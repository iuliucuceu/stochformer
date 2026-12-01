"""Training loop: offline + online via the same `ShardReader` interface.

Features:

- Z-score stats from the simulator's sidecar (`zscore_stats.npz`; the shards
  are already preprocessed); a reader bootstrap batch seeds the SDE.
- Objective-agnostic (`model/objectives.py`: DSM, FM velocity, dual head); for
  DSM the SDE is built with scale_min propagated (safe for VESDE σ_min
  overrides).
- Optional attention-mask mode (TrainConfig.attention_mask_mode).
- Structured-random / posterior / likelihood / joint / random conditioning.
- LR schedules: cosine, constant, "wsd" and "hold_anneal" (host-driven).
- Best-loss tracking with `checkpoint_best.pkl` save (and an optional
  calibration-selected `checkpoint_calib.pkl`).
- Optional validation loop (val_reader) with the schedule's stop criteria and
  the deterministic anchor monitor.
- Optional posterior-width monitoring with the SAME SamplerConfig the
  production sampler uses, plus the scheduled probes and TARP reads.
- Optional parameter (Polyak) weight EMA.
- Resume from a prior checkpoint (params + optimizer state + weight EMA +
  tracker state; the RNG restarts from `seed`).
- rebalance_loss forwarded to probjax's DSM loss.
"""

from __future__ import annotations

import collections
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..core.contracts import ModelCheckpoint, TokenMetadata
from ..core.metadata import SimulationMetadata
from ..core.pacer import banner as _banner
from ..data.shards import ShardReader
from ..data.stats import ZScore
from ..model.conditioning import make_condition_mask
from ..model.objectives import get_objective, is_dsm_objective
from ..data.gaps import GapAugmentConfig, apply_presence, sample_gap_presence
from ..model.score_network import build_score_network, make_node_id
from .checkpoint import load_checkpoint, save_checkpoint
from .config import TrainConfig, as_dict
from .during_training import BestTracker, CalibTracker, prune_checkpoints, validation_step


def _param_count(params: Any) -> int:
    """Total scalar count across a JAX/Haiku PyTree."""
    leaves = jax.tree_util.tree_leaves(params)
    return int(sum(int(np.prod(np.asarray(l).shape)) for l in leaves))


def _print_sigma_min_margin_warning(
    cfg: TrainConfig, metadata: SimulationMetadata, t0: float,
) -> None:
    """Warn at boot if σ_min would crush a known-narrow posterior.

    Two regimes (the reference posterior may be eryn MCMC or legacy NS;
    which one does not matter, only that one exists):

    - **Reference present** (loaded via
      `core.reference_obs.load_reference_posterior_samples`): compute the
      empirical z-scored posterior std per param and the ratio
      `r_p = σ_min / σ_z`. Warn for any `r_p > 0.1`.
    - **No reference**: print a one-line diagnostic showing σ_min vs the
      *prior* std (z-scored ≈ 1 by construction); no warning, since we
      can't tell whether the posterior shrinks below σ_min without it.
    """
    from ..core.reference_obs import load_reference_posterior_samples
    from ..model.objectives import is_dsm_objective

    sigma_min = float(cfg.sigma_min)
    if not is_dsm_objective(cfg):
        # FM/dual paths never touch the VESDE σ(t): their resolution floor is
        # the SI/OT std floor (scale_min / ot_sigma_min), so the σ_min margin
        # number below would be meaningless.
        _banner("train", t0,
                f"σ_min margin: skipped — objective={getattr(cfg, 'objective', '?')} "
                f"(floor is scale_min={getattr(cfg, 'scale_min', None)}, not VESDE σ_min)")
        return
    if cfg.sde_name.lower() != "vesde":
        # σ_min only acts as a resolution floor for VESDE; VPSDE uses βs.
        _banner("train", t0,
                f"σ_min margin: skipped — sde={cfg.sde_name} (only VESDE has σ_min floor)")
        return

    schema = metadata.schema
    save_dir = Path(cfg.save_dir)

    # Per-param data std needed for z-scoring.
    zscore_path = Path(cfg.data_root) / "zscore_stats.npz"
    if not zscore_path.exists():
        return  # the loader will already have errored out by now anyway
    with np.load(zscore_path) as z:
        zmean = np.asarray(z["mean"])
        zstd = np.asarray(z["std"])
    # Prior std per param.
    low, high = schema.prior_low_high()
    prior_std = (high - low) / np.sqrt(12.0)
    theta_dim = schema.theta_dim
    # The per-param theta z-score std lives at indices [0..theta_dim-1].
    theta_zstd = zstd[:theta_dim]

    ref = load_reference_posterior_samples(
        0, data_root=Path(cfg.data_root), save_dir=save_dir,
    )
    if ref is None:
        zscored_prior = prior_std / np.maximum(theta_zstd, 1e-12)
        worst = float(sigma_min / np.min(zscored_prior))
        _banner("train", t0,
                f"σ_min margin: σ_min={sigma_min:.2e}  "
                f"σ_min / min(σ_prior_zscored)={worst:.3f}  "
                "(no MCMC/NS reference at <data_root>/reference/posterior_mcmc_obs0.npz, "
                "<save_dir>/reference/posterior_mcmc_obs0.npz, "
                "<data_root>/reference/ns_obs0.npz, or "
                "<save_dir>/reference/ns_obs0.npz; "
                "drop one to enable empirical-posterior margin checking)")
        return

    ref_samples, ref_label = ref
    ref_std = ref_samples.std(axis=0)
    ref_zscored = ref_std / np.maximum(theta_zstd.astype(np.float64), 1e-12)
    ratios = sigma_min / np.maximum(ref_zscored, 1e-30)
    worst_idx = int(np.argmax(ratios))
    worst_name = schema.names[worst_idx]
    worst_ratio = float(ratios[worst_idx])
    _banner("train", t0,
            f"σ_min margin ({ref_label}-empirical): σ_min={sigma_min:.2e}  "
            f"worst σ_min/σ_post_zscored = {worst_ratio:.3f} for {worst_name}")
    flagged: list[str] = []
    for j, name in enumerate(schema.names):
        if ratios[j] > 0.1:
            flagged.append(f"{name}={ratios[j]:.2f}")
    if flagged:
        _banner("train", t0,
                "σ_min WARNING: ratio > 0.1 for [" + ", ".join(flagged) + "] "
                "— σ_min likely undersells the posterior. Consider lowering σ_min "
                "(see stochastic run-16 P_noise: ratio 12.5 → unresolvable).")


def _resolve_monitor_obs(
    data_root: Path, obs_idx: int,
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Resolve `(x_obs, theta_true, source_str)` for the posterior monitor.

    The monitor passes `x_obs` to `sample_posterior`, which dispatches on
    `ckpt.data_layout`. Each layout has a different obs-input convention:

      - `periodogram_1ch` (single-channel X / A): obs<i>.npz['x_raw'] is
        `(n_cg,)` float32 raw log10 periodogram. `sample_posterior` applies
        `apply_preprocessing(ref_log_psd subtract)` + internal z-score.
      - `matrix9_xyz` (XYZ): obs<i>.npz['x_raw'] is `(n_cg, 3, 3)`
        complex128 raw coarse sample covariance (eryn input format; must
        stay c128: c64 quantization sits at the simulator's regularizer
        floor and flips many bins to non-PSD, which breaks the eryn
        Wishart loglik).
        `sample_posterior_xyz` applies matrix prewhitening + 9-channel +
        band-order + internal z-score via `ckpt.matrix_whitening`.
      - the segmented layouts (`*_seg`): obs<i>.npz['x'] is the packed
        network input (see the comment in the body).

    This function returns whatever's stored, without re-casting types:
    complex arrays come through as complex (a float32 cast would silently
    discard the imaginary part of XYZ obs `x_raw`); sample_posterior
    dispatches on dtype/shape, and the contract checks happen there.

    Lookup order:
      1. `<data_root>/reference/obs{obs_idx}.npz` (canonical fiducial).
      2. First sample of `<data_root>/shards/test/test_000.npz` (raw).
         For X this is `(n_cg,)`; for XYZ this is `(9, n_cg)` un-z-scored
         9-channel banded, a form sample_posterior_xyz accepts.
      3. Neither found → return (None, None, "disabled").
    """
    ref_path = data_root / "reference" / f"obs{obs_idx}.npz"
    if ref_path.exists():
        with np.load(ref_path, allow_pickle=False) as npz:
            # The SEGMENTED layouts store the packed network input as `x` and
            # keep `x_raw` for the reference likelihood. Handing `x_raw` to
            # `sample_posterior` there would mean re-implementing the device
            # packer (whitener + 22 physics channels + z-score, in that order)
            # in the inference env, i.e. a second packing path free to drift
            # from the writer's.
            layout = (
                str(npz["data_layout"]) if "data_layout" in npz.files else ""
            )
            key = "x" if (layout.endswith("_seg") and "x" in npz.files) else "x_raw"
            x_obs = np.asarray(npz[key])  # dtype preserved (complex for XYZ)
            theta_true = (
                np.asarray(npz["theta_true"], dtype=np.float32)
                if "theta_true" in npz.files else None
            )
        return x_obs, theta_true, f"{ref_path}[{key}]"

    test_path = data_root / "shards" / "test" / "test_000.npz"
    if test_path.exists():
        with np.load(test_path, allow_pickle=False) as npz:
            test_x = np.asarray(npz["x"])
            # X path: (n, n_cg) → first row. XYZ path: (n, 9, n_cg) → first
            # sample's (9, n_cg) slice. sample_posterior_xyz accepts the
            # 2D form directly.
            x_obs = test_x[0]
            theta_true = (
                np.asarray(npz["theta"][0], dtype=np.float32)
                if "theta" in npz.files else None
            )
        return x_obs, theta_true, str(test_path)

    return None, None, "disabled"


def _gpu_mem_stats() -> dict[str, int] | None:
    """Best-effort GPU memory; returns None if unavailable.

    JAX 0.4.23 on GPU exposes `device.memory_stats()` with `bytes_in_use` (the
    current live allocation, between steps) and `peak_bytes_in_use` (the all-time
    high-water mark, which is what matters for OOM headroom, since it captures
    the in-step spike from the sim Cholesky + activations). On CPU and on older
    driver stacks it returns None or raises; we swallow either case so the
    columns simply go missing on platforms that can't report them.

    Returns `{"gpu_bytes_in_use": int[, "gpu_peak_bytes_in_use": int]}` or None.
    """
    try:
        device = jax.devices()[0]
        if device.platform != "gpu":
            return None
        stats = device.memory_stats()
        if not isinstance(stats, dict):
            return None
        out: dict[str, int] = {}
        cur = stats.get("bytes_in_use")
        if cur is not None:
            out["gpu_bytes_in_use"] = int(cur)
        peak = stats.get("peak_bytes_in_use")
        if peak is not None:
            out["gpu_peak_bytes_in_use"] = int(peak)
        return out or None
    except Exception:
        return None


def _print_boot_summary(
    cfg: TrainConfig,
    metadata: SimulationMetadata,
    params: Any,
    n_train_shards: int | None,
    n_val_shards: int | None,
    t0: float,
) -> None:
    """Pre-loop summary block, mostly for catching dumb config issues."""
    schema = metadata.schema
    pcount = _param_count(params)
    devices = jax.devices()
    dev_str = f"{devices[0].platform}:{getattr(devices[0], 'device_kind', '?')}" if devices else "?"
    low_arr, high_arr = schema.prior_low_high()
    bounds_str = ",".join(
        f"({lo:.2g},{hi:.2g})" for lo, hi in zip(low_arr.tolist(), high_arr.tolist())
    )

    _banner("train", t0, f"device={dev_str}  data_root={cfg.data_root}")
    _banner("train", t0,
            f"shards: train={n_train_shards}  val={n_val_shards}  "
            f"online_mode={cfg.online_mode}")
    _banner("train", t0,
            f"schema: dim={schema.theta_dim}  names={list(schema.names)}")
    _banner("train", t0, f"        bounds={bounds_str}")
    _banner("train", t0,
            f"x: n_cg={metadata.freq.n_cg}  channels={metadata.channels}  "
            f"tdi={metadata.tdi_gen}")
    t_kind_resolved = _resolve_t_sampling_kind(cfg)
    if t_kind_resolved == "karras_lognormal":
        t_kind_str = (
            f"karras_lognormal(P_mean={cfg.karras_p_mean:g}, "
            f"P_std={cfg.karras_p_std:g})"
        )
    else:
        t_kind_str = t_kind_resolved
    _banner("train", t0,
            f"sde: {cfg.sde_name}  sigma=[{cfg.sigma_min:g}, {cfg.sigma_max:g}]  "
            f"T=[{cfg.T_min:g}, {cfg.T_max:g}]  t_sampling={t_kind_str}")
    _banner("train", t0,
            f"loss weighting: weight_fn_kind={cfg.weight_fn_kind}"
            + (f"  γ={cfg.min_snr_gamma:g}" if cfg.weight_fn_kind == "min_snr_gamma" else ""))
    _banner("train", t0,
            f"arch: {cfg.embedder_cls_name}  token_dim={cfg.token_dim}  "
            f"layers={cfg.num_layers}  heads={cfg.num_heads}")
    _banner("train", t0,
            f"        params={pcount/1e6:.2f}M  "
            f"conditioning={cfg.conditioning_mode}  attn_mask={cfg.attention_mask_mode}")
    _banner("train", t0,
            f"lr: peak={cfg.learning_rate:g}  min={cfg.min_learning_rate:g}  "
            f"warmup={cfg.warmup_steps}  cosine={cfg.use_cosine_lr}")
    _banner("train", t0,
            f"batch={cfg.batch_size}  steps={cfg.num_steps}  "
            f"log_every={cfg.log_every}  ckpt_every={cfg.checkpoint_every}")
    _banner("train", t0,
            f"sampler: {cfg.sampler.method}  num_steps={cfg.sampler.num_steps}  "
            f"batch_size={cfg.sampler.batch_size}")


def _load_zscore_sidecar(data_root: Path) -> tuple[ZScore, np.ndarray]:
    """Load the z-score stats written by the simulator's offline_writer.

    Contract: `<data_root>/zscore_stats.npz` contains per-NODE `mean` and
    `std` arrays (one node per theta parameter, then the layout's data nodes:
    one for `periodogram_1ch`, the six writer bands of `matrix9_xyz`, the
    channel nodes shared across segments and bins on the segmented layouts),
    a `min_std` scalar, and the writer's per-token `node_id` map
    (`offline_writer._per_token_node_id*`, `data.segment_layout`). The map is
    returned unchecked.
    """
    path = data_root / "zscore_stats.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Expected z-score sidecar at {path}. Regenerate the dataset "
            "with the current simulator (normalization is now sim-side)."
        )
    d = np.load(path)
    zs = ZScore(
        mean=np.asarray(d["mean"], dtype=np.float32),
        std=np.asarray(d["std"], dtype=np.float32),
        min_std=float(d["min_std"]),
    )
    sidecar_node_id = np.asarray(d["node_id"], dtype=np.int64)
    return zs, sidecar_node_id


def to_training_theta_convention(
    theta: np.ndarray, *, schema: Any, normalize_params: bool, z_score_data: bool,
    z_score: ZScore, node_id: np.ndarray,
) -> np.ndarray:
    """Raw physical theta -> exactly what a TRAINING shard stores.

    `zs(normalize(theta))`, matching `offline_writer` (the train/val shard writer)
    and `online_producer`. A function of its own so the conversion is testable,
    because getting it wrong is silent.

    THE TWO CONVENTIONS, AND WHY BOTH ARE RIGHT
    -------------------------------------------
    `shards/{train,val}/` store `zs(normalize(theta))`: that is the network's
    input space.

    `shards/test/` stores RAW PHYSICAL theta, deliberately. It is a
    `(theta_true, x)` pairs file for `mini_sbc_tarp_probe` and
    `cli/diagnostics._load_test_pairs`, both of which rank it against RAW
    posterior draws, and the loader ASSERTS it is raw: a normalised truth ranked
    against raw draws sends every p-value to 0, and mini-TARP would normalise an
    already-normalised vector.

    So anything that reads `shards/test/` and feeds it to the NETWORK has to
    convert, as the deterministic anchor val monitor does through this function.
    Without it the theta tokens are off by large factors and `val_loss_anchor`
    is not the training risk at all.
    """
    out = np.asarray(theta, dtype=np.float32)
    if normalize_params:
        out = np.asarray(schema.normalize(out), dtype=np.float32)
    if z_score_data:
        out = np.asarray(z_score(out, np.asarray(node_id)[: schema.theta_dim]),
                         dtype=np.float32)
    return out


def to_training_x_convention(
    x: np.ndarray, *, theta_dim: int, z_score_data: bool, z_score: ZScore,
    data_layout: str,
) -> np.ndarray:
    """Raw test-shard `x` -> exactly what a TRAINING shard stores.

    The x half of the anchor monitor's conversion (the theta half is
    `to_training_theta_convention`). `shards/test/` stores `x` UN-z-scored
    (`offline_writer._write_test_shards_and_obs_bundle_xyz` saves
    `_decompose_S_cg_to_9channel_banded(...)` directly), while a train/val
    shard stores `zs(...)` of the same thing (`pack_normalized_shard` z-scores
    the joint `[theta || x_flat]` in one call). Handing the raw table to
    `_build_batch` would feed the network DATA tokens several times too large
    on the cross channels, whose writer-band z-score std is much smaller than
    the autos'.

    The z-score node grouping is the WRITER's six data bands
    (`whitening.WRITER_BAND_GROUPS`: 3 autos, then each cross channel's Re/Im
    pair sharing a node), NOT the trainer's `make_node_id`, which gives one node
    per channel (9 for `matrix9_xyz`) and would index past the end of a
    `theta_dim + 6` sidecar.
    """
    x = np.asarray(x, dtype=np.float32)
    if not z_score_data:
        return x
    if data_layout.endswith("_seg"):
        # The segmented packers z-score on the device and store `x` already
        # converted, so there is nothing left to do.
        return x
    if data_layout == "periodogram_1ch":
        # `offline_writer._per_token_node_id`: the WHOLE data block is one node,
        # at index `theta_dim`.
        mu = float(np.asarray(z_score.mean)[int(theta_dim)])
        sd = float(np.asarray(z_score.std)[int(theta_dim)])
        return ((x - mu) / sd).astype(np.float32)
    if data_layout != "matrix9_xyz":
        raise ValueError(
            f"to_training_x_convention does not know the z-score node map for "
            f"data_layout={data_layout!r}; refusing to convert silently."
        )
    from ..data.whitening import zscore_channel_stats

    mu, sd = zscore_channel_stats(z_score, int(theta_dim))
    mu = np.asarray(mu, dtype=np.float32).reshape(1, -1, 1)
    sd = np.asarray(sd, dtype=np.float32).reshape(1, -1, 1)
    if x.ndim != 3 or x.shape[1] != mu.shape[1]:
        raise ValueError(
            f"expected test-shard x of shape (N, {mu.shape[1]}, n_cg) for "
            f"matrix9_xyz, got {x.shape}"
        )
    return ((x - mu) / sd).astype(np.float32)


_VAL_GUARD_COLUMNS: tuple[str, ...] = ("ema", "live")


def _val_guard_input(val_loss: float | None, row: dict, column: str) -> float | None:
    """The val number the divergence guard reads (`TrainConfig.val_guard_column`).

    "ema" (default) is the validated (shipped) weights' `val_loss`. "live" is
    `val_loss_raw`, the live weights on the same batches.
    `val_loss_raw` is only logged when the validated weights ARE the EMA; when
    they are not (EMA off, or before its warmup) `val_loss` already is the live
    loss, so "live" falls back to it rather than skipping the update.
    """
    if val_loss is None or column == "ema":
        return val_loss
    raw = row.get("val_loss_raw")
    return val_loss if raw is None else float(raw)


def resolve_cooldown(cfg: TrainConfig) -> tuple[int, int]:
    """`(cooldown_start_step, cooldown_steps)` for the "wsd" schedule.

    `cooldown_start_step=None` means "plateau-triggered"; until the trigger fires
    there is no cooldown, which the STATIC schedule expresses by putting the start
    at `num_steps` (so the constant phase runs to the cap and the LR never decays).
    The dynamic path overwrites it once the detector fires.

    That parking is ONLY the shape of the pure-function schedule. The cooldown is
    RESERVED out of the step budget by `WsdController.latest_start`, so the
    constant phase can never run past `num_steps - cooldown_steps` (see the
    backstop in the training loop); otherwise a late plateau would truncate the
    cooldown and ship a model part-way down it, with no warning.

    `cooldown_steps=0` derives `max(30000, 0.15 * start)`, i.e. 15% of the TOTAL
    step budget when the cooldown is plateau-triggered. The 30000 floor is
    3 EMA time constants at `param_ema_decay` 0.9999; the 0.15 sits inside
    Hagele et al.'s "< 20% matches cosine" band and above their "10k steps
    sufficed on a 200k run" floor.
    """
    start = cfg.cooldown_start_step
    start = int(cfg.num_steps) if start is None else int(start)
    steps = int(cfg.cooldown_steps)
    if steps <= 0:
        steps = max(30_000, int(round(0.15 * max(start, 1))))
    return start, steps


class WsdController:
    """Host-side state machine for warmup -> constant -> (1-sqrt) cooldown.

    The cooldown START is not known when the schedule is built: it is whenever
    the val-plateau detector fires. An optax `Schedule` is a pure function of
    step, so a plateau-triggered cooldown cannot be one; hence this, plus
    `optax.inject_hyperparams`, which puts the learning rate in `opt_state` as a
    settable leaf so the host can drive it without recompiling and without
    disturbing the Adam moments.

    Phases, and what fires the transition:

        warmup    step < warmup_steps           linear floor -> peak
        constant  until `trigger(step)`         flat at peak
        cooldown  cooldown_steps after that     (1-sqrt) peak -> floor
        done      `finished(step)` is True      the loop stops

    The cooldown is RESERVED out of the budget: `latest_start` is the last step at
    which it can begin and still finish inside `num_steps`, and the training loop
    force-triggers there if the plateau has not fired. Without that the schedule
    silently degrades: a late plateau truncates the anneal and no plateau at all
    means no anneal.

    `cooldown_start_step` set explicitly in the config pins the transition and
    makes `trigger()` a no-op (park it at or beyond `num_steps` and the run is a
    pure constant-LR measurement). A static config wins over a resumed sidecar
    for BOTH the start and the length.
    """

    def __init__(self, cfg: TrainConfig) -> None:
        self.peak = float(cfg.learning_rate)
        self.floor = float(cfg.min_learning_rate)
        self.warmup = max(int(cfg.warmup_steps), 0)
        static_start, steps = resolve_cooldown(cfg)
        self.cooldown_steps = int(steps)
        self.static = cfg.cooldown_start_step is not None
        # `None` => not yet triggered. With a static start we are "triggered"
        # from the outset at that step.
        self.cooldown_start: int | None = int(static_start) if self.static else None
        self.num_steps = int(cfg.num_steps)

    # --- state machine -----------------------------------------------------

    def trigger(self, step: int) -> bool:
        """Begin the cooldown at `step`. Returns False if already triggered."""
        if self.cooldown_start is not None:
            return False
        self.cooldown_start = int(step)
        return True

    @property
    def triggered(self) -> bool:
        return self.cooldown_start is not None

    @property
    def latest_start(self) -> int:
        """Last step at which the cooldown can begin and still finish by `num_steps`.

        The training loop force-triggers here when the plateau has not fired, so
        the anneal is guaranteed rather than conditional on a detector. Clamped
        at `0` for the degenerate case `cooldown_steps >= num_steps`, which the
        preflight refuses.
        """
        return max(int(self.num_steps) - int(self.cooldown_steps), 0)

    def finished(self, step: int) -> bool:
        return (self.cooldown_start is not None
                and int(step) >= self.cooldown_start + self.cooldown_steps)

    def lr(self, step: int) -> float:
        s = float(step)
        if self.warmup > 0 and s < self.warmup:
            return self.floor + (self.peak - self.floor) * (s / float(self.warmup))
        if self.cooldown_start is None or s < float(self.cooldown_start):
            return self.peak
        frac = (s - float(self.cooldown_start)) / float(max(self.cooldown_steps, 1))
        frac = min(max(frac, 0.0), 1.0)
        return self.floor + (self.peak - self.floor) * (1.0 - frac ** 0.5)

    def phase(self, step: int) -> str:
        if self.warmup > 0 and step < self.warmup:
            return "warmup"
        if self.cooldown_start is None or step < self.cooldown_start:
            return "constant"
        return "done" if self.finished(step) else "cooldown"

    # --- resume ------------------------------------------------------------

    def state_dict(self) -> dict:
        return {"cooldown_start": self.cooldown_start,
                "cooldown_steps": int(self.cooldown_steps)}

    def load_state_dict(self, d: dict) -> None:
        if not d:
            return
        cs = d.get("cooldown_start")
        # A STATIC config always wins, for the LENGTH as well as the start: it is
        # what the config says this run is, and a resumed dynamic trigger must not
        # silently override it. Guarding only the start would let a run resumed
        # from another run's checkpoint inherit that run's cooldown length.
        if self.static:
            return
        if cs is not None:
            self.cooldown_start = int(cs)
        if d.get("cooldown_steps"):
            self.cooldown_steps = int(d["cooldown_steps"])


class HoldAnnealController:
    """warmup -> HOLD at peak -> ANNEAL to the floor -> TAIL at the floor -> cap.

    Unlike `WsdController` there is NO dynamic trigger: `hold_steps` and
    `anneal_steps` are chosen ad hoc per task and the shape is fully determined
    at boot. That is deliberate:

      * the anneal is worth far more than the same compute at constant LR: the
        excess posterior width it removes in a short anneal would take
        constant-LR training orders of magnitude more steps;
      * but WHERE it starts barely matters.

    So the thing worth guaranteeing is that the anneal HAPPENS and COMPLETES, not
    that it begins at a cleverly-chosen step. A dynamic trigger buys nothing and
    adds schedule luck.

    THE TAIL IS OPTIONAL AND USUALLY WASTEFUL. It exists because `anneal_end`
    may be less than `num_steps`. With the schedule owning the horizon there are
    no val stopping criteria that need un-confounded room after the anneal, so a
    tail is just constant-LR training at the floor, which improves the posterior
    width only slowly. Prefer `hold_steps + anneal_steps == num_steps` and spend
    the whole budget annealing; the cosine's own flat approach to the floor
    gives the end of a long anneal the character a tail would have.

    `hold_steps == warmup_steps` with `anneal_steps == num_steps - warmup_steps`
    and `anneal_shape="cosine"` reproduces the "cosine" schedule.
    """

    def __init__(self, cfg: TrainConfig) -> None:
        self.peak = float(cfg.learning_rate)
        self.floor = float(cfg.min_learning_rate)
        self.warmup = max(int(cfg.warmup_steps), 0)
        self.num_steps = int(cfg.num_steps)
        self.hold = int(getattr(cfg, "hold_steps", 0) or 0)
        self.anneal = int(getattr(cfg, "anneal_steps", 0) or 0)
        self.shape = str(getattr(cfg, "anneal_shape", "one_minus_sqrt")).lower()
        if self.shape not in ("one_minus_sqrt", "cosine", "linear"):
            raise ValueError(
                f"anneal_shape must be 'one_minus_sqrt', 'cosine' or 'linear'; "
                f"got {self.shape!r}"
            )
        if self.anneal <= 0:
            raise ValueError("hold_anneal needs anneal_steps > 0")
        if self.hold < self.warmup:
            raise ValueError(
                f"hold_steps ({self.hold}) must be >= warmup_steps "
                f"({self.warmup}): the warmup lives INSIDE the hold phase"
            )
        if self.hold + self.anneal > self.num_steps:
            raise ValueError(
                f"hold_steps + anneal_steps ({self.hold + self.anneal}) exceeds "
                f"num_steps ({self.num_steps}), so the anneal could not complete. "
                "That is the run54 defect; the cap must leave room for the whole "
                "anneal plus whatever tail the stopping criteria need."
            )

    # --- geometry ----------------------------------------------------------

    @property
    def anneal_end(self) -> int:
        return self.hold + self.anneal

    def phase(self, step: int) -> str:
        s = int(step)
        if self.warmup > 0 and s < self.warmup:
            return "warmup"
        if s < self.hold:
            return "hold"
        if s < self.anneal_end:
            return "anneal"
        return "tail"

    def annealed(self, step: int) -> bool:
        """True once the anneal is fully spent (logged as `cooldown_complete`)."""
        return int(step) >= self.anneal_end

    def _decay(self, frac: float) -> float:
        f = min(max(float(frac), 0.0), 1.0)
        if self.shape == "one_minus_sqrt":
            return 1.0 - f ** 0.5
        if self.shape == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * f))
        return 1.0 - f

    def lr(self, step: int) -> float:
        s = float(step)
        if self.warmup > 0 and s < self.warmup:
            return self.floor + (self.peak - self.floor) * (s / float(self.warmup))
        if s < float(self.hold):
            return self.peak
        frac = (s - float(self.hold)) / float(max(self.anneal, 1))
        return self.floor + (self.peak - self.floor) * self._decay(frac)

    # --- resume ------------------------------------------------------------
    # Nothing to carry: the schedule is a pure function of the step, which is the
    # point. A requeue reproduces it exactly.

    def state_dict(self) -> dict:
        return {"hold": self.hold, "anneal": self.anneal, "shape": self.shape}

    def load_state_dict(self, d: dict) -> None:
        return None


def _build_grad_clip(cfg: TrainConfig) -> tuple[Any, str]:
    """The gradient-clip transform + a one-line description for the boot banner.

    `grad_clip_kind` exists because a GLOBAL-NORM threshold is an ABSOLUTE knob
    on a quantity whose scale is set by the objective, and this project runs
    DSM against FM head-to-head.

    The gradient norms are proportionate to the loss levels, which differ by
    more than an order of magnitude between the two, so one shared threshold
    can clip every DSM step and no FM step: a pure scale artifact, the same
    class of defect as an absolute val-rate threshold. Its effect is not
    cosmetic: the DSM arm is then trained with every single update rescaled to
    a fixed norm, i.e. effectively normalised gradients, while its FM twin runs
    unclipped AdamW. Two arms that differ in that are not a controlled
    comparison of objectives.

    Kinds:
      "global_norm" (DEFAULT) : `optax.clip_by_global_norm(clip_max_norm)`.
            Kept as the default so older configs keep their meaning, NOT
            because it is the right choice for a paired run.
      "adaptive"              : `optax.adaptive_grad_clip(clip_max_norm)`, the
            unit-wise ratio clip of Brock+ 2102.06171. The threshold is on
            ||g_unit|| / ||W_unit||, which is dimensionless, so ONE number means
            the same thing on both arms. This is also exactly what upstream
            Simformer uses (`scoresbibm/methods/score_transformer.py`:
            `optax.chain(optax.adaptive_grad_clip(10.0), optax.adam(schedule))`),
            and at 10.0 it is a NaN guard rather than a regulariser: it fires
            only when a layer's gradient norm exceeds 10x its weight norm.
      "none"                  : no clipping (`optax.identity`).

    RECOMMENDED for a DSM/FM pair: `grad_clip_kind: adaptive` with
    `clip_max_norm: 10.0`, which reproduces upstream Simformer and treats the
    two arms identically. Resume note: all three transforms carry an EMPTY state
    namedtuple, so an `.optstate.pkl` written under one restores under another;
    only the class name in the pytree differs.
    """
    kind = str(getattr(cfg, "grad_clip_kind", "global_norm")).lower()
    c = float(cfg.clip_max_norm)
    if kind == "global_norm":
        return optax.clip_by_global_norm(c), (
            f"global_norm at {c:g} (ABSOLUTE: it means different things on "
            f"objectives with different loss scales; watch the `clip_frac` column)"
        )
    if kind == "adaptive":
        return optax.adaptive_grad_clip(c), (
            f"adaptive (unit-wise ||g||/||W|| ratio) at {c:g}: scale-free, "
            f"upstream Simformer's choice"
        )
    if kind == "none":
        return optax.identity(), "NONE (relying on the NaN/Inf guard alone)"
    raise ValueError(
        f"grad_clip_kind must be 'global_norm', 'adaptive' or 'none'; got {kind!r}"
    )


def _set_injected_lr(opt_state: Any, lr: float) -> Any:
    """Write `lr` into an `inject_hyperparams` leaf of `opt_state`.

    Returns `opt_state` unchanged if no injected state is present, so the cosine
    path (which does not use injection) is untouched.
    """
    import jax.numpy as _jnp

    def _fix(node):
        hp = getattr(node, "hyperparams", None)
        if isinstance(hp, dict) and "learning_rate" in hp:
            return node._replace(
                hyperparams={**hp, "learning_rate": _jnp.asarray(lr, _jnp.float32)}
            )
        return node

    if isinstance(opt_state, tuple):
        return tuple(_fix(n) for n in opt_state)
    return _fix(opt_state)


def _make_wsd_schedule(cfg: TrainConfig) -> optax.Schedule:
    """warmup -> constant -> (1-sqrt) cooldown, as a pure function of step.

    Cooldown shape, Hagele et al. 2024 eq. (1-sqrt):

        f(n) = 1 - sqrt( (n - (N - N_decay)) / N_decay )

    which decays from 1 to 0 over the cooldown and is the form they measure to
    consistently beat linear decay. The LR runs from `learning_rate` down to
    `min_learning_rate` (set `min_learning_rate: 0.0` to decay to zero).
    """
    peak = float(cfg.learning_rate)
    floor = float(cfg.min_learning_rate)
    warm = max(int(cfg.warmup_steps), 0)
    cd_start, cd_steps = resolve_cooldown(cfg)

    def sched(step):
        s = jnp.asarray(step, dtype=jnp.float32)
        # Linear warmup from `floor` to `peak`, then flat at `peak`.
        w = 1.0 if warm == 0 else jnp.clip(s / float(warm), 0.0, 1.0)
        lr_up = floor + (peak - floor) * w
        # (1-sqrt) cooldown, clamped so the schedule is defined past its end.
        frac = jnp.clip((s - float(cd_start)) / float(max(cd_steps, 1)), 0.0, 1.0)
        lr_down = floor + (peak - floor) * (1.0 - jnp.sqrt(frac))
        return jnp.where(s < float(cd_start), lr_up, lr_down)

    return sched


def _make_lr_schedule(cfg: TrainConfig, start_step: int = 0) -> optax.Schedule:
    """The optax LR schedule for `lr_schedule_kind`, shifted by `start_step`.

    With `start_step > 0` the schedule is shifted so its step 0 sees the LR the
    unshifted schedule has at `start_step`. "cosine" (with `use_cosine_lr` and
    `num_steps > warmup_steps`) is optax's warmup-cosine; otherwise "cosine" and
    "constant" give a constant LR. "wsd" and "hold_anneal" are driven host-side
    by their controllers through `inject_hyperparams`; their static forms here
    answer LR queries outside the loop.
    """
    kind = str(getattr(cfg, "lr_schedule_kind", "cosine")).lower()
    if kind not in ("cosine", "wsd", "constant", "hold_anneal"):
        raise ValueError(
            "lr_schedule_kind must be 'cosine', 'wsd', 'hold_anneal' or "
            f"'constant'; got {kind!r}"
        )
    if kind == "hold_anneal":
        # Driven host-side from `HoldAnnealController` via `inject_hyperparams`,
        # exactly like "wsd". This static form exists only so anything that asks
        # the schedule for an LR outside the loop gets the right answer.
        _h = HoldAnnealController(cfg)

        def _sched(step):
            s_ = jnp.asarray(step, dtype=jnp.float32) + float(start_step)
            warm = float(max(_h.warmup, 1))
            lr_warm = _h.floor + (_h.peak - _h.floor) * jnp.clip(s_ / warm, 0.0, 1.0)
            frac = jnp.clip((s_ - float(_h.hold)) / float(max(_h.anneal, 1)), 0.0, 1.0)
            if _h.shape == "one_minus_sqrt":
                dec = 1.0 - jnp.sqrt(frac)
            elif _h.shape == "cosine":
                dec = 0.5 * (1.0 + jnp.cos(jnp.pi * frac))
            else:
                dec = 1.0 - frac
            lr_dec = _h.floor + (_h.peak - _h.floor) * dec
            return jnp.where(s_ < float(_h.warmup), lr_warm,
                             jnp.where(s_ < float(_h.hold), _h.peak, lr_dec))

        return _sched
    if kind == "wsd":
        base = _make_wsd_schedule(cfg)
        if start_step == 0:
            return base
        return lambda step: base(jnp.asarray(step) + start_step)

    # optax convention: `decay_steps` is the TOTAL schedule length (warmup
    # + cosine decay combined). Inside the schedule the cosine phase covers
    # `decay_steps - warmup_steps`, which must be ≥ 1.
    if kind == "cosine" and cfg.use_cosine_lr and cfg.num_steps > cfg.warmup_steps:
        base = optax.warmup_cosine_decay_schedule(
            init_value=cfg.min_learning_rate,
            peak_value=cfg.learning_rate,
            warmup_steps=cfg.warmup_steps,
            decay_steps=max(cfg.warmup_steps + 1, cfg.num_steps),
            end_value=cfg.min_learning_rate,
        )
    else:
        base = optax.constant_schedule(cfg.learning_rate)

    if start_step == 0:
        return base

    # Shift the schedule so resumed step 0 sees the LR the original schedule
    # would have seen at `start_step`.
    def shifted(step):
        return base(jnp.asarray(step) + start_step)
    return shifted


def _resolve_t_sampling_kind(cfg: TrainConfig) -> str:
    """Decide which t-sampling distribution to use, honouring legacy fields.

    When `t_sampling_kind` is left at the "uniform" default but the legacy
    `log_uniform_t=True` is set, upgrade to "log_uniform", so configs that set
    only the legacy field keep their meaning.
    """
    kind = (cfg.t_sampling_kind or "uniform").lower()
    if kind == "uniform" and bool(cfg.log_uniform_t):
        return "log_uniform"
    return kind


def _sample_times(
    rng: jax.Array,
    batch: int,
    T_min: float,
    T_max: float,
    *,
    kind: str,
    sigma_min: float,
    sigma_max: float,
    karras_p_mean: float,
    karras_p_std: float,
    logit_normal_mean: float = 0.0,
    logit_normal_std: float = 1.0,
) -> jax.Array:
    """Sample training t-points under one of four distributions.

    - "logit_normal"     : t = T_min + (T_max - T_min) sigmoid(m + s xi), xi ~ N(0,1).
                           FORWARD-time (FM/dual) kind: on the linear path the
                           log-SNR is 2 logit(t), so this draws lambda ~ N(2m, (2s)^2).
                           m > 0 moves samples toward the DATA end (t -> 1).

    - "uniform"          : t ∼ U[T_min, T_max].
    - "log_uniform"      : log t ∼ U[log T_min, log T_max].
    - "karras_lognormal" : log σ ∼ N(P_mean, P_std²) truncated to
                           [log σ_min, log σ_max], then inverted to t via
                           σ(t) = σ_min · (σ_max/σ_min)^t (the VESDE
                           closed form). Mass concentrates at σ ≈ exp(P_mean).
    """
    if kind == "logit_normal":
        xi = jax.random.normal(rng, shape=(batch,))
        u01 = jax.nn.sigmoid(logit_normal_mean + logit_normal_std * xi)
        return T_min + (T_max - T_min) * u01
    if kind == "log_uniform":
        log_t = (
            jax.random.uniform(rng, shape=(batch,))
            * (jnp.log(T_max) - jnp.log(T_min))
            + jnp.log(T_min)
        )
        return jnp.exp(log_t)
    if kind == "karras_lognormal":
        log_sigma_min = jnp.log(sigma_min)
        log_sigma_max = jnp.log(sigma_max)
        # Truncated normal in standard-normal units, then affine to (mean, std).
        lower = (log_sigma_min - karras_p_mean) / karras_p_std
        upper = (log_sigma_max - karras_p_mean) / karras_p_std
        z = jax.random.truncated_normal(rng, lower, upper, shape=(batch,))
        log_sigma = z * karras_p_std + karras_p_mean
        denom = log_sigma_max - log_sigma_min
        t = (log_sigma - log_sigma_min) / denom
        # Clamp to [T_min, T_max] (the truncation above guarantees t ∈ [0, 1]
        # but T_min may be > 0, e.g. 1e-5).
        return jnp.clip(t, T_min, T_max)
    # default: uniform
    return jax.random.uniform(rng, shape=(batch,)) * (T_max - T_min) + T_min


def _quantile_t(
    u: jax.Array,
    T_min: float,
    T_max: float,
    *,
    kind: str,
    sigma_min: float,
    sigma_max: float,
    karras_p_mean: float,
    karras_p_std: float,
    logit_normal_mean: float = 0.0,
    logit_normal_std: float = 1.0,
) -> jax.Array:
    """The inverse CDF of `_sample_times`: `t` at probability level `u`.

    `_quantile_t(U)` for `U ~ Uniform(0,1)` is distributed exactly as
    `_sample_times(...)`, which is what makes a stratified grid a change of
    ESTIMATOR and not a change of what is being estimated. The two must be kept
    in step; `tests/test_val_monitor.py` pins that by comparing the quantiles of
    a large `_sample_times` draw against this function.
    """
    u = jnp.clip(u, 1e-7, 1.0 - 1e-7)
    if kind == "logit_normal":
        xi = jax.scipy.special.ndtri(u)
        return T_min + (T_max - T_min) * jax.nn.sigmoid(logit_normal_mean + logit_normal_std * xi)
    if kind == "log_uniform":
        return jnp.exp(jnp.log(T_min) + u * (jnp.log(T_max) - jnp.log(T_min)))
    if kind == "karras_lognormal":
        # Truncated normal in standard-normal units, inverted, then the same
        # affine + sigma->t map `_sample_times` uses.
        log_sigma_min, log_sigma_max = jnp.log(sigma_min), jnp.log(sigma_max)
        lower = (log_sigma_min - karras_p_mean) / karras_p_std
        upper = (log_sigma_max - karras_p_mean) / karras_p_std
        ndtr = jax.scipy.stats.norm.cdf
        p = ndtr(lower) + u * (ndtr(upper) - ndtr(lower))
        z = jax.scipy.special.ndtri(jnp.clip(p, 1e-7, 1.0 - 1e-7))
        log_sigma = z * karras_p_std + karras_p_mean
        t = (log_sigma - log_sigma_min) / (log_sigma_max - log_sigma_min)
        return jnp.clip(t, T_min, T_max)
    # default: uniform
    return T_min + u * (T_max - T_min)


_TRACKER_SIDECAR = "checkpoint_latest.trackers.json"


def _save_tracker_state(
    save_dir: Path, step: int, best_tracker: Any, calib_tracker: Any,
    wsd: Any = None, post_stop: Any = None, val_guard: Any = None,
) -> None:
    """Persist best/calib tracker state beside `checkpoint_latest.pkl`.

    Same sidecar pattern as `.optstate.pkl`: kept out of the portable
    ModelCheckpoint, restored on resume. Without it a requeue restarts
    best-checkpoint selection from scratch inside each job segment (see
    `during_training.BestTracker`'s resume note). Written best-effort: losing
    the sidecar degrades to that, but it must never take the training run down.
    """
    payload = {"step": int(step), "best": best_tracker.state_dict()}
    if calib_tracker is not None:
        payload["calib"] = calib_tracker.state_dict()
    if wsd is not None:
        # Load-bearing on a requeue: without it a resumed run forgets that the
        # cooldown already began, goes back to the constant LR, and re-triggers
        # a fresh cooldown later, shipping a model that was annealed twice from
        # different points.
        payload["wsd"] = wsd.state_dict()
    if post_stop is not None:
        payload["post_stop"] = post_stop.state_dict()
    if val_guard is not None:
        payload["val_guard"] = val_guard.state_dict()
    try:
        tmp = Path(save_dir) / (_TRACKER_SIDECAR + ".tmp")
        with open(tmp, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, Path(save_dir) / _TRACKER_SIDECAR)
    except Exception:
        pass


def _load_tracker_state(resume_from: str | Path) -> dict | None:
    """Read the tracker sidecar that sits next to the resumed checkpoint."""
    p = Path(resume_from).parent / _TRACKER_SIDECAR
    if not p.exists():
        return None
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def _posterior_monitor(
    params: Any,
    cfg: TrainConfig,
    metadata: SimulationMetadata,
    diff_md: Any,
    z_score: ZScore,
    ref_log_psd: np.ndarray | None,
    step: int,
    mip: dict,
    obs_x: np.ndarray,
    theta_true: np.ndarray | None,
    rng: Any,
    *,
    matrix_whitening: Any = None,
    data_layout: str = "periodogram_1ch",
    ema_params: Any = None,
) -> dict[str, float]:
    """Wrap the current params in a ModelCheckpoint stub + call sample_posterior.

    The stub uses the SAME SamplerConfig stored in cfg.sampler: σ_min,
    scale_min, num_steps, method all match what production inference will
    use (and the EMA weights when the run samples from them).

    Contract: `obs_x` is a RAW observation as `_resolve_monitor_obs` returns
    it, sourced from `<data_root>/reference/obs{i}.npz` or
    `shards/test/test_000.npz` (for `periodogram_1ch` the raw log10 PSD; a
    preprocessed shard's `x` would trip `sample_posterior`'s [-50, -25]
    guard). There is no exception handling here, so monitor failures
    surface rather than being swallowed.
    """
    from .during_training import posterior_width_check

    ckpt_stub = _make_checkpoint(
        params, cfg, metadata, diff_md, z_score, ref_log_psd,
        step=step, best_loss=None, mip=mip,
        matrix_whitening=matrix_whitening, data_layout=data_layout,
        ema_params=ema_params,
    )
    return posterior_width_check(
        ckpt_stub, obs_x,
        n_samples=cfg.posterior_check_n_samples,
        sampling_method=cfg.sampler.method,
        num_steps=cfg.sampler.num_steps,
        rng=rng,
        theta_true=theta_true,
    )


def train(
    cfg: TrainConfig,
    reader: ShardReader,
    metadata: SimulationMetadata,
    ref_log_psd: np.ndarray | None = None,
    val_reader: ShardReader | None = None,
) -> ModelCheckpoint:
    """Run the training loop. Returns the final `ModelCheckpoint`.

    `ref_log_psd` is not used by the hot path (shards are pre-preprocessed).
    It is threaded through onto the `ModelCheckpoint` so inference can
    subtract it from live observations; the CLI loads it from
    `<data_root>/ref_log_psd.npy`.
    """
    objective = get_objective(cfg)

    boot_t0 = time.time()
    log_cfg = getattr(cfg, "logging", None)

    rng = jax.random.PRNGKey(cfg.seed)
    schema = metadata.schema
    n_cg = metadata.freq.n_cg

    # Dispatch on the shard layout (the conditions are below). The simformer
    # score network operates on the flattened (theta || data) joint vector
    # regardless; only the dimensions and band layout differ.
    #
    # An XYZ shard is always (B, 9, n_cg), but the embedder may declare a
    # `shard_channel_selection` (e.g. (0, 1, 2) for an auto-only variant), in
    # which case the trainer slices the shard to (B, k, n_cg) before
    # flattening, and `n_data_dims = k · n_cg`. The shard layout itself
    # doesn't change (`data_layout="matrix9_xyz"`), so the same 9-channel
    # shards serve any selection without re-simulating; with no selection the
    # full 9 channels are used.
    from ..model.score_network import resolve_embedder_cls
    embedder_cls = resolve_embedder_cls(cfg.embedder_cls_name)
    embedder_channel_selection = embedder_cls.shard_channel_selection(
        **cfg.embedder_kwargs,
    )
    # Shard layout dispatches on the SAME conditions the offline writer uses
    # in `generate_and_save_dataset` (offline_writer.py): either branch that
    # goes through `_generate_and_save_dataset_xyz` writes `matrix9_xyz`
    # shards. That orchestrator handles both:
    #   - direct-Wishart (any channels),
    #   - fine-Cholesky with multi-channel `channels` (XYZ / AET).
    # Otherwise it's the legacy single-channel fine-Cholesky path
    # → `periodogram_1ch`.
    # The segmented layouts are dispatched on `segments.enabled`, the same
    # condition `generate_and_save_dataset` uses, so the trainer and the writer
    # cannot disagree about what is on disk.
    is_segmented = metadata.segments.enabled
    is_matrix9 = (not is_segmented) and (
        metadata.simulator_draw_method == "direct_coarse_wishart"
        or metadata.channels in ("XYZ", "AET")
    )
    n_seg = metadata.segments.n_seg
    n_fine_amp = metadata.freq.effective_n_fine() if is_segmented else 0
    if is_segmented:
        from ..core.contracts import N_POOLED_CHANNELS_SEG
        from ..data.segment_layout import N_AMPLITUDE_CHANNELS

        shard_data_layout = (
            "amplitude6_xyz_seg"
            if metadata.preprocessing.store_amplitudes else "matrix9_xyz_seg"
        )
        n_input_channels = N_POOLED_CHANNELS_SEG
        n_data_dims = n_seg * N_POOLED_CHANNELS_SEG * n_cg
        if shard_data_layout == "amplitude6_xyz_seg":
            # The amplitude block is INTERLEAVED per chunk, not appended, so
            # each chunk's band stays contiguous (see `data/segment_layout.py`).
            n_data_dims += n_seg * N_AMPLITUDE_CHANNELS * n_fine_amp
    elif is_matrix9:
        shard_data_layout = "matrix9_xyz"
        n_input_channels = (
            9 if embedder_channel_selection is None
            else len(embedder_channel_selection)
        )
        n_data_dims = n_input_channels * n_cg
    else:
        shard_data_layout = "periodogram_1ch"
        n_input_channels = 1
        n_data_dims = n_cg
    total_vars = schema.theta_dim + n_data_dims

    def _flatten_x(x: np.ndarray, z_amp: np.ndarray | None = None) -> np.ndarray:
        """Reshape shard `x` to a flat (B, n_data_dims) for joint concat.

        Segmented: `x` is `(B, n_seg, 22, n_cg)` and flattens CHUNK-MAJOR,
        which is what `segment_band_ranges` declares. On the amplitude layout
        `z_amp` is interleaved per chunk by `flatten_amplitude_layout`, the
        single place that order is defined, so the writer and the embedder
        cannot disagree about it.

        For 1-channel shards `x` is already (B, n_cg) and is returned
        unchanged. For XYZ shards `x` is (B, 9, n_cg); when the embedder
        declares `shard_channel_selection`, we slice the channel axis down to
        those indices before the row-major flatten. The post-slice flat
        layout is contiguous in band-aligned channel order: channel 0 of the
        selection occupies positions [0, n_cg), channel 1 occupies
        [n_cg, 2·n_cg), etc.
        """
        x32 = x.astype(np.float32, copy=False)
        if is_segmented:
            if x32.shape[1:] != (n_seg, n_input_channels, n_cg):
                raise ValueError(
                    f"segmented shard x has shape {x32.shape}; expected "
                    f"(B, {n_seg}, {n_input_channels}, {n_cg})."
                )
            if z_amp is None:
                return x32.reshape(x32.shape[0], -1)
            from ..data.segment_layout import flatten_amplitude_layout

            return flatten_amplitude_layout(x32, z_amp.astype(np.float32, copy=False))
        if x32.ndim == 2:
            return x32
        if x32.ndim == 3 and x32.shape[1:] == (9, n_cg):
            if embedder_channel_selection is not None:
                x32 = x32[:, list(embedder_channel_selection), :]
            return x32.reshape(x32.shape[0], -1)
        raise ValueError(
            f"Unsupported shard x shape {x32.shape}; expected (B, n_cg) or (B, 9, n_cg)."
        )

    # --- Build node_id from the intended embedder -----------------------
    # `setdefault`, matching `build_score_network`: passing `n_cg=n_cg` alongside
    # `**embedder_kwargs` would raise "multiple values for keyword argument
    # 'n_cg'" for any config that names `n_cg` in its embedder block, which the
    # network builder tolerates. The two must agree, or the band_ranges the
    # trainer validates against are not the ones the network builds with.
    # Segmented layouts: inject `lam_ratio` from the saved physics basis (the
    # null-VALIDITY companion channel). It is an eigenvalue ratio of a
    # `backgrounds` covariance, so it cannot be derived here, and without it the
    # embedder zeroes the channel and warns: the network is then left to infer
    # from frequency where the null-mode projection means anything, which is the
    # inference the channel exists to spare it.
    #
    # It goes into `cfg.embedder_kwargs` (n_cg floats) rather than being loaded
    # from `data_root` at build time, so the CHECKPOINT stays self-contained:
    # inference must rebuild the identical network from the checkpoint alone,
    # never from a data directory that may have moved.
    if is_segmented and "lam_ratio" not in (cfg.embedder_kwargs or {}):
        basis_path = Path(cfg.data_root) / "physics_basis_coarse.npz"
        if basis_path.exists():
            from ..data.physics_channels import PhysicsChannelBasis

            _lr = PhysicsChannelBasis.load(basis_path).lam_ratio
            if _lr.shape != (n_cg,):
                raise RuntimeError(
                    f"{basis_path} has lam_ratio of shape {_lr.shape}, expected "
                    f"({n_cg},): the basis was built on a different coarse grid "
                    "than this run's."
                )
            cfg.embedder_kwargs = {
                **(cfg.embedder_kwargs or {}),
                "lam_ratio": [float(v) for v in _lr],
            }
        else:
            warnings.warn(
                f"segmented run with no {basis_path.name} in data_root: the "
                "embedder's null-validity channel (plan §15.11) will be zeroed. "
                "Re-run the simulator to write it, or accept the loss knowingly.",
                stacklevel=2,
            )

    # `FreqSeriesEmbedder` needs two things the other stationary embedders do
    # not, injected here for the same reason `lam_ratio` is above: the
    # CHECKPOINT must stay self-contained, so inference rebuilds the identical
    # network without reading a data directory that may have moved.
    #
    #   * the grid scalars, for the coordinate channels (log10 f, 1/sqrt(N_j));
    #   * the per-channel z-score constants, because the shard stores z-scored
    #     values and the rotation invariants (tr, I2, det) are NONLINEAR, so
    #     they cannot be recovered from the stored data without the affine
    #     constants. Without them the embedder disables the invariant block and
    #     warns, which is a silent capability loss rather than a crash.
    #
    # Both are cheap and JSON-safe: 4 scalars and 2 x in_channels floats.
    if embedder_cls.__name__ == "FreqSeriesEmbedder" and not is_segmented:
        _ek = dict(cfg.embedder_kwargs or {})
        for _key, _val in (
            ("f_min", float(metadata.freq.f_min)),
            ("f_max", float(metadata.freq.f_max)),
            ("t_obs_seconds", float(metadata.freq.t_obs_seconds)),
            ("cg_scheme", str(metadata.freq.cg_scheme)),
        ):
            _ek.setdefault(_key, _val)
        if _ek.get("use_invariants", True) and "zscore_mean" not in _ek:
            from ..data.whitening import WRITER_BAND_GROUPS, zscore_channel_stats

            _zs_path = Path(cfg.data_root) / "zscore_stats.npz"
            if metadata.preprocessing.z_score_data and _zs_path.exists():
                _zs, _ = _load_zscore_sidecar(Path(cfg.data_root))
                # The WRITER's band layout, which is fixed at 6 nodes for
                # matrix9_xyz regardless of what the embedder tokenises into
                # (`offline_writer._per_token_node_id_xyz`). Reading the
                # embedder's own grouping here would mis-index the sidecar for
                # any embedder that does not use the 3-auto + 3-cross split.
                _m, _s = zscore_channel_stats(
                    _zs, schema.theta_dim, WRITER_BAND_GROUPS,
                    channel_selection=embedder_channel_selection,
                )
                _ek["zscore_mean"], _ek["zscore_std"] = _m, _s
            elif not metadata.preprocessing.z_score_data:
                # No z-score applied, so the identity is the correct inverse.
                _n_in = int(_ek.get("in_channels", 9))
                _ek["zscore_mean"] = [0.0] * _n_in
                _ek["zscore_std"] = [1.0] * _n_in
            else:
                warnings.warn(
                    f"FreqSeriesEmbedder with use_invariants but no {_zs_path}: "
                    "the rotation-invariant channels will be disabled. Re-run "
                    "sim to write the sidecar, or set use_invariants: false.",
                    stacklevel=2,
                )
        # --- the physics contraction block -----------------------------------
        # Injected here for the same reason `lam_ratio` and the z-score
        # constants are: the CHECKPOINT must stay self-contained, so inference
        # rebuilds the identical network without reading a data directory that
        # may have moved. The checkpoint is a pickle and nothing JSON-dumps
        # `embedder_kwargs`, so the arrays travel as arrays (small next to the
        # network weights).
        #
        # `data.contractions`, NOT `simulator.contractions`: importing anything
        # under `simreturn.simulator` runs that package's `__init__`, which flips
        # `jax_enable_x64` on and breaks every Haiku conv here. Same split the
        # segmented path uses for `PhysicsChannelBasis`.
        #
        # ABSENT SIDECAR IS NOT AN ERROR: it means no contraction block (the
        # embedder without it).
        if _ek.get("extra_contractions") is None:
            from ..data.contractions import CONTRACTIONS_FILENAME, ContractionBlock

            _cpath = Path(cfg.data_root) / CONTRACTIONS_FILENAME
            if _cpath.exists():
                _blk = ContractionBlock.load(_cpath)
                if _blk.B.shape[1] != n_cg:
                    raise RuntimeError(
                        f"{_cpath.name} was built on a {_blk.B.shape[1]}-bin "
                        f"coarse grid but this run has n_cg = {n_cg}. The "
                        "contraction basis is grid- AND whitener-specific, so a "
                        "mismatch is never harmless."
                    )
                _ek["extra_contractions"] = _blk.B
                _ek["extra_contraction_weights"] = _blk.W
                # The extra coordinate rows (lam_ratio) ride on top of the
                # canonical pair, so the canonical pair has to be materialised
                # here rather than left to the embedder to derive.
                if _ek.get("grid_constants") is None:
                    from ..embedding.freq_series import derive_grid_constants

                    _gc = derive_grid_constants(
                        n_cg,
                        f_min=float(metadata.freq.f_min),
                        f_max=float(metadata.freq.f_max),
                        t_obs_seconds=float(metadata.freq.t_obs_seconds),
                        cg_scheme=str(metadata.freq.cg_scheme),
                    )
                    _ek["grid_constants"] = np.vstack(
                        [np.asarray(_gc, dtype=np.float32),
                         np.asarray(_blk.grid_extra, dtype=np.float32)]
                    )
                print(
                    f"[train] contraction block: {_blk.B.shape[0]} channels "
                    f"({', '.join(_blk.labels[:3])}, ...), "
                    f"{_blk.grid_extra.shape[0]} extra coordinate row(s) "
                    f"({', '.join(_blk.grid_extra_labels)})",
                    flush=True,
                )
        cfg.embedder_kwargs = _ek

    _emb_kwargs = dict(cfg.embedder_kwargs or {})
    _emb_kwargs.setdefault("n_cg", n_cg)
    band_ranges = embedder_cls.get_band_ranges(**_emb_kwargs)
    if is_segmented:
        # NOT `make_node_id`. That assigns one node per BAND, and a segmented
        # band is a whole chunk, giving one data node per chunk and dividing
        # every per-node z-score statistic by the chunk count relative to what
        # the writer computed. The 22 channels must be shared across segments
        # AND bins, which is what `segmented_node_id` builds and what the
        # writer's `zscore_stats.npz` was fitted with.
        # `z_amp` is NOT z-scored (`asinh` already bounds it and a robust
        # scale over the prior would be dominated by the M_kk tail), so
        # the amplitude layout's ids carry 6 extra IDENTITY nodes, interleaved
        # in the same order the data is.
        # From `data.segment_layout`, NOT `simulator.pack_device`: importing
        # anything under `simreturn.simulator` runs that package's `__init__`,
        # which flips `jax_enable_x64` on and breaks every Haiku conv here.
        from ..data.segment_layout import (
            segmented_amplitude_node_id,
            segmented_node_id,
        )

        node_id_np = (
            segmented_amplitude_node_id(schema.theta_dim, n_seg, n_cg, n_fine_amp)
            if shard_data_layout == "amplitude6_xyz_seg"
            else segmented_node_id(schema.theta_dim, n_seg, n_cg)
        )
        node_id = jnp.asarray(node_id_np, dtype=jnp.int32)
    else:
        node_id = make_node_id(schema, n_cg, [tuple(br) for br in band_ranges])
        node_id_np = np.asarray(node_id)

    # Sanity: the embedder's band_ranges must cover the (post-slice) data axis
    # exactly.
    expected_data_span = sum(int(e - s) for s, e in band_ranges)
    if expected_data_span != n_data_dims:
        raise RuntimeError(
            f"Embedder {cfg.embedder_cls_name!r} reports band_ranges spanning "
            f"{expected_data_span} data positions but shards have {n_data_dims} "
            f"data dimensions per sample after channel selection "
            f"(data_layout={shard_data_layout!r}, "
            f"shard_channel_selection={embedder_channel_selection!r}). "
            "Check that the embedder matches the shard layout."
        )

    # --- Z-score stats + SDE init data ----------------------------------
    # Shards are already preprocessed per metadata.preprocessing. Load the
    # sim-side z-score stats sidecar and use a bootstrap batch from the
    # reader as the SDE's empirical-p0 seed.
    z_score, _sidecar_node_id = _load_zscore_sidecar(Path(cfg.data_root))

    # XYZ and segmented layouts: load the cached MatrixWhitening so it can be
    # carried into the ModelCheckpoint. Inference reproduces the prewhitening using this
    # same Cholesky factor; without it the network sees mis-scaled obs.
    matrix_whitening = None
    if shard_data_layout == "matrix9_xyz" or is_segmented:
        from ..data.whitening import MatrixWhitening
        mw_path = Path(cfg.data_root) / "matrix_whitening.npz"
        if not mw_path.exists():
            raise FileNotFoundError(
                f"{shard_data_layout} shards require {mw_path} (the offline writer "
                "writes this alongside zscore_stats.npz). Re-run sim or restore."
            )
        matrix_whitening = MatrixWhitening.load(mw_path)
    boot = reader.bootstrap(cfg.n_bootstrap)
    joint_boot = np.concatenate(
        # No gaps here: the SDE's empirical-p0 seed should describe the data
        # distribution, and a zeroed segment is not a draw from it.
        [boot["theta"].astype(np.float32), _flatten_x(boot["x"], boot.get("z_amp"))],
        axis=-1,
    )
    sde_data = jnp.asarray(joint_boot, dtype=jnp.float32)[..., None]

    # --- path + weighting via the objective --------------------------------
    # `objective.build_path` wraps `init_sde` for DSM (the analytic path for
    # FM/dual); `objective.build_weight_fn` applies the `weight_fn_kind`
    # dispatch on top of the SDE's own weight. The weighting details live in
    # `model/objectives.py:DSMObjective`; tests/test_objectives_seam_noop.py
    # pins the DSM path.
    path = objective.build_path(sde_data, cfg)
    sde = path.sde
    T_min, T_max = path.T_min, path.T_max
    diff_md = path.diffusion_metadata
    weight_fn = objective.build_weight_fn(path, cfg)

    # Resolve the data-head gate. AUTO (None) -> emit only when the
    # heads can ever receive gradient, i.e. outside posterior conditioning.
    # Resolved IN PLACE on cfg so the checkpoint's training_config snapshot
    # (as_dict(cfg)) records the concrete bool: inference reads that key to
    # rebuild the same network and to refuse unpinned data-score use.
    _emit_heads = getattr(cfg, "emit_data_score_heads", None)
    if _emit_heads is None:
        _emit_heads = cfg.conditioning_mode != "posterior"
    cfg.emit_data_score_heads = bool(_emit_heads)

    init_fn, apply_fn, mip = build_score_network(
        schema=schema, n_cg=n_cg,
        embedder_cls=cfg.embedder_cls_name,
        embedder_kwargs=cfg.embedder_kwargs,
        token_dim=cfg.token_dim,
        condition_token_dim=cfg.condition_token_dim,
        time_embedding_dim=cfg.time_embedding_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        attn_size=cfg.attn_size,
        widening_factor=cfg.widening_factor,
        output_scale_fn=objective.head_output_scale_fn(path, cfg),
        attention_mask_mode=cfg.attention_mask_mode,
        head_spec=objective.head_spec(cfg),
        emit_data_score_heads=cfg.emit_data_score_heads,
    )

    # --- Init params (possibly from a resumed checkpoint) ---------------
    dummy_data = jnp.zeros((min(4, cfg.batch_size), total_vars, 1), dtype=jnp.float32)
    dummy_t = jnp.ones((min(4, cfg.batch_size),), dtype=jnp.float32) * 0.5
    cond_fn = make_condition_mask(
        cfg.conditioning_mode, schema.theta_dim, n_data_dims, **cfg.conditioning_kwargs,
    )
    dummy_mask = cond_fn(jax.random.PRNGKey(123), dummy_data.shape[0])
    rng, init_rng = jax.random.split(rng)
    params = init_fn(init_rng, dummy_t, dummy_data, node_id, dummy_mask)

    start_step = 0
    resumed_opt_state: Any = None

    resumed_ema_params: Any = None
    if cfg.resume_from is not None:
        resumed = load_checkpoint(cfg.resume_from)
        if resumed.params is not None:
            params = resumed.params
        start_step = int(resumed.step)
        # Carry the weight-EMA snapshot across a resume if the checkpoint has one
        # (legacy checkpoints predate the field -> None -> the EMA re-inits from the
        # resumed params below, i.e. the averaging window restarts at the resume).
        resumed_ema_params = getattr(resumed, "ema_params", None)
        # Optimizer state restore is attempted if a sibling .optstate.pkl
        # exists alongside: the main checkpoint pickle doesn't carry
        # opt_state by design (it's a large JAX PyTree; keep it out of the
        # portable ckpt).
        opt_sidecar = Path(cfg.resume_from).with_suffix(".optstate.pkl")
        if cfg.resume_optimizer and opt_sidecar.exists():
            import pickle
            with open(opt_sidecar, "rb") as f:
                resumed_opt_state = pickle.load(f)
        print(f"[resume] from step {start_step}: {cfg.resume_from}", flush=True)

    # Optimizer (fresh unless we have a sidecar to restore).
    lr_sched = _make_lr_schedule(cfg, start_step=0)  # absolute step goes into it
    _wd = float(getattr(cfg, "weight_decay", 0.0))
    _kind = str(getattr(cfg, "lr_schedule_kind", "cosine")).lower()
    wsd = WsdController(cfg) if _kind == "wsd" else None
    # "hold_anneal": shares `wsd`'s host-driven LR injection but has no dynamic
    # trigger (see `HoldAnnealController`).
    hac = HoldAnnealController(cfg) if _kind == "hold_anneal" else None
    if hac is not None:
        _banner("train", boot_t0,
                f"hold_anneal: warmup {hac.warmup} -> hold at {hac.peak:.3e} to "
                f"{hac.hold} -> {hac.shape} anneal to {hac.floor:.3e} over "
                f"{hac.anneal} (ends {hac.anneal_end}) -> tail to the cap "
                f"{hac.num_steps}")
    _clip_tx, _clip_txt = _build_grad_clip(cfg)
    _banner("train", boot_t0, f"grad clip: {_clip_txt}")
    _clip_is_global = str(getattr(cfg, "grad_clip_kind", "global_norm")).lower() == "global_norm"
    _clip_seen = 0
    _clip_hits = 0
    _CLIP_WARN_AT = 2000
    if wsd is not None or hac is not None:
        # `inject_hyperparams` so the host-side controller (the plateau-triggered
        # WSD cooldown, the fixed hold_anneal shape) can drive the LR. It
        # changes the opt_state PYTREE, which is why it is gated on the
        # schedule kind: a cosine / constant run keeps the plain `adamw` state
        # its `.optstate.pkl` files hold.
        _ctrl0 = wsd if wsd is not None else hac
        optimizer = optax.chain(
            _clip_tx,
            optax.inject_hyperparams(optax.adamw)(
                learning_rate=_ctrl0.lr(0), weight_decay=_wd,
            ),
        )
    else:
        optimizer = optax.chain(
            _clip_tx,
            optax.adamw(learning_rate=lr_sched, weight_decay=_wd),
        )
    opt_state = resumed_opt_state if resumed_opt_state is not None else optimizer.init(params)

    # --- Parameter (Polyak) weight EMA (collapse guardrail) -------------
    # A side copy of the weights; NEVER fed back into the optimiser, so training
    # follows the same trajectory with or without it. `param_ema_decay=None`
    # disables it entirely (no state, no per-step cost). On resume we restore the
    # saved EMA if present, else seed it from the (resumed or fresh) params. The
    # decay is forced to 0 until `param_ema_warmup_steps` so the EMA does not lag
    # the fast early descent.
    ema_decay_cfg = getattr(cfg, "param_ema_decay", None)
    ema_enabled = ema_decay_cfg is not None
    ema_warmup = int(getattr(cfg, "param_ema_warmup_steps", 0))
    ema_params = None
    if ema_enabled:
        ema_params = resumed_ema_params if resumed_ema_params is not None else params

        @jax.jit
        def _ema_update(ema, params_now, decay):
            return jax.tree_util.tree_map(
                lambda e, p: decay * e + (1.0 - decay) * p, ema, params_now
            )

    # --- Loss fn + jitted update step -----------------------------------
    # The objective owns the loss: for objective="dsm" this is probjax's
    # denoising_score_matching_loss (model_fn passes (node_id,
    # condition_mask); conditioned tokens pinned via loss_mask).
    _loss_fn = objective.make_loss_fn(
        apply_fn=apply_fn, path=path, weight_fn=weight_fn, node_id=node_id, cfg=cfg,
    )

    t_kind_resolved = _resolve_t_sampling_kind(cfg)
    # t-convention guard: the reverse-time t-samplers (log_uniform, karras_lognormal)
    # invert sigma->t in the VESDE/DSM convention (t=0 clean, via sigma(t)=
    # sigma_min*(sigma_max/sigma_min)^t). FM/dual read t as FORWARD time (t=0 noise),
    # so such a kind would silently concentrate mass at the mirror-flipped
    # sigma region. FM/dual are designed for uniform t (bounded targets need no
    # sigma-compensation) or the forward-time logit_normal, which DSM in turn
    # refuses; reject either mismatch loudly.
    if is_dsm_objective(cfg) and t_kind_resolved == "logit_normal":
        raise ValueError(
            "t_sampling_kind='logit_normal' is a FORWARD-time kind (t=1 is data) for "
            "objective in {fm_velocity, dual}; the DSM/VESDE path runs t=0 clean."
        )
    if not is_dsm_objective(cfg) and t_kind_resolved not in ("uniform", "logit_normal"):
        raise ValueError(
            f"objective={cfg.objective!r} (forward-time FM/dual) requires "
            f"t_sampling_kind='uniform'; got {t_kind_resolved!r}. The "
            "log_uniform/karras_lognormal kinds invert sigma->t in the reverse "
            "VESDE/DSM convention and would mis-sample t for a forward-time path "
            "(and FM/dual want uniform t anyway: their bounded targets need no "
            "sigma-compensation)."
        )

    def _sample_t(t_key, batch_size):
        return _sample_times(
            t_key, batch_size, T_min, T_max,
            kind=t_kind_resolved,
            sigma_min=float(cfg.sigma_min),
            sigma_max=float(cfg.sigma_max),
            karras_p_mean=float(cfg.karras_p_mean),
            karras_p_std=float(cfg.karras_p_std),
            logit_normal_mean=float(getattr(cfg, "logit_normal_mean", 0.0)),
            logit_normal_std=float(getattr(cfg, "logit_normal_std", 1.0)),
        )

    # Dual-head two-term balance + breakdown wiring. For DSM/FM-velocity
    # `produces_breakdown` is False -> the bare-scalar loss path below. The dual
    # head returns (total, (L_velocity, L_denoiser));
    # `dual_loss_balance="ema_norm"` (default) divides each term by its own
    # running magnitude (EMA) before summing, while "static" passes
    # scales=(1,1) -> the fixed-weight `L_v + w*L_s` combination.
    produces_breakdown = bool(getattr(objective, "produces_loss_breakdown", False))
    dual_balance = str(getattr(cfg, "dual_loss_balance", "ema_norm"))
    dual_ema_decay = float(getattr(cfg, "dual_loss_ema_decay", 0.99))
    use_dual_ema = produces_breakdown and dual_balance == "ema_norm"
    if produces_breakdown and dual_balance not in ("ema_norm", "static"):
        raise ValueError(
            f"dual_loss_balance must be 'ema_norm' or 'static'; got {dual_balance!r}."
        )
    # Per-term running magnitudes; (1,1) start -> a brief warmup where the terms
    # are under-normalised (negligible vs a long run). NOT persisted in the
    # checkpoint, so a RESUME re-inits these (another short warmup); resume a run
    # trained under "static" with dual_loss_balance="static" to keep its loss.
    dual_ema = (jnp.asarray(1.0, jnp.float32), jnp.asarray(1.0, jnp.float32))

    # --- Minibatch-OT / Multisample-FM coupling (opt-in) ------------------------
    # When on, each step's source is OT-coupled to the batch targets (exact
    # assignment on the latent block, solved host-side) and reused as the bridge
    # noise, straightening the conditional paths. Off (default) -> independent
    # coupling. Gated to FM/dual +
    # deterministic masks (the latent block must be common across the batch).
    use_coupling = bool(getattr(cfg, "minibatch_ot", False))
    _draw_coupled_noise = None
    if use_coupling:
        if is_dsm_objective(cfg):
            raise ValueError(
                "minibatch_ot requires objective in {fm_velocity, dual} (the "
                "source<->data OT coupling only applies to flow matching); got "
                f"objective={cfg.objective!r}.")
        _DET_MASKS = ("posterior", "likelihood", "joint")
        if cfg.conditioning_mode not in _DET_MASKS:
            raise ValueError(
                f"minibatch_ot requires a deterministic conditioning_mode in "
                f"{_DET_MASKS} (the OT latent block must be common across the "
                f"batch; per-sample masks have no shared latent block); got "
                f"conditioning_mode={cfg.conditioning_mode!r}.")
        if cfg.path_kind == "vp_equiv":
            _banner("train", boot_t0,
                    "WARNING: minibatch_ot + path_kind='vp_equiv' correlates the "
                    "diffusion noise with the data, so the source marginal is no "
                    "longer the N(0,sigma_max^2) the velocity-ODE/eps(t) sampler "
                    "inits from (a small high-dim bias) AND it breaks vp_equiv's "
                    "identical-VESDE-marginals A/B property. Prefer SI/OT for "
                    "coupling; the diagnostics will reveal any bias.")
        from ..model.objectives import minibatch_ot_assignment

        _ot_rng = np.random.default_rng(int(cfg.seed))

        def _draw_coupled_noise(joint_np, cond):
            """Exact minibatch-OT source. Draw a fresh N(0,I) source, then reorder
            it so each target gets its OT-assigned source (cost = squared-Euclidean
            on the latent token block). A permutation preserves the N(0,I) marginal,
            so the generative model is unchanged at the optimum; only the path
            straightness (training variance) changes."""
            jn = np.asarray(joint_np)
            B, total = int(jn.shape[0]), int(jn.shape[1])
            z = _ot_rng.standard_normal((B, total, 1)).astype(np.float32)
            latent = np.where(np.asarray(cond)[0] < 0.5)[0]  # deterministic mask -> row 0 is representative
            if latent.size == 0:
                return jnp.asarray(z)
            perm = minibatch_ot_assignment(z[:, latent, 0], jn[:, latent, 0])
            return jnp.asarray(z[perm])                        # reordered[j] pairs with target j

    def _head_grad_norm(grads, prefixes):
        """L2 norm of grad leaves whose top-level Haiku module name starts with any
        of `prefixes` -> per-head grad norms (vel_* vs den_*/score_*), to confirm
        each dual head receives meaningful gradient."""
        leaves = [
            leaf
            for mod_name, sub in grads.items()
            if any(str(mod_name).startswith(p) for p in prefixes)
            for leaf in jax.tree_util.tree_leaves(sub)
        ]
        return optax.global_norm(leaves) if leaves else jnp.asarray(0.0)

    @jax.jit
    def update_step(params, opt_state, key, joint_data, condition_mask):
        t_key, eps_key = jax.random.split(key)
        t = _sample_t(t_key, joint_data.shape[0])
        loss, grads = jax.value_and_grad(_loss_fn)(
            params, eps_key, t, joint_data, condition_mask
        )
        gnorm = optax.global_norm(grads)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        unorm = optax.global_norm(updates)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss, gnorm, unorm

    @jax.jit
    def update_step_dual(params, opt_state, ema, key, joint_data, condition_mask):
        t_key, eps_key = jax.random.split(key)
        t = _sample_t(t_key, joint_data.shape[0])
        # scales for THIS step come from the carried EMA (static -> (1,1)); the
        # EMA is updated AFTER the grad so it is a fixed normalisation within the step.
        scales = ema if use_dual_ema else (jnp.asarray(1.0, jnp.float32), jnp.asarray(1.0, jnp.float32))
        (loss, (loss_v, loss_s)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
            params, eps_key, t, joint_data, condition_mask, scales
        )
        gnorm = optax.global_norm(grads)
        gnorm_vel = _head_grad_norm(grads, ("vel_",))
        gnorm_den = _head_grad_norm(grads, ("den_", "score_"))
        updates, opt_state = optimizer.update(grads, opt_state, params)
        unorm = optax.global_norm(updates)
        params = optax.apply_updates(params, updates)
        new_ema = (
            dual_ema_decay * ema[0] + (1.0 - dual_ema_decay) * loss_v,
            dual_ema_decay * ema[1] + (1.0 - dual_ema_decay) * loss_s,
        )
        return (params, opt_state, new_ema, loss, loss_v, loss_s,
                gnorm, gnorm_vel, gnorm_den, unorm)

    if use_coupling:
        # Coupled variants: identical to the above but threading the host-computed
        # OT-reordered source `coupling_noise` into the (6/7-arg) coupling loss_fn.
        @jax.jit
        def update_step_coupled(params, opt_state, key, joint_data, condition_mask, coupling_noise):
            t_key, eps_key = jax.random.split(key)
            t = _sample_t(t_key, joint_data.shape[0])
            loss, grads = jax.value_and_grad(_loss_fn)(
                params, eps_key, t, joint_data, condition_mask, coupling_noise)
            gnorm = optax.global_norm(grads)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            unorm = optax.global_norm(updates)
            params = optax.apply_updates(params, updates)
            return params, opt_state, loss, gnorm, unorm

        @jax.jit
        def update_step_dual_coupled(params, opt_state, ema, key, joint_data, condition_mask, coupling_noise):
            t_key, eps_key = jax.random.split(key)
            t = _sample_t(t_key, joint_data.shape[0])
            scales = ema if use_dual_ema else (jnp.asarray(1.0, jnp.float32), jnp.asarray(1.0, jnp.float32))
            (loss, (loss_v, loss_s)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                params, eps_key, t, joint_data, condition_mask, scales, coupling_noise)
            gnorm = optax.global_norm(grads)
            gnorm_vel = _head_grad_norm(grads, ("vel_",))
            gnorm_den = _head_grad_norm(grads, ("den_", "score_"))
            updates, opt_state = optimizer.update(grads, opt_state, params)
            unorm = optax.global_norm(updates)
            params = optax.apply_updates(params, updates)
            new_ema = (
                dual_ema_decay * ema[0] + (1.0 - dual_ema_decay) * loss_v,
                dual_ema_decay * ema[1] + (1.0 - dual_ema_decay) * loss_s,
            )
            return (params, opt_state, new_ema, loss, loss_v, loss_s,
                    gnorm, gnorm_vel, gnorm_den, unorm)

    @jax.jit
    def eval_loss_at(params, eps_key, t, joint_data, condition_mask):
        """The val loss at an EXPLICIT `t` vector. `eval_loss` draws t and calls this.

        Split out so the deterministic monitor can pin `t` to a fixed grid while
        the ordinary online val keeps drawing it. Coupling is a training-time
        variance reduction targeting the SAME expected loss, so the val estimate
        uses the independent draw (coupling_noise=None).
        """
        if produces_breakdown:
            # Validation/best-tracking uses the RAW static two-term total
            # (scales=(1,1)) -> an EMA-independent, stable val scalar.
            one = jnp.asarray(1.0, jnp.float32)
            args = (params, eps_key, t, joint_data, condition_mask, (one, one))
            total, _ = _loss_fn(*(args + (None,) if use_coupling else args))
            return total
        args = (params, eps_key, t, joint_data, condition_mask)
        return _loss_fn(*(args + (None,) if use_coupling else args))

    def _stratified_t(batch_size: int) -> jnp.ndarray:
        """A FIXED, deterministic `t` vector: one point per (i+0.5)/B quantile of
        the configured t distribution.

        Stratified sampling, not a change of what is being measured: the same
        expectation over t is taken, by quadrature instead of Monte Carlo, over
        the same [T_min, T_max] and the same distribution. Every noise level the
        random draw would have visited is still visited; what changes is that the
        SET of t values is identical at every validation, so the between-t
        component cancels out of the DIFFERENCE between two validations, which is
        the quantity a trend or a plateau test actually reads.

        Costs nothing: the same `batch_size` forward passes as the random draw.
        (sbi's `validation_times` scores every sample at all 10 grid points, a
        10x cost; that is not necessary for the pairing, only identical t sets
        are.) For a smooth integrand, one point per stratum also integrates
        better than an iid draw, so this is not a trade.
        """
        u = (jnp.arange(batch_size, dtype=jnp.float32) + 0.5) / float(batch_size)
        return _quantile_t(u, T_min, T_max, kind=t_kind_resolved,
                           sigma_min=float(cfg.sigma_min),
                           sigma_max=float(cfg.sigma_max),
                           karras_p_mean=float(cfg.karras_p_mean),
                           karras_p_std=float(cfg.karras_p_std),
                           logit_normal_mean=float(getattr(cfg, "logit_normal_mean", 0.0)),
                           logit_normal_std=float(getattr(cfg, "logit_normal_std", 1.0)))

    _val_t_grid = str(getattr(cfg, "val_t_grid", "random")).lower()
    if _val_t_grid not in ("random", "stratified"):
        raise ValueError(
            f"val_t_grid must be 'random' or 'stratified'; got {_val_t_grid!r}")
    _val_strat_column = bool(getattr(cfg, "val_strat_column", True))
    # Which val series feeds BestTracker (checkpoint_best) and ValDivergenceStop.
    # "online" (default) feeds them the fresh online val loss; "anchor" swaps in
    # the deterministic monitor. Do not move this to "anchor" on a run whose
    # anchor trace has not been compared against its online one: that
    # comparison is what the two columns are for.
    _val_decision_source = str(getattr(cfg, "val_decision_source", "online")).lower()
    if _val_decision_source not in ("online", "anchor"):
        raise ValueError("val_decision_source must be 'online' or 'anchor'; "
                         f"got {_val_decision_source!r}")
    def _val_t(t_key, batch_size: int) -> jnp.ndarray:
        # `batch_size` is static under jit, so the stratified branch traces to a
        # constant array; no caching needed and none that could go stale.
        return (_sample_t(t_key, batch_size) if _val_t_grid == "random"
                else _stratified_t(batch_size))

    @jax.jit
    def eval_loss_strat(params, key, joint_data, condition_mask):
        """Companion column: the SAME batch and the SAME eps, stratified t.

        Splits `key` exactly as `eval_loss` does and keeps the eps half, so the
        only difference between this and `eval_loss` on a given batch is where
        the t values came from. Logged as `val_loss_strat`, which makes the
        variance ratio a paired, in-situ measurement on the trainer's own val
        path rather than something inferred from a reconstruction of it. Costs
        one extra forward pass per val batch.
        """
        _, eps_key = jax.random.split(key)
        return eval_loss_at(params, eps_key, _stratified_t(joint_data.shape[0]),
                            joint_data, condition_mask)

    @jax.jit
    def eval_loss(params, key, joint_data, condition_mask):
        t_key, eps_key = jax.random.split(key)
        return eval_loss_at(params, eps_key, _val_t(t_key, joint_data.shape[0]),
                            joint_data, condition_mask)

    # --- Helpers for the main loop --------------------------------------
    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    history_path = save_dir / "training_history.jsonl"
    history_f = history_path.open("a")

    # --- Boot summary ---------------------------------------------------
    if log_cfg is None or log_cfg.boot_summary:
        try:
            n_train_shards = (
                len(getattr(reader, "_shard_paths", [])) if not cfg.online_mode else None
            )
            n_val_shards = (
                len(getattr(val_reader, "_shard_paths", [])) if val_reader is not None else None
            )
        except Exception:
            n_train_shards = n_val_shards = None
        _print_boot_summary(cfg, metadata, params, n_train_shards, n_val_shards, boot_t0)

    # Objective banner (FM/dual): make the resolved sampler family + the dual
    # loss balance visible at every start, so a RESUME that changes either (e.g.
    # the dual default ema_norm vs a run trained under static) is never silent.
    if not is_dsm_objective(cfg):
        _default_kind = getattr(cfg.sampler, "kind", None) or objective.sampler_kind
        _resume_tag = " [RESUME]" if getattr(cfg, "resume_from", None) else ""
        _bal = (f"  loss_balance={dual_balance}" if produces_breakdown else "")
        _banner("train", boot_t0,
                f"objective={cfg.objective} path={cfg.path_kind} "
                f"sampler_kind={_default_kind}{_bal}{_resume_tag}")

    # --- gap augmentation (segmented layouts) -----------------------------
    # A network trained with every segment present is out of distribution with
    # one missing and will be OVERCONFIDENT there, so gaps are trained for.
    # Applied here rather than in the writer so one shard is worth many gap
    # topologies.
    #
    # Two modes, and the split matters: TRAIN draws a fresh pattern each time a
    # sample is seen (that is the augmentation), while VAL derives the pattern
    # from the sample's own theta. Deterministic val keeps the val curve free of
    # augmentation noise (the stopping and plateau logic reads that curve)
    # while still estimating the objective actually being trained, which an
    # all-present val set would not (it measures a SUBSET of the train
    # distribution, so the train/val gap becomes partly an artefact).
    #
    # Default OFF; see `data/gaps.GapAugmentConfig`.
    gaps_cfg = getattr(cfg, "gaps", None) or GapAugmentConfig()
    gaps_on = bool(gaps_cfg.enabled)
    if gaps_on and not is_segmented:
        raise ValueError(
            "training.gaps.enabled is set but this is not a segmented run "
            f"(data_layout={shard_data_layout!r}). Per-segment dropout has no "
            "meaning without a segment axis."
        )
    gap_rng = np.random.default_rng(int(cfg.seed) + 90210) if gaps_on else None
    seg_per_block = metadata.segments.seg_per_block if is_segmented else 1

    def _apply_gaps(batch_dict: dict, *, deterministic: bool) -> dict:
        """Zero the data channels of absent segments. No-op unless enabled."""
        if not gaps_on:
            return batch_dict
        theta = batch_dict["theta"]
        presence = sample_gap_presence(
            theta.shape[0], n_seg, seg_per_block, gaps_cfg,
            rng=None if deterministic else gap_rng,
            theta=theta if deterministic else None,
        )
        x, z_amp = apply_presence(
            batch_dict["x"], presence, batch_dict.get("z_amp"),
        )
        out = dict(batch_dict)
        out["x"] = x
        out["presence"] = presence
        if z_amp is not None:
            out["z_amp"] = z_amp
        return out

    def _build_batch(batch_dict: dict, cond_rng: Any) -> tuple[jnp.ndarray, jnp.ndarray]:
        batch_dict = _apply_gaps(batch_dict, deterministic=True)
        theta = batch_dict["theta"].astype(np.float32)
        x_flat = _flatten_x(batch_dict["x"], batch_dict.get("z_amp"))
        joint = np.concatenate([theta, x_flat], axis=-1)[..., None]
        cond = cond_fn(cond_rng, theta.shape[0])
        return jnp.asarray(joint), cond

    # --- The deterministic ANCHOR monitor -----------------------------------
    # A FIXED held-out set, a FIXED stratified t per sample, a FIXED eps and a
    # FIXED conditioning mask. The anchor val loss is therefore a DETERMINISTIC
    # function of the weights: its entire wiggle is the model moving, with zero
    # estimation noise. Logged as `val_loss_anchor`.
    #
    # WHY, in one line: a monitor's job is to compare step N with step N+k, and
    # the only statistic that matters is the variance of the DIFFERENCE. With a
    # fresh draw each time that is 2*SEM^2; with everything fixed it is zero.
    # This is common random numbers, the standard technique for comparing two
    # systems by simulation, and it is what every reference implementation
    # already does: sbi carves a fixed `validation_fraction` split and rescores
    # the same tensors every epoch, Simformer splits `data_val` once at the top
    # of `run_train_transformer_model`, flax's `EarlyStopping` assumes it.
    #
    # IT DOES NOT COMPROMISE ONLINE TRAINING. Online means the OPTIMISER never
    # sees a sample twice, which is what closes the memorisation channel. The
    # anchor is never trained on. The only way it could leak is through the
    # scalars read off it (a stop decision, a checkpoint selection), a few
    # hundred bits against millions of parameters.
    #
    # WHAT IT COSTS: the anchor is a low-variance estimate of the risk ON THAT
    # SAMPLE, which differs from the population risk by an O(1/sqrt(N)) offset.
    # That offset is CONSTANT IN STEP, so it cancels exactly from every trend and
    # every step-to-step comparison, which is all it is used for. It does not
    # cancel when comparing two arms in absolute terms, but arms that validate
    # on DIFFERENT random data are worse off for exactly that; a shared anchor
    # makes their val curves paired. `val_loss` (fresh online draw, unbiased,
    # wide error bar) stays logged beside it, so nothing is lost.
    #
    # ON FIXING eps: this pins WHICH noise realisation each anchor sample gets,
    # not WHICH NOISE LEVELS are visited (that is `t`, and it still sweeps the
    # full [T_min, T_max] on a stratified grid). Across the anchor set the network
    # is still scored over the whole sigma range, at N different (x, t, eps)
    # triples. (x_j, t_j, eps_j) are jointly a draw from the joint distribution,
    # so the mean is still an estimate of the risk, with the same constant offset
    # as above. On the FM side it is the same object and needs no separate
    # reading: the bridge noise enters as x_t = alpha(t) x1 + sigma(t) eps and
    # the velocity target is a deterministic function of (x0, x1, t, eps), so
    # fixing them makes the FM anchor deterministic in exactly the same way. It
    # does NOT shrink FM's irreducible floor (the conditional variance of u_t
    # given x_t); that is a property of the target, not the estimator.
    #
    # THE ONE REAL RISK: with everything fixed the anchor exposes structure the
    # random draw averages away. The DSM per-sample loss is heavy-tailed (its
    # coefficient of variation is above 1), so a few samples at high-weight t
    # dominate the sum and "the anchor" becomes largely a report on those. Mitigated by a large `val_anchor_n`, by stratifying t so
    # no sample lands at an extreme by accident, and by logging the per-batch
    # spread. This is why `val_decision_source` defaults to "online": the anchor
    # is a LOGGED column until its trace has been compared against the online one
    # on a real run.
    _anchor_state: dict[str, Any] = {}
    _anchor_n = int(getattr(cfg, "val_anchor_n", 0))
    if _anchor_n > 0:
        try:
            from ..data.shards import OfflineShardReader

            _asplit = str(getattr(cfg, "val_anchor_split", "test"))
            _areader = OfflineShardReader(Path(cfg.data_root), split=_asplit,
                                          shuffle=False, repeat=False)
            _aboot = _areader.bootstrap(_anchor_n)
            # ---- THETA CONVENTION ------------------------------------------
            # `shards/test/` stores RAW PHYSICAL theta, deliberately and
            # correctly: it is a (theta_true, x) pairs file for the probes and
            # `cli/diagnostics._load_test_pairs`, which compare it against RAW
            # posterior draws (and assert that it is raw). A TRAINING shard
            # stores `zs(normalize(theta))`, so the raw table must be converted
            # before `_build_batch`, or `val_loss_anchor` is not the training
            # risk at all (see `to_training_theta_convention`).
            _aboot["theta"] = to_training_theta_convention(
                _aboot["theta"], schema=schema,
                normalize_params=bool(metadata.preprocessing.normalize_params),
                z_score_data=bool(metadata.preprocessing.z_score_data),
                z_score=z_score, node_id=node_id_np,
            )
            # ---- AND THE X CONVENTION ---------------------------------------
            # `shards/test/` stores x un-z-scored; a training shard stores it
            # z-scored. See `to_training_x_convention`.
            _aboot["x"] = to_training_x_convention(
                _aboot["x"], theta_dim=int(schema.theta_dim),
                z_score_data=bool(metadata.preprocessing.z_score_data),
                z_score=z_score, data_layout=str(shard_data_layout),
            )
            _abs_ = int(cfg.batch_size)
            _ajoints, _aconds, _ats, _akeys = [], [], [], []
            _n_have = int(_aboot["theta"].shape[0])
            for _i0 in range(0, _n_have - _abs_ + 1, _abs_):
                _sl = slice(_i0, _i0 + _abs_)
                _chunk = {k: v[_sl] for k, v in _aboot.items()
                          if hasattr(v, "shape") and v.shape[:1] == (_n_have,)}
                # A FIXED cond key per batch: under posterior conditioning the
                # mask is deterministic anyway (every data token pinned, no theta
                # token), so this only matters for the randomised modes.
                _j, _c = _build_batch(_chunk, jax.random.PRNGKey(0x4E43 + _i0))
                _ajoints.append(_j)
                _aconds.append(_c)
                _ats.append(_stratified_t(_abs_))
                _akeys.append(jax.random.PRNGKey(0xA9C + _i0))
            if not _ajoints:
                raise RuntimeError(
                    f"anchor split {_asplit!r} yielded {_n_have} samples, fewer "
                    f"than one batch of {_abs_}")
            _anchor_state = {"joints": _ajoints, "conds": _aconds,
                             "ts": _ats, "keys": _akeys}
            _banner("train", boot_t0,
                    f"anchor val monitor: {len(_ajoints) * _abs_} samples from "
                    f"shards/{_asplit}/, fixed stratified t + fixed eps + fixed "
                    f"masks -> `val_loss_anchor` is DETERMINISTIC in the weights. "
                    f"Decision source is {str(getattr(cfg, 'val_decision_source', 'online'))!r}.")
        except Exception as exc:
            _banner("train", boot_t0,
                    f"anchor val monitor DISABLED: {exc!r}")
            _anchor_state = {}

    def _anchor_val(p) -> tuple[float, float] | None:
        """(mean, per-batch sd) of the deterministic anchor loss. None if off."""
        if not _anchor_state:
            return None
        vals = [float(eval_loss_at(p, k, t, j, c))
                for j, c, t, k in zip(_anchor_state["joints"],
                                      _anchor_state["conds"],
                                      _anchor_state["ts"],
                                      _anchor_state["keys"])]
        return float(np.mean(vals)), float(np.std(vals))

    best_tracker = BestTracker(
        val_error_ratio=cfg.val_error_ratio,
        stop_early_count=cfg.stop_early_count,
        val_plateau_patience=int(getattr(cfg, "val_plateau_patience", 0)),
        val_plateau_min_delta=float(getattr(cfg, "val_plateau_min_delta", 0.0)),
        val_plateau_ema_decay=float(getattr(cfg, "val_plateau_ema_decay", 0.9)),
        # A val reader exists: log-only steps (val_loss=None) must never
        # overwrite checkpoint_best with a train-loss minimum.
        val_expected=(val_reader is not None),
        select_on_ema=bool(getattr(cfg, "best_select_on_ema", False)),
    )
    # Calibration-based checkpoint tracker (opt-in). Selects checkpoint_calib.pkl
    # on the best in-training mini-SBC/TARP calibration, NOT on val-loss.
    calib_tracker = (
        CalibTracker(
            metric=str(getattr(cfg, "calib_metric", "tarp")),
            min_step=int(getattr(cfg, "calib_min_step", 0)),
        )
        if bool(getattr(cfg, "calib_tracker", False))
        else None
    )
    # The scheduled TARP read. NOT gated on the schedule kind, because it is a
    # probe and not a gate: a logged diagnostic has no reason to be available
    # only under "hold_anneal".
    _tarp_steps = sorted({int(x) for x in (getattr(cfg, "tarp_steps", None) or [])})
    _tarp_stat = str(getattr(cfg, "tarp_statistic", "var"))
    _tarp_cal = _tarp_var_cal = None
    if _tarp_steps:
        from .tarp_probe import build_c_calibration, build_var_calibration
        _tarp_cal = build_c_calibration(
            int(metadata.schema.theta_dim), int(cfg.tarp_n_post))
        _tarp_var_cal = build_var_calibration(int(cfg.tarp_n_post))
        _banner("train", boot_t0,
                f"TARP scheduled at {_tarp_steps} ({cfg.tarp_n_trials} trials "
                f"x {cfg.tarp_n_post} draws, statistic={_tarp_stat}): "
                f"LOGGED ONLY. No calibration read can stop this run.")

    # The val divergence guard. Only active on "hold_anneal": the other
    # schedules keep BestTracker's plateau/ratio criteria, so their configs
    # keep their meaning.
    #
    # THE SCHEDULE OWNS THE HORIZON. This is a divergence GUARD and the cap is
    # the horizon; there is no val patience rule, no tail rate test and no
    # calibration gate. See `during_training.ValDivergenceStop` for why.
    val_guard = None
    _guard_col = str(getattr(cfg, "val_guard_column", "ema")).lower()
    if _guard_col not in _VAL_GUARD_COLUMNS:
        raise ValueError(f"val_guard_column must be one of {_VAL_GUARD_COLUMNS}; "
                         f"got {_guard_col!r}")
    if _guard_col == "live" and _val_decision_source == "anchor":
        raise ValueError("val_guard_column: live reads the ONLINE val's live-weights "
                         "column, but val_decision_source: anchor feeds the guard the "
                         "anchor monitor; choose one.")
    if hac is not None:
        from .during_training import ValDivergenceStop
        val_guard = ValDivergenceStop(
            k_sigma=float(getattr(cfg, "val_guard_k_sigma", 2.0)),
            patience=int(getattr(cfg, "val_guard_patience", 20)),
            window=int(getattr(cfg, "val_guard_window", 40)),
            min_rel_delta=float(getattr(cfg, "val_guard_min_rel_delta", 0.0)),
            ema_decay=float(getattr(cfg, "val_plateau_ema_decay", 0.9)),
            min_steps=int(getattr(cfg, "val_guard_min_steps", 0)),
        )
        _tail = int(hac.num_steps) - int(hac.anneal_end)
        _banner("train", boot_t0,
                f"stopping: the SCHEDULE owns the horizon -- the run ends at the "
                f"cap {hac.num_steps}"
                + (f" ({_tail} steps of constant-LR tail after the anneal; that "
                   f"phase follows the measured (w-1) ~ N^-0.49 law and buys "
                   f"very little)" if _tail > 0 else " (anneal ends AT the cap, "
                   "no dead tail)")
                + f". The only early exit is the val DIVERGENCE guard: smoothed "
                f"val more than {val_guard.k_sigma:g} x the raw-val sd above its "
                f"own best for {val_guard.patience} consecutive validations"
                + (f", not before step {val_guard.min_steps}"
                   if val_guard.min_steps else "")
                + (f", floor {val_guard.min_rel_delta:.2%} of |best|"
                   if val_guard.min_rel_delta else "")
                + f"; it reads the {_guard_col.upper()} val column")

    # Posterior-vs-reference cooldown trigger (opt-in, "wsd" only). Reads the
    # corner-snapshot draws, so it costs no extra sampling; see
    # `training/reference_metric.py` for why it exists and why the default rule is
    # a TARGET rather than a stall test.
    post_stop = None
    post_whiteners: list = []
    _ps_mode = str(getattr(cfg, "posterior_stop_mode", "off")).lower()
    # `probes_cfg` is bound further down, so read the same attribute here.
    _snap = getattr(getattr(cfg, "probes", None), "corner_snapshot", None)
    _snap_every = int(getattr(_snap, "every", 0) or 0)
    if wsd is not None and _ps_mode != "off" and _snap_every <= 0:
        # The metric is scored on the corner-snapshot draws, so with that probe
        # off it would never be computed and the trigger would silently fall
        # through to the backstop. Refuse rather than pretend to be armed.
        raise ValueError(
            f"posterior_stop.mode is {_ps_mode!r} but probes.corner_snapshot.every "
            f"is {_snap_every}: the posterior metric is scored on that probe's "
            "draws, so it needs a cadence. Set probes.corner_snapshot.every "
            "(10000 on run54) or turn posterior_stop off."
        )
    # Build the whiteners whenever a reference exists and the snapshot probe is
    # running, EVEN WITH THE TRIGGER OFF: `post_width_ratio` is then a free
    # logged column (the draws are already taken for the corner figures) and it
    # is the only way a future stopping rule gets calibrated against the truth on
    # the rungs that have one.
    if _snap_every > 0 and _ps_mode == "off":
        try:
            from .reference_metric import build_whiteners
            post_whiteners = build_whiteners(
                tuple(getattr(_snap, "obs_idxs", ()) or ()),
                data_root=Path(cfg.data_root), save_dir=save_dir,
                n_samples=int(getattr(_snap, "n_samples", 500)), verbose=False,
            )
            if post_whiteners:
                _banner("train", boot_t0,
                        f"posterior width vs reference will be LOGGED (not a "
                        f"trigger) on {len(post_whiteners)} observations "
                        f"{[w.obs_idx for w in post_whiteners]}")
        except Exception:
            post_whiteners = []

    # DEPRECATED (2026-11-06): the posterior_stop trigger (PosteriorStopTracker), never
    # enabled by a run config; last used by no run; known issues: none recorded. See
    # DEPRECATED.md.
    if wsd is not None and _ps_mode != "off":
        from .reference_metric import PosteriorStopTracker, build_whiteners
        post_stop = PosteriorStopTracker(
            mode=_ps_mode,
            target=float(getattr(cfg, "posterior_stop_target", 0.35)),
            window=int(getattr(cfg, "posterior_stop_window", 8)),
            min_rate=float(getattr(cfg, "posterior_stop_min_rate", 0.015)),
            patience=int(getattr(cfg, "posterior_stop_patience", 2)),
            min_steps=int(getattr(cfg, "posterior_stop_min_steps", 100_000)),
        )
        try:
            post_whiteners = build_whiteners(
                tuple(getattr(_snap, "obs_idxs", ()) or ()),
                data_root=Path(cfg.data_root), save_dir=save_dir,
                n_samples=int(getattr(_snap, "n_samples", 500)),
            )
        except Exception as exc:
            _banner("train", boot_t0,
                    f"posterior-stop: could not build reference whiteners ({exc!r}); "
                    "falling back to the val-loss plateau trigger")
            post_whiteners = []
        if not post_whiteners:
            _banner("train", boot_t0,
                    "posterior-stop: NO reference chain passed its gate; the "
                    "cooldown falls back to the val-loss plateau plus the backstop")
            post_stop = None
        else:
            _banner("train", boot_t0,
                    f"posterior-stop armed [{_ps_mode}] on {len(post_whiteners)} "
                    f"observations {[w.obs_idx for w in post_whiteners]}, every "
                    f"{_snap_every} steps from step {post_stop.min_steps}; the "
                    "val-loss plateau is logged and IGNORED while it is armed")

    # Restore the trackers across a requeue (see `_save_tracker_state`).
    if cfg.resume_from is not None:
        _tstate = _load_tracker_state(cfg.resume_from)
        if _tstate is None:
            _banner("train", boot_t0,
                    "resume: no tracker sidecar found; best/calib selection "
                    "restarts from this segment (pre-2026-08-10 behaviour)")
        else:
            best_tracker.load_state_dict(_tstate.get("best", {}))
            if calib_tracker is not None:
                calib_tracker.load_state_dict(_tstate.get("calib", {}))
            if post_stop is not None:
                post_stop.load_state_dict(_tstate.get("post_stop", {}))
            if val_guard is not None:
                # Reads the `val_guard` key or the retired `two_tier` one, so an
                # older sidecar still restores its val history.
                # `ValDivergenceStop.load_state_dict` allowlists what it
                # honours, so a latched `tarp_stop: True` from the retired TARP
                # stop is read as absent rather than re-firing a criterion that
                # no longer exists.
                _vstate = _tstate.get("val_guard") or _tstate.get("two_tier", {})
                val_guard.load_state_dict(_vstate)
                if _vstate.get("tarp_stop"):
                    _banner("train", boot_t0,
                            "resume: this sidecar carries a latched TARP stop "
                            f"({_vstate.get('tarp_reason', '')!r}). IGNORED: "
                            "calibration reads no longer stop training.")
            if wsd is not None:
                wsd.load_state_dict(_tstate.get("wsd", {}))
                if wsd.triggered:
                    _banner("train", boot_t0,
                            f"resume: cooldown already began at step "
                            f"{wsd.cooldown_start}, ends at "
                            f"{wsd.cooldown_start + wsd.cooldown_steps}")
            _banner("train", boot_t0,
                    f"resume: tracker state restored from step "
                    f"{_tstate.get('step')} (best_val={best_tracker.min_val_loss:.5g}"
                    f" at step {best_tracker.best_step}"
                    + (f", calib={calib_tracker.best_value:.5g}"
                       if calib_tracker is not None else "") + ")")

    # Resolve the monitor observations. Source from the canonical raw-obs bundle
    # written by the sim writer's `test_shards.enabled` path, falling back to
    # the first sample of the raw test shard; an index with neither is skipped,
    # and with none resolved the monitor is disabled. Training shards are never
    # used: they are preprocessed and would trip `sample_posterior`'s raw-x
    # range guard.
    # `posterior_check_obs_idx` may be a scalar or a tuple (e.g. a clean control
    # with an analytic target plus a representative observation; see
    # TrainConfig). `monitor_specs` is the resolved list of
    # `(prefix, obs_x, theta_true)`; a single index gives an EMPTY prefix, so
    # its column names stay unprefixed.
    _mon_raw = cfg.posterior_check_obs_idx
    _mon_idxs = (tuple(int(v) for v in _mon_raw)
                 if isinstance(_mon_raw, (list, tuple)) else (int(_mon_raw),))
    _mon_prefixed = len(_mon_idxs) > 1
    monitor_specs: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    if cfg.posterior_check_every > 0:
        for _oi in _mon_idxs:
            _x, _tt, _src = _resolve_monitor_obs(Path(cfg.data_root), _oi)
            if _x is None:
                _banner("train", boot_t0,
                        f"posterior monitor: NO obs source for index {_oi} under "
                        f"{cfg.data_root}/reference/obs{_oi}.npz nor "
                        f"shards/test/test_000.npz -- skipping this index")
                continue
            monitor_specs.append((f"obs{_oi}_" if _mon_prefixed else "", _x, _tt))
            _banner("train", boot_t0,
                    f"posterior monitor obs source: {_src}"
                    f"{' + theta_true' if _tt is not None else ''}"
                    f"  shape={tuple(_x.shape)} dtype={_x.dtype}"
                    f"{f'  columns prefixed obs{_oi}_' if _mon_prefixed else ''}")
        if not monitor_specs:
            _banner("train", boot_t0,
                    f"posterior monitor disabled: none of {list(_mon_idxs)} resolved")
    # Back-compat aliases: the single-observation names are still used by the
    # probes below (corner snapshots resolve their own obs) and by anything that
    # asks "is the monitor live".
    monitor_obs_x = monitor_specs[0][1] if monitor_specs else None
    monitor_theta_true = monitor_specs[0][2] if monitor_specs else None

    # `is_xyz` is the dispatch flag for the in-loop probes. `sample_posterior`
    # itself dispatches on `ckpt.data_layout` so the same probe code path
    # works for both X (1-channel obs, ref_log_psd subtract) and XYZ (raw
    # complex S_cg or 9-channel banded, matrix-whitening prewhiten).
    is_xyz = (shard_data_layout == "matrix9_xyz")

    # --- Probes: boot-time one-shots + cached test shard ----------------
    probes_cfg = getattr(cfg, "probes", None)
    test_shard_cached: tuple[np.ndarray, np.ndarray] | None = None
    if probes_cfg is not None:
        from .probes import (
            cond_mask_realised_distribution as _cmrd,
            load_test_shard as _load_test_shard,
            t_distribution_histogram as _tdh,
        )
        # σ_min margin warning (boot-only).
        if probes_cfg.sigma_min_margin_warning:
            try:
                _print_sigma_min_margin_warning(cfg, metadata, boot_t0)
            except Exception as exc:
                _banner("train", boot_t0, f"sigma_min margin probe failed: {exc!r}")
        if probes_cfg.cond_mask_realised_distribution:
            try:
                summary = _cmrd(cond_fn, schema.theta_dim, n_cg, n_draws=1000)
                _banner("train", boot_t0,
                        f"cond_mask realised: data_frac mean="
                        f"{summary['data_conditioned_frac_mean']:.3f} "
                        f"theta_frac={[f'{x:.2f}' for x in summary['theta_conditioned_frac']]}")
            except Exception as exc:
                _banner("train", boot_t0, f"cond_mask realised probe failed: {exc!r}")
        if probes_cfg.t_distribution_histogram:
            def _smp_t(rng_, n_):
                return _sample_t(rng_, int(n_))
            try:
                hist = _tdh(_smp_t, T_min, T_max, n_draws=20000)
                hist_str = "  ".join(f"{k}={v:.3f}" for k, v in hist.items())
                _banner("train", boot_t0, f"t-distribution: {hist_str}")
            except Exception as exc:
                _banner("train", boot_t0, f"t-hist probe failed: {exc!r}")
        if (
            probes_cfg.mini_sbc.every > 0 or probes_cfg.mini_tarp.every > 0
            or probes_cfg.corner_snapshot.every > 0
        ):
            # `schema` -> the loader asserts the stored theta is RAW (inside the
            # prior support). A shard that stores normalised theta crashes here
            # instead of silently reporting SBC p = 0.
            test_shard_cached = _load_test_shard(Path(cfg.data_root), schema)
            if test_shard_cached is None:
                _banner("train", boot_t0,
                        "mini-SBC/TARP/corner probes need test shards "
                        f"({cfg.data_root}/shards/test/test_000.npz); disabling")

    # --- Main loop ------------------------------------------------------
    t0 = time.time()
    step = start_step
    stopped_early = False
    # Online drain guard: after a val-stream watchdog timeout (producer gone,
    # bank/reservoir still feeding the train stream), further validations are
    # skipped fast while the stream stays dry instead of re-paying the full
    # watchdog wait (or killing the run). The TRAIN stream watchdog remains the
    # only crash trigger.
    val_stream_dry = False
    jit_announced = False
    step_times: collections.deque[float] = collections.deque(maxlen=50)
    last_step_time = t0
    loss_ema: float | None = None
    for batch in reader.iter_batches(batch_size=cfg.batch_size):
        if step >= cfg.num_steps:
            break
        batch = _apply_gaps(batch, deterministic=False)
        theta = batch["theta"].astype(np.float32)
        x = batch["x"].astype(np.float32)
        x_flat = _flatten_x(x, batch.get("z_amp"))
        joint = np.concatenate([theta, x_flat], axis=-1)[..., None]

        rng, step_rng, cond_rng = jax.random.split(rng, 3)
        cond = cond_fn(cond_rng, theta.shape[0])
        if not jit_announced and (log_cfg is None or log_cfg.print_jit_compile_time):
            _banner("train", boot_t0, "jit-compiling update_step ...")
            _jit_t0 = time.time()
        loss_v_v = loss_s_v = gnorm_vel_v = gnorm_den_v = None
        # "wsd" / "hold_anneal": the LR lives in opt_state and is driven from
        # here (for "wsd" because the cooldown start is decided at runtime by
        # the plateau detector). Same shape and dtype every step, so this never
        # triggers a recompile.
        if hac is not None:
            opt_state = _set_injected_lr(opt_state, hac.lr(step))
        if wsd is not None:
            # BACKSTOP, checked every step so the start is exact: the cooldown is
            # RESERVED out of the step budget and begins here at the latest,
            # whether or not the plateau detector ever fires. With the plateau
            # as the only trigger there are two silent failure modes: a late
            # plateau ships a model part-way down a truncated cooldown, and a
            # plateau that never fires ships at full LR with no anneal at all.
            if not wsd.triggered and step >= wsd.latest_start:
                wsd.trigger(step)
                msg = (f"COOLDOWN FORCED at step {step}: the plateau had not "
                       f"fired and the {wsd.cooldown_steps}-step cooldown must "
                       f"fit inside num_steps={wsd.num_steps}. (1-sqrt) "
                       f"{wsd.peak:.3e} -> {wsd.floor:.3e}, ending at "
                       f"{wsd.cooldown_start + wsd.cooldown_steps}")
                print(f"[{step}] {msg}", flush=True)
                _banner("train", boot_t0, msg)
                # Same re-arm as the plateau path: a fresh plateau mid-cooldown
                # must not re-trigger or shorten anything.
                best_tracker.plateau_wait = 0
                best_tracker.plateau_best = float("inf")
            opt_state = _set_injected_lr(opt_state, wsd.lr(step))
        # Minibatch-OT (opt-in): solve the per-step source<->target assignment
        # host-side and thread the reordered source into the coupling update_step.
        _cn = _draw_coupled_noise(joint, cond) if use_coupling else None
        if produces_breakdown:
            _dual_fn = update_step_dual_coupled if use_coupling else update_step_dual
            _dual_args = (params, opt_state, dual_ema, step_rng, jnp.asarray(joint), cond)
            (params, opt_state, dual_ema, loss, loss_v_v, loss_s_v,
             gnorm_v, gnorm_vel_v, gnorm_den_v, unorm_v) = _dual_fn(
                *(_dual_args + (_cn,) if use_coupling else _dual_args))
        elif use_coupling:
            params, opt_state, loss, gnorm_v, unorm_v = update_step_coupled(
                params, opt_state, step_rng, jnp.asarray(joint), cond, _cn
            )
        else:
            params, opt_state, loss, gnorm_v, unorm_v = update_step(
                params, opt_state, step_rng, jnp.asarray(joint), cond
            )
        # Parameter-EMA shadow update (decay forced to 0 during warmup so it tracks
        # the live weights exactly there). Pure side computation: does NOT feed back
        # into params/opt_state, so training is the same as with the EMA off.
        if ema_enabled:
            _ed = 0.0 if step < ema_warmup else float(ema_decay_cfg)
            ema_params = _ema_update(ema_params, params, jnp.asarray(_ed, jnp.float32))
        if not jit_announced and (log_cfg is None or log_cfg.print_jit_compile_time):
            _ = float(loss)  # force device→host sync so the timing bounds the compile
            _banner("train", boot_t0, f"jit done (compile={time.time()-_jit_t0:.1f}s); starting loop")
            jit_announced = True

        loss_f = float(loss)
        # NaN/Inf guard: don't let a bad batch corrupt checkpoint_best.pkl.
        if (log_cfg is None or log_cfg.nan_inf_guard) and not np.isfinite(loss_f):
            debug_path = save_dir / f"debug_naninf_step{step:06d}.npz"
            try:
                np.savez(
                    debug_path,
                    theta=np.asarray(theta), x=np.asarray(x), step=int(step),
                    loss=np.float32(loss_f),
                )
            except Exception:
                pass
            history_f.close()
            raise RuntimeError(
                f"[train step={step}] non-finite loss={loss_f}; debug shard at {debug_path}"
            )

        gnorm_f = float(gnorm_v)
        unorm_f = float(unorm_v)
        # Running fraction of steps whose pre-clip gradient norm exceeded the
        # global-norm threshold, i.e. how often the clip is actually the thing
        # setting the update size. Cheap (gnorm is already computed every step),
        # and it shows at a glance when one objective is clipped on every step
        # and its twin on none (see `_build_grad_clip`). Meaningless for the
        # unit-wise/none kinds, so it is only accumulated for "global_norm".
        if _clip_is_global:
            _clip_seen += 1
            _clip_hits += int(gnorm_f > float(cfg.clip_max_norm))
            if _clip_seen == _CLIP_WARN_AT:
                _frac = _clip_hits / float(_clip_seen)
                if _frac > 0.9 or _frac < 0.01:
                    _banner("train", boot_t0,
                            f"[grad clip] {_frac:.0%} of the first {_clip_seen} "
                            f"steps hit the global-norm clip at "
                            f"{cfg.clip_max_norm:g} (median-ish ||g|| is "
                            f"{'well above' if _frac > 0.9 else 'well below'} it). "
                            f"An absolute threshold this far from the operating "
                            f"point is not comparable across objectives; consider "
                            f"grad_clip_kind: adaptive.")
        # Comparable train-loss scalar. For the dual head under
        # dual_loss_balance="ema_norm" the optimiser objective `loss_f` is the
        # EMA-NORMALISED total (loss_v/ema_v + w*loss_s/ema_s, which self-pins to
        # ~1+w and is flat by construction), NOT on the same scale as val_loss or
        # the early-stop tracker, which both use the STATIC total (loss_v + w*loss_s).
        # Report the static total as the train loss everywhere it is compared to val
        # (row["loss"], the printed line, loss_ema, track_loss); keep the raw
        # optimiser objective in a separate `loss_optim` column. For DSM /
        # FM-velocity / dual-static, loss_report == loss_f.
        if produces_breakdown:
            loss_report = float(loss_v_v) + float(cfg.dual_score_weight) * float(loss_s_v)
        else:
            loss_report = loss_f
        loss_ema = loss_report if loss_ema is None else 0.9 * loss_ema + 0.1 * loss_report

        # Steps/sec rolling estimate over the last 50 step intervals.
        now = time.time()
        step_times.append(now - last_step_time)
        last_step_time = now

        # Periodic logging + validation + monitor + checkpoint ----------
        if step % cfg.log_every == 0:
            lr = float(wsd.lr(step)) if wsd is not None else float(lr_sched(step))
            elapsed = time.time() - t0
            steps_per_s = (
                (len(step_times) - 1) / max(sum(list(step_times)[1:]), 1e-9)
                if len(step_times) >= 2 else 0.0
            )
            row: dict[str, Any] = {
                "step": step, "loss": loss_report, "lr": lr, "elapsed_s": elapsed,
                "loss_ema": loss_ema, "steps_per_s": steps_per_s,
            }
            if wsd is not None:
                # So a reader of training_history.jsonl can tell WHEN the cooldown
                # began without cross-referencing the log, which matters because
                # "where did the EMA-val minimum land relative to the cooldown"
                # is how this run reports its own convergence.
                row["lr_phase"] = wsd.phase(step)
                if wsd.triggered:
                    row["cooldown_start"] = int(wsd.cooldown_start)
            if log_cfg is None or log_cfg.grad_norm:
                row["gnorm"] = gnorm_f
                if _clip_is_global and _clip_seen:
                    row["clip_frac"] = _clip_hits / float(_clip_seen)
            if log_cfg is None or log_cfg.update_norm:
                row["unorm"] = unorm_f
            # Dual-head per-term loss breakdown + per-head grad norms. The
            # logged `loss` is the STATIC total (loss_v + w*loss_s) so it is on the
            # same scale as val_loss; L_velocity / L_denoiser are the RAW per-term
            # losses so the head balance is visible. Under ema_norm the actual
            # optimiser objective (the EMA-normalised total) is preserved separately
            # in `loss_optim` so the two are never conflated.
            if produces_breakdown:
                row["loss_velocity"] = float(loss_v_v)
                row["loss_denoiser"] = float(loss_s_v)
                if log_cfg is None or log_cfg.grad_norm:
                    row["gnorm_vel"] = float(gnorm_vel_v)
                    row["gnorm_den"] = float(gnorm_den_v)
                if use_dual_ema:
                    row["loss_optim"] = loss_f
                    row["dual_ema_v"] = float(dual_ema[0])
                    row["dual_ema_s"] = float(dual_ema[1])
            if log_cfg is not None and log_cfg.gpu_mem_every > 0 and step % log_cfg.gpu_mem_every == 0:
                gpu = _gpu_mem_stats()
                if gpu is not None:
                    row.update(gpu)

            # Online consumer telemetry + starvation guardrail. Pulls the
            # interval throughput stats off the online reader(s) and appends a
            # row to <data_root>/telemetry/trainer_online.jsonl (the same dir the
            # producer writes to, so scripts/online_monitor.py reads both). A
            # high starvation fraction means the trainer is idling for shards
            # (producer too slow) - the lever is sim throughput / sim_chunk_size
            # / a smaller batch, NOT the trainer.
            if (
                getattr(cfg, "online_mode", False)
                and getattr(cfg, "online_telemetry", True)
                and hasattr(reader, "pop_stats")
            ):
                tstats = reader.pop_stats()
                row["consume_rate_shards_s"] = tstats["consume_rate_shards_s"]
                row["starvation_frac"] = tstats["starvation_frac"]
                row["read_frac"] = tstats["read_frac"]
                if getattr(reader, "replay_enabled", False):
                    row["replay_frac"] = tstats["replay_frac"]
                tele = {"step": step, "t": time.time() - t0, **{f"train_{k}": v for k, v in tstats.items()}}
                if val_reader is not None and hasattr(val_reader, "pop_stats"):
                    vstats = val_reader.pop_stats()
                    tele.update({f"val_{k}": v for k, v in vstats.items()})
                gpu = _gpu_mem_stats()
                if gpu is not None:
                    tele.update(gpu)
                tele_path = Path(cfg.data_root) / "telemetry" / "trainer_online.jsonl"
                tele_path.parent.mkdir(parents=True, exist_ok=True)
                with tele_path.open("a") as _tf:
                    _tf.write(json.dumps(tele) + "\n")
                if tstats["starvation_frac"] > 0.3:
                    # Distinguish producer-too-slow (waiting for shards to appear)
                    # from reader-bound (shards present but deserialize is the cost).
                    cause = (
                        "deserialize/read-bound: shards arrive but loading them is the "
                        "cost (lever: reader prefetch / raw format)"
                        if tstats["read_frac"] > tstats["starvation_frac"]
                        else "producer too slow (lever: sim throughput / sim_chunk_size "
                             "/ more producer GPUs, or bigger trainer model / smaller batch)"
                    )
                    _banner("train", boot_t0,
                            f"[guardrail] trainer idle {tstats['starvation_frac']:.0%} "
                            f"(read {tstats['read_frac']:.0%}) of the last interval -> {cause}")

            # Validation
            val_loss: float | None = None
            if (
                val_reader is not None
                and cfg.validation_every > 0
                and step % cfg.validation_every == 0
            ):
                rng, vk = jax.random.split(rng)
                want_ci = probes_cfg is not None and probes_cfg.val_loss_ci
                # Fast-skip while the (online) val stream is known dry: a
                # ready-shard peek costs ~nothing; if the producer came back
                # the peek is non-empty and validation resumes normally.
                if val_stream_dry and hasattr(val_reader, "_ready_paths") and not val_reader._ready_paths():
                    row["val_skipped"] = 1
                else:
                    # Validate the weights that are actually SHIPPED. When
                    # `use_ema_for_sampling` is set, `sample_posterior` swaps in
                    # `ema_params`, so validating the raw weights would make the
                    # stopping decision and `checkpoint_best` selection track a
                    # model nobody ever deploys (the raw and EMA posteriors can
                    # differ substantially). `val_loss_raw` is logged alongside,
                    # on the SAME batches, so the live-weight quantity stays
                    # visible without consuming any extra val stream.
                    val_params = (
                        ema_params
                        if (bool(getattr(cfg, "use_ema_for_sampling", False))
                            and ema_params is not None
                            and step >= ema_warmup)
                        else params
                    )
                    _aux = None if val_params is params else params
                    # Paired stratified-t companion on the SAME batches, keys and
                    # params. Off once `val_t_grid` is already "stratified" (the
                    # column would then be the val loss itself).
                    _alt = eval_loss_strat if (
                        _val_strat_column and _val_t_grid == "random") else None
                    try:
                        if want_ci:
                            val_loss, per_batch = validation_step(
                                val_params, val_reader, eval_loss,
                                batch_size=cfg.batch_size, n_batches=cfg.val_n_batches, rng=vk,
                                build_batch=_build_batch, return_per_batch=True,
                                aux_params=_aux, aux_loss_fn=_alt,
                            )
                            if per_batch:
                                row["val_loss_std"] = float(np.std(per_batch))
                                row["val_loss_p05"] = float(np.percentile(per_batch, 5))
                                row["val_loss_p95"] = float(np.percentile(per_batch, 95))
                        else:
                            val_loss = validation_step(
                                val_params, val_reader, eval_loss,
                                batch_size=cfg.batch_size, n_batches=cfg.val_n_batches, rng=vk,
                                build_batch=_build_batch, aux_params=_aux,
                                aux_loss_fn=_alt,
                            )
                        _aux_mean = getattr(validation_step, "last_aux_mean", None)
                        if _aux_mean is not None:
                            row["val_loss_raw"] = float(_aux_mean)
                        row["val_loss"] = float(val_loss)
                        val_stream_dry = False
                        # The IN-SITU variance measurement. sd(val_loss) over a
                        # run against sd(val_loss_strat) is what decides whether
                        # `val_t_grid: stratified` is worth switching on, measured
                        # on the trainer's own val path rather than inferred from
                        # a reconstruction of it.
                        _alt_mean = getattr(validation_step, "last_alt_mean", None)
                        if _alt_mean is not None:
                            row["val_loss_strat"] = float(_alt_mean)
                        # The deterministic anchor. Computed on the SAME weights
                        # the online val used, so the two columns are directly
                        # comparable step by step.
                        _anc = _anchor_val(val_params)
                        if _anc is not None:
                            row["val_loss_anchor"] = _anc[0]
                            row["val_loss_anchor_std"] = _anc[1]
                            if _val_decision_source == "anchor":
                                val_loss = _anc[0]
                    except TimeoutError as exc:
                        # Online drain semantics: a dry VAL stream must not kill
                        # a run that is still training fine off the banked train
                        # stream + replay reservoir. Skip this validation (the
                        # best-tracker/plateau simply don't advance) and let the
                        # TRAIN watchdog be the sole crash trigger.
                        val_loss = None
                        val_stream_dry = True
                        row["val_skipped"] = 1
                        _banner("train", boot_t0,
                                f"validation SKIPPED at step {step}: val stream dry "
                                f"({exc}); continuing on the train stream "
                                "(train watchdog still guards the run)")

            # Posterior-width monitor (uses cfg.sampler → σ_min propagates).
            # The input is the RAW observation by construction (see
            # `_resolve_monitor_obs`); `theta_true` is passed through if the
            # canonical bundle provided it, so the row also gets
            # `post_mean_resid_<param>` columns.
            if (
                cfg.posterior_check_every > 0
                and step > 0
                and step % cfg.posterior_check_every == 0
                and monitor_obs_x is not None
            ):
                for _pfx, _ox, _ott in monitor_specs:
                    rng, mk = jax.random.split(rng)
                    widths = _posterior_monitor(
                        params, cfg, metadata, diff_md, z_score, ref_log_psd,
                        step=step, mip=mip, obs_x=_ox,
                        theta_true=_ott, rng=mk,
                        matrix_whitening=matrix_whitening,
                        data_layout=shard_data_layout,
                        ema_params=ema_params,
                    )
                    row.update({f"{_pfx}{k}": v for k, v in widths.items()})

            # --- Scheduled probes --------------------------------------
            if probes_cfg is not None and step > 0:
                from .probes import (
                    corner_snapshot_probe as _corner_snap,
                    mini_sbc_tarp_probe as _mstp,
                    score_magnitude_probe as _smp,
                    score_residual_by_t_bucket_probe as _srbtb,
                    velocity_residual_by_t_bucket_probe as _vrbtb,
                )

                # Residual per t-bucket. DSM measures the score residual
                # (σ·s_θ + ε)² on a VESDE σ-bucketing. FM/dual measure the
                # velocity residual (v_θ - u_t)² on a uniform-t bucketing.
                if (
                    probes_cfg.score_residual_by_t_bucket.every > 0
                    and step % probes_cfg.score_residual_by_t_bucket.every == 0
                ):
                    rng, lk, ck = jax.random.split(rng, 3)
                    cond_fixed = cond_fn(ck, joint.shape[0])
                    joint_jax = jnp.asarray(joint)
                    loss_mask_b = cond_fixed.astype(jnp.bool_)[..., None]
                    inv_mask_b = jnp.logical_not(loss_mask_b)
                    n_unmasked = jnp.maximum(
                        jnp.sum(inv_mask_b.astype(jnp.float32)), 1.0,
                    )
                    _n_buckets = probes_cfg.score_residual_by_t_bucket.n_buckets

                    if is_dsm_objective(cfg):
                        def _eval_residual_at_t(t_val: float) -> float:
                            # Closure over current params/joint/cond. Bypasses
                            # `_sample_times` to fix t at the bucket midpoint and
                            # measures (σ·s_θ + ε)² on unmasked tokens. The factor
                            # σ removes the t-dependent rescaling baked into
                            # `output_scale_fn` so the result is on a unit scale.
                            keys = jax.random.split(lk, 2)
                            t_flat = jnp.full((joint_jax.shape[0],), t_val)
                            t_arr = t_flat.reshape(-1, 1)
                            eps = jax.random.normal(keys[1], shape=joint_jax.shape)
                            mean_t = sde.marginal_mean(t_arr, joint_jax)
                            std_t = sde.marginal_stddev(t_arr, joint_jax)
                            xs_t = mean_t + std_t * eps
                            xs_t = jnp.where(loss_mask_b, joint_jax, xs_t)
                            s_pred = apply_fn(
                                params, t_flat, xs_t, node_id, cond_fixed,
                            )
                            residual = std_t * s_pred + eps
                            sq = residual * residual
                            sq = jnp.where(inv_mask_b, sq, 0.0)
                            return float(jnp.sum(sq) / n_unmasked)
                        try:
                            row.update(_srbtb(
                                _eval_residual_at_t,
                                sigma_min=float(cfg.sigma_min),
                                sigma_max=float(cfg.sigma_max),
                                n_buckets=_n_buckets,
                            ))
                        except Exception as exc:
                            row["score_residual_by_t_bucket_err"] = repr(exc)[:120]
                    else:
                        # FM/dual: velocity residual (v_θ - u_t)² per uniform-t bucket.
                        # For the DUAL head ALSO log the denoiser residual (η_pred-ε)²
                        # and the velocity<->denoiser score self-consistency per
                        # t-bucket, sharing the same bridge draw.
                        _u_target = objective.velocity_target_fn(path)
                        _fm = path.fm_path

                        def _fm_noised(t_val):
                            """Conditioned-token bridge sample at fixed t (matches the
                            CFM loss). Same lk across buckets -> one noise realisation."""
                            k_src, k_eps = jax.random.split(lk)
                            t_flat = jnp.full((joint_jax.shape[0],), t_val)
                            t_arr = t_flat.reshape(-1, 1, 1)
                            eps = jax.random.normal(k_eps, shape=joint_jax.shape)
                            src = jnp.where(
                                loss_mask_b, joint_jax,
                                jax.random.normal(k_src, shape=joint_jax.shape),
                            )
                            xs_t = _fm.mean_fn(src, joint_jax, t_arr) + _fm.std_fn(src, joint_jax, t_arr) * eps
                            xs_t = jnp.where(loss_mask_b, joint_jax, xs_t)
                            return xs_t, eps, src, t_flat, t_arr

                        def _eval_velocity_residual_at_t(t_val: float) -> float:
                            xs_t, eps, src, t_flat, t_arr = _fm_noised(t_val)
                            out = apply_fn(params, t_flat, xs_t, node_id, cond_fixed)
                            v_pred = out[0] if isinstance(out, tuple) else out
                            u_t = _u_target(src, joint_jax, t_arr, eps)
                            sq = jnp.where(inv_mask_b, (v_pred - u_t) ** 2, 0.0)
                            return float(jnp.sum(sq) / n_unmasked)
                        try:
                            row.update(_vrbtb(
                                _eval_velocity_residual_at_t,
                                T_min=float(T_min), T_max=float(T_max),
                                n_buckets=_n_buckets,
                            ))
                        except Exception as exc:
                            row["velocity_residual_by_t_bucket_err"] = repr(exc)[:120]

                        if produces_breakdown:
                            from .probes import (
                                denoiser_residual_by_t_bucket_probe as _drbtb,
                                score_self_consistency_by_t_bucket_probe as _sscb,
                            )
                            from ..model.objectives import one_sided_affine_coeffs
                            _sp_run = str(getattr(cfg, "score_parameterization", "denoiser"))
                            _m, _mdot, _g, _gdot = one_sided_affine_coeffs(_fm)

                            def _eta_routes(t_val):
                                """(η from denoiser head, η from velocity head, ε) at t."""
                                xs_t, eps, src, t_flat, t_arr = _fm_noised(t_val)
                                v_pred, head = apply_fn(params, t_flat, xs_t, node_id, cond_fixed)
                                g_t = _g(t_val)
                                eta_den = head if _sp_run == "denoiser" else -head * g_t
                                # velocity->eta inversion:
                                #   b = (ṁ/m) x_t + (γ̇ - ṁγ/m) η.
                                m_t, md_t, gd_t = _m(t_val), _mdot(t_val), _gdot(t_val)
                                eta_vel = (v_pred - (md_t / m_t) * xs_t) / (gd_t - md_t * g_t / m_t)
                                return eta_den, eta_vel, eps

                            def _eval_denoiser_residual_at_t(t_val: float) -> float:
                                eta_den, _ev, eps = _eta_routes(t_val)
                                sq = jnp.where(inv_mask_b, (eta_den - eps) ** 2, 0.0)
                                return float(jnp.sum(sq) / n_unmasked)

                            def _eval_selfconsistency_at_t(t_val: float) -> float:
                                eta_den, eta_vel, _e = _eta_routes(t_val)
                                num = jnp.sum(jnp.where(inv_mask_b, (eta_vel - eta_den) ** 2, 0.0))
                                den = jnp.sum(jnp.where(inv_mask_b, eta_den ** 2, 0.0))
                                return float(num / (den + 1e-8))  # relative discrepancy

                            try:
                                row.update(_drbtb(
                                    _eval_denoiser_residual_at_t,
                                    T_min=float(T_min), T_max=float(T_max),
                                    n_buckets=_n_buckets,
                                ))
                            except Exception as exc:
                                row["denoiser_residual_by_t_bucket_err"] = repr(exc)[:120]
                            try:
                                row.update(_sscb(
                                    _eval_selfconsistency_at_t,
                                    T_min=float(T_min), T_max=float(T_max),
                                    n_buckets=_n_buckets,
                                ))
                            except Exception as exc:
                                row["score_selfconsistency_by_t_bucket_err"] = repr(exc)[:120]

                # Output-head magnitude (objective-aware column). DSM: the
                # score L2 (`score_l2`). FM/dual: the velocity-head L2
                # (`velocity_l2`); dual additionally the denoiser/score-head L2
                # (`denoiser_l2`). The probe's `head` selects the tuple element.
                if (
                    probes_cfg.score_magnitude.every > 0
                    and step % probes_cfg.score_magnitude.every == 0
                ):
                    _ft = float(0.5 * (T_min + T_max))
                    try:
                        mag0 = _smp(
                            apply_fn, params, fixed_t=_ft,
                            fixed_joint=np.asarray(joint),
                            node_id=np.asarray(node_id),
                            condition_mask=np.asarray(cond), head=0,
                        )
                        if is_dsm_objective(cfg):
                            row["score_l2"] = mag0
                        else:
                            row["velocity_l2"] = mag0
                            if produces_breakdown:
                                # head 1 is the denoiser (denoiser param) or the
                                # raw score head (raw param); name the column for
                                # what it actually is.
                                _h1 = ("denoiser_l2"
                                       if str(getattr(cfg, "score_parameterization", "denoiser")) == "denoiser"
                                       else "score_head_l2")
                                row[_h1] = _smp(
                                    apply_fn, params, fixed_t=_ft,
                                    fixed_joint=np.asarray(joint),
                                    node_id=np.asarray(node_id),
                                    condition_mask=np.asarray(cond), head=1,
                                )
                    except Exception as exc:
                        row["output_l2_err"] = repr(exc)[:120]

                # mini-SBC + mini-TARP (requires cached test shard)
                if test_shard_cached is not None:
                    sbc_due = (
                        probes_cfg.mini_sbc.every > 0
                        and step % probes_cfg.mini_sbc.every == 0
                    )
                    tarp_due = (
                        probes_cfg.mini_tarp.every > 0
                        and step % probes_cfg.mini_tarp.every == 0
                    )
                    if sbc_due or tarp_due:
                        ckpt_stub = _make_checkpoint(
                            params, cfg, metadata, diff_md, z_score, ref_log_psd,
                            step=step, best_loss=None, mip=mip,
                            matrix_whitening=matrix_whitening,
                            data_layout=shard_data_layout,
                            ema_params=ema_params,
                        )
                        # mini_sbc_tarp_probe computes both in one sweep.
                        n_trials = max(
                            probes_cfg.mini_sbc.n_trials if sbc_due else 0,
                            probes_cfg.mini_tarp.n_trials if tarp_due else 0,
                        )
                        n_post = max(
                            probes_cfg.mini_sbc.n_post if sbc_due else 0,
                            probes_cfg.mini_tarp.n_post if tarp_due else 0,
                        )
                        try:
                            cols = _mstp(
                                ckpt_stub, test_shard_cached,
                                n_trials=int(n_trials), n_post=int(n_post),
                                seed=int(step),
                                # Wall-clock budget: the burst must not be able to
                                # eat the job. Partial trials still give a valid,
                                # weaker KS test; `sbc_n_trials_done` records how
                                # many backed the number.
                                max_seconds=float(max(
                                    probes_cfg.mini_sbc.max_seconds if sbc_due else 0.0,
                                    probes_cfg.mini_tarp.max_seconds if tarp_due else 0.0,
                                )),
                                # Measure the population the trainer
                                # actually sees. The test shard is all-present,
                                # so with `training.gaps` on and this off the
                                # trajectory covers only the all-present 1-p_gap
                                # slice. OR of the two blocks because SBC and
                                # TARP are ONE sweep and cannot disagree on which
                                # data they read.
                                gaps=(
                                    gaps_cfg
                                    if (gaps_on and (
                                        probes_cfg.mini_sbc.apply_gaps
                                        or probes_cfg.mini_tarp.apply_gaps))
                                    else None
                                ),
                                n_seg=int(n_seg) if is_segmented else 0,
                                seg_per_block=int(seg_per_block),
                            )
                            # Strip by the FAMILY prefix, not by one column name
                            # per probe: the probe logs `sbc_ks_*`, `sbc_var_*`,
                            # `sbc_var_z_*`, `sbc_outer_*` and `tarp_excess_*`,
                            # `tarp_ks_p` / `tarp_var_p` / `tarp_var_z` (see
                            # `inference.rank_stats`), and a name-specific filter
                            # would silently leak those into rows where the probe
                            # did not run. `sbc_n_trials_done` / `sbc_seconds` are
                            # provenance for the SBC/TARP burst as a whole and are
                            # kept whenever EITHER was due.
                            if not sbc_due:
                                cols = {
                                    k: v for k, v in cols.items()
                                    if not (k.startswith("sbc_") and k not in
                                            ("sbc_n_trials_done", "sbc_seconds",
                                             "sbc_presence_frac"))
                                }
                            if not tarp_due:
                                cols = {k: v for k, v in cols.items()
                                        if not k.startswith("tarp_")}
                            if not (sbc_due or tarp_due):
                                cols = {k: v for k, v in cols.items()
                                        if k not in ("sbc_n_trials_done", "sbc_seconds",
                                                     "sbc_presence_frac")}
                            row.update(cols)
                        except Exception as exc:
                            row["mini_sbc_tarp_err"] = repr(exc)[:120]

                # TARP, on its explicit step list. Reference-free, so it is the
                # one calibration read that works identically on the rungs with
                # no usable likelihood, and that is why it is worth logging.
                #
                # IT DOES NOT STOP THE RUN. As a gate its firing step would be a
                # function of the schedule (the first read it is allowed to act
                # on), and it is circular by construction: a rule of the form
                # "stop when the calibration test passes" guarantees the
                # reported calibration test passes, which voids the post-hoc
                # SBC/TARP result on the shipped checkpoint. TARP
                # (Lemos+ 2302.03026) and SBC (Talts+ 1804.06788) are validation
                # instruments; wiring one into the stop destroys its own validity.
                if _tarp_steps and step in set(_tarp_steps):
                    try:
                        from .tarp_probe import run_tarp
                        _tr = run_tarp(
                            _make_checkpoint(
                                params, cfg, metadata, diff_md, z_score,
                                ref_log_psd, step=step, best_loss=None, mip=mip,
                                matrix_whitening=matrix_whitening,
                                data_layout=shard_data_layout,
                                ema_params=ema_params,
                            ),
                            data_root=Path(cfg.data_root),
                            n_trials=int(cfg.tarp_n_trials),
                            n_post=int(cfg.tarp_n_post),
                            obs_chunk=int(cfg.tarp_obs_chunk),
                            seed=step, cal=_tarp_cal, tol=float(cfg.tarp_tol),
                            k_sigma=float(cfg.tarp_k_sigma),
                            max_seconds=float(cfg.tarp_max_seconds),
                            statistic=_tarp_stat, var_cal=_tarp_var_cal,
                        )
                        if _tr is not None:
                            row.update(_tr.columns())
                            print(f"[{step}] TARP [logged only]: {_tr.reason}",
                                  flush=True)
                        else:
                            # `None` = no usable test shard. Say so: a silent
                            # absence looks exactly like a probe that ran.
                            print(f"[{step}] TARP: NO VERDICT (test shard missing "
                                  f"or smaller than {cfg.tarp_n_trials} trials)",
                                  flush=True)
                    except Exception as exc:
                        # PRINT IT, not just the JSONL column: a probe that has
                        # silently stopped running is worse than one that was
                        # never armed.
                        row["tarp_err"] = repr(exc)[:160]
                        print(f"[{step}] TARP FAILED, no verdict this step: "
                              f"{exc!r}"[:400], flush=True)

                # corner snapshot (requires reference/obs{i}.npz)
                if (
                    probes_cfg.corner_snapshot.every > 0
                    and step % probes_cfg.corner_snapshot.every == 0
                ):
                    ckpt_stub2 = _make_checkpoint(
                        params, cfg, metadata, diff_md, z_score, ref_log_psd,
                        step=step, best_loss=None, mip=mip,
                        matrix_whitening=matrix_whitening,
                        data_layout=shard_data_layout,
                        ema_params=ema_params,
                    )
                    try:
                        _snap_theta: dict = {}
                        _corner_snap(
                            ckpt_stub2,
                            tuple(probes_cfg.corner_snapshot.obs_idxs),
                            save_dir=save_dir, step=step,
                            data_root=Path(cfg.data_root),
                            n_samples=probes_cfg.corner_snapshot.n_samples,
                            max_seconds=float(probes_cfg.corner_snapshot.max_seconds),
                            params=str(probes_cfg.corner_snapshot.params),
                            theta_out=_snap_theta,
                        )
                        # Score those same draws against the reference. Logged
                        # whenever the whiteners exist, so `post_width_ratio` is a
                        # column even on runs that do not stop on it: that trace
                        # is what any future stopping rule has to be calibrated on.
                        if post_whiteners:
                            from .reference_metric import score_snapshot
                            _m = score_snapshot(_snap_theta, post_whiteners)
                            row.update(_m)
                            _w = _m.get("post_width_ratio")
                            if _w is not None:
                                print(f"[{step}] posterior width vs reference: "
                                      f"{_w:.4f} (excess {_w - 1:+.4f}) over "
                                      f"{int(_m['post_width_n_obs'])} obs", flush=True)
                            if (post_stop is not None
                                    and post_stop.update(step, _w)
                                    and wsd is not None and not wsd.triggered):
                                wsd.trigger(step)
                                msg = (f"posterior metric at step {step} -> COOLDOWN "
                                       f"begins: (1-sqrt) {wsd.peak:.3e} -> "
                                       f"{wsd.floor:.3e} over {wsd.cooldown_steps} "
                                       f"steps, ending at "
                                       f"{wsd.cooldown_start + wsd.cooldown_steps}. "
                                       f"Trigger reason: {post_stop.last_reason}")
                                print(f"[{step}] {msg}", flush=True)
                                _banner("train", boot_t0, msg)
                                best_tracker.plateau_wait = 0
                                best_tracker.plateau_best = float("inf")
                    except Exception as exc:
                        row["corner_snapshot_err"] = repr(exc)[:120]

            # Best-loss tracking (val-preferred) + best.pkl save --------
            # `loss_report` is the comparable train loss (STATIC total loss_v + w*loss_s
            # for the dual head, loss_f otherwise), on the SAME scale `eval_loss`/val
            # returns, so the best-tracker / early-stop train-vs-val comparison
            # (val_error_ratio) is like-for-like and best-checkpoint selection is on a
            # fixed, EMA-independent scale. This is what row["loss"] logs too, so
            # the plotted train curve and the early-stop signal are the same quantity.
            track_loss = loss_report
            is_best = best_tracker.update(step, train_loss=track_loss, val_loss=val_loss)
            row["best_loss"] = (
                best_tracker.min_val_loss if val_loss is not None
                else best_tracker.min_train_loss
            )
            history_f.write(json.dumps(row) + "\n")
            history_f.flush()
            val_str = f" val={val_loss:.5f}" if val_loss is not None else ""
            optim_str = (
                f" optim={loss_f:.5f}" if (produces_breakdown and use_dual_ema) else ""
            )
            sps_str = f" sps={steps_per_s:.1f}" if steps_per_s > 0 else ""
            gnorm_str = f" gnorm={gnorm_f:.2e}" if (log_cfg is None or log_cfg.grad_norm) else ""
            gpu_str = ""
            if "gpu_bytes_in_use" in row:
                _peak = row.get("gpu_peak_bytes_in_use")
                gpu_str = (
                    f" gpu={row['gpu_bytes_in_use'] / 1024**2:.0f}MiB"
                    + (f"(peak {_peak / 1024**2:.0f})" if _peak is not None else "")
                )
            print(
                f"[{step:>6d}] loss={loss_report:.5f}{optim_str}{val_str} lr={lr:.2e} best={row['best_loss']:.5f}"
                f"{gnorm_str}{sps_str}{gpu_str} elapsed={elapsed:.1f}s",
                flush=True,
            )
            if is_best and cfg.save_best_checkpoint:
                best_ckpt = _make_checkpoint(
                    params, cfg, metadata, diff_md, z_score, ref_log_psd,
                    step, best_tracker.min_val_loss if val_loss is not None else best_tracker.min_train_loss,
                    mip,
                    matrix_whitening=matrix_whitening,
                    data_layout=shard_data_layout,
                    ema_params=ema_params,
                )
                save_checkpoint(save_dir / "checkpoint_best.pkl", best_ckpt)

            # Calibration-based checkpoint (FM/dual): val-loss lands at the overfit
            # onset, so ALSO snapshot the best-CALIBRATED step (read off the mini
            # SBC/TARP probe columns just written into `row`). Only advances on steps
            # where that probe actually ran (its columns are present in `row`).
            if calib_tracker is not None and calib_tracker.update(step, row):
                calib_ckpt = _make_checkpoint(
                    params, cfg, metadata, diff_md, z_score, ref_log_psd,
                    step, best_tracker.min_train_loss, mip,
                    matrix_whitening=matrix_whitening,
                    data_layout=shard_data_layout,
                    ema_params=ema_params,
                )
                save_checkpoint(save_dir / "checkpoint_calib.pkl", calib_ckpt)
                print(
                    f"[{step}] new best-calibrated ({cfg.calib_metric}="
                    f"{calib_tracker.best_value:.4f}) -> checkpoint_calib.pkl",
                    flush=True,
                )

            # --- the "hold_anneal" stop ------------------------------------
            # Owns the decision on this schedule; BestTracker's stop criteria
            # below are then not consulted, so the two can never race.
            # `val_rate_per_10k` and `val_excess_over_best` are LOGGED and decide
            # nothing: they are the trace any future stopping rule would have to
            # be calibrated on.
            if val_guard is not None:
                val_guard.update(step, _val_guard_input(val_loss, row, _guard_col))
                if val_guard.should_stop(step):
                    msg = (f"stopping at step {step} ({hac.phase(step)} phase, "
                           f"lr {hac.lr(step):.3e}): {val_guard.reason}")
                    print(f"[{step}] {msg}", flush=True)
                    _banner("train", boot_t0, msg)
                    stopped_early = True
                row["stop_best_step"] = int(val_guard.best_step)
                row["val_guard_bad_count"] = int(val_guard.bad_count)
                _r = val_guard.rate_per_10k()
                if _r is not None:
                    row["val_rate_per_10k"] = float(_r)
                if np.isfinite(val_guard.best) and np.isfinite(val_guard.val_ema):
                    row["val_excess_over_best"] = float(
                        val_guard.val_ema - val_guard.best)

            if val_guard is None and best_tracker.should_stop():
                if post_stop is not None and wsd is not None and not wsd.triggered:
                    # The posterior metric owns the trigger on this run, so the
                    # val-loss plateau is a LOGGED OBSERVATION, not a control
                    # input. Letting both fire would just race two detectors and
                    # hand the horizon to whichever one's noise arrived first
                    # (and the val-loss one has the least power).
                    print(f"[{step}] val plateau at step {step} (IGNORED: the "
                          f"posterior metric owns the cooldown trigger). "
                          f"{best_tracker.last_stop_reason}", flush=True)
                    best_tracker.plateau_wait = 0
                    best_tracker.plateau_best = float("inf")
                elif wsd is not None and not wsd.triggered:
                    # NOT a stop: the plateau is what BEGINS the cooldown. The run
                    # continues for `cooldown_steps` at a (1-sqrt)-decaying LR and
                    # only then finishes. Stopping here instead would ship a model
                    # that never got its anneal, which is the whole point of the
                    # schedule.
                    wsd.trigger(step)
                    msg = (f"val plateau at step {step} -> COOLDOWN begins: "
                           f"(1-sqrt) {wsd.peak:.3e} -> {wsd.floor:.3e} over "
                           f"{wsd.cooldown_steps} steps, ending at "
                           f"{wsd.cooldown_start + wsd.cooldown_steps}. "
                           f"Trigger reason: {best_tracker.last_stop_reason}")
                    print(f"[{step}] {msg}", flush=True)
                    _banner("train", boot_t0, msg)
                    # Re-arm the detector so it cannot fire again mid-cooldown
                    # (val keeps falling there, but a fresh plateau must not
                    # re-trigger or shorten anything).
                    best_tracker.plateau_wait = 0
                    best_tracker.plateau_best = float("inf")
                else:
                    print(
                        f"[{step}] early stopping: {best_tracker.last_stop_reason}",
                        flush=True,
                    )
                    _banner("train", boot_t0,
                            f"early stopping at step {step}: {best_tracker.last_stop_reason}")
                    stopped_early = True

        # End of the cooldown = the end of the run, whatever the detector says.
        if wsd is not None and wsd.finished(step):
            msg = (f"cooldown complete at step {step} "
                   f"(began {wsd.cooldown_start}, {wsd.cooldown_steps} steps); "
                   f"final lr {wsd.lr(step):.3e}")
            print(f"[{step}] {msg}", flush=True)
            _banner("train", boot_t0, msg)
            stopped_early = True

        if stopped_early:
            break

        # Active replot (synchronous, no sidecar).
        if (
            log_cfg is not None and log_cfg.replot_every > 0
            and step > 0 and step % log_cfg.replot_every == 0
        ):
            try:
                from .probes import replot_training_history
                replot_training_history(
                    history_path, save_dir / "figs" / "training_history.png",
                )
            except Exception as exc:
                _banner("train", boot_t0, f"replot failed: {exc!r}")

        if step > 0 and step % cfg.checkpoint_every == 0:
            ckpt = _make_checkpoint(
                params, cfg, metadata, diff_md, z_score, ref_log_psd,
                step, best_tracker.min_train_loss, mip,
                matrix_whitening=matrix_whitening,
                data_layout=shard_data_layout,
                ema_params=ema_params,
            )
            save_checkpoint(save_dir / f"checkpoint_step{step:06d}.pkl", ckpt)
            save_checkpoint(save_dir / "checkpoint_latest.pkl", ckpt)
            # Save optimizer state sidecar so resume can restore it.
            if cfg.resume_optimizer:
                import pickle
                with open(save_dir / "checkpoint_latest.optstate.pkl", "wb") as f:
                    pickle.dump(opt_state, f)
            _save_tracker_state(save_dir, step, best_tracker, calib_tracker, wsd, post_stop, val_guard)
            prune_checkpoints(save_dir, keep=cfg.keep_checkpoints)

        step += 1

    # Did the schedule actually complete? A "wsd" or "hold_anneal" run whose
    # anneal was cut short ships a model at a fraction of its intended final LR,
    # and that is invisible from the loss curve alone. The "wsd" backstop above
    # makes this unreachable for a fresh run that reaches the cap; it can still
    # happen when a job is killed mid-cooldown or stopped early, so it is
    # recorded rather than assumed.
    cooldown_complete: bool | None = None
    if hac is not None:
        cooldown_complete = bool(hac.annealed(step))
        if not cooldown_complete:
            _banner("train", boot_t0,
                    f"WARNING: the run ended at step {step}, BEFORE the anneal "
                    f"completed at {hac.anneal_end} (lr {hac.lr(step):.3e} vs "
                    f"floor {hac.floor:.3e}). The shipped model did not get its "
                    "anneal, which is worth ~92x the constant phase; do not "
                    "compare it against a run that did.")
    if wsd is not None:
        cooldown_complete = bool(wsd.finished(step))
        if not cooldown_complete:
            frac = (0.0 if not wsd.triggered
                    else min(1.0, (step - wsd.cooldown_start) / max(wsd.cooldown_steps, 1)))
            _banner("train", boot_t0,
                    f"WARNING: the run ended at step {step} with an INCOMPLETE "
                    f"cooldown ({frac:.0%} of {wsd.cooldown_steps} steps, final lr "
                    f"{wsd.lr(step):.3e} vs floor {wsd.floor:.3e}). The shipped "
                    "model did not get its anneal; do not compare it against a "
                    "run that did.")

    # Online handshake: publish the trainer-done sentinel the moment
    # the loop exits (BEFORE final checkpointing and the potentially hours-long
    # end-of-training diagnostics in the CLI), so the concurrent producer stops
    # instead of idling at a full buffer. Atomic write (tmp + os.replace)
    # matches the producer's sentinel convention.
    if getattr(cfg, "online_mode", False):
        import os as _os

        from ..data.shards import TRAINING_DONE_SENTINEL
        done_path = Path(cfg.data_root) / TRAINING_DONE_SENTINEL
        try:
            tmp_path = done_path.with_suffix(done_path.suffix + ".tmp")
            tmp_path.write_text(json.dumps({
                "ts": time.time(), "step": int(step),
                "stopped_early": bool(stopped_early),
                "cooldown_complete": cooldown_complete,
                "final_lr": (float(hac.lr(step)) if hac is not None
                             else (None if wsd is None else float(wsd.lr(step)))),
            }))
            _os.replace(tmp_path, done_path)
            _banner("train", boot_t0,
                    f"training loop done at step {step}; published {done_path.name} "
                    "(producer will stop)")
        except OSError as exc:
            _banner("train", boot_t0, f"could not publish {done_path.name}: {exc!r}")

    ckpt = _make_checkpoint(
        params, cfg, metadata, diff_md, z_score, ref_log_psd,
        step, best_tracker.min_train_loss, mip,
        matrix_whitening=matrix_whitening,
        data_layout=shard_data_layout,
        ema_params=ema_params,
    )
    save_checkpoint(save_dir / "checkpoint_final.pkl", ckpt)
    save_checkpoint(save_dir / "checkpoint_latest.pkl", ckpt)
    if cfg.resume_optimizer:
        import pickle
        with open(save_dir / "checkpoint_latest.optstate.pkl", "wb") as f:
            pickle.dump(opt_state, f)
    _save_tracker_state(save_dir, step, best_tracker, calib_tracker, wsd, post_stop, val_guard)
    history_f.close()
    return ckpt


def _make_checkpoint(
    params, cfg: TrainConfig, md: SimulationMetadata, diff_md, z_score,
    ref_log_psd, step: int, best_loss: float | None, mip: dict,
    *,
    matrix_whitening: Any = None,
    data_layout: str = "periodogram_1ch",
    ema_params: Any = None,
) -> ModelCheckpoint:
    band_ranges = tuple(tuple(br) for br in mip["band_ranges"])
    # n_tokens = theta_dim params + (one transformer token per band).
    # The per-band score head emits `band_size` scalars but the embedder
    # produces ONE token per band (for both the X-channel and XYZ
    # embedders), so `n_cg` is not the token count.
    token_md = TokenMetadata(
        embedder_cls_name=cfg.embedder_cls_name,
        n_tokens=int(md.schema.theta_dim + len(band_ranges)),
        token_dim=int(cfg.token_dim),
        band_ranges=band_ranges,
        embedder_extra_kwargs=dict(cfg.embedder_kwargs),
        # Record which output head(s) the network exposes so inference rebuilds
        # the same architecture (None on DSM checkpoints -> single_score).
        head_spec=mip.get("head_spec"),
    )
    bl = float(best_loss) if (best_loss is not None and best_loss != float("inf")) else None
    return ModelCheckpoint(
        params=params,
        token_metadata=token_md,
        simulation_metadata=md,
        diffusion_metadata=diff_md,
        z_score=z_score,
        ref_log_psd=np.asarray(ref_log_psd) if ref_log_psd is not None else None,
        matrix_whitening=matrix_whitening,
        data_layout=data_layout,
        training_config=as_dict(cfg),
        step=int(step),
        best_loss=bl,
        ema_params=ema_params,
    )
