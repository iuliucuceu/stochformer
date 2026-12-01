"""In-training probes.

Glue around already-implemented utilities that runs *during* training to
produce the calibration trajectory + score-network health columns + per-K-step
artifacts. Every probe is opt-in via `TrainConfig.probes`.

Constraint baked in by the architecture: the simformer env cannot call
`task.simulate(...)` (it imports backgrounds), so the mini-SBC and mini-TARP
probes consume **cached** (θ_true, x_raw) pairs from
`<data_root>/shards/test/test_000.npz` (the raw test shard) rather than
calling `inference.sbi_checks.compute_rank_statistics` (which calls
`task.simulate`). The SBC ranks are the same; the rank statistics come from
`inference.rank_stats` (randomised ranks, KS and rank-variance tests).

Sampler config: every posterior-sampling probe inherits the checkpoint's
stored `SamplerConfig` (`sde`, default `num_steps=200`).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np


# ---------------------------------------------------------------------------
# Probes config
# ---------------------------------------------------------------------------

@dataclass
class ScheduledProbe:
    """Common shape for every-K-steps probe; `every=0` disables the probe."""
    every: int = 0


@dataclass
class _PostWidth(ScheduledProbe):
    n_samples: int = 100
    obs_idx: int = 0


@dataclass
class _MiniSbcTarp(ScheduledProbe):
    n_trials: int = 64
    n_post: int = 64
    # WALL-CLOCK BUDGET. `0` = unbounded.
    #
    # An in-training probe must never be able to eat the job: inside the
    # trainer process (sharing the GPU with training, with the sampler
    # materialising a full trajectory per batch on large layouts) the same work
    # can run several times slower than standalone, and a burst that overruns
    # the job's time limit writes no row at all.
    #
    # On timeout the probe returns the statistics computed from the trials it DID
    # finish plus `sbc_n_trials_done` / `sbc_seconds`, because fewer trials is a
    # weaker KS test but still a VALID one, and infinitely better than the row
    # never being written. It also turns the in-trainer cost into a logged number
    # the next run can be tuned from.
    max_seconds: float = 0.0
    # GAP AUGMENTATION IN THE PROBE. DEFAULT FALSE, which keeps the probe series
    # comparable with all-present probing.
    #
    # Why it matters: the probe reads the test shard, which the writer produced
    # with every chunk present, while `training.gaps` drops a contiguous run of
    # 1-3 chunks on `p_gap` of the TRAINING samples. So with gaps on and this
    # off, the calibration trajectory measures only the all-present slice of the
    # training distribution (70% of it at `p_gap: 0.3`) and is silent about the
    # regime gaps were turned on for. The end-of-training
    # `diagnostics.segment_count_panel` covers that regime properly, but only
    # once, at the end.
    #
    # When True the probe draws a fresh presence pattern per trial from the
    # run's own `training.gaps` config, keyed on the probe seed so a firing is
    # reproducible, and zeroes the absent chunks exactly as the trainer does
    # (`data.gaps.apply_presence`, i.e. AFTER the writer's z-score). theta is
    # untouched, so the SBC/TARP ranks stay ranks of the true joint under the
    # gapped forward model. `presence_frac` is logged beside them.
    apply_gaps: bool = False


@dataclass
class _CornerSnap(ScheduledProbe):
    n_samples: int = 500
    obs_idxs: tuple[int, ...] = (0, 1, 2)
    max_seconds: float = 0.0
    # Which parameters to draw. `science` (default) draws only the science
    # parameters the schema has (`log_Agal`, `log_fr1`, `log_frk`,
    # `log10_omega_cosmo`, `n_t_cosmo`; at least two) whenever that removes
    # panels: a corner of a large schema (27 x 27 = 729 panels, each
    # off-diagonal one with two KDEs under a reference overlay) is unreadable
    # AND slower than the sampling itself. `all` draws every parameter.
    params: str = "science"


@dataclass
class _ScoreResidualByT(ScheduledProbe):
    n_buckets: int = 10


@dataclass
class _ScoreMag(ScheduledProbe):
    pass


@dataclass
class ProbesConfig:
    """In-training probe schedule. Each entry's `every=0` disables it.

    The posterior-width monitor (`during_training.posterior_width_check`) stays
    under the `posterior_check_*` fields on `TrainConfig`; it also returns the
    posterior-mean residuals. The probes here:

      score_residual_by_t_bucket       : residual² per noise bucket (DSM:
                                         ε-residual per σ-bucket; FM/dual:
                                         velocity, and for the dual head
                                         denoiser + self-consistency, per
                                         t-bucket). The legacy
                                         `loss_by_t_bucket` key maps here.
      mini_sbc / mini_tarp             : calibration trajectory
      corner_snapshot                  : periodic posterior corner
      score_magnitude                  : fixed-point output-head L2 norm
      t_distribution_histogram         : printed once at boot
      cond_mask_realised_distribution  : printed once at boot
      sigma_min_margin_warning         : boot-time σ_min check
      val_loss_ci                      : std/p05/p95 from `validation_step`
    """

    score_residual_by_t_bucket: _ScoreResidualByT = field(default_factory=_ScoreResidualByT)
    score_magnitude: _ScoreMag = field(default_factory=_ScoreMag)
    mini_sbc: _MiniSbcTarp = field(default_factory=_MiniSbcTarp)
    mini_tarp: _MiniSbcTarp = field(default_factory=_MiniSbcTarp)
    corner_snapshot: _CornerSnap = field(default_factory=_CornerSnap)

    # always-on if true; printed once at boot
    cond_mask_realised_distribution: bool = False
    t_distribution_histogram: bool = False
    sigma_min_margin_warning: bool = False

    # one-cell knob; std/p05/p95 columns get appended to JSONL when True
    val_loss_ci: bool = False


def parse_probes_config(block: dict | None) -> ProbesConfig:
    """Parse YAML `training.probes:` block into a `ProbesConfig`.

    Each sub-block accepts either a dict of fields or a single bool/int:
    an int maps to {every: <int>}, and True to {every: 1} (rare; mainly for
    tests).
    """
    if not block:
        return ProbesConfig()

    def _sched(name: str, factory):
        v = block.get(name)
        if isinstance(v, dict):
            kwargs = {k: v[k] for k in factory.__dataclass_fields__ if k in v}
            return factory(**kwargs)
        if v is True:
            return factory(every=1)
        if isinstance(v, int):
            return factory(every=v)
        return factory()

    # Legacy `loss_by_t_bucket` block: map onto the score-residual probe with
    # a deprecation note. Semantics differ (see
    # `score_residual_by_t_bucket_probe`), so legacy YAMLs that still set this
    # key get the score-residual probe, not the old weighted-DSM histogram.
    if "loss_by_t_bucket" in block and "score_residual_by_t_bucket" not in block:
        print(
            "[probes] note: legacy `loss_by_t_bucket` config key remapped to "
            "`score_residual_by_t_bucket`. The new probe reports ε-residual² "
            "on a unit scale (zero-net=1, optimum≈0) instead of weighted DSM "
            "loss; old vs new bucket values are NOT comparable.",
            flush=True,
        )
        block = dict(block)
        block["score_residual_by_t_bucket"] = block.pop("loss_by_t_bucket")

    return ProbesConfig(
        score_residual_by_t_bucket=_sched(
            "score_residual_by_t_bucket", _ScoreResidualByT,
        ),
        score_magnitude=_sched("score_magnitude", _ScoreMag),
        mini_sbc=_sched("mini_sbc", _MiniSbcTarp),
        mini_tarp=_sched("mini_tarp", _MiniSbcTarp),
        corner_snapshot=_sched("corner_snapshot", _CornerSnap),
        cond_mask_realised_distribution=bool(block.get("cond_mask_realised_distribution", False)),
        t_distribution_histogram=bool(block.get("t_distribution_histogram", False)),
        sigma_min_margin_warning=bool(block.get("sigma_min_margin_warning", False)),
        val_loss_ci=bool(block.get("val_loss_ci", False)),
    )


# ---------------------------------------------------------------------------
# Test shard loader
# ---------------------------------------------------------------------------

def load_test_shard(
    data_root: Path, schema: Any = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return `(theta_true, x)` from `<data_root>/shards/test/test_000.npz`.

    Returns `None` when the test shard is missing. mini-SBC / mini-TARP
    callers should silently skip when this returns None.

    **`theta` must be RAW** (prior units), which is the convention every test-shard
    writer follows (`_write_test_shards_and_obs_bundle{,_xyz}` and the segmented
    writer). `x` is in whatever form that layout's obs convention uses
    (un-z-scored channels on the stationary layouts, the packed z-scored block
    on the segmented layouts); `sample_posterior` normalises that difference
    away.

    When `schema` is supplied, RAISE if `theta` is outside the prior support.
    That is a cheap, non-heuristic detector for a silent failure: a shard
    written with `zs(normalize(theta))` reads as a plausible float array, and
    mini-SBC would rank raw posterior draws against normalised truths and
    report KS p = 0 for every parameter. A bounds check turns that into a crash
    on the first tick.
    """
    path = Path(data_root) / "shards" / "test" / "test_000.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as npz:
        theta = np.asarray(npz["theta"], dtype=np.float32)
        x = np.asarray(npz["x"], dtype=np.float32)
    if schema is not None:
        from ..core.priors import prior_bounds_array

        bounds = prior_bounds_array(schema)
        lo, hi = bounds[:, 0], bounds[:, 1]
        span = np.maximum(hi - lo, 1e-12)
        # 1e-3 of the span of slack: raw prior draws are inside by construction,
        # and a normalised/z-scored shard is outside by many spans.
        bad = (theta < lo - 1e-3 * span) | (theta > hi + 1e-3 * span)
        if bad.any():
            j = int(np.argmax(bad.any(axis=0)))
            raise ValueError(
                f"{path} stores theta OUTSIDE the prior support (first offender: "
                f"{list(schema.names)[j]} in [{theta[:, j].min():.4g}, "
                f"{theta[:, j].max():.4g}] vs prior [{lo[j]:.4g}, {hi[j]:.4g}]). "
                "The test shard must hold RAW theta; this file was written with "
                "the pre-2026-08-10 segmented convention (normalised + z-scored) "
                "and must be regenerated (delete it and let the producer's "
                "Phase A rewrite it -- the draw is seeded, so it is idempotent)."
            )
    return theta, x


# ---------------------------------------------------------------------------
# mini-SBC / mini-TARP on the cached test shard
# ---------------------------------------------------------------------------

def mini_sbc_tarp_probe(
    ckpt: Any,
    test_shard: tuple[np.ndarray, np.ndarray],
    *,
    n_trials: int,
    n_post: int,
    seed: int = 0,
    max_seconds: float = 0.0,
    gaps: Any = None,
    n_seg: int = 0,
    seg_per_block: int = 1,
) -> dict[str, float]:
    """Run mini-SBC + mini-TARP against cached (θ_true, x_raw) pairs.

    The per-parameter SBC ranks and random-reference TARP ranks of
    `inference.sbi_checks.compute_rank_statistics` and
    `expected_coverage_random_ref`, *except* that the (θ, x) pairs come from
    the cached test shard rather than `task.simulate(...)` (the simformer env
    can't call backgrounds), the TARP references are uniform on the prior box,
    and the rank statistics come from `inference.rank_stats`.

    Returns a flat dict of JSONL columns:
        sbc_ks_<param>                 KS-uniformity p-value per parameter
        sbc_var_<param>, sbc_var_z_<param>, sbc_outer_<param>
                                       rank-variance p-value and z, outer-tail
                                       p-value
        tarp_excess_50                 TARP coverage(0.5) − 0.5
        tarp_excess_90                 TARP coverage(0.9) − 0.9
        tarp_ks_p, tarp_var_p, tarp_var_z
                                       the same tests on the TARP ranks
        sbc_n_trials_done, sbc_seconds, sbc_presence_frac
                                       provenance of the burst

    The sampler is inherited from `ckpt.training_config["sampler"]` (sde
    by default).

    `gaps` (a `data.gaps.GapAugmentConfig`) makes the probe measure the SAME
    data distribution the trainer sees: the test shard is all-present, so
    without it a gap-trained run's calibration trajectory describes only the
    all-present slice. A fresh presence pattern is drawn per trial from a
    probe-local RNG keyed on `seed`, so the firing is reproducible, and the
    absent chunks are zeroed with `apply_presence` exactly as in the train loop.
    `n_seg` / `seg_per_block` come from the run's `SegmentConfig`. Leave `gaps`
    None (the default) to probe all-present.
    """
    import jax
    from scipy.stats import kstest

    from ..inference.sampling import sample_posterior
    from ..training.config import sampler_config_from_dict

    # Validate the gap request BEFORE anything expensive or stateful: a probe
    # that discovers a config error after 40 minutes of sampling has wasted the
    # burst, and this one is reachable only from a mis-wired call site.
    if gaps is not None and getattr(gaps, "enabled", False) and int(n_seg) <= 0:
        raise ValueError(
            "mini_sbc_tarp_probe: gaps were requested but n_seg is unset; "
            "the probe cannot build a presence mask without the segment axis."
        )

    schema = ckpt.simulation_metadata.schema
    theta_dim = schema.theta_dim
    sampler_cfg = sampler_config_from_dict(
        (ckpt.training_config or {}).get("sampler")
    )

    theta_all, x_all = test_shard
    n_avail = int(theta_all.shape[0])
    n = min(int(n_trials), n_avail)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_avail)[:n]
    theta_true = theta_all[perm]
    x_true = x_all[perm]

    # Gap augmentation, on its OWN generator so the trial permutation, the TARP
    # reference draws and the sampler keys are all bit-identical to a gap-free
    # firing at the same seed. That keeps `apply_gaps` a change of measured
    # population and not a reshuffle of which trials were measured.
    presence_frac = 1.0
    if gaps is not None and getattr(gaps, "enabled", False):
        from ..data.gaps import apply_presence, sample_gap_presence

        presence = sample_gap_presence(
            n, int(n_seg), int(seg_per_block), gaps,
            rng=np.random.default_rng(seed + 8675309),
        )
        x_true, _ = apply_presence(x_true, presence)
        presence_frac = float(presence.mean())

    # SBC ranks (per-param) + Lemos random-ref TARP rank, both pulled out of
    # the same `n` posterior draws to save sampling.
    theta_true_n = np.asarray(schema.normalize(theta_true.astype(np.float32)))
    theta_refs = np.asarray(
        schema.normalize(
            np.asarray([
                schema.denormalize(rng.uniform(-1, 1, size=(1, theta_dim)).astype(np.float32))[0]
                for _ in range(n)
            ])
        )
    )

    ranks_sbc = np.empty((n, theta_dim), dtype=np.int64)
    ranks_tarp = np.empty(n, dtype=np.float64)
    t_start = time.time()
    n_done = 0
    for t in range(n):
        if max_seconds > 0 and t > 0 and (time.time() - t_start) > max_seconds:
            print(
                f"[probes] mini-SBC/TARP budget of {max_seconds:.0f}s reached after "
                f"{t}/{n} trials ({(time.time() - t_start) / t:.1f}s per trial); "
                "reporting the completed trials",
                flush=True,
            )
            break
        key = jax.random.PRNGKey(seed + 47 + t)
        ps = sample_posterior(
            ckpt, x_obs=x_true[t], n_samples=int(n_post),
            sampling_method=sampler_cfg.method,
            num_steps=int(sampler_cfg.num_steps),
            sampling_batch_size=int(sampler_cfg.batch_size),
            resampling_steps=int(sampler_cfg.resampling_steps),
            rng=key,
            **dict(sampler_cfg.extras),
        )
        for j in range(theta_dim):
            ranks_sbc[t, j] = int((ps.theta[:, j] < theta_true[t, j]).sum())
        theta_post_n = np.asarray(schema.normalize(ps.theta.astype(np.float32)))
        ref_n = theta_refs[t]
        d_post = np.linalg.norm(theta_post_n - ref_n[None, :], axis=-1)
        d_true = float(np.linalg.norm(theta_true_n[t] - ref_n))
        # RANDOMISED: `mean(d_post < d_true)` is a lattice of n_post+1 values, and
        # KS-testing that against a continuous uniform rejects as soon as the KS
        # critical value drops below the lattice step. See `inference.rank_stats`
        # and the note in `cli/diagnostics._tarp_cached`.
        ranks_tarp[t] = float(
            (int((d_post < d_true).sum()) + rng.random()) / (int(n_post) + 1.0)
        )
        n_done = t + 1

    if n_done < 2:
        raise RuntimeError(
            f"mini-SBC/TARP completed only {n_done} trial(s) inside its "
            f"{max_seconds:.0f}s budget; raise `max_seconds` or lower `n_post` / "
            "`sampler.batch_size`. Refusing to report a statistic on <2 trials."
        )
    # Statistics on the COMPLETED trials only.
    ranks_sbc = ranks_sbc[:n_done]
    ranks_tarp = ranks_tarp[:n_done]

    # Rank statistics come from `inference.rank_stats`, the single implementation
    # shared with `cli/diagnostics`. Two things matter here:
    #   * the rank -> uniform map. `ranks / n_post` is uniform on a LATTICE of
    #     n_post+1 points, not on [0,1], so a KS test against the continuous
    #     uniform carries a floor of ~1/(2(n_post+1)), which matters at small
    #     n_post with many trials. `rank_to_uniform` randomises the tie and is
    #     exactly uniform at any n_post.
    #   * the statistic. A one-sided rank-VARIANCE test has far more power than
    #     KS against a modest over-dispersion, and it reports the DIRECTION
    #     (var_z < 0 = over-dispersed). Both are logged; `sbc_ks_<p>` keeps its
    #     name and meaning (`calib_metric: sbc` reads it).
    from ..inference.rank_stats import rank_statistics, rank_to_uniform

    out: dict[str, float] = {}
    u_all = rank_to_uniform(ranks_sbc, n_post, rng=np.random.default_rng(seed + 1))
    for j, name in enumerate(schema.names):
        st = rank_statistics(u_all[:, j])
        out[f"sbc_ks_{name}"] = st["ks"]
        out[f"sbc_var_{name}"] = st["var"]
        out[f"sbc_var_z_{name}"] = st["var_z"]
        out[f"sbc_outer_{name}"] = st["outer"]
    out["tarp_excess_50"] = float(np.mean(ranks_tarp <= 0.5) - 0.5)
    out["tarp_excess_90"] = float(np.mean(ranks_tarp <= 0.9) - 0.9)
    # TARP's credibility values are themselves uniform under H0, so they get the
    # same treatment: the two excesses alone can hide a failure that the
    # p-value shows, since the null already produces excesses of that size.
    try:
        st_t = rank_statistics(np.asarray(ranks_tarp, dtype=float))
        out["tarp_ks_p"] = st_t["ks"]
        out["tarp_var_p"] = st_t["var"]
        out["tarp_var_z"] = st_t["var_z"]
    except ValueError:
        pass
    # Provenance: how many trials actually backed the statistic, and what the
    # in-trainer cost per trial was. Both are needed to read the KS p-values (the
    # test weakens as n falls) and to tune the budget from measurement.
    out["sbc_n_trials_done"] = float(n_done)
    out["sbc_seconds"] = float(time.time() - t_start)
    # 1.0 when the probe ran all-present. Anything below says the trajectory
    # describes the GAPPED distribution, which is not comparable to a run (or a
    # segment of this run) that probed at 1.0.
    out["sbc_presence_frac"] = float(presence_frac)
    return out


# ---------------------------------------------------------------------------
# Output-head magnitude probe (fixed-point L2 norm)
# ---------------------------------------------------------------------------

def score_magnitude_probe(
    apply_fn: Callable, params: Any, fixed_t: float, fixed_joint: np.ndarray,
    node_id: np.ndarray, condition_mask: np.ndarray, head: int = 0,
) -> float:
    """L2 norm of a model output head at a fixed (t, joint, mask) point.

    Useful tracker for network health: explosion (gradient instability) or
    collapse to ~0 (model degenerated to predicting the mean) both show up as
    visible deflections in the curve before the loss does.

    `head` selects the tuple element for dual-head networks (which return
    (velocity, score/denoiser)): 0 = velocity (the FM/dual default, reported as
    `velocity_l2`), 1 = the score/denoiser head (`denoiser_l2`, or
    `score_head_l2` under the raw parameterisation). Single-array
    (DSM / FM-velocity) output ignores `head` (`score_l2` / `velocity_l2`).
    """
    import jax.numpy as jnp

    j = jnp.asarray(fixed_joint)
    t = jnp.full((j.shape[0],), float(fixed_t))
    out = apply_fn(params, t, j, jnp.asarray(node_id), jnp.asarray(condition_mask))
    if isinstance(out, tuple):
        out = out[head]
    return float(jnp.linalg.norm(out))


# ---------------------------------------------------------------------------
# Residual-by-t-bucket probes
# ---------------------------------------------------------------------------

def _score_residual_bucket_midpoints(
    sigma_min: float, sigma_max: float, n_buckets: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Log-uniform-in-σ bucket midpoints, plus the corresponding t midpoints.

    Buckets are equispaced in log σ from σ_min to σ_max regardless of the
    training-time `t_sampling_kind`, so bucket axis is the same "decades of σ"
    grid across runs. The companion t array is the VESDE inversion
    t = log(σ/σ_min) / log(σ_max/σ_min).
    """
    log_edges = np.linspace(np.log(sigma_min), np.log(sigma_max), n_buckets + 1)
    log_mids = 0.5 * (log_edges[:-1] + log_edges[1:])
    sigma_mids = np.exp(log_mids)
    denom = float(np.log(sigma_max) - np.log(sigma_min))
    t_mids = (log_mids - np.log(sigma_min)) / denom
    return sigma_mids, t_mids


def score_residual_by_t_bucket_probe(
    eval_residual_at_t: Callable[[float], float],
    *,
    sigma_min: float, sigma_max: float, n_buckets: int,
) -> dict[str, float]:
    """Mean ε-residual squared per t-bucket, on a unit scale.

    `eval_residual_at_t(t) -> scalar` is provided by the caller and must
    return `mean over unmasked tokens & batch of (σ(t)·s_θ + ε)²`. The
    pre-multiplied σ(t) recovers the EFFECTIVE ε-prediction residual from
    the rescaled-score output of `apply_fn`, removing the t-dependent
    irreducible-floor differential that a weighted-DSM loss histogram carries.

    Interpretation per bucket:
      - 1.0  : zero-network baseline (no learning).
      - < 1  : the network has captured some structure at this σ.
      - 0    : near-optimal ε prediction (only possible at moderate-to-high σ;
               at very low σ the irreducible Var(ε|x_t) is ≤ 1).
    """
    sigma_mids, t_mids = _score_residual_bucket_midpoints(
        sigma_min, sigma_max, n_buckets,
    )
    out: dict[str, float] = {}
    for i, t in enumerate(t_mids):
        out[f"score_residual_t_bucket_{i}"] = float(eval_residual_at_t(float(t)))
    # Pin the σ RANGE edges (not the first/last bucket midpoint) so the plotter
    # reconstructs the per-bucket σ labels at their true value.
    out["score_residual_t_bucket_sigma_min"] = float(sigma_min)
    out["score_residual_t_bucket_sigma_max"] = float(sigma_max)
    return out


def _uniform_t_bucket_probe(
    eval_at_t: Callable[[float], float], prefix: str,
    *, T_min: float, T_max: float, n_buckets: int,
) -> dict[str, float]:
    """Evaluate `eval_at_t` at UNIFORM-t bucket midpoints over [T_min, T_max]
    (FM forward time: t=0 noise -> t=1 data) and emit `{prefix}_t_bucket_{i}` +
    the `_t_min` / `_t_max` grid endpoints. Shared by the FM/dual by-t probes."""
    edges = np.linspace(float(T_min), float(T_max), n_buckets + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    out: dict[str, float] = {}
    for i, t in enumerate(mids):
        out[f"{prefix}_t_bucket_{i}"] = float(eval_at_t(float(t)))
    # Store the true RANGE edges (not the first/last midpoint) so the plotter,
    # which reconstructs bucket midpoints from these endpoints, labels buckets
    # at their true t.
    out[f"{prefix}_t_bucket_t_min"] = float(T_min)
    out[f"{prefix}_t_bucket_t_max"] = float(T_max)
    return out


def velocity_residual_by_t_bucket_probe(
    eval_velocity_residual_at_t: Callable[[float], float],
    *,
    T_min: float, T_max: float, n_buckets: int,
) -> dict[str, float]:
    """Mean velocity residual (v_θ - u_t)² per UNIFORM-t bucket (FM/dual arms).

    The FM-aligned analogue of `score_residual_by_t_bucket_probe`:
    FM/dual use the bounded velocity target and uniform-t sampling, so buckets
    are equispaced in t over [T_min, T_max] (FM forward time: t=0 noise -> t=1
    data) rather than log-σ. `eval_velocity_residual_at_t(t)` returns the mean
    over unmasked tokens & batch of (v_θ - u_t)². Lower is better; unlike the
    score residual there is no fixed 1.0 baseline (the target is not unit-variance).
    """
    return _uniform_t_bucket_probe(
        eval_velocity_residual_at_t, "velocity_residual",
        T_min=T_min, T_max=T_max, n_buckets=n_buckets,
    )


def denoiser_residual_by_t_bucket_probe(
    eval_denoiser_residual_at_t: Callable[[float], float],
    *,
    T_min: float, T_max: float, n_buckets: int,
) -> dict[str, float]:
    """Mean denoiser residual (η_θ - ε)² per UNIFORM-t bucket (dual head).

    The denoiser analogue of the velocity-residual probe. `η_θ` is the dual
    denoiser-head prediction (or `-s·γ` recovered from a raw-score head);
    `eval_denoiser_residual_at_t(t)` returns the mean over unmasked tokens & batch
    of (η_θ - ε)². Read together with the velocity-residual on one figure, the two
    heads' per-t signal is visible: the denoiser is informative at high noise
    (the small-t buckets, near the source) and near-useless at low noise, the
    velocity the opposite. Zero-network baseline is E[ε²]=1; optimum approaches the
    irreducible Var(ε|x_t) ≤ 1.
    """
    return _uniform_t_bucket_probe(
        eval_denoiser_residual_at_t, "denoiser_residual",
        T_min=T_min, T_max=T_max, n_buckets=n_buckets,
    )


def score_self_consistency_by_t_bucket_probe(
    eval_self_consistency_at_t: Callable[[float], float],
    *,
    T_min: float, T_max: float, n_buckets: int,
) -> dict[str, float]:
    """Velocity<->denoiser score self-consistency per UNIFORM-t bucket (dual head).

    On a one-sided path the score is OVERDETERMINED: η can be read off the
    denoiser head directly OR inverted from the velocity head via the marginal
    relation b = (ṁ/m) x_t + (γ̇ - ṁγ/m) η. At convergence the
    two routes must agree; `eval_self_consistency_at_t(t)` returns the RELATIVE
    discrepancy ||η_vel - η_den||² / (||η_den||² + ε) per bucket. A persistent
    gap (especially at low noise) flags an UNDERTRAINED denoiser head while the
    velocity route still yields a usable score (a verification, not just a probe).
    """
    return _uniform_t_bucket_probe(
        eval_self_consistency_at_t, "score_selfconsistency",
        T_min=T_min, T_max=T_max, n_buckets=n_buckets,
    )


# ---------------------------------------------------------------------------
# Corner-snapshot probe
# ---------------------------------------------------------------------------

def corner_snapshot_probe(
    ckpt: Any,
    obs_idxs: tuple[int, ...],
    save_dir: Path,
    step: int,
    *,
    data_root: Path,
    n_samples: int = 500,
    max_seconds: float = 0.0,
    params: str = "all",
    theta_out: dict | None = None,
) -> list[Path]:
    """For each fiducial obs i, draw posterior + plot corner with truth overlay.

    Reads `<data_root>/reference/obs{i}.npz` (the reference obs bundle);
    silently skips obs indices that lack a reference file. If a cached reference
    posterior is also present (sim-side eryn output at
    `<data_root>/reference/posterior_mcmc_obs<i>.npz`, training-side at
    `<save_dir>/reference/...`, or legacy `ns_obs<i>.npz`) it is overlaid
    on the corner so the user can monitor calibration during training.

    Per obs, writes two paired artifacts under `<save_dir>/figs/`:
      - `corner_step{step:06d}_obs{i}.png`: the corner figure
      - `posterior_step{step:06d}_obs{i}.npz`: the raw `PosteriorSamples`
        behind that figure, so the snapshot can be re-plotted / analysed
        later without re-sampling.
    Returns the list of corner-PNG paths written.

    `theta_out`, when given, is filled with `{obs_idx: theta}` for every
    observation drawn. That is what the posterior-vs-reference metric
    (`post_width_ratio`) reads, so it costs no extra sampling: it scores exactly
    the draws this probe already makes, from the same (EMA) weights that ship.
    """
    import jax

    from ..core.reference_obs import (
        load_reference_posterior_samples,
        obs_array_for_network,
    )
    from ..inference.sampling import sample_posterior
    from ..viz.corner import build_obs_overlay_bundle, plot_corner

    figs_dir = save_dir / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)
    schema = ckpt.simulation_metadata.schema
    # At theta = 27 a full corner is 729 panels, unreadable and slow (351
    # off-diagonal panels, each with TWO 2-D KDEs when a reference is overlaid,
    # cost far more than the sampling). `params="science"` draws the science
    # block only; "all" draws every parameter and suits a small schema.
    idx_sel = None
    if str(params) == "science":
        wanted = ("log_Agal", "log_fr1", "log_frk", "log10_omega_cosmo", "n_t_cosmo")
        names = list(schema.names)
        sel = [names.index(w) for w in wanted if w in names]
        # Only worth subsetting when it actually removes panels.
        if 2 <= len(sel) < len(names):
            idx_sel = sel
    t_start = time.time()
    # The coarse freq grid is fixed across the run: compute once for the
    # obs-overlay bundles below.
    coarse_freqs = ckpt.simulation_metadata.freq.coarse_freqs()
    written: list[Path] = []
    for i in obs_idxs:
        if max_seconds > 0 and written and (time.time() - t_start) > max_seconds:
            print(
                f"[probes] corner-snapshot budget of {max_seconds:.0f}s reached "
                f"after {len(written)}/{len(obs_idxs)} observations; skipping the "
                "rest of this burst",
                flush=True,
            )
            break
        ref = data_root / "reference" / f"obs{int(i)}.npz"
        if not ref.exists():
            continue
        with np.load(ref, allow_pickle=False) as npz:
            # Layout-aware: `x_raw` (complex) on the stationary layouts, the
            # packed `x` on the segmented layouts. Shared with cli/diagnostics
            # so the two cannot disagree (taking `x_raw` unconditionally breaks
            # every segmented corner snapshot).
            x_obs = obs_array_for_network(npz)
            theta_true = (
                np.asarray(npz["theta_true"], dtype=np.float32)
                if "theta_true" in npz.files else None
            )
            # Build the obs-overlay bundle while the npz is open. XYZ obs
            # files store the additional `x` (network-side band-ordered
            # 9-channel view) and `preset` keys; legacy single-channel obs
            # files don't, in which case we pass no overlay.
            obs_overlay = None
            if "x" in npz.files:
                obs_overlay = build_obs_overlay_bundle(
                    npz, coarse_freqs, obs_idx=int(i),
                )
        ps = sample_posterior(
            ckpt, x_obs=x_obs, n_samples=int(n_samples),
            rng=jax.random.PRNGKey(step + 100 * int(i)),
            theta_true=theta_true,
        )
        # Persist the raw posterior next to the corner PNG so the snapshot
        # is re-analysable without re-sampling (paired filename convention).
        ps.extras.update({"step": int(step), "obs_idx": int(i)})
        ps.save(figs_dir / f"posterior_step{step:06d}_obs{int(i)}.npz")
        if theta_out is not None:
            theta_out[int(i)] = np.asarray(ps.theta)
        ref_loaded = load_reference_posterior_samples(
            int(i), data_root=data_root, save_dir=save_dir,
        )
        if ref_loaded is None:
            ref_samples, ref_label = None, None
        else:
            ref_samples, ref_label = ref_loaded
        fig = plot_corner(
            ps.theta, schema, theta_true=theta_true,
            reference_samples=ref_samples,
            reference_label=ref_label or "ref",
            obs_overlay=obs_overlay,
            param_indices=idx_sel,
        )
        out_path = figs_dir / f"corner_step{step:06d}_obs{int(i)}.png"
        fig.savefig(out_path, bbox_inches="tight", dpi=110)
        # Free the figure aggressively: corner plots are heavy.
        try:
            import matplotlib.pyplot as plt
            plt.close(fig)
        except Exception:
            pass
        written.append(out_path)
    return written


# ---------------------------------------------------------------------------
# Boot-time probes
# ---------------------------------------------------------------------------

def t_distribution_histogram(
    sample_times_fn: Callable, T_min: float, T_max: float, n_draws: int = 50000,
) -> dict[str, float]:
    """Cumulative fractions of `_sample_times` draws at fixed cuts.

    `t_lt_<cut>` = fraction of draws with t <= cut, at the log-decade cuts
    1e-3, 1e-2, 0.1, 0.5 and 1, so the printed line is short. Useful sanity
    for the `t_sampling_kind` / `log_uniform_t` toggles.
    """
    import jax

    rng = jax.random.PRNGKey(0)
    t = np.asarray(sample_times_fn(rng, int(n_draws)))
    out: dict[str, float] = {}
    for cut in (1e-3, 1e-2, 0.1, 0.5, 1.0):
        out[f"t_lt_{cut:g}"] = float(np.mean(t <= cut))
    return out


def cond_mask_realised_distribution(
    cond_fn: Callable, theta_dim: int, n_cg: int, *, n_draws: int = 1000,
) -> dict[str, Any]:
    """Per-token-id fraction conditioned, averaged over `n_draws` mask realisations.

    Returns:
        {
            "theta_conditioned_frac": [<float per param>],
            "data_conditioned_frac_mean": <float>,
            "data_conditioned_frac_min": <float>,
            "data_conditioned_frac_max": <float>,
        }
    """
    import jax

    masks = np.asarray(cond_fn(jax.random.PRNGKey(0), int(n_draws)))
    # masks shape: (n_draws, theta_dim + n_data) bool/float
    masks = masks.astype(np.float64)
    theta_frac = masks[:, :theta_dim].mean(axis=0).tolist()
    data_frac = masks[:, theta_dim:].mean(axis=0)
    return {
        "theta_conditioned_frac": theta_frac,
        "data_conditioned_frac_mean": float(data_frac.mean()),
        "data_conditioned_frac_min": float(data_frac.min()),
        "data_conditioned_frac_max": float(data_frac.max()),
    }


# ---------------------------------------------------------------------------
# The val-loss confidence interval (`val_loss_ci`) is computed by the trainer
# from `validation_step`'s per-batch losses; no function here.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Replot helper
# ---------------------------------------------------------------------------

def replot_training_history(history_path: Path, out_png: Path) -> None:
    """Synchronous active replot, used by the trainer every `replot_every` steps.

    Calls `viz.diagnostics.plot_training_history` on the JSONL and
    overwrites `out_png`. No multiprocessing sidecar.
    Tolerates missing JSONL columns (post_std_*, sbc_ks_*, tarp_excess_*,
    gnorm, etc.) since not every row contains every column.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..viz.diagnostics import plot_training_history

    if not Path(history_path).exists():
        return
    fig = plot_training_history(history_path)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)


def append_history_row_diff(history_path: Path, base_row: dict, new_cols: dict) -> dict:
    """Merge `new_cols` into `base_row` for emission. Mostly a thin helper
    for symmetric trainer call sites; kept here so the merge convention
    lives next to the producers."""
    out = dict(base_row)
    out.update(new_cols)
    return out
