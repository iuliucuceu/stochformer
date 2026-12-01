"""Offline dataset writer: draws thetas, simulates, writes DatasetShard npz files.

Layout (single-channel; the multi-channel and segmented paths write
`matrix_whitening.npz` and their own sidecars instead of `ref_log_psd.npy`):
    <root>/metadata.json        # SimulationMetadata sidecar
    <root>/ref_log_psd.npy      # (n_cg,) reference instrumental log-PSD
    <root>/zscore_stats.npz     # per-token mean, std, min_std, node_id, kind
    <root>/shards/<split>/<idx:06d>.npz  # DatasetShard files (ALREADY PREPROCESSED)
    <root>/shards/test/, <root>/reference/, <root>/checks/  # opt-in, see below

Preprocessing policy: shards contain model-ready float32 data. Theta is
prior-scaled to [-1, 1] (if `metadata.preprocessing.normalize_params`) and
z-scored; x is `log10(PSD) - ref_log_psd` (if `normalize_by_ref_psd`) on the
single-channel path and the whitened channel decomposition on the multi-channel
and segmented paths, z-scored either way. Inference inverts via
`ParameterSchema.denormalize` + the checkpoint's `ZScore`. See
core/metadata.py::PreprocessingConfig.

Writer is resume-aware: if shards already exist in the target directory,
generation starts from `len(existing) * shard_size`. Call twice with the
same (seed, n_samples, shard_size) and you get a byte-identical dataset.
The bootstrap pass at the top is only run when `zscore_stats.npz` is
missing: resumes load the existing stats so shards remain consistent.
"""

from __future__ import annotations

import json
import shutil
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# See simulator/templates.py: backgrounds needs x64 to avoid float32 underflow.
import jax
jax.config.update("jax_enable_x64", True)

from ..core.contracts import (
    N_AMPLITUDE_CHANNELS_SEG,
    N_POOLED_CHANNELS_SEG,
    DatasetShard,
    write_metadata_sidecar,
)
from ..core.metadata import SimulationMetadata
from ..core.pacer import Pacer, banner as _banner
from ..core.priors import sample_prior
from ..data.stats import ZScore
from .checks import ChecksConfig, check_shard_checksum, run_post_sim_checks
from .channels import is_single_channel
from .simulate import SimulatorContext, simulate_batch_jax
from .mbhb_waveform import N_MBHB_PARAMS
from .simulate_direct_wishart import (
    DirectWishartContext,
    build_direct_wishart_context,
    simulate_batch_direct_wishart_jax,
)
from .templates import (
    compute_reference_C_noise_coarse,
    compute_reference_log_psd_coarse,
    load_reference_log_psd,
    make_noise_signal_models,
    save_reference_log_psd,
)
from dataclasses import replace as _dc_replace_wh

from ..data.whitening import _DIAG_FLOOR as _DIAG_FLOOR_LEGACY
from ..data.whitening import MatrixWhitening, to_band_order


@dataclass
class SimRunOptions:
    """Sim-side runtime visibility flags.

    Parsed by `cli/simulate.py` from the YAML `logging:` block (and, for
    `contractions`, from the config's top-level `contractions:` block). The
    finiteness guard inside `_simulate_chunked` (`nan_inf_guard`) is on by
    default.
    """

    pacer_every_seconds: float = 10.0
    print_jit_compile_time: bool = True
    print_chunk_memory: bool = True
    free_disk_check: bool = True
    nan_inf_guard: bool = True
    # `None` (the default) means the physics contraction block is NOT built. A
    # dict turns it on and its keys are forwarded to
    # `simulator.contractions.build_contraction_block` (`n_mbhb_bank`, `n_beta`,
    # `beta_range`, `betas`, `beta_mosa`, `mosa_ids`, `n_sky`, `n_epoch`,
    # `cos_inc`, `seed`); an `enabled` key is stripped first so the YAML can
    # carry the switch and the knobs in one block.
    #
    # `beta_mosa` accepts an int, a list, or "all", so the glitch matched-filter
    # bank spans any (MOSA x beta) grid; E is therefore NOT fixed at 20 and the
    # banner below prints what was actually built.
    #
    # The TRAINER decides whether to USE the block, by whether the sidecar
    # exists, so a run with and a run without the block can share one
    # simulation.
    contractions: dict | None = None


@dataclass
class EryRunConfig:
    """Sim-side eryn parallel-tempered MCMC pass.

    Runs after all shards, test shards, reference obs bundle, and
    post-sim checks have been written. Iterates the obs bundle in canonical
    order (`reference/obs0.npz`, `obs1.npz`, ...) and runs eryn on the first
    `n_obs` of them (or on `obs_indices`), producing
    `<root>/reference/posterior_mcmc_obs<i>.npz` files (`PosteriorSamples`
    schema).

    Uses the canonical backgrounds-recipe coarse-grid loglikelihood
    (`reference.wishart.build_reference_loglikelihood`; segmented runs use
    the per-block segmented likelihood): JIT-compiled, vmap over the
    (n_temps × n_walkers) flat batch, evaluates the model only at coarse-bin
    centres.

    The closure is built ONCE outside the per-obs loop so the JIT cache
    hits across all obs. Existing posterior files are skipped (resume).

    Threading: this stage is CPU-bound, so set `--cpus-per-task` via slurm
    so JAX's XLA intra-op parallelism uses all cores. The default eryn
    knobs match the canonical backgrounds tutorial (32 walkers, 10 temps).
    """

    enabled: bool = False
    # Run the eryn pass as a SEPARATE CPU-only process concurrent
    # with an online producer/trainer (see cli/reference_mcmc.py) instead of
    # blocking Phase A (`enabled`, above). The offline writer and the online
    # producer's Phase A both ignore this flag; only the standalone CLI reads
    # it. Setting both `enabled` and `concurrent` is redundant but harmless
    # (the per-obs skip-if-exists resume dedupes the work).
    concurrent: bool = False
    # Number of reference obs (in canonical 0..n_total order: hardcoded
    # first, then prior-draw) to run eryn on. Clamped to the number of
    # obs files actually present. Default 7 = 5 hardcoded + 2 prior-draw.
    n_obs: int = 7
    n_walkers: int = 32
    n_temps: int = 10
    n_steps: int = 5000
    burn_in: int = 1000
    seed: int = 0
    # OPT-IN. Persists eryn's `EnsembleSampler` backend to
    # `<ref_dir>/eryn_backend_obs<i>.h5`: all `n_temps` rungs, log-likelihood,
    # log-prior, the ladder and the full acceptance bookkeeping. OFF by default
    # because it is large (gigabytes per observation at production chain
    # sizes), which is not a price every run should pay silently. Turn it on
    # for a run you intend to interrogate deeply. The per-observation size is
    # printed in the run log when it is on.
    #
    # What IS standard is the per-move acceptance in the posterior npz's `extras`
    # (`reference.runners._eryn_sampler_diagnostics`), which costs nothing.
    save_backend: bool = False
    backend_compression: str | None = "gzip"
    # `tempering_kwargs` and `moves` both default to None = eryn's own defaults.
    # Why they exist (`reference.runners.run_eryn_mcmc` has the details): eryn's
    # default temperature ladder is built for `effective_ndim = theta_dim` while
    # `sd(logL)` here is set by the DATA, so the ladder can be badly
    # mis-specified on this likelihood; and the default move set is
    # affine-invariant, so it cannot re-expand along an exactly-flat likelihood
    # direction, of which Model B has two.
    #
    # `tempering_kwargs` is passed through verbatim to eryn's TemperatureControl
    # (`adaptive`, `Tmax`, `betas`, `adaptation_lag`, `adaptation_time`,
    # `stop_adaptation`, ...), MINUS `ntemps`, which is refused there because
    # `n_temps` above already owns it.
    tempering_kwargs: dict | None = None
    # `moves` cannot come from YAML as objects, so this is a small declarative
    # spec that `_build_eryn_moves` turns into eryn moves. `None` = eryn's
    # default. The one non-obvious entry is "gaussian_flat", which builds a
    # GaussianMove whose covariance carries PRIOR-SCALE steps along the schema's
    # exactly-flat directions; along such a direction the likelihood ratio is
    # exactly 1, so a proposal of any size is accepted on the prior ratio alone.
    moves: list | None = None
    ####################################################################
    ###  `init_at_truth` starts every walker in a ball of            ###
    ###  `init_scale` prior sd around THAT observation's own         ###
    ###  `theta_true`, which is known by construction here. It is    ###
    ###  what makes the temperature ladder work on this              ###
    ###  likelihood: within a rung, sd(logL) is then the             ###
    ###  posterior's own spread rather than a searching chain's,     ###
    ###  so the swap barriers are small. STATE THE CONSEQUENCE: a    ###
    ###  truth-started chain cannot testify that the mode is         ###
    ###  unique, and its convergence must be read off a width        ###
    ###  drift (last quarter vs first quarter), NEVER off tau,       ###
    ###  which stays small while the width is still expanding.       ###
    ###                                                              ###
    ###  `thin` keeps 1 step in N of the KEPT chain (all walkers,    ###
    ###  along the step axis, before flattening), to bound the       ###
    ###  posterior file size.                                        ###
    ####################################################################
    init_at_truth: bool = False
    init_scale: float = 0.1
    thin: int = 1
    ####################################################################
    ###  `n_obs` can only say "the FIRST n obs in numeric order",    ###
    ###  which on a run with the five default presets means those    ###
    ###  five, and on a SPLINE noise schema four of them share one   ###
    ###  noise and cosmology truth: the `inst_*_analytic` keys the   ###
    ###  presets carry do not exist there, so they fall back to      ###
    ###  knots = 0, offsets = 0 and cosmo at the prior midpoint,     ###
    ###  and differ only in the three galactic parameters.           ###
    ###                                                              ###
    ###  `obs_indices` names the observations outright, the way      ###
    ###  `cli/reference_mcmc.py --obs` can, so a run can ask for     ###
    ###  obs0 plus four PRIOR DRAWS (`[0, 5, 6, 7, 8]`) without      ###
    ###  disturbing the obs layout that every probe's `obs_idx`      ###
    ###  list is written against.                                    ###
    ###                                                              ###
    ###  None (the default) is the first-`n_obs` behaviour. When     ###
    ###  it IS set, `n_obs` must agree with its length or            ###
    ###  `_run_eryn_reference` refuses: two sources of truth for     ###
    ###  which observations ran is how a chain bundle ends up not    ###
    ###  being the bundle its config describes. An explicit          ###
    ###  `--obs` on the CLI still wins over both.                    ###
    ####################################################################
    obs_indices: tuple[int, ...] | None = None


def preset_order(test_cfg: "TestShardsConfig") -> tuple[str, ...]:
    """The hardcoded-preset order this run uses.

    `test_shards.presets` when set, else the package default; see
    `TestShardsConfig.presets`.
    """
    from ..core.reference_obs import REFERENCE_PRESET_ORDER

    order = getattr(test_cfg, "presets", None)
    return REFERENCE_PRESET_ORDER if not order else tuple(order)


@dataclass
class TestShardsConfig:
    """Opt-in raw-shards + canonical-obs bundle for in-training probes.

    When `enabled`, the sim writer additionally produces:

    - `<root>/shards/test/test_000.npz`: `n_samples` (theta, x) pairs for the
      probes. Theta is in physical units (NOT prior-normalized, NOT z-scored).
      x is, on the single-channel path, the raw `log10(P)` simulator output
      (NOT ref-PSD-subtracted, NOT z-scored); on the multi-channel path the
      whitened band-ordered 9-channel block (NOT z-scored); on the segmented
      path the packed block exactly as a train shard has it. The trainer's
      mini-SBC/TARP probes consume these directly.

    - `<root>/reference/obs{i}.npz` files: `n_hardcoded + n_prior_draws`
      observation bundles `{theta_true, x_raw, obs_seed, ...}` (then the
      `designed` entries), dispatched as:

        * `i < n_hardcoded` → θ from the i-th preset of `preset_order(self)`
          (`presets`, else `core.reference_obs.REFERENCE_PRESET_ORDER`, the
          stochastic-style 5-fiducial set, stable across runs).
        * `i ≥ n_hardcoded` → θ from `prior_draw_obs_thetas(schema,
          n_prior_draws, master_seed)` (one draw per file, deterministic
          in `seed`; change the master sim `seed` to refresh), or the rows
          of `theta_file` when it is set.

      Each file gets its own noise realisation via `obs_seed(i)` (plus
      `obs_seed_offset`). The "1 Gaussian draw per C" stochastic convention
      is preserved.

      Downstream readers (posterior monitor, corner snapshots, diagnostics
      driver) only see `obs{i}.npz` files: they don't distinguish hardcoded
      from prior-draw, so bumping `n_prior_draws` is a free way to add
      coverage without touching anything else.
    """

    enabled: bool = False
    n_samples: int = 256
    # Number of stochastic-style hardcoded reference fiducials (capped at the
    # length of `preset_order`, 5 by default; raises if higher).
    n_hardcoded: int = 5
    # Number of additional reference obs drawn from the prior. Determinism:
    # seeded via `master_seed + 1009` (`_PRIOR_DRAW_SEED_OFFSET`), so re-runs
    # at the same `seed` produce byte-identical bundles; change `seed` (or
    # schema bounds) for fresh draws.
    n_prior_draws: int = 5
    # Glitch policy for the reference obs bundle (fine-grid XYZ and segmented
    # paths):
    #   - Hardcoded fiducials (i < n_hardcoded) are glitch-free so the
    #     eryn/dynesty reference posterior is well-defined and the simformer
    #     ↔ MCMC benchmark is on clean data.
    #   - Prior-draw obs (i ≥ n_hardcoded) draw glitches at the SAME per-sample
    #     Poisson rate as the training shards (i.e. `metadata.glitch.rate_hz`)
    #     when this flag is True. These are where MCMC is expected to fail (its
    #     likelihood model is glitch-free), and the simformer is judged on its
    #     own + SBC/TARP. Per-obs `glitch_mask`/`glitch_params` are saved into
    #     `obs{i}.npz` so readers can stratify by glitch presence.
    #   - Under `glitch.in_theta` (XYZ path) EVERY obs, hardcoded included, gets
    #     the glitch its own theta describes, and this flag is ignored.
    # On the direct-Wishart path this flag is ignored (that draw method
    # rejects glitches upstream in build_direct_wishart_context).
    glitch_on_prior_draws: bool = True
    # SAME policy for the MBHB: hardcoded fiducials stay MBHB-free (so the
    # central-Wishart eryn reference is valid on them) and prior-draw obs inherit
    # the training-time MBHB rate when this is True, giving a stratified
    # clean/contaminated benchmark via each obs file's `mbhb_active` field.
    mbhb_on_prior_draws: bool = False

    # Segmented runs only: one EXTRA obs is written with a contiguous gap of
    # this many chunks starting on a noise-block boundary, at obs 0's theta.
    # 0 disables it. It is a copy of obs 0, so the gapped and un-gapped
    # observations differ in NOTHING but the presence pattern.
    gap_n_chunks: int = 2

    # Explicitly DESIGNED observations, written after the hardcoded presets and
    # the prior draws. See `simulator/designed_obs.py` for why the two other
    # modes are not enough (the presets put most truths at exactly the prior
    # centre, where the block-level information gain vanishes). Empty = none.
    designed: tuple[Any, ...] = ()
    ####################################################################
    ###  Per-run override of the preset ORDER used for the           ###
    ###  `n_hardcoded` fiducial observations. `None` =               ###
    ###  `core.reference_obs.REFERENCE_PRESET_ORDER`.                ###
    ###                                                              ###
    ###  It exists because obs0 is not just "one of five": it is     ###
    ###  the observation the training-history posterior-sd panel,    ###
    ###  the posterior monitor and the sigma_min margin check all    ###
    ###  read by index, so "make obs0 a chosen observation" is       ###
    ###  not expressible through `designed:` (which appends AFTER    ###
    ###  the presets and the prior draws) or through `n_hardcoded`.  ###
    ###                                                              ###
    ###  Names are validated at parse time                           ###
    ###  (`cli/simulate._parse_presets`), so a typo fails before     ###
    ###  any simulation rather than silently writing a different     ###
    ###  observation.                                                ###
    ####################################################################
    presets: tuple[str, ...] | None = None
    ####################################################################
    ###  `theta_file` (used by `inference/tilted_sbc.py`): an npz    ###
    ###  whose `theta` array, shape (n_prior_draws, theta_dim),      ###
    ###  REPLACES the prior draws of the prior-draw block. A         ###
    ###  tilted-prior bundle thereby goes through the SAME writer    ###
    ###  path as every other bundle instead of a second packing      ###
    ###  path free to drift. `obs_seed_offset` shifts every          ###
    ###  per-obs noise seed, so a derived bundle never reuses        ###
    ###  another bundle's noise realisations. Defaults None / 0:     ###
    ###  off.                                                        ###
    ####################################################################
    theta_file: str | None = None
    obs_seed_offset: int = 0

    @property
    def n_obs(self) -> int:
        """Total NON-gapped reference obs files (presets + prior draws + designed).

        The gapped extra is counted separately because it is an extra FILE at index
        `n_obs`, not one of the designed set (see `gap_n_chunks`).
        """
        return (int(self.n_hardcoded) + int(self.n_prior_draws)
                + len(tuple(self.designed)))


def _obs_bundle_prior_thetas(test_cfg, schema, n_prior_draws: int, seed: int):
    """Thetas of the prior-draw block of the reference obs bundle (None if empty).

    Default (`test_shards.theta_file` unset): `prior_draw_obs_thetas`. With
    `theta_file` set: that npz's `theta` array, which must hold exactly
    `n_prior_draws` finite rows inside the prior support, checked AFTER the
    float32 cast the obs files store (a tilted-SBC bundle).
    """
    from ..core.reference_obs import prior_draw_obs_thetas

    if n_prior_draws <= 0:
        return None
    path = getattr(test_cfg, "theta_file", None)
    if not path:
        return prior_draw_obs_thetas(schema, n_prior_draws, master_seed=seed)
    from ..core.priors import prior_log_prob

    with np.load(path, allow_pickle=False) as z:
        th = np.asarray(z["theta"], dtype=np.float64).astype(np.float32)
    if th.shape != (int(n_prior_draws), int(schema.theta_dim)):
        raise ValueError(
            f"test_shards.theta_file {path}: theta has shape {th.shape}, expected "
            f"({n_prior_draws}, {schema.theta_dim}) = (n_prior_draws, theta_dim)"
        )
    if not np.isfinite(th).all():
        raise ValueError(f"test_shards.theta_file {path}: non-finite theta")
    bad = ~np.isfinite(prior_log_prob(schema, th.astype(np.float64)))
    if bad.any():
        raise ValueError(
            f"test_shards.theta_file {path}: {int(bad.sum())} rows outside the prior support "
            f"(first: {int(np.flatnonzero(bad)[0])}); a truth the prior cannot produce is not a test"
        )
    return th


def _obs_bundle_seed(test_cfg, i: int) -> int:
    """Per-obs noise seed: `obs_seed(i)` plus `test_shards.obs_seed_offset` (default 0)."""
    from ..core.reference_obs import obs_seed

    return int(obs_seed(i)) + int(getattr(test_cfg, "obs_seed_offset", 0) or 0)


def _obs_bundle_prior_name(test_cfg, j: int) -> str:
    return f"theta_file_{j}" if getattr(test_cfg, "theta_file", None) else f"prior_draw_{j}"


def _fmt_bytes(n: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    f = float(n)
    for u in units:
        if f < 1024.0:
            return f"{f:.1f} {u}"
        f /= 1024.0
    return f"{f:.1f} PiB"


ZSCORE_STATS_FILENAME = "zscore_stats.npz"


def _theta_driven_glitch(metadata: SimulationMetadata) -> bool:
    """True iff the OPT-IN explicit-glitch run is active (θ carries the glitch group).

    Gates the writer's θ-driven glitch path: each sample's glitch is built from
    its own θ glitch columns instead of an independent Poisson draw. Requires
    BOTH `glitch.in_theta` (the sim switch) and a `glitch` schema group. Default
    runs (glitches marginalised, not in theta) return False.
    """
    return bool(metadata.glitch.in_theta and "glitch" in metadata.schema.groups)


def _theta_driven_mbhb(metadata: SimulationMetadata) -> bool:
    """True when the MBHB must be built FROM theta rather than from the prior.

    The explicit-MBHB run (`mbhb.in_theta` + a schema `mbhb` group) needs the
    injected source to be exactly the one theta claims, so a posterior can be scored
    against it. `validate_mbhb` keeps the two switches in lockstep, so checking
    either would do; both are checked here so a partially-migrated config cannot
    slip through.
    """
    from ..core.parameters import MBHB_GROUP

    return bool(metadata.mbhb.in_theta) and MBHB_GROUP in metadata.schema.groups


def _snr_target_box(
    metadata: SimulationMetadata,
) -> tuple[float, float, str] | None:
    """`(low, high, kind)` when the run draws MBHB amplitudes by target SNR, else None.

    Single source of truth so the bootstrap pass, the test shards, the obs bundle and
    the streaming producer cannot disagree about whether the rescaling is on: a
    mismatch there would put differently-normalised transients in the training
    stream and in the evaluation obs.
    """
    mb = getattr(metadata, "mbhb", None)
    if mb is None or not mb.enabled or not mb.snr_target_enabled:
        return None
    return mb.snr_target_box()


def _preprocess_joint(
    theta: np.ndarray,
    x: np.ndarray,
    metadata: SimulationMetadata,
    ref_log_psd: np.ndarray,
) -> np.ndarray:
    """Apply the deterministic (pre-z-score) transforms.

    Returns the joint `[theta' || x']` float32 array of shape (B, theta_dim + n_cg).
    Z-scoring is NOT applied here: callers either compute stats from this
    joint (bootstrap path) or apply an already-computed ZScore afterwards.
    """
    pp = metadata.preprocessing
    theta = np.asarray(theta, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)

    if pp.normalize_params:
        theta = metadata.schema.normalize(theta)
    if pp.normalize_by_ref_psd:
        x = x - ref_log_psd.astype(np.float32)

    return np.concatenate([theta, x], axis=-1).astype(np.float32)


def _split_joint(
    joint: np.ndarray, theta_dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split a (B, theta_dim + n_cg) joint back into (theta, x)."""
    theta = joint[..., :theta_dim]
    x = joint[..., theta_dim:]
    return theta, x


def _per_token_node_id(theta_dim: int, n_cg: int) -> np.ndarray:
    """Node_id with per-param uniqueness for theta and a SINGLE shared id for
    the entire data block.

    Returns `[0, 1, ..., theta_dim-1, theta_dim, theta_dim, ..., theta_dim]`
    (length theta_dim + n_cg). The data block thus contributes ONE
    (mean, std) entry to `zscore_stats.npz` (at index `theta_dim`).

    The inference-time `make_node_id` (`model/score_network.py`) may use
    band-shared per-band IDs ≥ theta_dim for multi-band embedders;
    `inference/sampling.py:_build_scoresbibm_model` clamps any
    `node_id >= theta_dim` back to `theta_dim` before stats lookup, so
    train and inference share one data-block normalisation regardless of
    the embedder's band layout.
    """
    ids = np.empty(theta_dim + n_cg, dtype=np.int64)
    ids[:theta_dim] = np.arange(theta_dim, dtype=np.int64)
    ids[theta_dim:] = theta_dim
    return ids


# ---------------------------------------------------------------------------
# Multi-channel (`matrix9_xyz`) helpers, siblings of the single-channel
# functions above. Used by the XYZ/AET orchestrator
# (`_generate_and_save_dataset_xyz`) on both its draw methods,
# `direct_coarse_wishart` and `fine_cholesky_coarse_grain`.
# ---------------------------------------------------------------------------

# Band layout sizes for the XYZ embedder, in order:
#   3 auto bands of size n_cg + 3 cross bands of size 2·n_cg = 9·n_cg total.
# Mirrors `simreturn.embedding.xyz_global_unet1d._xyz_band_ranges`. Kept here
# as a tuple so the offline writer doesn't need to import the simformer-env
# embedder package.
_XYZ_BAND_SIZE_MULTIPLIERS: tuple[int, ...] = (1, 1, 1, 2, 2, 2)
_XYZ_N_BANDS: int = 6


def _per_token_node_id_xyz(theta_dim: int, n_cg: int) -> np.ndarray:
    """Per-token node_id for the `matrix9_xyz` data layout (6 distinct data ids).

    Returns an int64 array of length `theta_dim + 9·n_cg` whose values are:

        positions 0..theta_dim-1                  -> 0..theta_dim-1
        positions theta_dim   ..theta_dim+ n_cg-1 -> theta_dim+0  (auto X)
        positions theta_dim+ n_cg..+2 n_cg-1      -> theta_dim+1  (auto Y)
        positions theta_dim+2 n_cg..+3 n_cg-1     -> theta_dim+2  (auto Z)
        positions theta_dim+3 n_cg..+5 n_cg-1     -> theta_dim+3  (cross XY re/im)
        positions theta_dim+5 n_cg..+7 n_cg-1     -> theta_dim+4  (cross XZ re/im)
        positions theta_dim+7 n_cg..+9 n_cg-1     -> theta_dim+5  (cross YZ re/im)

    This produces 6 distinct z-score nodes for the data block. The auto
    channels (log-diagonals) and cross channels (zero-mean off-diagonals)
    have very different statistics, so a single shared z-score would crush
    the cross channels relative to the autos. Re and Im parts of each cross
    channel share a node because they have identical statistics by symmetry.
    """
    n_data = 9 * n_cg
    ids = np.empty(theta_dim + n_data, dtype=np.int64)
    ids[:theta_dim] = np.arange(theta_dim, dtype=np.int64)
    cursor = theta_dim
    for b, mult in enumerate(_XYZ_BAND_SIZE_MULTIPLIERS):
        sz = mult * n_cg
        ids[cursor:cursor + sz] = theta_dim + b
        cursor += sz
    assert cursor == theta_dim + n_data, (cursor, theta_dim, n_data)
    return ids


def _decompose_S_cg_to_9channel_banded(
    S_cg: np.ndarray,
    whitening: MatrixWhitening,
    cross_channel_repr: str = "linear",
    device_ctx: Any = None,
) -> np.ndarray:
    """Apply MatrixWhitening to a batch of coarse sample covariances.

    Input  S_cg: (B, n_cg, 3, 3) complex.
    Output u  : (B, 9, n_cg) float32 in BAND-aligned channel order.

    `cross_channel_repr` (`PreprocessingConfig.cross_channel_repr`) selects the
    cross-channel parametrisation:

      * `"linear"`    : `to_9channel` + `to_band_order` (the default).
      * `"coherence"` : `to_scale_free_9channel`, which is ALREADY band-ordered and
        replaces `Re/Im S~_ij` with the bounded complex coherence
        `g_ij = S~_ij/sqrt(S~_ii S~_jj)`. Exactly invertible via
        `from_scale_free_9channel`, so this is a reparametrisation and not a loss.

    Both paths must stay in step with `inference.sampling._sample_posterior_xyz`,
    which dispatches on the same field when it preprocesses `x_obs`.
    """
    ####################################################################
    ###  DEVICE FAST PATH. `device_ctx` is a                         ###
    ###  `pack_device.DeviceXYZPackContext`, built cold-path by the  ###
    ###  online producer. Much faster per shard than the host path   ###
    ###  and, unlike it, it scales across writer threads. NOT        ###
    ###  bit-identical (einsum against `L_ref^{-1}` instead of a     ###
    ###  solve). This host branch stays the readable definition      ###
    ###  and the parity reference; tests/test_pack_device_xyz.py     ###
    ###  pins them.                                                  ###
    ####################################################################
    if device_ctx is not None:
        if cross_channel_repr != "coherence":
            raise ValueError(
                "device_ctx was supplied but cross_channel_repr is "
                f"{cross_channel_repr!r}; the device path implements 'coherence' "
                "only. Pass device_ctx=None for the linear layout."
            )
        ################################################################
        ###  THE COHERENCE GUARD. The device packer reduces it       ###
        ###  inside the jit and cannot raise from there, so the      ###
        ###  policy is applied HERE, on the writer thread. A `fail`  ###
        ###  becomes a `ShardIntegrityError`, exactly the exception  ###
        ###  the producer's repack / re-simulate / skip machinery    ###
        ###  already catches, so a guard failure enters that path    ###
        ###  and the producer stops after k consecutive skips.       ###
        ################################################################
        from ..data.whitening import CoherenceGuardError, apply_coherence_guard
        u, guard = device_ctx(S_cg, return_guard=True)
        try:
            apply_coherence_guard(
                guard, device_ctx.guard_policy, "device pack (matrix9_xyz)"
            )
        except CoherenceGuardError as exc:
            from .pack_integrity import ShardIntegrityError
            raise ShardIntegrityError(str(exc)) from exc
        return u
    ####################################################################

    S_tilde = whitening.whiten(S_cg)                # (B, n_cg, 3, 3) complex
    if cross_channel_repr == "coherence":
        # Same escalation as the device branch above: `to_scale_free_9channel`
        # raises `CoherenceGuardError`, and the producer only knows how to retry
        # a `ShardIntegrityError`.
        from ..data.whitening import CoherenceGuardError
        try:
            u = whitening.to_scale_free_9channel(S_tilde)
        except CoherenceGuardError as exc:
            from .pack_integrity import ShardIntegrityError
            raise ShardIntegrityError(str(exc)) from exc
        return u.astype(np.float32, copy=False)
    u_natural = whitening.to_9channel(S_tilde)       # (B, 9, n_cg) float32
    return to_band_order(u_natural).astype(np.float32, copy=False)


def _preprocess_joint_xyz(
    theta: np.ndarray,
    S_cg: np.ndarray,
    metadata: SimulationMetadata,
    whitening: MatrixWhitening,
    device_ctx: Any = None,
) -> np.ndarray:
    """Multi-channel sibling of `_preprocess_joint`: NO ref_log_psd, uses MatrixWhitening.

    Input:
        theta : (B, theta_dim) raw prior draws.
        S_cg  : (B, n_cg, 3, 3) complex sample covariance from either
                draw method (`_simulate_S_cg_chunked`).
    Output:
        joint : (B, theta_dim + 9·n_cg) float32: (theta-normalized || flattened
                band-ordered 9-channel periodogram). Z-scoring is NOT applied
                here; bootstrap callers compute stats over the joint, shard
                writers apply an already-built ZScore.
    """
    pp = metadata.preprocessing
    theta = np.asarray(theta, dtype=np.float32)
    if pp.normalize_params:
        theta = metadata.schema.normalize(theta)

    # Whiten + 9-channel + band-order. Band-aligned channel layout is the
    # contract that links the writer to `XYZGlobalUNet1DEmbedder`'s 6-band
    # score head; see `simreturn.data.whitening.BAND_PERMUTATION`.
    u_banded = _decompose_S_cg_to_9channel_banded(
        S_cg, whitening, metadata.preprocessing.cross_channel_repr,
        device_ctx=device_ctx,
    )                                                              # (B, 9, n_cg)

    B = theta.shape[0]
    flat = u_banded.reshape(B, -1)                                 # (B, 9·n_cg)
    return np.concatenate([theta, flat], axis=-1).astype(np.float32)


def pack_normalized_shard(
    thetas_raw: np.ndarray,
    sim_out: np.ndarray,
    metadata: SimulationMetadata,
    *,
    ref_log_psd: np.ndarray | None = None,
    whitening: MatrixWhitening | None = None,
    zs: ZScore,
    seed: int,
    split: str = "train",
    glitch_mask: np.ndarray | None = None,
    glitch_params: np.ndarray | None = None,
    mbhb_mask: np.ndarray | None = None,
    mbhb_params: np.ndarray | None = None,
    mbhb_snr: np.ndarray | None = None,
    device_ctx: Any = None,
    integrity: Any = None,
) -> DatasetShard:
    """Preprocess + (optional) z-score a raw batch into a model-ready DatasetShard.

    This is the SINGLE shared shard-packer used by the offline writer (both the
    single-channel and XYZ orchestrators) and the online producer, so the
    preprocessing pipeline can never drift across the three call sites.

    Dispatch is on which reference object is supplied (exactly one required):
      - `ref_log_psd` (single-channel `periodogram_1ch`): `sim_out` is the raw
        `(B, n_cg)` float32 log10 periodogram; preprocessing subtracts
        `ref_log_psd` (per `metadata.preprocessing`).
      - `whitening` (multi-channel `matrix9_xyz`): `sim_out` is the raw
        `(B, n_cg, 3, 3)` complex sample covariance; preprocessing applies the
        MatrixWhitening + 9-channel + band-order decomposition.

    Z-scoring is applied iff `metadata.preprocessing.z_score_data`, using the
    per-token node_id that matches the layout. The returned shard carries the
    `p_glitch_applied` / `channel` / `data_layout` metadata and whatever glitch
    / MBHB metadata the caller passes in.

    `integrity` (a `pack_integrity.PackIntegrityLimits`, matrix9_xyz only) turns
    on the pre-z-score physics gate (`coherence` only) and raises
    `ShardIntegrityError` on a block that violates it. `None`, the default,
    skips the gate; only the online producer turns it on.
    """
    if (whitening is None) == (ref_log_psd is None):
        raise ValueError(
            "pack_normalized_shard: pass exactly one of ref_log_psd (single-channel) "
            "or whitening (multi-channel)."
        )
    pp = metadata.preprocessing
    theta_dim = metadata.schema.theta_dim
    n_cg = metadata.freq.n_cg

    if whitening is not None:
        joint = _preprocess_joint_xyz(
            thetas_raw, sim_out, metadata, whitening, device_ctx=device_ctx,
        )
        node_id = _per_token_node_id_xyz(theta_dim, n_cg)
        data_layout = "matrix9_xyz"
        ################################################################
        ###  INTEGRITY GATE. `None` = off, the default; the online   ###
        ###  producer opts in. Checked HERE and not after the        ###
        ###  z-score because the bounds are statements about the     ###
        ###  PHYSICS (Cauchy-Schwarz on the coherence, the whitened  ###
        ###  diagonal's dynamic range), and the z-score would turn   ###
        ###  them into statements about the bootstrap. See           ###
        ###  `pack_integrity` for the bounds.                        ###
        ###                                                          ###
        ###  `coherence` ONLY, and that is not a convenience: the    ###
        ###  headline bound is Cauchy-Schwarz on `g_ij`, which       ###
        ###  exists only in the scale-free layout. In the `linear`   ###
        ###  layout channels 3-8 are the RAW whitened cross terms,   ###
        ###  which span several decades over the prior by design,    ###
        ###  and no bound has been sized for that layout, so it is   ###
        ###  not gated rather than gated on a guess.                 ###
        ################################################################
        if integrity is not None and pp.cross_channel_repr == "coherence":
            from .pack_integrity import ShardIntegrityError, check_packed_block

            report = check_packed_block(
                joint[..., theta_dim:].reshape(-1, 9, n_cg), integrity
            )
            if not report.ok:
                raise ShardIntegrityError(report.summary())
    else:
        if device_ctx is not None:
            raise ValueError(
                "device_ctx is a matrix9_xyz-only fast path; it cannot be used "
                "with the single-channel (ref_log_psd) layout."
            )
        joint = _preprocess_joint(thetas_raw, sim_out, metadata, ref_log_psd)
        node_id = _per_token_node_id(theta_dim, n_cg)
        data_layout = "periodogram_1ch"

    if pp.z_score_data:
        joint = zs(joint, node_id)

    theta_out = joint[..., :theta_dim].astype(np.float32)
    x_flat = joint[..., theta_dim:].astype(np.float32)
    x_out = x_flat.reshape(-1, 9, n_cg) if data_layout == "matrix9_xyz" else x_flat

    return DatasetShard(
        theta=theta_out,
        x=x_out,
        seed=int(seed),
        channel=metadata.channels,
        p_glitch_applied=metadata.glitch.effective_per_sample_probability(
            metadata.freq.t_obs_seconds
        ),
        split=split,
        data_layout=data_layout,
        glitch_mask=glitch_mask,
        glitch_params=glitch_params,
        mbhb_mask=mbhb_mask,
        mbhb_params=mbhb_params,
        mbhb_snr=mbhb_snr,
    )


def _save_zscore_stats(path: Path, zs: ZScore, node_id: np.ndarray) -> None:
    np.savez(
        path,
        mean=np.asarray(zs.mean, dtype=np.float32),
        std=np.asarray(zs.std, dtype=np.float32),
        min_std=np.float32(zs.min_std),
        node_id=np.asarray(node_id, dtype=np.int64),
        # Records which estimator produced (mean, std): "moment" (mean/std)
        # or "robust" (median / 1.4826·MAD). A file without `kind` loads as
        # "moment".
        kind=np.array(str(zs.kind), dtype="U16"),
    )


def _load_zscore_stats(
    path: Path, theta_dim: int | None = None
) -> tuple[ZScore, np.ndarray]:
    """Load zscore_stats.npz and (optionally) validate the band-shared
    single-data-block format.

    When `theta_dim` is provided, the saved `node_id` must equal
    `[0, 1, ..., theta_dim-1, theta_dim, theta_dim, ..., theta_dim]` and
    `mean`/`std` must have length `theta_dim + 1`. A mismatch raises
    `RuntimeError` with a migration message.
    """
    data = np.load(path)
    kind = str(data["kind"]) if "kind" in data.files else "moment"
    zs = ZScore(
        mean=np.asarray(data["mean"], dtype=np.float32),
        std=np.asarray(data["std"], dtype=np.float32),
        min_std=float(data["min_std"]),
        kind=kind,
    )
    node_id = np.asarray(data["node_id"], dtype=np.int64)
    if theta_dim is not None:
        n_total = node_id.shape[0]
        expected_param = np.arange(theta_dim, dtype=np.int64)
        param_block = node_id[:theta_dim]
        data_block = node_id[theta_dim:]
        new_format = (
            zs.mean.shape[0] == theta_dim + 1
            and np.array_equal(param_block, expected_param)
            and (data_block.size == 0 or np.all(data_block == theta_dim))
        )
        if not new_format:
            raise RuntimeError(
                "Existing zscore_stats.npz at "
                f"{path} is in the legacy per-bin format "
                f"(stats length={zs.mean.shape[0]}, n_total_tokens={n_total}). "
                f"The current band-shared scheme expects stats length="
                f"{theta_dim + 1} and node_id="
                f"[0..{theta_dim - 1}, {theta_dim}, ..., {theta_dim}]. "
                "Delete <root>/zscore_stats.npz and <root>/shards/ and "
                "regenerate the dataset with the current simreturn code."
            )
    return zs, node_id


########################################################################
########################################################################
###  HOT-PATH jax.jit                                                ###
###                                                                  ###
###  The `_jax` suffix on `simulate_batch_jax` /                     ###
###  `simulate_and_pack_segmented_jax` means "written in JAX",       ###
###  not "jitted". Under eager dispatch the first call is a few      ###
###  hundred ONE-OP compiles rather than one module, and eager       ###
###  materialises every intermediate with no buffer reuse, so it     ###
###  costs more memory and more wall per sample, compiles slower,    ###
###  and caps the chunk size. The one-op modules also make an OOM    ###
###  read as a numerics bug: XLA autotunes each of them, and         ###
###  profiling a large standalone add needs its output allocated     ###
###  on top of everything already live.                              ###
###                                                                  ###
###  ROLLBACK: `SIMRETURN_JIT_HOT_PATH=0` in the environment         ###
###  falls back to eager dispatch. It exists because jit changes     ###
###  XLA fusion and therefore the last bits, and on the SEGMENTED    ###
###  layout that is not cosmetic: the `i2` and `det_n` channels      ###
###  are floating-point cancellation residue in a large share of     ###
###  bins, so their values (and signs) differ between the two.       ###
###  Reproducing eager-written shards bit-for-bit needs this set     ###
###  to 0.                                                           ###
###                                                                  ###
###  The un-jitted functions stay the readable reference and the     ###
###  CPU debugging path; this only wraps them at the chunk loop,     ###
###  where `ctx` is already fixed for the whole loop so one trace    ###
###  serves every chunk.                                             ###
########################################################################
########################################################################
def _jit_hot_path_enabled() -> bool:
    """`SIMRETURN_JIT_HOT_PATH=0` (or `false`/`no`) restores eager dispatch."""
    import os
    return str(os.environ.get("SIMRETURN_JIT_HOT_PATH", "1")).strip().lower() not in (
        "0", "false", "no", "off",
    )


def _jit_or_eager(fn: Any) -> Any:
    """`jax.jit(fn)` unless the hot-path jit is switched off."""
    if not _jit_hot_path_enabled():
        return fn
    import jax
    return jax.jit(fn)


_HOT_PATH_JIT_ATTR = "_simreturn_hot_path_jit"


def _hot_path_jit(ctx: Any, key: tuple, build: Any) -> Any:
    """Return the jitted callable for `(ctx, key)`, building it at most once.

    THE CACHE MUST OUTLIVE THE CALL. `jax.jit` keys its trace cache on the
    wrapped function's identity, so a closure rebuilt on every call retraces on
    every call: a recompile per shard, which in the online producer is every
    shard for the whole run, and slower than eager dispatch.

    The cache is stashed ON the context, which is built once cold-path and lives
    for the run, so it dies with the context and cannot leak executables. It is
    NOT a dict keyed by the context: every simulator context is a plain
    `@dataclass`, and `@dataclass` with the default `eq=True` sets
    `__hash__ = None`, so a `dict`/`WeakKeyDictionary` lookup raises
    `TypeError: unhashable`. That failure mode is silent if you catch it and
    fall back (the jit then never engages). `object.__setattr__` so a frozen
    context works too.
    """
    if not _jit_hot_path_enabled():
        return build()
    per_ctx = getattr(ctx, _HOT_PATH_JIT_ATTR, None)
    if per_ctx is None:
        per_ctx = {}
        try:
            object.__setattr__(ctx, _HOT_PATH_JIT_ATTR, per_ctx)
        except AttributeError:
            # __slots__ context: cannot cache. Loud, because it costs a
            # recompile per chunk, which is far worse than eager dispatch.
            warnings.warn(
                f"{type(ctx).__name__} does not accept attributes, so the "
                "hot-path jit cannot be cached and would retrace on every "
                "chunk; falling back to eager dispatch for this context.",
                RuntimeWarning, stacklevel=2,
            )
            return build()
    if key not in per_ctx:
        per_ctx[key] = _jit_or_eager(build())
    return per_ctx[key]
########################################################################
###  END HOT-PATH jax.jit                                            ###
########################################################################


def _simulate_chunked(
    thetas: np.ndarray,
    ctx: SimulatorContext,
    key_base: Any,
    sim_chunk_size: int,
    *,
    opts: SimRunOptions | None = None,
    pacer: Pacer | None = None,
    sim_t0: float | None = None,
    jit_state: dict | None = None,
    glitch_rng: np.random.Generator | None = None,
    t_obs_seconds: float | None = None,
    return_glitch_inputs: bool = False,
    schema: Any = None,
    theta_driven_glitch: bool = False,
    mbhb_rng: np.random.Generator | None = None,
    return_mbhb_inputs: bool = False,
    theta_driven_mbhb: bool = False,
    snr_target_box: tuple[float, float, str] | None = None,
    mbhb_snr_seed: int = 0,
    mbhb_snr_stream_index: int | None = None,
    perlink_latents: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, ...]:
    """Run `simulate_batch_jax` in fixed-size `sim_chunk_size` slices.

    Each call to `simulate_batch_jax` materialises `O(chunk_size · n_fine · 9)`
    complex128 entries for the per-bin Cholesky path; that's the GPU-memory
    ceiling. By looping in fixed-size chunks we (a) keep the live tensor
    bounded and (b) JIT-compile only once because every chunk presents the
    same `(chunk_size, theta_dim)` shape.

    The final chunk is padded to `chunk_size` by repeating the last theta;
    the corresponding outputs are trimmed before return so the result
    matches `thetas.shape[0]` exactly. Each chunk is keyed via
    `jax.random.fold_in(key_base, i)`.

    Also: an optional Pacer for per-chunk progress, an optional
    JIT-compile-time announcement (the first call compiles), and a
    `np.isfinite` guard per chunk (`nan_inf_guard`, on by default) that aborts
    loudly on bad samples rather than letting NaNs propagate into a shard.

    Glitch handling: when `glitch_rng` is provided and `ctx.glitch_injector`
    is non-trivial, glitch parameters are drawn host-side per chunk and
    passed through to `simulate_batch_jax`. With `return_glitch_inputs=True`
    the function returns `(x, glitch_mask, glitch_params)` so the caller can
    persist the per-sample metadata alongside the shard.

    MBHB handling is the same shape but one level further out: the injector's
    `delta_z_batch` builds the whole chunk's `(n, 3, n_fine)` increment ON THE
    DEVICE (it sub-batches internally and skips inactive samples), and that array
    is handed to `simulate_batch_jax` rather than a per-sample callable: building
    it on the host would round-trip the whole increment. See `simulator/mbhb.py`
    for why the MBHB cannot use the glitch's inside-vmap interface. Returned
    metadata is appended AFTER the glitch pair, so a caller asking for both gets
    `(x, glitch_mask, glitch_params, mbhb_mask, mbhb_params, mbhb_snr)`, with
    `mbhb_snr` the realised SNR per sample (all-zero without `snr_target`).
    """
    import jax

    n = int(thetas.shape[0])
    if n == 0:
        raise ValueError("_simulate_chunked: empty thetas")
    n_padded = ((n + sim_chunk_size - 1) // sim_chunk_size) * sim_chunk_size
    pad_n = n_padded - n
    if pad_n > 0:
        last = thetas[n - 1:n]
        padding = np.broadcast_to(last, (pad_n,) + thetas.shape[1:])
        padded = np.concatenate([thetas, padding], axis=0)
    else:
        padded = thetas

    # Output dtype dispatches on channel kind. Single-channel returns the
    # float32 log10-periodogram; multi-channel returns the complex128 3x3
    # sample covariance per coarse bin (so the matrix-prewhitening pipeline
    # downstream gets the full Hermitian information). `ctx=None` is
    # tolerated so unit tests that pass a fake `simulate_batch_jax`
    # don't need a real SimulatorContext: in that case single-channel /
    # no-glitch is assumed.
    if ctx is None:
        single = True
        injector = None
        n_max = 0
    else:
        single = is_single_channel(ctx.channels)
        injector = ctx.glitch_injector
        n_max = int(ctx.glitch_n_max)
    out_dtype = np.float32 if single else np.complex128

    n_chunks = n_padded // sim_chunk_size
    out_chunks: list[np.ndarray] = []
    mask_chunks: list[np.ndarray] = []
    params_chunks: list[np.ndarray] = []
    mbhb_snr_chunks: list[np.ndarray] = []
    nan_guard = opts is None or opts.nan_inf_guard
    print_jit = opts is None or opts.print_jit_compile_time
    have_glitches = (
        glitch_rng is not None and n_max > 0 and t_obs_seconds is not None
        and injector is not None
    )
    mbhb_injector = None if ctx is None else getattr(ctx, "mbhb_injector", None)
    mbhb_n_max = 0 if ctx is None else int(getattr(ctx, "mbhb_n_max", 0))
    have_mbhb = (
        mbhb_rng is not None and mbhb_n_max > 0 and t_obs_seconds is not None
        and mbhb_injector is not None
    )
    mbhb_mask_chunks: list[np.ndarray] = []
    mbhb_params_chunks: list[np.ndarray] = []
    pass_glitch_kwarg = ctx is not None  # tests stub the sim with no kwargs
    ####################################################################
    ###  PER-LINK LATENTS. Coordinates the schema DRAWS but does     ###
    ###  not infer: the three arm-antisymmetric TM contrasts under   ###
    ###  `per_link_tm_grouping: arm`. The CALLER draws them, from a  ###
    ###  stream seeded disjointly from theta/glitch/MBHB, and        ###
    ###  passes the `(n, n_lat)` array; here it is padded like       ###
    ###  `thetas` and sliced per chunk. `simulate_batch_jax`         ###
    ###  REFUSES a schema that declares latents without them, so     ###
    ###  this cannot silently degrade to an arm-symmetric            ###
    ###  instrument.                                                 ###
    ####################################################################
    from ..core.parameters import perlink_latent_names
    have_latents = (
        ctx is not None and schema is not None and bool(perlink_latent_names(schema))
    )
    if have_latents:
        n_lat = len(perlink_latent_names(schema))
        if perlink_latents is None:
            raise ValueError(
                "This schema marginalises "
                f"{list(perlink_latent_names(schema))} but `_simulate_chunked` was "
                "called without `perlink_latents`. Draw them with "
                "`core.parameters.draw_perlink_latents(schema, rng, n)` from a "
                "stream disjoint from theta/glitch/MBHB, pass them here, and STORE "
                "them: they are part of the data-generating process and are not "
                "recoverable afterwards."
            )
        lat_arr = np.asarray(perlink_latents, dtype=np.float64)
        if lat_arr.shape != (n, n_lat):
            raise ValueError(
                f"perlink_latents must be ({n}, {n_lat}); got {tuple(lat_arr.shape)}."
            )
        # Padded exactly like `thetas`, so a short final chunk keeps one trace.
        lat_padded = np.concatenate(
            [lat_arr, np.zeros((n_padded - n, n_lat), dtype=np.float64)], axis=0
        ) if n_padded > n else lat_arr
    elif perlink_latents is not None:
        raise ValueError(
            "perlink_latents was passed but this schema declares none."
        )
    ####################################################################
    ###  One trace for the whole loop. `ctx` is closed over rather     ###
    ###  than passed, because `SimulatorContext` holds device arrays   ###
    ###  in a plain dataclass: not hashable (so not a static arg) and  ###
    ###  not a registered pytree (so not a traced arg). Built here     ###
    ###  rather than in `simulate.py` so tests that monkeypatch        ###
    ###  `offline_writer.simulate_batch_jax` still take effect.        ###
    ####################################################################
    if pass_glitch_kwarg:
        def _build_mbhb():
            def _sim_call(key, thetas_c, mask_c, params_c, dz_c, lat_c=None):
                return simulate_batch_jax(
                    key, thetas_c, ctx, glitch_inputs=(mask_c, params_c),
                    mbhb_delta_z=dz_c,
                    perlink_latents=(lat_c if have_latents else None),
                )
            return _sim_call

        def _build_plain():
            def _sim_call_no_mbhb(key, thetas_c, mask_c, params_c, lat_c=None):
                return simulate_batch_jax(
                    key, thetas_c, ctx, glitch_inputs=(mask_c, params_c),
                    perlink_latents=(lat_c if have_latents else None),
                )
            return _sim_call_no_mbhb
        # No batch size in the key: jax.jit keys its own trace cache on shapes,
        # so one callable covers full chunks and the short final chunk alike.
        # The latent block is a traced argument, so it needs its own cache key:
        # reusing ("flat", "mbhb") would hand a 5-argument call to a 4-argument
        # trace.
        _tag = ("lat",) if have_latents else ()
        _sim_mbhb = _hot_path_jit(ctx, ("flat", "mbhb") + _tag, _build_mbhb)
        _sim_plain = _hot_path_jit(ctx, ("flat", "plain") + _tag, _build_plain)
    else:
        _sim_mbhb = _sim_plain = None

    def _run_sim_chunk(key, chunk_c, gi_c, dz_c, lat_c=None):
        """One chunk through whichever traced variant this run needs.

        `mbhb_delta_z=None` vs an array is a Python-level branch inside
        `simulate_batch_jax`, so the two need separate traces; both are built
        above and neither retraces, because the shapes are fixed by
        `sim_chunk_size` for the whole loop.
        """
        if not pass_glitch_kwarg:
            return simulate_batch_jax(key, chunk_c, ctx)   # stubbed sim (tests)
        if have_latents:
            if dz_c is None:
                return _sim_plain(key, chunk_c, gi_c.mask, gi_c.params, lat_c)
            return _sim_mbhb(key, chunk_c, gi_c.mask, gi_c.params, dz_c, lat_c)
        if dz_c is None:
            return _sim_plain(key, chunk_c, gi_c.mask, gi_c.params)
        return _sim_mbhb(key, chunk_c, gi_c.mask, gi_c.params, dz_c)
    ####################################################################
    for i in range(n_chunks):
        start = i * sim_chunk_size
        chunk = padded[start:start + sim_chunk_size]
        key = jax.random.fold_in(key_base, i)
        if have_glitches and theta_driven_glitch:
            # EXPLICIT-glitch validation run: build the glitch straight from each
            # sample's θ glitch columns (guarantees θ_glitch is a prior sample).
            from .glitch import glitch_inputs_from_theta
            gi = glitch_inputs_from_theta(schema, chunk, t_obs_seconds, glitch_rng)
        elif have_glitches:
            gi = injector.sample_params(glitch_rng, sim_chunk_size, t_obs_seconds)
        else:
            # All-False inputs of the right slot shape (n_max may be 0).
            from .glitch import GlitchInputs as _GI
            mask_pad = np.zeros((sim_chunk_size, n_max), dtype=np.bool_)
            params_pad = np.zeros((sim_chunk_size, n_max, 4), dtype=np.float64)
            gi = _GI(mask=mask_pad, params=params_pad)
        lat_c = lat_padded[start:start + sim_chunk_size] if have_latents else None
        if have_mbhb and theta_driven_mbhb:
            # EXPLICIT-MBHB run: read the inferred parameters straight out of each
            # sample's theta columns so the injected source IS the theta target.
            from .mbhb import mbhb_inputs_from_theta
            mi = mbhb_inputs_from_theta(
                schema, chunk, float(t_obs_seconds), mbhb_rng,
                mbhb_injector.priors, n_max=mbhb_n_max,
            )
            mbhb_dz = mbhb_injector.delta_z_batch(mi)
        elif have_mbhb:
            mi = mbhb_injector.sample_params(
                mbhb_rng, sim_chunk_size, float(t_obs_seconds)
            )
            mbhb_dz = mbhb_injector.delta_z_batch(mi)
        else:
            from .mbhb import MBHBInputs as _MI
            mi = _MI.empty(sim_chunk_size, mbhb_n_max)
            mbhb_dz = None
        # SNR-TARGETED AMPLITUDE. Rescale each active transient so its
        # standard matched-filter SNR against THIS sample's total stochastic
        # covariance equals a draw from `mbhb.snr_target`; the derived log10_DL goes
        # back into `mi.params`. Applies to the theta-driven branch too, where it
        # would change the theta target, so it is refused there by
        # `SimulationMetadata.validate_mbhb`.
        mbhb_snr_chunk = np.zeros(sim_chunk_size, dtype=np.float64)
        if have_mbhb and snr_target_box is not None and mbhb_dz is not None:
            from .mbhb import draw_target_snrs, rescale_delta_z_to_target_snr
            _lo, _hi, _kind = snr_target_box
            ############################################################
            ###  Stream tag 3: disjoint from theta (0) / glitch (1)  ###
            ###  / mbhb-params (2) / per-link (4), so the target     ###
            ###  draw shifts no other stream.                        ###
            ###                                                      ###
            ###  `mbhb_snr_stream_index` IS LOAD-BEARING. The        ###
            ###  offline writer chunks one dataset, so the chunk     ###
            ###  index `i` varies and `[mbhb_snr_seed, 3, i]` is     ###
            ###  unique per chunk. The ONLINE producer calls this    ###
            ###  once per SHARD, usually with `shard_size ==         ###
            ###  sim_chunk_size`, so `i == 0` ALWAYS there and       ###
            ###  `mbhb_snr_seed` is the constant `seed_base`:        ###
            ###  without the shard index every shard would draw      ###
            ###  the IDENTICAL target SNRs at the identical          ###
            ###  positions, and the `snr_target` prior would be a    ###
            ###  fixed grid of `sim_chunk_size` atoms instead of     ###
            ###  the configured law. With it, a shard stays a pure   ###
            ###  function of its index.                              ###
            ############################################################
            _snr_entropy = [int(mbhb_snr_seed), 3]
            if mbhb_snr_stream_index is not None:
                _snr_entropy.append(int(mbhb_snr_stream_index))
            _snr_entropy.append(int(i))
            _tgt = draw_target_snrs(
                np.random.default_rng(np.random.SeedSequence(_snr_entropy)),
                sim_chunk_size, _lo, _hi, _kind,
            )
            mbhb_dz, mbhb_snr_chunk, _ = rescale_delta_z_to_target_snr(
                mbhb_dz, mi, chunk, ctx, _tgt,
            )
        mbhb_snr_chunks.append(mbhb_snr_chunk)
        if (
            i == 0 and print_jit and sim_t0 is not None
            and jit_state is not None and not jit_state.get("announced", False)
        ):
            _banner(
                "sim", sim_t0,
                "jit-compiling simulate_batch_jax ..."
                + ("" if _jit_hot_path_enabled() else " (SIMRETURN_JIT_HOT_PATH=0: eager)"),
            )
            _jit_t0 = time.time()
            x = np.asarray(_run_sim_chunk(key, chunk, gi, mbhb_dz, lat_c), dtype=out_dtype)
            _banner("sim", sim_t0, f"jit done (compile={time.time()-_jit_t0:.1f}s)")
            jit_state["announced"] = True
        else:
            x = np.asarray(_run_sim_chunk(key, chunk, gi, mbhb_dz, lat_c), dtype=out_dtype)
        if nan_guard and not np.isfinite(x).all():
            bad_mask = ~np.isfinite(x).all(axis=tuple(range(1, x.ndim)))
            bad_idx = int(np.flatnonzero(bad_mask)[0])
            theta_bad = padded[start + bad_idx]
            raise RuntimeError(
                f"_simulate_chunked: non-finite values in chunk {i} "
                f"(sample {start + bad_idx}); offending theta={theta_bad.tolist()}"
            )
        out_chunks.append(x)
        if return_glitch_inputs:
            mask_chunks.append(np.asarray(gi.mask, dtype=np.bool_))
            params_chunks.append(np.asarray(gi.params, dtype=np.float32))
        if return_mbhb_inputs:
            mbhb_mask_chunks.append(np.asarray(mi.mask, dtype=np.bool_))
            mbhb_params_chunks.append(np.asarray(mi.params, dtype=np.float32))
        if pacer is not None:
            pacer.tick(min(sim_chunk_size, n - start))
    x_out = np.concatenate(out_chunks, axis=0)[:n]
    extra: list[np.ndarray] = []
    if return_glitch_inputs:
        extra.append(np.concatenate(mask_chunks, axis=0)[:n])
        extra.append(np.concatenate(params_chunks, axis=0)[:n])
    if return_mbhb_inputs:
        extra.append(np.concatenate(mbhb_mask_chunks, axis=0)[:n])
        extra.append(np.concatenate(mbhb_params_chunks, axis=0)[:n])
        # Realised standard SNR per sample (0 on inactive). Always present when MBHB
        # metadata is requested, so downstream diagnostics can stratify on it whether
        # or not `snr_target` was configured; it is all-zero in the latter case and
        # `_unpack_sim_out` says so.
        extra.append(
            np.concatenate(mbhb_snr_chunks, axis=0)[:n]
            if mbhb_snr_chunks else np.zeros(n, dtype=np.float64)
        )
    if extra:
        return (x_out, *extra)
    return x_out


def _simulate_chunked_xyz(
    thetas: np.ndarray,
    ctx: DirectWishartContext,
    key_base: Any,
    sim_chunk_size: int,
    *,
    opts: SimRunOptions | None = None,
    pacer: Pacer | None = None,
    sim_t0: float | None = None,
    jit_state: dict | None = None,
) -> np.ndarray:
    """Run `simulate_batch_direct_wishart_jax` in fixed-size chunks.

    Sibling of `_simulate_chunked` for the direct-Wishart path. Returns
    a `(n, n_cg, 3, 3)` complex128 array: the raw coarse sample covariance
    BEFORE prewhitening. Caller (writer / bootstrap) feeds this through
    `_preprocess_joint_xyz` (whiten + 9-channel + band-order) downstream.
    """
    import jax

    n = int(thetas.shape[0])
    if n == 0:
        raise ValueError("_simulate_chunked_xyz: empty thetas")
    n_padded = ((n + sim_chunk_size - 1) // sim_chunk_size) * sim_chunk_size
    pad_n = n_padded - n
    if pad_n > 0:
        last = thetas[n - 1:n]
        padding = np.broadcast_to(last, (pad_n,) + thetas.shape[1:])
        padded = np.concatenate([thetas, padding], axis=0)
    else:
        padded = thetas

    n_chunks = n_padded // sim_chunk_size
    out_chunks: list[np.ndarray] = []
    nan_guard = opts is None or opts.nan_inf_guard
    print_jit = opts is None or opts.print_jit_compile_time
    # One trace for the loop; `ctx` closed over. See the HOT-PATH jax.jit note.
    _dw = _hot_path_jit(
        ctx, ("direct_wishart",),
        lambda: (lambda k, th: simulate_batch_direct_wishart_jax(k, th, ctx)),
    )
    for i in range(n_chunks):
        start = i * sim_chunk_size
        chunk = padded[start:start + sim_chunk_size]
        key = jax.random.fold_in(key_base, i)
        if (
            i == 0 and print_jit and sim_t0 is not None
            and jit_state is not None and not jit_state.get("announced", False)
        ):
            _banner(
                "sim", sim_t0,
                "jit-compiling simulate_batch_direct_wishart_jax ..."
                + ("" if _jit_hot_path_enabled() else " (SIMRETURN_JIT_HOT_PATH=0: eager)"),
            )
            _jit_t0 = time.time()
            x = np.asarray(_dw(key, chunk), dtype=np.complex128)
            _banner("sim", sim_t0, f"jit done (compile={time.time()-_jit_t0:.1f}s)")
            jit_state["announced"] = True
        else:
            x = np.asarray(_dw(key, chunk), dtype=np.complex128)
        if nan_guard and not np.isfinite(x).all():
            bad_mask = ~np.isfinite(x).all(axis=tuple(range(1, x.ndim)))
            bad_idx = int(np.flatnonzero(bad_mask)[0])
            theta_bad = padded[start + bad_idx]
            raise RuntimeError(
                f"_simulate_chunked_xyz: non-finite values in chunk {i} "
                f"(sample {start + bad_idx}); offending theta={theta_bad.tolist()}"
            )
        out_chunks.append(x)
        if pacer is not None:
            pacer.tick(min(sim_chunk_size, n - start))
    return np.concatenate(out_chunks, axis=0)[:n]


def _simulate_S_cg_chunked(
    thetas: np.ndarray,
    ctx: SimulatorContext | DirectWishartContext,
    key_base: Any,
    sim_chunk_size: int,
    *,
    opts: SimRunOptions | None = None,
    pacer: Pacer | None = None,
    sim_t0: float | None = None,
    jit_state: dict | None = None,
    glitch_rng: np.random.Generator | None = None,
    t_obs_seconds: float | None = None,
    return_glitch_inputs: bool = False,
    schema: Any = None,
    theta_driven_glitch: bool = False,
    mbhb_rng: np.random.Generator | None = None,
    return_mbhb_inputs: bool = False,
    theta_driven_mbhb: bool = False,
    snr_target_box: tuple[float, float, str] | None = None,
    mbhb_snr_seed: int = 0,
    mbhb_snr_stream_index: int | None = None,
    perlink_latents: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, ...]:
    """Polymorphic multi-channel sample-cov sim: works on either context type.

    - `DirectWishartContext` → `_simulate_chunked_xyz` (direct-Wishart).
    - `SimulatorContext` (fine-grid) with multi-channel `ctx.channels` →
      `_simulate_chunked` (which returns complex128 for multi).
    Returns `(N, n_cg, 3, 3) complex128`, plus per-sample glitch and MBHB
    metadata when requested (only honoured on the fine-grid path; the
    direct-Wishart path rejects glitches in build_direct_wishart_context and
    an MBHB upstream).
    """
    if isinstance(ctx, DirectWishartContext):
        # Direct-Wishart path never carries glitches (rejected upstream).
        if return_glitch_inputs:
            raise ValueError(
                "_simulate_S_cg_chunked: direct-Wishart context does not carry "
                "glitch metadata; cannot return glitch inputs."
            )
        if return_mbhb_inputs or mbhb_rng is not None:
            raise ValueError(
                "_simulate_S_cg_chunked: direct-Wishart context cannot carry an MBHB "
                "(there is no fine-grid complex draw to add delta_z to). "
                "validate_mbhb refuses this config upstream."
            )
        if perlink_latents is not None:
            raise ValueError(
                "_simulate_S_cg_chunked: direct-Wishart context cannot carry "
                "per-link latents (it has no per-link covariance path)."
            )
        return _simulate_chunked_xyz(
            thetas, ctx, key_base, sim_chunk_size,
            opts=opts, pacer=pacer, sim_t0=sim_t0, jit_state=jit_state,
        )
    # Fine-grid path. `_simulate_chunked` returns complex128 when ctx.channels
    # is multi-channel (XYZ/AET) and float32 when it's single-channel (X/A).
    if is_single_channel(ctx.channels):
        raise ValueError(
            "_simulate_S_cg_chunked: SimulatorContext must be multi-channel "
            f"(XYZ/AET); got channels={ctx.channels!r}."
        )
    return _simulate_chunked(
        thetas, ctx, key_base, sim_chunk_size,
        opts=opts, pacer=pacer, sim_t0=sim_t0, jit_state=jit_state,
        glitch_rng=glitch_rng, t_obs_seconds=t_obs_seconds,
        return_glitch_inputs=return_glitch_inputs,
        schema=schema, theta_driven_glitch=theta_driven_glitch,
        mbhb_rng=mbhb_rng, return_mbhb_inputs=return_mbhb_inputs,
        theta_driven_mbhb=theta_driven_mbhb,
        snr_target_box=snr_target_box, mbhb_snr_seed=mbhb_snr_seed,
        mbhb_snr_stream_index=mbhb_snr_stream_index,
        perlink_latents=perlink_latents,
    )


########################################################################
###  PER-LINK LATENT RNG OFFSETS. Chosen clear of every offset       ###
###  derived from `seed` (0, 11, 12, 13, 17, 31, 32, 257, 1009,      ###
###  4099, 7919) and of the MBHB block below, so the latent          ###
###  draw shifts NO other stream. (`0xB007` is a fixed seed,         ###
###  not an offset. The bootstrap's latents are seeded from          ###
###  `mbhb_snr_seed`, i.e. `seed + 4099` on the XYZ path, plus       ###
###  `_PERLINK_BOOTSTRAP_SEED_OFFSET`.)                              ###
########################################################################
_PERLINK_MAIN_SEED_OFFSET = 200003
_PERLINK_BOOTSTRAP_SEED_OFFSET = 200009
_PERLINK_OBS_SEED_OFFSET = 200017
_PERLINK_TEST_SEED_OFFSET = 200023


def _draw_latents_for(metadata, seed_offset: int, n: int, seed: int):
    """`(n, 3)` per-link latents on a dedicated stream, or None."""
    from ..core.parameters import draw_perlink_latents
    return draw_perlink_latents(
        metadata.schema, np.random.default_rng(int(seed) + int(seed_offset)), int(n)
    )


# MBHB host-side RNG offsets. Chosen well clear of every offset already derived
# from `seed` (0, 11, 12, 13, 17, 31, 32, 257, 1009, 4099, 7919) and of the online
# producer's train/val offsets (1_000_003 / 2_000_029), so no MBHB stream can ever
# alias a glitch, theta, obs or test stream. Consecutive primes near 1e5.
_MBHB_MAIN_SEED_OFFSET = 104729
_MBHB_BOOTSTRAP_SEED_OFFSET = 104743
_MBHB_OBS_SEED_OFFSET = 104759
_MBHB_TEST_SEED_OFFSET = 104761


def _unpack_sim_out(
    sim_out: Any,
    *,
    have_glitch: bool,
    have_mbhb: bool,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Split `_simulate_*_chunked`'s variable-length return into a fixed 6-tuple.

    The chunked simulators append `(glitch_mask, glitch_params)` and then
    `(mbhb_mask, mbhb_params, mbhb_snr)` only when asked for them, so the arity is
    1, 3, 4 or 6. Unpacking that inline at every call site is exactly how a silent
    mask/params mix-up gets introduced, so it lives here once.

    Returns `(x, glitch_mask, glitch_params, mbhb_mask, mbhb_params, mbhb_snr)` with
    `None` for whatever was not requested. `mbhb_snr` is the REALISED standard
    matched-filter SNR per sample, all-zero when `mbhb.snr_target` was not
    configured.
    """
    if not isinstance(sim_out, tuple):
        return sim_out, None, None, None, None, None
    parts = list(sim_out)
    expected = 1 + 2 * int(have_glitch) + 3 * int(have_mbhb)
    if len(parts) != expected:
        raise RuntimeError(
            f"_unpack_sim_out: got {len(parts)} values but have_glitch={have_glitch}, "
            f"have_mbhb={have_mbhb} implies {expected}."
        )
    x = parts.pop(0)
    gm = gp = mm = mp = ms = None
    if have_glitch:
        gm, gp = parts.pop(0), parts.pop(0)
    if have_mbhb:
        mm, mp, ms = parts.pop(0), parts.pop(0), parts.pop(0)
    return x, gm, gp, mm, mp, ms


def _bootstrap_zscore_xyz(
    metadata: SimulationMetadata,
    ctx: SimulatorContext | DirectWishartContext,
    whitening: MatrixWhitening,
    rng: np.random.Generator,
    key_base: Any,
    n_bootstrap: int,
    sim_chunk_size: int,
    *,
    opts: SimRunOptions | None = None,
    sim_t0: float | None = None,
    jit_state: dict | None = None,
    glitch_rng: np.random.Generator | None = None,
    mbhb_rng: np.random.Generator | None = None,
    # Seed for the SNR-target draw (and the per-link latents). Explicit rather
    # than pulled from `rng` so the bootstrap's theta stream is untouched, and
    # OFFSET from the training stream's seed so the bootstrap sees independent
    # targets from the same box.
    mbhb_snr_seed: int = 0,
) -> tuple[ZScore, np.ndarray, np.ndarray, np.ndarray,
           np.ndarray | None, np.ndarray | None,
           np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """XYZ bootstrap pass; works on either DirectWishartContext or fine-grid SimulatorContext.

    Returns `(zs, node_id, bootstrap_theta_raw, bootstrap_S_cg_raw,
    bootstrap_glitch_mask, bootstrap_glitch_params, bootstrap_mbhb_mask,
    bootstrap_mbhb_params, bootstrap_mbhb_snr)`. The glitch pair is None when
    the context has no glitch injector active (direct-Wishart or
    NullInjector); otherwise it carries the per-sample mask + params drawn
    during bootstrap so the recycled shards can persist the same metadata
    as the main loop's shards. The MBHB triple is None likewise.

    `glitch_rng` (fine-grid only): if non-None and the context carries a
    non-trivial glitch injector, glitches are drawn host-side per chunk so
    the bootstrap statistics reflect the actual glitch-mixed distribution.

    `mbhb_rng` does the same for the MBHB, and matters MORE than it does for the
    glitch: a loud MBHB is a heavy-tailed outlier in the affected bands, so the
    robust z-score scale has to be estimated on the MBHB-mixed distribution or the
    training data ends up with the transient bands squashed.
    """
    n_cg = metadata.freq.n_cg
    thetas = sample_prior(metadata.schema, n_bootstrap, rng).astype(np.float32)
    pacer = None
    if opts is not None and sim_t0 is not None:
        pacer = Pacer(total=n_bootstrap, tag="bootstrap-xyz",
                      every_seconds=opts.pacer_every_seconds)
        pacer.t0 = sim_t0
    fine_glitch_rng = (
        glitch_rng if isinstance(ctx, SimulatorContext) and ctx.glitch_n_max > 0 else None
    )
    fine_mbhb_rng = (
        mbhb_rng
        if isinstance(ctx, SimulatorContext) and int(getattr(ctx, "mbhb_n_max", 0)) > 0
        else None
    )
    boot_latents = _draw_latents_for(
        metadata, _PERLINK_BOOTSTRAP_SEED_OFFSET, int(n_bootstrap), int(mbhb_snr_seed)
    )
    sim_out = _simulate_S_cg_chunked(
        thetas, ctx, key_base, sim_chunk_size,
        opts=opts, pacer=pacer, sim_t0=sim_t0, jit_state=jit_state,
        perlink_latents=boot_latents,
        glitch_rng=fine_glitch_rng,
        t_obs_seconds=metadata.freq.t_obs_seconds,
        return_glitch_inputs=(fine_glitch_rng is not None),
        schema=metadata.schema, theta_driven_glitch=_theta_driven_glitch(metadata),
        mbhb_rng=fine_mbhb_rng,
        return_mbhb_inputs=(fine_mbhb_rng is not None),
        theta_driven_mbhb=_theta_driven_mbhb(metadata),
        snr_target_box=_snr_target_box(metadata),
        mbhb_snr_seed=int(mbhb_snr_seed),
    )
    (S_cg, boot_gmask, boot_gparams, boot_mmask, boot_mparams,
     _boot_msnr) = _unpack_sim_out(
        sim_out, have_glitch=(fine_glitch_rng is not None),
        have_mbhb=(fine_mbhb_rng is not None),
    )

    joint = _preprocess_joint_xyz(thetas, S_cg, metadata, whitening)
    node_id = _per_token_node_id_xyz(metadata.schema.theta_dim, n_cg)
    zs = ZScore.from_data(joint, node_id, kind=metadata.preprocessing.zscore_kind,
                          min_std=float(metadata.preprocessing.zscore_min_std))
    if opts is not None and sim_t0 is not None:
        theta_dim = metadata.schema.theta_dim
        m_theta = np.asarray(zs.mean[:theta_dim])
        s_theta = np.asarray(zs.std[:theta_dim])
        m_data = np.asarray(zs.mean[theta_dim:theta_dim + _XYZ_N_BANDS])
        s_data = np.asarray(zs.std[theta_dim:theta_dim + _XYZ_N_BANDS])
        _banner("sim", sim_t0,
                f"bootstrap stats (xyz, kind={zs.kind}): "
                f"theta mean={np.array2string(m_theta, precision=3)} "
                f"std={np.array2string(s_theta, precision=3)}  "
                f"per-band data mean={np.array2string(m_data, precision=3)} "
                f"std={np.array2string(s_data, precision=3)}")
    return (zs, node_id, thetas, S_cg, boot_gmask, boot_gparams,
            boot_mmask, boot_mparams, _boot_msnr)


def _bootstrap_zscore(
    metadata: SimulationMetadata,
    ctx: SimulatorContext,
    ref_log_psd: np.ndarray,
    rng: np.random.Generator,
    key_base: Any,
    n_bootstrap: int,
    sim_chunk_size: int,
    *,
    opts: SimRunOptions | None = None,
    sim_t0: float | None = None,
    jit_state: dict | None = None,
    glitch_rng: np.random.Generator | None = None,
) -> tuple[ZScore, np.ndarray, np.ndarray, np.ndarray,
           np.ndarray | None, np.ndarray | None]:
    """Run the single-channel bootstrap pass.

    Returns `(zs, node_id, bootstrap_theta_raw, bootstrap_x_raw,
    bootstrap_glitch_mask, bootstrap_glitch_params)`. The last two are None
    when `glitch_rng` is None or the context has no active glitch injector.
    `n_bootstrap` controls the size of the **coarse-grained** sample pool
    used to compute z-score statistics; the underlying full-grid Cholesky
    is run in `sim_chunk_size`-sized slices via `_simulate_chunked`, so a
    large `n_bootstrap` (~500k) does not blow up GPU memory.
    """
    thetas = sample_prior(metadata.schema, n_bootstrap, rng).astype(np.float32)
    pacer = None
    if opts is not None and sim_t0 is not None:
        pacer = Pacer(total=n_bootstrap, tag="bootstrap",
                      every_seconds=opts.pacer_every_seconds)
        pacer.t0 = sim_t0
    use_glitches = glitch_rng is not None and ctx.glitch_n_max > 0
    sim_out = _simulate_chunked(
        thetas, ctx, key_base, sim_chunk_size,
        opts=opts, pacer=pacer, sim_t0=sim_t0, jit_state=jit_state,
        glitch_rng=(glitch_rng if use_glitches else None),
        t_obs_seconds=metadata.freq.t_obs_seconds,
        return_glitch_inputs=use_glitches,
        schema=metadata.schema, theta_driven_glitch=_theta_driven_glitch(metadata),
    )
    if isinstance(sim_out, tuple):
        x, boot_gmask, boot_gparams = sim_out
    else:
        x, boot_gmask, boot_gparams = sim_out, None, None

    joint = _preprocess_joint(thetas, x, metadata, ref_log_psd)
    node_id = _per_token_node_id(metadata.schema.theta_dim, metadata.freq.n_cg)
    zs = ZScore.from_data(joint, node_id, kind=metadata.preprocessing.zscore_kind,
                          min_std=float(metadata.preprocessing.zscore_min_std))
    if opts is not None and sim_t0 is not None:
        # One-line z-score sanity print: should be ~0 mean and ~1 std after bootstrap.
        theta_dim = metadata.schema.theta_dim
        m_theta = np.asarray(zs.mean[:theta_dim])
        s_theta = np.asarray(zs.std[:theta_dim])
        m_x = float(zs.mean[theta_dim]) if zs.mean.shape[0] > theta_dim else float("nan")
        s_x = float(zs.std[theta_dim]) if zs.std.shape[0] > theta_dim else float("nan")
        _banner("sim", sim_t0,
                f"bootstrap stats (kind={zs.kind}): "
                f"theta mean={np.array2string(m_theta, precision=3)} "
                f"std={np.array2string(s_theta, precision=3)}  "
                f"x mean={m_x:.3f} std={s_x:.3f}")
    return zs, node_id, thetas, x, boot_gmask, boot_gparams


def _write_test_shards_and_obs_bundle(
    root: Path,
    metadata: SimulationMetadata,
    ctx: SimulatorContext,
    test_cfg: TestShardsConfig,
    *,
    sim_chunk_size: int,
    opts: SimRunOptions,
    sim_t0: float,
    seed: int,
    jit_state: dict,
) -> None:
    """Produce raw test shards + canonical obs bundle.

    Outputs:
        <root>/shards/test/test_000.npz   # raw (theta, x): NOT preprocessed
        <root>/reference/obs{i}.npz       # {theta_true, x_raw} per fiducial seed
    """
    import jax

    from ..core.priors import sample_prior
    from ..core.reference_obs import (
        REFERENCE_PRESET_ORDER,
        hardcoded_obs_theta,
        obs_seed,
        prior_draw_obs_thetas,
    )

    n = max(1, int(test_cfg.n_samples))
    test_dir = root / "shards" / "test"
    test_dir.mkdir(parents=True, exist_ok=True)

    _banner("sim", sim_t0,
            f"test shards: simulating {n} raw (un-preprocessed) samples ...")
    rng_test = np.random.default_rng(seed + 31)
    thetas_test = sample_prior(metadata.schema, n, rng_test).astype(np.float32)
    test_key = jax.random.fold_in(jax.random.PRNGKey(seed + 31), 0)
    x_test = _simulate_chunked(
        thetas_test, ctx, test_key, sim_chunk_size,
        opts=opts, pacer=None, sim_t0=sim_t0, jit_state=jit_state,
    )
    # Save raw: DatasetShard validates against metadata's theta_dim/n_cg
    # which still match (we only skipped the prior-norm + ref-subtract +
    # z-score transforms).
    DatasetShard(
        theta=thetas_test, x=x_test,
        seed=int(seed + 31), channel=metadata.channels,
        p_glitch_applied=metadata.glitch.effective_per_sample_probability(metadata.freq.t_obs_seconds),
        split="test",
    ).save(test_dir / "test_000.npz")
    _banner("sim", sim_t0, f"test shards: wrote {test_dir / 'test_000.npz'}")

    # Reference obs bundle: K hardcoded fiducials (stochastic-style) + M prior
    # draws. Each file gets its own noise realisation via `obs_seed(i)` ("1
    # Gaussian per C" convention); θ source dispatched per index.
    ref_dir = root / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    n_hardcoded = max(0, int(test_cfg.n_hardcoded))
    n_prior_draws = max(0, int(test_cfg.n_prior_draws))
    _order = preset_order(test_cfg)
    if n_hardcoded > len(_order):
        raise ValueError(
            f"test_shards.n_hardcoded={n_hardcoded} exceeds the number of "
            f"hardcoded presets ({len(_order)}: {_order}). Either lower "
            "n_hardcoded, add a preset to "
            "`core/reference_obs.py:REFERENCE_PRESET_ORDER`, or name more in "
            "`test_shards.presets`."
        )
    n_total = n_hardcoded + n_prior_draws
    if n_total == 0:
        _banner("sim", sim_t0,
                "reference obs bundle: skipped (n_hardcoded=0 and n_prior_draws=0)")
        return
    _banner(
        "sim", sim_t0,
        f"reference obs bundle: writing {n_hardcoded} hardcoded + "
        f"{n_prior_draws} prior-draw obs ...",
    )
    # Pre-draw all prior thetas in one shot so the rng stream is deterministic
    # in `seed`.
    prior_thetas = _obs_bundle_prior_thetas(test_cfg, metadata.schema, n_prior_draws, seed)
    for i in range(n_total):
        if i < n_hardcoded:
            theta_i = np.asarray(
                hardcoded_obs_theta(metadata.schema, i, order=_order),
                dtype=np.float32,
            )
            preset_name = _order[i]
        else:
            theta_i = prior_thetas[i - n_hardcoded].astype(np.float32)
            preset_name = _obs_bundle_prior_name(test_cfg, i - n_hardcoded)
        key_i = jax.random.PRNGKey(_obs_bundle_seed(test_cfg, i))
        x_obs = np.asarray(simulate_batch_jax(key_i, theta_i[None, :], ctx))[0]
        # For single-channel runs `simulate_batch_jax` returns float32 log10 P;
        # for multi-channel runs it returns complex128 (n_cg, 3, 3) sample
        # covariance. Preserve dtype: a blanket `.astype(np.float32)` would
        # silently strip the imaginary part of the off-diagonals (eryn's
        # multi-channel Wishart needs the full complex matrix). Multi-channel
        # **must stay complex128**: on the rank-deficient bins the smallest
        # eigenvalue of S sits far below the complex64 element-wise
        # quantization (~1e-7 of the element magnitude; the simulator's
        # Cholesky floor is 1e-12·trace/3), so a c64 round-trip flips those
        # bins to non-PSD and breaks the eryn Wishart loglik (it peaks at the
        # prior wall instead of the truth). Real arrays still cast to float32
        # for storage compactness.
        if np.iscomplexobj(x_obs):
            x_obs = x_obs.astype(np.complex128)
        else:
            x_obs = x_obs.astype(np.float32)
        np.savez(
            ref_dir / f"obs{i}.npz",
            theta_true=theta_i,
            x_raw=x_obs,
            obs_seed=np.int64(_obs_bundle_seed(test_cfg, i)),
            preset=np.array(preset_name, dtype="U64"),
        )
    _banner(
        "sim", sim_t0,
        f"reference obs bundle: wrote {n_total} files "
        f"({n_hardcoded} hardcoded + {n_prior_draws} prior) to {ref_dir}",
    )


def _write_test_shards_and_obs_bundle_xyz(
    root: Path,
    metadata: SimulationMetadata,
    ctx: SimulatorContext | DirectWishartContext,
    whitening: MatrixWhitening,
    zs: ZScore | None,
    test_cfg: TestShardsConfig,
    *,
    sim_chunk_size: int,
    opts: SimRunOptions,
    sim_t0: float,
    seed: int,
    jit_state: dict,
    glitch_rng: np.random.Generator | None = None,
) -> None:
    """Multi-channel sibling of `_write_test_shards_and_obs_bundle`.

    Outputs the same on-disk layout (`<root>/shards/test/test_000.npz` plus
    `<root>/reference/obs{i}.npz`) but with two adjustments:

    1. Test shards carry the preprocessed band-ordered 9-channel layout
       `(n, 9, n_cg)` float32 (`data_layout="matrix9_xyz"`). Whitening +
       9-channel + band-order have been applied; z-score has NOT, so the
       test shards remain comparable across runs that share a fiducial
       `theta_noise_ref` but differ in z-score statistics. (This mirrors
       the X-channel test shard's "post-log10, pre-z-score" semantics.)
    2. Obs files use DUAL STORAGE:
        - `x_raw` : (n_cg, 3, 3) **complex128**: raw coarse sample covariance,
          consumed by `reference/wishart.py`'s multi-channel Wishart
          loglikelihood for the eryn / dynesty reference posteriors.
          MUST stay complex128: complex64 quantization (~1e-7 of the element
          magnitude) is far coarser than the smallest eigenvalue of S on the
          rank-deficient bins, so the round-trip flips those bins to non-PSD
          and the Wishart loglik returns garbage there.
        - `x`     : (9, n_cg) float32 z-scored band-ordered preprocessed
          form: what the simformer trainer's posterior monitor feeds to
          the network. The auto channels are `log10 Re S_diag` of the
          whitened matrix; the cross channels are `Re/Im S_off` (`linear`)
          or the bounded complex coherence (`coherence`). float32 is fine
          here because we never run a 3x3 inverse on this representation.
       Single-channel obs files (X / A) keep the legacy single-key
       `x_raw` format; nothing in this function touches that path.
    """
    import jax

    from ..core.priors import sample_prior
    from ..core.reference_obs import (
        REFERENCE_PRESET_ORDER,
        hardcoded_obs_theta,
        obs_seed,
        prior_draw_obs_thetas,
    )

    n_cg = metadata.freq.n_cg
    n = max(1, int(test_cfg.n_samples))
    test_dir = root / "shards" / "test"
    test_dir.mkdir(parents=True, exist_ok=True)

    _banner("sim", sim_t0,
            f"test shards (xyz): simulating {n} samples, preprocessing to (9, n_cg) ...")
    rng_test = np.random.default_rng(seed + 31)
    thetas_test = sample_prior(metadata.schema, n, rng_test).astype(np.float32)
    test_key = jax.random.fold_in(jax.random.PRNGKey(seed + 31), 0)
    mbhb_test_active = (
        isinstance(ctx, SimulatorContext) and int(getattr(ctx, "mbhb_n_max", 0)) > 0
    )
    mbhb_test_rng = (
        np.random.default_rng(seed + _MBHB_TEST_SEED_OFFSET) if mbhb_test_active else None
    )
    latents_test = _draw_latents_for(
        metadata, _PERLINK_TEST_SEED_OFFSET, n, int(seed)
    )
    sim_out = _simulate_S_cg_chunked(
        thetas_test, ctx, test_key, sim_chunk_size,
        opts=opts, pacer=None, sim_t0=sim_t0, jit_state=jit_state,
        perlink_latents=latents_test,
        glitch_rng=(glitch_rng if isinstance(ctx, SimulatorContext) else None),
        t_obs_seconds=metadata.freq.t_obs_seconds,
        return_glitch_inputs=isinstance(ctx, SimulatorContext),
        schema=metadata.schema, theta_driven_glitch=_theta_driven_glitch(metadata),
        mbhb_rng=mbhb_test_rng,
        return_mbhb_inputs=mbhb_test_active,
        theta_driven_mbhb=_theta_driven_mbhb(metadata),
        snr_target_box=_snr_target_box(metadata), mbhb_snr_seed=int(seed),
    )
    (S_cg_test, gmask_test, gparams_test,
     mmask_test, mparams_test, msnr_test) = _unpack_sim_out(
        sim_out, have_glitch=isinstance(ctx, SimulatorContext),
        have_mbhb=mbhb_test_active,
    )
    u_banded_test = _decompose_S_cg_to_9channel_banded(
        S_cg_test, whitening, metadata.preprocessing.cross_channel_repr,
    )
    DatasetShard(
        theta=thetas_test, x=u_banded_test,
        seed=int(seed + 31), channel=metadata.channels,
        p_glitch_applied=metadata.glitch.effective_per_sample_probability(metadata.freq.t_obs_seconds),
        split="test",
        data_layout="matrix9_xyz",
        glitch_mask=gmask_test,
        glitch_params=gparams_test,
        mbhb_mask=mmask_test,
        mbhb_params=mparams_test,
        # SBC/TARP run off THIS shard, so the realised SNR has to travel
        # with it or those diagnostics cannot be stratified by transient loudness.
        mbhb_snr=msnr_test,
        # Likewise the per-link latents: the coordinates the network
        # marginalises rather than infers have to travel with it.
        perlink_latents=latents_test,
    ).save(test_dir / "test_000.npz")
    _banner("sim", sim_t0, f"test shards (xyz): wrote {test_dir / 'test_000.npz'}")

    # Reference obs bundle. Same dispatch semantics as the X-channel writer.
    ref_dir = root / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    n_hardcoded = max(0, int(test_cfg.n_hardcoded))
    n_prior_draws = max(0, int(test_cfg.n_prior_draws))
    _order = preset_order(test_cfg)
    if n_hardcoded > len(_order):
        raise ValueError(
            f"test_shards.n_hardcoded={n_hardcoded} exceeds the number of "
            f"hardcoded presets ({len(_order)}: {_order})."
        )
    n_total = n_hardcoded + n_prior_draws
    if n_total == 0:
        _banner("sim", sim_t0,
                "reference obs bundle (xyz): skipped (no hardcoded, no prior draws)")
        return
    _banner(
        "sim", sim_t0,
        f"reference obs bundle (xyz): writing {n_hardcoded} hardcoded + "
        f"{n_prior_draws} prior-draw obs ...",
    )
    prior_thetas = _obs_bundle_prior_thetas(test_cfg, metadata.schema, n_prior_draws, seed)
    theta_dim = metadata.schema.theta_dim
    node_id_xyz = _per_token_node_id_xyz(theta_dim, n_cg)

    # Glitch injection policy for the prior-draw obs (fine-grid only): when
    # enabled, draw glitches at the SAME per-sample Poisson rate as the
    # training shards so the prior-draw obs distribution matches what the
    # network was trained on. Hardcoded fiducials stay glitch-free regardless.
    # The fine-grid ctx carries the injector; direct-Wishart ctx does not (it
    # rejects glitches at build time), so we just skip injection on that path.
    # THETA-DRIVEN OBS GLITCHES. On the explicit-glitch run the glitch is a
    # FUNCTION of theta, so an observation whose glitch was drawn independently
    # would have a `theta_true` that does not describe its own data, and every
    # per-observation check on (log_dv, log_beta) (the corner overlays, the IS
    # weights, the L1/L2 agreement test) would be scored against the wrong
    # truth. The training and test-shard paths do the same (see
    # `_simulate_S_cg_chunked`'s `theta_driven_glitch`).
    #
    # Two consequences, both deliberate:
    #   * it applies to the HARDCODED observations too, not just the prior draws.
    #     Keeping the hardcoded obs clean is right when the glitch is
    #     marginalised (it makes the central Wishart a valid reference on them),
    #     but when theta CARRIES the glitch a clean observation makes theta_true
    #     a lie, and the reference for such a run is L1, which models the glitch
    #     anyway.
    #   * it ignores `glitch_on_prior_draws`. That knob chooses whether the
    #     observations sample the training glitch population; under
    #     `glitch.in_theta` the training population IS theta, so the choice is
    #     already made and honouring the knob would only let a config ask for a
    #     self-inconsistent bundle.
    obs_glitch_theta_driven = (
        isinstance(ctx, SimulatorContext)
        and ctx.glitch_n_max > 0
        and _theta_driven_glitch(metadata)
    )
    obs_glitch_active = obs_glitch_theta_driven or (
        isinstance(ctx, SimulatorContext)
        and ctx.glitch_n_max > 0
        and bool(test_cfg.glitch_on_prior_draws)
    )
    # Seed offset chosen disjoint from training (seed+257), bootstrap
    # (seed+4099), and test-shard (seed+31) RNGs so the obs bundle's glitch
    # draws don't shadow any other stream.
    obs_glitch_rng = (
        np.random.default_rng(seed + 7919) if obs_glitch_active else None
    )
    if obs_glitch_theta_driven:
        _banner("sim", sim_t0,
                "reference obs bundle (xyz): glitch.in_theta -> building EVERY obs's "
                "glitch from its OWN theta (exactly one per obs, hardcoded included), "
                "so theta_true describes the injected glitch")
    elif obs_glitch_active:
        lam = float(ctx.glitch_injector.rate_hz) * float(metadata.freq.t_obs_seconds)
        p_at_least_one = 1.0 - float(np.exp(-lam))
        _banner("sim", sim_t0,
                f"reference obs bundle (xyz): injecting glitches on prior-draw obs "
                f"at λ={lam:.3f} (P[N≥1]≈{p_at_least_one:.2%}); hardcoded obs stay clean")

    # MBHB policy, deliberately identical in shape to the glitch one above: the
    # hardcoded fiducials stay MBHB-free so the central-Wishart eryn reference is a
    # valid reference on them, and prior-draw obs inherit the training rate.
    obs_mbhb_active = (
        isinstance(ctx, SimulatorContext)
        and int(getattr(ctx, "mbhb_n_max", 0)) > 0
        and bool(getattr(test_cfg, "mbhb_on_prior_draws", False))
    )
    obs_mbhb_rng = (
        np.random.default_rng(seed + _MBHB_OBS_SEED_OFFSET) if obs_mbhb_active else None
    )
    if obs_mbhb_active:
        p_mbhb = metadata.mbhb.effective_per_sample_probability(
            metadata.freq.t_obs_seconds
        )
        _banner("sim", sim_t0,
                f"reference obs bundle (xyz): injecting MBHBs on prior-draw obs at "
                f"P[N>=1]~{p_mbhb:.2%}; hardcoded obs stay clean")

    # Shapes for the glitch metadata fields saved into every obs file (uniform
    # across hardcoded and prior-draw entries: readers don't have to branch).
    ####################################################################
    ###  PER-LINK LATENTS IN THE OBS BUNDLE. The hardcoded           ###
    ###  observations sit at the prior centre, so they get ZERO      ###
    ###  latents: the arm-symmetric point, which makes the           ###
    ###  classical reference (which pins the arm-antisymmetric       ###
    ###  directions at 0) EXACT on them. Prior-draw obs get real     ###
    ###  draws, so the marginalisation is actually exercised, and    ###
    ###  the drawn values are SAVED: they are part of the            ###
    ###  data-generating process, they are not in theta, and         ###
    ###  nothing can recover them afterwards.                        ###
    ####################################################################
    from ..core.parameters import perlink_latent_names
    obs_latent_names = perlink_latent_names(metadata.schema)
    obs_latents = (
        _draw_latents_for(metadata, _PERLINK_OBS_SEED_OFFSET, n_total, int(seed))
        if obs_latent_names else None
    )
    if obs_latents is not None and n_hardcoded > 0:
        obs_latents[:n_hardcoded] = 0.0
    glitch_n_max_save = int(ctx.glitch_n_max) if isinstance(ctx, SimulatorContext) else 0
    mbhb_n_max_save = (
        int(getattr(ctx, "mbhb_n_max", 0)) if isinstance(ctx, SimulatorContext) else 0
    )

    for i in range(n_total):
        if i < n_hardcoded:
            theta_i = np.asarray(
                hardcoded_obs_theta(metadata.schema, i, order=_order),
                dtype=np.float32,
            )
            preset_name = _order[i]
        else:
            theta_i = prior_thetas[i - n_hardcoded].astype(np.float32)
            preset_name = _obs_bundle_prior_name(test_cfg, i - n_hardcoded)
        key_i = jax.random.PRNGKey(_obs_bundle_seed(test_cfg, i))
        lat_i = (
            obs_latents[i][None, :] if obs_latents is not None
            else ("zero" if obs_latent_names else None)
        )
        # Default: no glitch on this obs (zero-padded metadata).
        gi_mask = np.zeros((1, max(glitch_n_max_save, 0)), dtype=np.bool_)
        gi_params = np.zeros((1, max(glitch_n_max_save, 0), 4), dtype=np.float64)
        mi_mask = np.zeros((1, max(mbhb_n_max_save, 0)), dtype=np.bool_)
        mi_params = np.zeros(
            (1, max(mbhb_n_max_save, 0), N_MBHB_PARAMS), dtype=np.float64
        )
        mbhb_dz_obs = None
        mbhb_snr_obs = 0.0
        if obs_mbhb_active and i >= n_hardcoded:
            mi = ctx.mbhb_injector.sample_params(
                obs_mbhb_rng, 1, metadata.freq.t_obs_seconds,
            )
            mi_mask = np.asarray(mi.mask, dtype=np.bool_)
            mi_params = np.asarray(mi.params, dtype=np.float64)
            mbhb_dz_obs = ctx.mbhb_injector.delta_z_batch(mi)
            # Same SNR-targeted rescaling as the training stream, against
            # THIS obs's own theta. Skipping it here would put differently-normalised
            # transients in the obs bundle than in training.
            _box = _snr_target_box(metadata)
            if _box is not None:
                from .mbhb import MBHBInputs as _MBHBInputs
                from .mbhb import draw_target_snrs, rescale_delta_z_to_target_snr
                _mi_live = _MBHBInputs(mask=mi_mask.copy(), params=mi_params.copy())
                _tgt = draw_target_snrs(
                    np.random.default_rng(
                        np.random.SeedSequence(
                            [int(seed) + _MBHB_OBS_SEED_OFFSET, 3, int(i)]
                        )
                    ),
                    1, _box[0], _box[1], _box[2],
                )
                mbhb_dz_obs, _snr_obs, _ = rescale_delta_z_to_target_snr(
                    mbhb_dz_obs, _mi_live, theta_i[None, :].astype(np.float64),
                    ctx, _tgt,
                )
                mi_params = np.asarray(_mi_live.params, dtype=np.float64)
                mbhb_snr_obs = float(_snr_obs[0])
        if isinstance(ctx, DirectWishartContext):
            S_cg_obs = np.asarray(
                simulate_batch_direct_wishart_jax(key_i, theta_i[None, :], ctx)
            )[0]
        else:
            # Fine-grid path. Hardcoded fiducials stay glitch-free so eryn /
            # dynesty have a well-defined reference posterior to compare the
            # simformer against. Prior-draw obs inherit the training-time
            # glitch rate when `glitch_on_prior_draws=True`, so the simformer
            # is benchmarked across both clean and contaminated obs.
            if obs_glitch_active and (obs_glitch_theta_driven or i >= n_hardcoded):
                if obs_glitch_theta_driven:
                    # EXACTLY ONE glitch, its (log_dv, beta) read straight from
                    # this obs's own theta, so theta_true is the truth. tau is
                    # NOT in theta (it cancels identically in the modulus
                    # statistic) so it is drawn here and marginalised, exactly as
                    # the training path does.
                    from .glitch import glitch_inputs_from_theta
                    gi = glitch_inputs_from_theta(
                        metadata.schema, theta_i[None, :].astype(np.float64),
                        metadata.freq.t_obs_seconds, obs_glitch_rng,
                    )
                else:
                    gi = ctx.glitch_injector.sample_params(
                        obs_glitch_rng, 1, metadata.freq.t_obs_seconds,
                    )
                gi_mask = np.asarray(gi.mask, dtype=np.bool_)
                gi_params = np.asarray(gi.params, dtype=np.float64)
                S_cg_obs = np.asarray(
                    simulate_batch_jax(
                        key_i, theta_i[None, :], ctx, glitch_inputs=(gi_mask, gi_params),
                        mbhb_delta_z=mbhb_dz_obs, perlink_latents=lat_i,
                    )
                )[0].astype(np.complex128)
            else:
                # NOTE: `mbhb_delta_z` MUST be passed here too. MBHB runs have
                # glitches disabled, so EVERY obs takes this branch and omitting it
                # would silently drop the transient from the whole obs bundle.
                S_cg_obs = np.asarray(
                    simulate_batch_jax(
                        key_i, theta_i[None, :], ctx, mbhb_delta_z=mbhb_dz_obs,
                        perlink_latents=lat_i,
                    )
                )[0].astype(np.complex128)
        # Keep complex128 for the eryn loglik: complex64 element-wise
        # quantization (~1e-7 of the element magnitude) is far coarser than
        # the smallest eigenvalue on the rank-deficient bins, so a round-trip
        # flips it negative there and the Wishart loglik returns garbage (it
        # peaks at the prior wall instead of theta_true).
        x_raw = S_cg_obs.astype(np.complex128)        # for eryn

        # Network-side input: prewhiten -> 9-channel -> band-order -> z-score
        u_banded = _decompose_S_cg_to_9channel_banded(
            S_cg_obs[None, :, :, :], whitening,
            metadata.preprocessing.cross_channel_repr,
        )                                             # (1, 9, n_cg) float32
        if zs is not None:
            joint = _preprocess_joint_xyz(theta_i[None, :], S_cg_obs[None, :, :, :],
                                          metadata, whitening)
            joint_z = zs(joint, node_id_xyz)
            # Strip theta back off; x is the data-block portion reshaped to (9, n_cg).
            x_z = np.asarray(joint_z[..., theta_dim:]).reshape(9, n_cg).astype(np.float32)
        else:
            x_z = u_banded[0].astype(np.float32)

        glitch_any = bool(gi_mask.any()) if gi_mask.size > 0 else False
        mbhb_any = bool(mi_mask.any()) if mi_mask.size > 0 else False
        np.savez(
            ref_dir / f"obs{i}.npz",
            theta_true=theta_i,
            x_raw=x_raw,
            x=x_z,
            obs_seed=np.int64(_obs_bundle_seed(test_cfg, i)),
            preset=np.array(preset_name, dtype="U64"),
            data_layout=np.array("matrix9_xyz", dtype="U32"),
            # Ground-truth glitch metadata (zero-padded for hardcoded / clean
            # obs). `glitch_active` is the single-bool stratifier downstream
            # readers (posterior monitor, diagnostics, MCMC-vs-simformer
            # comparison) should branch on; `glitch_mask` / `glitch_params`
            # carry the actual Poisson draw + per-slot (τ, log Δv̇, β, mosa_id).
            glitch_active=np.bool_(glitch_any),
            glitch_mask=gi_mask[0],
            glitch_params=gi_params[0],
            # Same contract for the MBHB: `mbhb_active` is the stratifier, and
            # `mbhb_params` carries the 11-column draw
            # (mbhb_waveform.MBHB_PARAM_NAMES).
            mbhb_active=np.bool_(mbhb_any),
            mbhb_mask=mi_mask[0],
            mbhb_params=mi_params[0],
            # The REALISED standard matched-filter SNR of this obs's
            # transient against its own total stochastic covariance (0 when absent).
            # Stored so diagnostics can stratify on loudness without recomputing a
            # waveform, and so the SNR that was actually injected is on the record.
            mbhb_snr=np.float64(mbhb_snr_obs),
            # The per-link coordinates this obs was SIMULATED with
            # but whose posterior the network marginalises. Empty array when the
            # schema declares none. Zero on the hardcoded fiducials by design.
            perlink_latents=(
                np.asarray(obs_latents[i], dtype=np.float64)
                if obs_latents is not None else np.zeros(0, dtype=np.float64)
            ),
            perlink_latent_names=np.array(list(obs_latent_names), dtype="U32"),
        )
    _banner(
        "sim", sim_t0,
        f"reference obs bundle (xyz): wrote {n_total} files "
        f"({n_hardcoded} hardcoded + {n_prior_draws} prior) to {ref_dir}",
    )


def _run_eryn_reference(
    root: Path,
    metadata: SimulationMetadata,
    ery_cfg: EryRunConfig,
    *,
    sim_t0: float,
    orbits_root: Path,
    obs_indices: list[int] | None = None,
    skip_existing: bool = True,
    sim_ctx_for_eryn: Any = None,
) -> None:
    """Run eryn PT-MCMC on the first `n_obs` reference obs files.

    Writes `<root>/reference/posterior_mcmc_obs<i>.npz` next to each
    `obs<i>.npz`. Skips obs whose posterior already exists (resume; disable
    with `skip_existing=False` to overwrite).

    Obs selection: obs files are ordered by the INTEGER index parsed from the
    filename, NOT lexicographically (which would put obs10 before obs2).
    `obs_indices` (the config's `eryn.obs_indices`, or
    `cli/reference_mcmc.py --obs`, which wins) bypasses the first-n_obs rule
    and runs exactly the given indices.

    The reference loglikelihood is built ONCE outside the per-obs loop: its
    JIT compile (and the coarse-grid backgrounds model build) amortise across
    all obs. The closure dispatches single-channel vs multi-channel
    internally based on `metadata.channels`.

    Failures on individual obs are logged and don't abort the loop: eryn
    occasionally trips on degenerate priors / low-walker chains, and we want
    the rest of the obs to still produce posteriors.
    """
    from ..reference.runners import build_eryn_moves, run_eryn_mcmc
    from ..reference.wishart import build_reference_loglikelihood
    from ..reference.wishart_segmented import build_segmented_eryn_loglikelihood
    # Import-light module (stdlib + numpy at module scope): shared with the
    # standalone eryn CLI and the CPU unit tests. See obs_index_from_path.
    from ..cli.diagnostics import obs_index_from_path, sort_obs_files_numeric

    if metadata.reference.likelihood == "background_with_glitch_marginalized":
        _banner(
            "ery", sim_t0,
            "reference.likelihood=background_with_glitch_marginalized (L2) is not produced "
            "by the offline eryn pass (it needs the retained fine d_f + a fixed glitch x0); "
            "skip. Build it post-hoc with "
            "reference.marginal_wishart.build_l2_marginal_loglikelihood.",
        )
        return

    # Built ONCE, outside the per-obs loop: `gaussian_flat` inverts nothing but
    # it does allocate a (theta_dim, theta_dim) covariance, and more importantly
    # a bad `moves:` block must fail before any chain starts rather than on the
    # first observation. None (the default) reproduces eryn's own move set.
    _eryn_moves = build_eryn_moves(
        getattr(ery_cfg, "moves", None), metadata.schema,
    )
    if _eryn_moves is not None:
        _banner("ery", sim_t0, f"eryn moves: {[type(m).__name__ for m, _ in _eryn_moves]}")

    ref_dir = root / "reference"
    if not ref_dir.exists():
        _banner("ery", sim_t0, f"reference dir {ref_dir} missing; skip")
        return
    obs_files = sort_obs_files_numeric(ref_dir.glob("obs[0-9]*.npz"))
    if not obs_files:
        _banner("ery", sim_t0, f"no obs files under {ref_dir}; skip")
        return
    # The config's `eryn.obs_indices`, when the caller did not name indices
    # itself. Resolved HERE rather than in each of the four call sites so the
    # writers' blocking eryn pass, the online producer's Phase A and the
    # standalone CPU CLI all honour it identically. An explicit `--obs` still
    # wins.
    cfg_obs_indices = getattr(ery_cfg, "obs_indices", None)
    if obs_indices is None and cfg_obs_indices:
        cfg_obs_indices = [int(i) for i in cfg_obs_indices]
        if len(set(cfg_obs_indices)) != len(cfg_obs_indices):
            raise ValueError(
                f"eryn.obs_indices has repeated entries: {cfg_obs_indices}. "
                "Each observation is run once (existing posteriors are skipped), "
                "so a duplicate silently does nothing."
            )
        if int(ery_cfg.n_obs) != len(cfg_obs_indices):
            raise ValueError(
                f"eryn.n_obs is {int(ery_cfg.n_obs)} but eryn.obs_indices names "
                f"{len(cfg_obs_indices)} observations ({cfg_obs_indices}). "
                "Set n_obs to that length: two sources of truth for which "
                "observations ran is how a chain bundle ends up not being the "
                "bundle its config describes."
            )
        obs_indices = cfg_obs_indices
        _banner(
            "ery", sim_t0,
            f"eryn.obs_indices={cfg_obs_indices} (overrides the first-n_obs rule)",
        )
    if obs_indices is not None:
        by_idx = {obs_index_from_path(p): p for p in obs_files}
        missing = sorted(set(int(i) for i in obs_indices) - set(by_idx))
        if missing:
            _banner(
                "ery", sim_t0,
                f"requested obs indices {missing} have no obs<i>.npz under "
                f"{ref_dir}; dropping them",
            )
        run_files = [by_idx[int(i)] for i in obs_indices if int(i) in by_idx]
    else:
        run_files = obs_files[: max(0, min(int(ery_cfg.n_obs), len(obs_files)))]
    n_run = len(run_files)
    if n_run == 0:
        _banner("ery", sim_t0, "n_obs=0 (or no requested obs present); eryn pass disabled")
        return

    _banner(
        "ery", sim_t0,
        f"building coarse-grid reference loglikelihood "
        f"(likelihood={metadata.reference.likelihood}, channels={metadata.channels}, "
        f"n_cg={metadata.freq.n_cg}) ...",
    )
    t0 = time.time()
    is_segmented = bool(metadata.segments.enabled)
    if is_segmented:
        # The segmented likelihood sums over the `n_seg` chunks but reduces per
        # BLOCK: the chunks of a block share one `C_bar`, so their `S` are
        # summed before the inverse (`n_block` inversions per evaluation, not
        # `n_seg`). `presence` is inferred from `x_obs` inside the closure so
        # one compiled function serves every obs in the bundle, gapped or not.
        loglike, bundle = build_segmented_eryn_loglikelihood(
            metadata, orbits_root, ctx=sim_ctx_for_eryn,
        )
        _banner(
            "ery", sim_t0,
            f"segmented loglik built in {time.time()-t0:.1f}s "
            f"(n_seg={bundle.n_seg} n_block={bundle.n_block} n_cg={bundle.n_cg}, "
            f"N_j in [{int(bundle.n_per_bin.min())}, {int(bundle.n_per_bin.max())}])",
        )
    else:
        loglike, bundle = build_reference_loglikelihood(
            metadata, orbits_root, likelihood=metadata.reference.likelihood,
        )
        _banner(
            "ery", sim_t0,
            f"loglik built in {time.time()-t0:.1f}s "
            f"(k_seg per cg bin: min={int(bundle.k_seg.min())} "
            f"mean={int(bundle.k_seg.mean())} max={int(bundle.k_seg.max())})",
        )

    _banner(
        "ery", sim_t0,
        f"running eryn on {n_run}/{len(obs_files)} obs files "
        f"(walkers={ery_cfg.n_walkers}, temps={ery_cfg.n_temps}, "
        f"steps={ery_cfg.n_steps}, burn={ery_cfg.burn_in})",
    )
    for k, obs_path in enumerate(run_files):
        # obs filename pattern: obs<i>.npz (no underscore); align posterior name to it.
        stem = obs_path.stem  # "obs5"
        obs_idx = obs_index_from_path(obs_path)
        out_path = ref_dir / f"posterior_mcmc_{stem}.npz"
        if out_path.exists():
            if skip_existing:
                _banner("ery", sim_t0, f"  [{k+1}/{n_run}] {stem}: posterior exists; skip")
                continue
            _banner(
                "ery", sim_t0,
                f"  [{k+1}/{n_run}] {stem}: posterior exists; OVERWRITING (skip_existing=False)",
            )
        with np.load(obs_path, allow_pickle=False) as npz:
            x_obs = np.asarray(npz["x_raw"])
            theta_true = (
                np.asarray(npz["theta_true"], dtype=np.float32)
                if "theta_true" in npz.files else None
            )
        t_obs = time.time()
        try:
            ps = run_eryn_mcmc(
                metadata.schema, loglike, x_obs,
                n_walkers=int(ery_cfg.n_walkers),
                n_temps=int(ery_cfg.n_temps),
                n_steps=int(ery_cfg.n_steps),
                burn_in=int(ery_cfg.burn_in),
                # Decorrelate across obs. Keyed on the obs INDEX (not the loop
                # position) so an explicit `obs_indices` fill-in pass draws the
                # same chain seed the default first-n_obs pass would have used.
                # On the default path this is `seed + k` (obs files are
                # contiguous 0..N-1 after the numeric sort).
                seed=int(ery_cfg.seed) + int(obs_idx),
                source_label="wishart-mcmc",
                progress=False,
                # Full sampler state beside the posterior, named after the same
                # obs stem so the two are unambiguously paired.
                backend_path=(
                    ref_dir / f"eryn_backend_{stem}.h5"
                    if bool(getattr(ery_cfg, "save_backend", True)) else None
                ),
                backend_compression=getattr(ery_cfg, "backend_compression", "gzip"),
                # Both default to None = eryn's own defaults. Built ONCE outside
                # the loop.
                tempering_kwargs=getattr(ery_cfg, "tempering_kwargs", None),
                moves=_eryn_moves,
                # Truth-start (opt-in). `theta_true` is read from this obs file
                # a few lines above; when it is missing we fall back to the
                # prior start rather than guessing, and say so.
                init_theta=(
                    theta_true
                    if (bool(getattr(ery_cfg, "init_at_truth", False))
                        and theta_true is not None)
                    else None
                ),
                init_scale=float(getattr(ery_cfg, "init_scale", 0.1)),
            )
        except Exception as exc:  # noqa: BLE001
            _banner(
                "ery", sim_t0,
                f"  [{k+1}/{n_run}] {stem}: FAILED ({type(exc).__name__}: {exc}); skip",
            )
            continue
        ####################################################################
        ###  THINNING. Applied to the (n_steps, n_walkers, dim) chain      ###
        ###  BEFORE flattening: `run_eryn_mcmc` returns the flattened      ###
        ###  array, so striding it directly would interleave walkers       ###
        ###  instead of subsampling steps.                                 ###
        ####################################################################
        _thin = max(1, int(getattr(ery_cfg, "thin", 1)))
        if _thin > 1 and ps.theta is not None:
            _w = int(ery_cfg.n_walkers)
            _tot, _dim = ps.theta.shape
            if _tot % _w == 0:
                _chain = ps.theta.reshape(_tot // _w, _w, _dim)[::_thin]
                ps.theta = _chain.reshape(-1, _dim)
                if getattr(ps, "log_prob", None) is not None and \
                        np.asarray(ps.log_prob).size == _tot:
                    ps.log_prob = np.asarray(ps.log_prob).reshape(
                        _tot // _w, _w)[::_thin].reshape(-1)
                ps.extras["thin"] = _thin
            else:
                ps.extras["thin_skipped"] = (
                    f"chain length {_tot} is not a multiple of n_walkers {_w}"
                )
        # Attach obs metadata so diagnostics overlays can tie posteriors back to obs.
        if theta_true is not None:
            ps.theta_true = theta_true
        if x_obs.dtype.kind == "f":  # contract is float32; complex multi-channel obs go to extras.
            ps.x_obs = x_obs.astype(np.float32)
        ps.extras.update({
            "obs_file": str(obs_path.name),
            "wallclock_s": float(time.time() - t_obs),
            "channels": str(metadata.channels),
        })
        ps.save(out_path)
        # Surface acceptance in the run log: a reference posterior whose chain
        # barely moved should be caught while the run is still going, not months
        # later from a re-derivation. The WORST per-move cold acceptance is the
        # number that matters (the global aggregate hides a dead move), and the
        # backend size is only mentioned when a backend was actually written.
        moves = ps.extras.get("accept_moves") or {}
        cold = {k: v["cold"] for k, v in moves.items() if "cold" in v}
        acc = min(cold.values()) if cold else ps.extras.get("accept_global_cold_mean")
        swp = ps.extras.get("swap_accept_mean")
        nb = ps.extras.get("backend_bytes")
        health = ""
        if acc is not None:
            worst = min(cold, key=cold.get) if cold else "global"
            health = f", accept(worst move: {worst}) {acc:.3f}"
            if swp is not None:
                health += f", swap {swp:.3f}"
            health += f", tau {ps.extras.get('tau_max', float('nan')):.1f}"
        if nb:
            health += f", backend {nb / 2**30:.2f} GB"
        _banner(
            "ery", sim_t0,
            f"  [{k+1}/{n_run}] {stem}: wrote {out_path.name} "
            f"({ps.theta.shape[0]:,} samples, {time.time()-t_obs:.1f}s{health})",
        )
    _banner("ery", sim_t0, f"eryn pass done ({n_run} obs)")


def generate_and_save_dataset(
    root: str | Path,
    metadata: SimulationMetadata,
    n_samples: int,
    split: str = "train",
    shard_size: int = 1024,
    seed: int = 0,
    orbits_root: str | Path | None = None,
    sim_chunk_size: int | None = None,
    opts: SimRunOptions | None = None,
    checks_cfg: ChecksConfig | None = None,
    test_shards_cfg: TestShardsConfig | None = None,
    eryn_cfg: EryRunConfig | None = None,
) -> int:
    # Dispatch. Direct-coarse-Wishart routes through the XYZ orchestrator (with
    # `sim_kind='direct_coarse_wishart'`). Fine-Cholesky with multi-channel
    # XYZ/AET also routes through the XYZ orchestrator (with
    # `sim_kind='fine_cholesky_coarse_grain'`) so it reuses the same
    # MatrixWhitening / preprocessing / shard layout while drawing samples on
    # the fine grid. Glitches require the fine-grid branch (the Wishart branch
    # rejects them in build_direct_wishart_context).
    # The segmented / nonstationary layouts get their own orchestrator (see its
    # module note). Keyed on the SEGMENT config rather than on `draw_method` so
    # a mis-set draw_method cannot silently route a segmented config into the
    # single-chunk writer, which would produce shards of the right dtype and
    # the wrong physics. `validate_segments()` (first statement of the
    # segmented orchestrator) is what enforces the draw_method pairing, in
    # both directions.
    if metadata.segments.enabled:
        return _generate_and_save_dataset_segmented(
            root=root, metadata=metadata, n_samples=n_samples, split=split,
            shard_size=shard_size, seed=seed, orbits_root=orbits_root,
            sim_chunk_size=sim_chunk_size, opts=opts, checks_cfg=checks_cfg,
            test_shards_cfg=test_shards_cfg, eryn_cfg=eryn_cfg,
        )
    # DEPRECATED (2026-11-06): `simulator.draw_method: direct_coarse_wishart`; last used
    # by run23; known issues: none recorded. See DEPRECATED.md.
    if metadata.simulator_draw_method == "direct_coarse_wishart":
        return _generate_and_save_dataset_xyz(
            root=root, metadata=metadata, n_samples=n_samples, split=split,
            shard_size=shard_size, seed=seed, orbits_root=orbits_root,
            sim_chunk_size=sim_chunk_size, opts=opts, checks_cfg=checks_cfg,
            test_shards_cfg=test_shards_cfg, eryn_cfg=eryn_cfg,
            sim_kind="direct_coarse_wishart",
        )
    if metadata.channels in ("XYZ", "AET"):
        return _generate_and_save_dataset_xyz(
            root=root, metadata=metadata, n_samples=n_samples, split=split,
            shard_size=shard_size, seed=seed, orbits_root=orbits_root,
            sim_chunk_size=sim_chunk_size, opts=opts, checks_cfg=checks_cfg,
            test_shards_cfg=test_shards_cfg, eryn_cfg=eryn_cfg,
            sim_kind="fine_cholesky_coarse_grain",
        )
    return _generate_and_save_dataset_fine_cholesky(
        root=root, metadata=metadata, n_samples=n_samples, split=split,
        shard_size=shard_size, seed=seed, orbits_root=orbits_root,
        sim_chunk_size=sim_chunk_size, opts=opts, checks_cfg=checks_cfg,
        test_shards_cfg=test_shards_cfg, eryn_cfg=eryn_cfg,
    )


def _generate_and_save_dataset_fine_cholesky(
    root: str | Path,
    metadata: SimulationMetadata,
    n_samples: int,
    split: str = "train",
    shard_size: int = 1024,
    seed: int = 0,
    orbits_root: str | Path | None = None,
    sim_chunk_size: int | None = None,
    opts: SimRunOptions | None = None,
    checks_cfg: ChecksConfig | None = None,
    test_shards_cfg: TestShardsConfig | None = None,
    eryn_cfg: EryRunConfig | None = None,
) -> int:
    """Generate `n_samples` (theta, x) pairs and write to `<root>/shards/<split>/`.

    `sim_chunk_size` is the **simulator-side** JIT batch: the live
    `(B, n_fine, 3, 3)` Cholesky tensor scales with this, so on a long
    observation over a wide band only a small chunk fits on one GPU.
    `shard_size` is the disk-granularity / trainer-batch knob and must be a
    multiple of `sim_chunk_size`. Default: `sim_chunk_size = shard_size` (one
    JIT call per shard); the bootstrap pass is chunked either way, so a large
    `n_bootstrap` never needs one `n_bootstrap`-wide call.

    Returns the total number of samples on disk after this call. Shards are
    written pre-normalized per `metadata.preprocessing`; z-score stats are
    persisted to `<root>/zscore_stats.npz`.
    """
    import jax

    sim_chunk_size = int(sim_chunk_size) if sim_chunk_size is not None else int(shard_size)
    if sim_chunk_size <= 0:
        raise ValueError(f"sim_chunk_size must be positive, got {sim_chunk_size}")
    if shard_size % sim_chunk_size != 0:
        raise ValueError(
            f"shard_size ({shard_size}) must be a multiple of sim_chunk_size "
            f"({sim_chunk_size}) — keeps the simulator JIT cache stable and "
            "avoids partial-chunk recompiles."
        )

    sim_t0 = time.time()
    if opts is None:
        opts = SimRunOptions()
    jit_state: dict = {"announced": False}

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    orbits_root = Path(orbits_root) if orbits_root is not None else root

    _banner("sim", sim_t0,
            f"config: theta_dim={metadata.schema.theta_dim}  channels={metadata.channels}  "
            f"tdi={metadata.tdi_gen}  n_cg={metadata.freq.n_cg}")
    _banner("sim", sim_t0,
            f"freq grid: f=[{metadata.freq.f_min:g}, {metadata.freq.f_max:g}] Hz  "
            f"T_obs={metadata.freq.t_obs_seconds:g}s  n_fine={metadata.freq.n_fine}")
    if opts.print_chunk_memory:
        nf = (
            int(metadata.freq.n_fine)
            if metadata.freq.n_fine is not None
            else int(round((metadata.freq.f_max - metadata.freq.f_min) * metadata.freq.t_obs_seconds))
        )
        chol_bytes = sim_chunk_size * nf * 9 * 16
        _banner("sim", sim_t0,
                f"Cholesky tensor (per chunk): chunk={sim_chunk_size} × n_fine={nf} × 9 × 16B = {_fmt_bytes(chol_bytes)}")

    # Metadata sidecar (overwritten on each call: the simulator config is
    # authoritative). Existing shards are NOT checked against it, so a changed
    # config needs a fresh root.
    write_metadata_sidecar(root, metadata)

    # Build models + context + reference PSD (cold path, idempotent).
    _banner("sim", sim_t0, "building noise/signal models (templates) ...")
    models = make_noise_signal_models(metadata, orbits_root=orbits_root)
    _banner("sim", sim_t0, "building simulator context ...")
    ctx = build_simulator_context_from_models(models, metadata)
    ref_path = root / "ref_log_psd.npy"
    if ref_path.exists():
        _banner("sim", sim_t0, f"loaded ref_log_psd from {ref_path.name}")
        ref_log_psd = load_reference_log_psd(ref_path)
    else:
        _banner("sim", sim_t0, "computing reference log PSD on coarse grid ...")
        ref_log_psd = compute_reference_log_psd_coarse(
            models, metadata.freq, metadata.channels
        )
        save_reference_log_psd(ref_path, ref_log_psd)

    # Free-disk sanity.
    if opts.free_disk_check:
        try:
            usage = shutil.disk_usage(root)
            est_bytes = n_samples * (metadata.schema.theta_dim + metadata.freq.n_cg) * 4
            _banner("sim", sim_t0,
                    f"disk: free={_fmt_bytes(usage.free)} / "
                    f"required~={_fmt_bytes(est_bytes)} (uncompressed)")
        except OSError:
            pass

    # Resume accounting.
    shard_dir = root / "shards" / split
    shard_dir.mkdir(parents=True, exist_ok=True)
    existing_shards = sorted(shard_dir.glob("*.npz"))
    start_shard = len(existing_shards)
    start_sample = start_shard * shard_size

    if start_sample >= n_samples:
        return start_sample

    rng = np.random.default_rng(seed)
    # Split the master key into independent streams for the bootstrap pass and
    # the main shard-writing loop. Without the split, the bootstrap-recycled
    # shards (keyed by chunk index) would collide with the main loop's
    # per-shard keys (keyed by shard_idx) once chunked.
    key_master = jax.random.PRNGKey(seed + 17)
    key_boot, key_loop = jax.random.split(key_master, 2)

    # Bootstrap: compute z-score stats if missing (fresh run), else load.
    stats_path = root / ZSCORE_STATS_FILENAME
    pp = metadata.preprocessing
    theta_dim = metadata.schema.theta_dim

    bootstrap_theta: np.ndarray | None = None
    bootstrap_x: np.ndarray | None = None
    bootstrap_gmask: np.ndarray | None = None
    bootstrap_gparams: np.ndarray | None = None
    if stats_path.exists():
        zs, _ = _load_zscore_stats(stats_path, theta_dim=theta_dim)
    else:
        if start_shard > 0:
            raise RuntimeError(
                f"Shards exist in {shard_dir} but {ZSCORE_STATS_FILENAME} is "
                "missing — refusing to resume because new stats would be "
                "inconsistent with the existing shards. Delete the shards to "
                "regenerate from scratch, or restore the zscore_stats.npz file."
            )
        _banner("sim", sim_t0, f"bootstrap z-score pass: n={pp.n_bootstrap} ...")
        boot_glitch_rng = (
            np.random.default_rng(seed + 4099) if ctx.glitch_n_max > 0 else None
        )
        zs, _, bootstrap_theta, bootstrap_x, bootstrap_gmask, bootstrap_gparams = (
            _bootstrap_zscore(
                metadata, ctx, ref_log_psd, rng, key_boot, pp.n_bootstrap, sim_chunk_size,
                opts=opts, sim_t0=sim_t0, jit_state=jit_state,
                glitch_rng=boot_glitch_rng,
            )
        )
        _save_zscore_stats(stats_path, zs, _per_token_node_id(theta_dim, metadata.freq.n_cg))

    # Reseed the numpy prior rng to match what we'd have drawn up to start_sample.
    # This ensures resume-from-partial produces the same thetas as a fresh run.
    # sample_prior is deterministic in (rng, n) → we can forward exactly as-is.
    if start_sample > 0:
        # Forward the rng past the bootstrap + any already-written shards.
        # Bootstrap draws n_bootstrap first (at fresh-run seed), then shards.
        # On resume the bootstrap pass is skipped (stats loaded), so we only
        # advance by `start_sample`, which matches the fresh-run pattern where
        # bootstrap theta is recycled into the first shards (see below).
        _ = sample_prior(metadata.schema, start_sample, rng)

    sample_idx = start_sample
    shard_idx = start_shard

    # Per-shard checksum manifest is opt-in via checks_cfg; the hook
    # appends a JSONL row inside `_apply_zscore_and_save` so the manifest
    # tracks every shard as it's written (resume-friendly: we open in append
    # mode every time).
    checksums_jsonl_path: Path | None = None
    if checks_cfg is not None and checks_cfg.enabled and checks_cfg.shard_checksum_manifest:
        checksums_jsonl_path = root / "checks" / "checksums.jsonl"
        checksums_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def _apply_zscore_and_save(
        thetas_raw: np.ndarray, x_raw: np.ndarray, this_shard_idx: int,
        glitch_mask: np.ndarray | None = None,
        glitch_params: np.ndarray | None = None,
    ) -> None:
        shard = pack_normalized_shard(
            thetas_raw, x_raw, metadata, ref_log_psd=ref_log_psd, zs=zs,
            seed=seed, split=split,
            glitch_mask=glitch_mask, glitch_params=glitch_params,
        )
        shard.validate(metadata)
        shard_path = shard_dir / f"{this_shard_idx:06d}.npz"
        shard.save(shard_path)
        if checksums_jsonl_path is not None:
            row = check_shard_checksum(shard_path, shard.theta, shard.x)
            with checksums_jsonl_path.open("a") as f:
                f.write(json.dumps(row) + "\n")

    # If we just ran the bootstrap, recycle those samples as the first shards
    # (saves one redundant simulation batch of n_bootstrap).
    if bootstrap_theta is not None:
        bn = bootstrap_theta.shape[0]
        written = 0
        while written < bn and sample_idx < n_samples:
            this_size = min(shard_size, bn - written, n_samples - sample_idx)
            th = bootstrap_theta[written:written + this_size]
            xs = bootstrap_x[written:written + this_size]
            gm_slice = (
                None if bootstrap_gmask is None
                else bootstrap_gmask[written:written + this_size]
            )
            gp_slice = (
                None if bootstrap_gparams is None
                else bootstrap_gparams[written:written + this_size]
            )
            _apply_zscore_and_save(th, xs, shard_idx, gm_slice, gp_slice)
            written += this_size
            sample_idx += this_size
            shard_idx += 1
        # Advance the numpy prior rng past the bootstrap thetas so subsequent
        # shards use fresh draws. `sample_prior` already advanced the rng
        # inside `_bootstrap_zscore`; the main loop just keeps going.

    if sample_idx < n_samples:
        _banner("sim", sim_t0,
                f"main shard loop: writing shards {shard_idx}.. ({n_samples - sample_idx} samples remaining)")
    shard_pacer = Pacer(
        total=n_samples, tag="shards", every_seconds=opts.pacer_every_seconds,
    )
    shard_pacer.t0 = sim_t0
    shard_pacer._done = sample_idx  # pre-credit any bootstrap-recycled shards
    glitch_rng_main = (
        np.random.default_rng(seed + 257) if ctx.glitch_n_max > 0 else None
    )
    while sample_idx < n_samples:
        this_shard = min(shard_size, n_samples - sample_idx)
        thetas = sample_prior(metadata.schema, this_shard, rng).astype(np.float32)
        shard_key = jax.random.fold_in(key_loop, shard_idx)
        sim_out = _simulate_chunked(
            thetas, ctx, shard_key, sim_chunk_size,
            opts=opts, pacer=None, sim_t0=sim_t0, jit_state=jit_state,
            glitch_rng=glitch_rng_main,
            t_obs_seconds=metadata.freq.t_obs_seconds,
            return_glitch_inputs=(glitch_rng_main is not None),
            schema=metadata.schema, theta_driven_glitch=_theta_driven_glitch(metadata),
        )
        if isinstance(sim_out, tuple):
            x, gmask, gparams = sim_out
        else:
            x, gmask, gparams = sim_out, None, None
        _apply_zscore_and_save(thetas, x, shard_idx, gmask, gparams)
        sample_idx += this_shard
        shard_idx += 1
        shard_pacer.tick(this_shard)

    _banner("sim", sim_t0, f"done: wrote {sample_idx} samples to {root}")

    # Opt-in raw test shards + canonical obs bundle. Must run BEFORE
    # the checks orchestrator so that `theta_marginal_histograms` can pick up
    # the test split too.
    if test_shards_cfg is not None and test_shards_cfg.enabled:
        _write_test_shards_and_obs_bundle(
            root, metadata, ctx, test_shards_cfg,
            sim_chunk_size=sim_chunk_size, opts=opts, sim_t0=sim_t0,
            seed=seed, jit_state=jit_state,
        )

    # Opt-in physics/data checks. The orchestrator inspects the
    # ChecksConfig and dispatches the enabled wrappers; passes the
    # bootstrap (theta, x) through so `check_zscore_convergence` doesn't
    # re-simulate. `sim_chunk_size` flows through so the gaussianity check
    # batches `simulate_batch_jax` calls at the same memory budget the
    # main loop already validated.
    if checks_cfg is not None and checks_cfg.enabled:
        run_post_sim_checks(
            root, metadata, ctx, models,
            bootstrap_theta=bootstrap_theta, bootstrap_x=bootstrap_x,
            cfg=checks_cfg, sim_t0=sim_t0,
            sim_chunk_size=sim_chunk_size,
        )

    # Opt-in eryn reference posterior pass. Runs after all shards + obs bundle
    # + checks are persisted so it's restart-safe and can be re-run
    # independently. Builds its own coarse-grid models: it does NOT reuse the
    # fine-grid `models`/`ctx` here.
    if eryn_cfg is not None and eryn_cfg.enabled:
        _run_eryn_reference(
            root, metadata, eryn_cfg,
            sim_t0=sim_t0, orbits_root=Path(orbits_root) if orbits_root else root,
        )

    return sample_idx


def build_simulator_context_from_models(models: Any, metadata: SimulationMetadata) -> SimulatorContext:
    """Thin re-export so callers have a single entry point from this module."""
    from .simulate import build_simulator_context

    return build_simulator_context(models, metadata)


# ---------------------------------------------------------------------------
# Multi-channel XYZ/AET orchestrator (direct-coarse-Wishart and fine-Cholesky)
# ---------------------------------------------------------------------------

def _generate_and_save_dataset_xyz(
    root: str | Path,
    metadata: SimulationMetadata,
    n_samples: int,
    split: str = "train",
    shard_size: int = 1024,
    seed: int = 0,
    orbits_root: str | Path | None = None,
    sim_chunk_size: int | None = None,
    opts: SimRunOptions | None = None,
    checks_cfg: ChecksConfig | None = None,
    test_shards_cfg: TestShardsConfig | None = None,
    eryn_cfg: EryRunConfig | None = None,
    sim_kind: str = "direct_coarse_wishart",
) -> int:
    """Multi-channel XYZ/AET orchestrator.

    Dispatches on `sim_kind`:
      - `"direct_coarse_wishart"` (the default): builds a
        `DirectWishartContext` and uses `simulate_batch_direct_wishart_jax`.
        Glitches are rejected at context-build time.
      - `"fine_cholesky_coarse_grain"`: builds a fine-grid
        `SimulatorContext` via `make_noise_signal_models` +
        `build_simulator_context`, uses `simulate_batch_jax`, and threads
        per-sample glitch and MBHB metadata through into the shards.

    Both branches share the same downstream stack: `MatrixWhitening` built on
    the coarse grid from the reference covariance of
    `preprocessing.whitening_components` (default: instrument noise,
    `C_noise(theta=0)`), `_preprocess_joint_xyz`, `_per_token_node_id_xyz`,
    `(n, 9, n_cg) float32` `matrix9_xyz` shards.
    """
    import jax

    sim_chunk_size = int(sim_chunk_size) if sim_chunk_size is not None else int(shard_size)
    if sim_chunk_size <= 0:
        raise ValueError(f"sim_chunk_size must be positive, got {sim_chunk_size}")
    if shard_size % sim_chunk_size != 0:
        raise ValueError(
            f"shard_size ({shard_size}) must be a multiple of sim_chunk_size "
            f"({sim_chunk_size})."
        )

    sim_t0 = time.time()
    if opts is None:
        opts = SimRunOptions()
    jit_state: dict = {"announced": False}

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    orbits_root = Path(orbits_root) if orbits_root is not None else root

    n_cg = metadata.freq.n_cg
    theta_dim = metadata.schema.theta_dim
    n_data = 9 * n_cg

    _banner("sim", sim_t0,
            f"config (xyz): theta_dim={theta_dim}  channels={metadata.channels}  "
            f"tdi={metadata.tdi_gen}  n_cg={n_cg}  draw_method={sim_kind}")
    _banner("sim", sim_t0,
            f"freq grid: f=[{metadata.freq.f_min:g}, {metadata.freq.f_max:g}] Hz  "
            f"T_obs={metadata.freq.t_obs_seconds:g}s  n_fine={metadata.freq.n_fine}")

    write_metadata_sidecar(root, metadata)

    # Cold-path context. The direct-Wishart branch builds coarse-grid models
    # only; the fine-Cholesky branch builds fine-grid models so glitches can
    # be injected as a deterministic δz add-on to the CN draw.
    ctx: SimulatorContext | DirectWishartContext
    models_fine_for_prewhiten: Any = None
    if sim_kind == "direct_coarse_wishart":
        _banner("sim", sim_t0, "building direct-Wishart context (coarse-grid models) ...")
        ctx = build_direct_wishart_context(metadata, orbits_root=orbits_root)
    elif sim_kind == "fine_cholesky_coarse_grain":
        _banner("sim", sim_t0, "building fine-grid context (multi-channel XYZ/AET) ...")
        models_fine_for_prewhiten = make_noise_signal_models(metadata, orbits_root=orbits_root)
        from .simulate import build_simulator_context as _bsc
        ctx = _bsc(models_fine_for_prewhiten, metadata)
    else:
        raise ValueError(
            f"_generate_and_save_dataset_xyz: unknown sim_kind {sim_kind!r}"
        )

    # Cold path: build / load MatrixWhitening on the coarse grid (reference below).
    whitening_path = root / "matrix_whitening.npz"
    if whitening_path.exists():
        _banner("sim", sim_t0,
                f"loaded MatrixWhitening from {whitening_path.name}")
        whitening = MatrixWhitening.load(whitening_path)
    else:
        _banner("sim", sim_t0, "computing MatrixWhitening reference (theta=0) ...")
        # Build fine-grid models to mirror the X path's
        # `compute_reference_log_psd_coarse` (which evaluates the noise model on
        # the simulator fine grid, then coarse-grains): the XYZ reference uses
        # the same convention. The fine-Cholesky branch reuses the fine-grid
        # models built above.
        models_fine = (
            models_fine_for_prewhiten
            if models_fine_for_prewhiten is not None
            else make_noise_signal_models(metadata, orbits_root=orbits_root)
        )
        # The reference covariance spans `preprocessing.whitening_components`
        # at `whitening_values`, defaulting to instrument noise only (which
        # returns `compute_reference_C_noise_coarse` unchanged).
        import json as _json

        from .templates import compute_reference_C_whitening_coarse

        C_noise_ref, _prov = compute_reference_C_whitening_coarse(
            models_fine, metadata, metadata.schema,
        )
        n_oms = int(models_fine.noise_oms.ndim)
        n_tm = int(models_fine.noise_tm.ndim)
        pp = metadata.preprocessing
        whitening = MatrixWhitening.from_C_noise_ref(
            C_noise_ref, metadata.freq.coarse_freqs(), np.zeros(n_oms + n_tm),
            diag_floor=(
                float(pp.coherence_diag_floor)
                if pp.cross_channel_repr == "coherence" else _DIAG_FLOOR_LEGACY
            ),
            factorisation=str(getattr(pp, "whitening_factorisation", "cholesky")),
        )
        whitening = _dc_replace_wh(
            whitening, reference_provenance=_json.dumps(_prov, sort_keys=True),
        )
        whitening.save(whitening_path)
        _banner("sim", sim_t0,
                f"saved MatrixWhitening (reg_eps={whitening.regularization_eps:.0e}, "
                f"components={_prov['components']}, repr={pp.cross_channel_repr}, "
                f"factorisation={getattr(pp, 'whitening_factorisation', 'cholesky')}, "
                f"diag_floor={whitening.diag_floor:.0e}) to {whitening_path.name}")

    # --- the physics contraction block ------------------------------------
    # A RUN ARTEFACT, written next to the whitener because it is meaningless
    # without exactly that whitener: the embedder's channel contracts against
    # the WHITENED matrix it rebuilds from the stored nine channels, so a block
    # built from a different reference is silently a different basis.
    #
    # OFF BY DEFAULT (`opts.contractions is None`). The trainer reads the
    # sidecar if it is there and runs the plain front end if it is not.
    if opts.contractions:
        from .contractions import CONTRACTIONS_FILENAME, build_contraction_block

        _cpath = root / CONTRACTIONS_FILENAME
        if _cpath.exists():
            _banner("sim", sim_t0, f"contraction block: reusing {_cpath.name}")
        else:
            _copts = dict(opts.contractions)
            _copts.pop("enabled", None)
            _banner("sim", sim_t0, "building the physics contraction block ...")
            _models_c = (
                models_fine_for_prewhiten
                if models_fine_for_prewhiten is not None
                else make_noise_signal_models(metadata, orbits_root=orbits_root)
            )
            # On the COARSE grid, and from the coarse models: the block lives
            # where the pooled data lives.
            from .templates import make_noise_signal_models_on_grid

            _cg = metadata.freq.coarse_freqs()
            _models_cg = make_noise_signal_models_on_grid(
                metadata, _cg, orbits_root=orbits_root,
            )
            from .templates import compute_reference_C_whitening_coarse

            _C_ref, _ = compute_reference_C_whitening_coarse(
                _models_c, metadata, metadata.schema,
            )
            _blk = build_contraction_block(
                _models_cg, whitening, _C_ref, _cg,
                t_obs_seconds=float(metadata.freq.t_obs_seconds),
                tdi_gen=str(metadata.tdi_gen), **_copts,
            )
            _blk.save(_cpath)
            _banner("sim", sim_t0,
                    f"contraction block: {_blk.B.shape[0]} channels "
                    f"+ {_blk.grid_extra.shape[0]} coordinate row(s) -> "
                    f"{_cpath.name} ({_fmt_bytes(_cpath.stat().st_size)})")

    # Free-disk sanity. Each XYZ shard carries 9× the X-channel data volume.
    if opts.free_disk_check:
        try:
            usage = shutil.disk_usage(root)
            est_bytes = n_samples * (theta_dim + n_data) * 4
            _banner("sim", sim_t0,
                    f"disk: free={_fmt_bytes(usage.free)} / "
                    f"required~={_fmt_bytes(est_bytes)} (uncompressed, 9-channel)")
        except OSError:
            pass

    # Resume accounting.
    shard_dir = root / "shards" / split
    shard_dir.mkdir(parents=True, exist_ok=True)
    existing_shards = sorted(shard_dir.glob("*.npz"))
    start_shard = len(existing_shards)
    start_sample = start_shard * shard_size

    if start_sample >= n_samples:
        return start_sample

    rng = np.random.default_rng(seed)
    key_master = jax.random.PRNGKey(seed + 17)
    key_boot, key_loop = jax.random.split(key_master, 2)

    stats_path = root / ZSCORE_STATS_FILENAME
    pp = metadata.preprocessing

    bootstrap_theta: np.ndarray | None = None
    bootstrap_S_cg: np.ndarray | None = None
    bootstrap_gmask: np.ndarray | None = None
    bootstrap_gparams: np.ndarray | None = None
    bootstrap_mmask: np.ndarray | None = None
    bootstrap_mparams: np.ndarray | None = None
    bootstrap_msnr: np.ndarray | None = None
    if stats_path.exists():
        # Multi-band z-score: skip the strict-format check (theta_dim + 1) used
        # for the X path and load directly. The trainer-side z-score lookup is
        # generalised to handle either layout.
        data = np.load(stats_path)
        zs = ZScore(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
            min_std=float(data["min_std"]),
        )
        if zs.mean.shape[0] != theta_dim + _XYZ_N_BANDS:
            raise RuntimeError(
                f"Existing zscore_stats.npz at {stats_path} has length "
                f"{zs.mean.shape[0]} but XYZ run expects {theta_dim + _XYZ_N_BANDS}."
            )
        _banner("sim", sim_t0, f"loaded z-score stats from {stats_path.name}")
    else:
        if start_shard > 0:
            raise RuntimeError(
                f"Shards exist in {shard_dir} but {ZSCORE_STATS_FILENAME} is "
                "missing — refusing to resume."
            )
        _banner("sim", sim_t0, f"bootstrap z-score pass (xyz): n={pp.n_bootstrap} ...")
        # Bootstrap glitch RNG (independent of the main-loop one) so bootstrap
        # z-score stats include glitch-present samples in their distribution.
        boot_glitch_rng = (
            np.random.default_rng(seed + 4099)
            if isinstance(ctx, SimulatorContext) and ctx.glitch_n_max > 0
            else None
        )
        boot_mbhb_rng = (
            np.random.default_rng(seed + _MBHB_BOOTSTRAP_SEED_OFFSET)
            if isinstance(ctx, SimulatorContext) and int(getattr(ctx, "mbhb_n_max", 0)) > 0
            else None
        )
        (zs, _, bootstrap_theta, bootstrap_S_cg, bootstrap_gmask, bootstrap_gparams,
         bootstrap_mmask, bootstrap_mparams, bootstrap_msnr) = (
            _bootstrap_zscore_xyz(
                metadata, ctx, whitening, rng, key_boot, pp.n_bootstrap, sim_chunk_size,
                opts=opts, sim_t0=sim_t0, jit_state=jit_state,
                glitch_rng=boot_glitch_rng, mbhb_rng=boot_mbhb_rng,
                mbhb_snr_seed=int(seed) + 4099,
            )
        )
        _save_zscore_stats(stats_path, zs, _per_token_node_id_xyz(theta_dim, n_cg))

    if start_sample > 0:
        _ = sample_prior(metadata.schema, start_sample, rng)

    sample_idx = start_sample
    shard_idx = start_shard

    checksums_jsonl_path: Path | None = None
    if checks_cfg is not None and checks_cfg.enabled and checks_cfg.shard_checksum_manifest:
        checksums_jsonl_path = root / "checks" / "checksums.jsonl"
        checksums_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def _apply_zscore_and_save_xyz(
        thetas_raw: np.ndarray, S_cg_raw: np.ndarray, this_shard_idx: int,
        glitch_mask: np.ndarray | None = None,
        glitch_params: np.ndarray | None = None,
        mbhb_mask: np.ndarray | None = None,
        mbhb_params: np.ndarray | None = None,
        mbhb_snr: np.ndarray | None = None,
    ) -> None:
        """Whiten + 9-channel + band-order + z-score + write shard."""
        shard = pack_normalized_shard(
            thetas_raw, S_cg_raw, metadata, whitening=whitening, zs=zs,
            seed=seed, split=split,
            glitch_mask=glitch_mask, glitch_params=glitch_params,
            mbhb_mask=mbhb_mask, mbhb_params=mbhb_params, mbhb_snr=mbhb_snr,
        )
        shard.validate(metadata)
        shard_path = shard_dir / f"{this_shard_idx:06d}.npz"
        shard.save(shard_path)
        if checksums_jsonl_path is not None:
            row = check_shard_checksum(shard_path, shard.theta, shard.x)
            with checksums_jsonl_path.open("a") as f:
                f.write(json.dumps(row) + "\n")

    # Recycle bootstrap samples as the first shards.
    if bootstrap_theta is not None:
        bn = bootstrap_theta.shape[0]
        written = 0
        while written < bn and sample_idx < n_samples:
            this_size = min(shard_size, bn - written, n_samples - sample_idx)
            th = bootstrap_theta[written:written + this_size]
            xs = bootstrap_S_cg[written:written + this_size]
            gm_slice = (
                None if bootstrap_gmask is None
                else bootstrap_gmask[written:written + this_size]
            )
            gp_slice = (
                None if bootstrap_gparams is None
                else bootstrap_gparams[written:written + this_size]
            )
            mm_slice = (
                None if bootstrap_mmask is None
                else bootstrap_mmask[written:written + this_size]
            )
            mp_slice = (
                None if bootstrap_mparams is None
                else bootstrap_mparams[written:written + this_size]
            )
            _apply_zscore_and_save_xyz(
                th, xs, shard_idx, gm_slice, gp_slice, mm_slice, mp_slice,
                None if bootstrap_msnr is None
                else bootstrap_msnr[written:written + this_size],
            )
            written += this_size
            sample_idx += this_size
            shard_idx += 1

    if sample_idx < n_samples:
        _banner("sim", sim_t0,
                f"main shard loop (xyz): writing shards {shard_idx}.. "
                f"({n_samples - sample_idx} samples remaining)")
    shard_pacer = Pacer(
        total=n_samples, tag="shards-xyz", every_seconds=opts.pacer_every_seconds,
    )
    shard_pacer.t0 = sim_t0
    shard_pacer._done = sample_idx
    # Glitch RNG for the main shard loop (fine-grid only). Direct-Wishart
    # context rejects glitches earlier, so `glitch_rng=None` is safe there.
    glitch_rng_main = (
        np.random.default_rng(seed + 257)
        if isinstance(ctx, SimulatorContext) and ctx.glitch_n_max > 0
        else None
    )
    mbhb_rng_main = (
        np.random.default_rng(seed + _MBHB_MAIN_SEED_OFFSET)
        if isinstance(ctx, SimulatorContext) and int(getattr(ctx, "mbhb_n_max", 0)) > 0
        else None
    )
    while sample_idx < n_samples:
        this_shard = min(shard_size, n_samples - sample_idx)
        thetas = sample_prior(metadata.schema, this_shard, rng).astype(np.float32)
        shard_key = jax.random.fold_in(key_loop, shard_idx)
        sim_out = _simulate_S_cg_chunked(
            thetas, ctx, shard_key, sim_chunk_size,
            opts=opts, pacer=None, sim_t0=sim_t0, jit_state=jit_state,
            perlink_latents=_draw_latents_for(
                metadata, _PERLINK_MAIN_SEED_OFFSET + int(shard_idx),
                this_shard, int(seed),
            ),
            glitch_rng=glitch_rng_main,
            t_obs_seconds=metadata.freq.t_obs_seconds,
            return_glitch_inputs=(glitch_rng_main is not None),
            schema=metadata.schema, theta_driven_glitch=_theta_driven_glitch(metadata),
            mbhb_rng=mbhb_rng_main,
            return_mbhb_inputs=(mbhb_rng_main is not None),
            theta_driven_mbhb=_theta_driven_mbhb(metadata),
            snr_target_box=_snr_target_box(metadata), mbhb_snr_seed=int(seed),
        )
        S_cg, gmask, gparams, mmask, mparams, msnr = _unpack_sim_out(
            sim_out, have_glitch=(glitch_rng_main is not None),
            have_mbhb=(mbhb_rng_main is not None),
        )
        _apply_zscore_and_save_xyz(
            thetas, S_cg, shard_idx, gmask, gparams, mmask, mparams, msnr,
        )
        sample_idx += this_shard
        shard_idx += 1
        shard_pacer.tick(this_shard)

    _banner("sim", sim_t0, f"done (xyz): wrote {sample_idx} samples to {root}")

    # Test shards + canonical obs bundle (dual storage).
    if test_shards_cfg is not None and test_shards_cfg.enabled:
        _write_test_shards_and_obs_bundle_xyz(
            root, metadata, ctx, whitening, zs, test_shards_cfg,
            sim_chunk_size=sim_chunk_size, opts=opts, sim_t0=sim_t0,
            seed=seed, jit_state=jit_state,
            glitch_rng=(glitch_rng_main if isinstance(ctx, SimulatorContext) else None),
        )

    # XYZ post-sim checks. The check orchestrator duck-types `ctx` and the
    # bootstrap_x dtype to dispatch X- vs XYZ-aware paths internally; the
    # `whitening` kwarg is required by the z-score convergence check (which
    # applies matrix prewhitening + 9-channel + band-order before computing
    # per-channel running stats on the complex `bootstrap_S_cg`).
    if checks_cfg is not None and checks_cfg.enabled:
        run_post_sim_checks(
            root, metadata, ctx, models=None,
            bootstrap_theta=bootstrap_theta, bootstrap_x=bootstrap_S_cg,
            cfg=checks_cfg, sim_t0=sim_t0,
            sim_chunk_size=sim_chunk_size,
            whitening=whitening,
        )

    if eryn_cfg is not None and eryn_cfg.enabled:
        _run_eryn_reference(
            root, metadata, eryn_cfg,
            sim_t0=sim_t0, orbits_root=Path(orbits_root) if orbits_root else root,
        )

    return sample_idx


# ===========================================================================
# the SEGMENTED orchestrator
# ===========================================================================
#
# Two things make this a separate orchestrator rather than a branch inside
# `_generate_and_save_dataset_xyz`, and both are about memory rather than taste:
#
#  1. **Nothing raw may cross a batch boundary.** A stationary sample is one
#     `(n_cg, 3, 3)` block; a segmented sample is `n_seg` of them plus `n_seg`
#     fine-grid amplitude arrays. At `sim_chunk_size = 512` and 35 segments the
#     fine `z` alone is 717 MB (512 x 35 x 834 x 3 x 16 B), so the draw and the
#     pack are FUSED (`simulate_and_pack_segmented_jax`) and only the packed
#     block ever reaches the host.
#
#  2. **The z-score bootstrap cannot be held in memory.** The XYZ path keeps all
#     `n_bootstrap` raw samples so it can recycle them as the first shards. Here
#     that array is `n_bootstrap x n_seg x n_cg x 3 x 3` complex128 (8.2 GB at
#     10000 x 35 x 162), and the `(N, theta_dim + n_seg*22*n_cg)` joint handed
#     to `ZScore.from_data` is another 5 GB in float32 at the same sizes. So the
#     bootstrap STREAMS (below) and the samples are not recycled: re-drawing
#     costs `n_bootstrap / n_samples` of the run and removes both buffers.
#
# The gap pattern is NOT sampled here. It is a training-time augmentation
# (`data/gaps.py`), which is right: the same shard can be seen under many gap
# patterns, and baking one in would fix one per sample. Training shards are
# therefore written all-present, and the only deliberately gapped data in the
# observation bundle is the EXTRA gapped copy of obs 0 (`gap_n_chunks`) and
# any designed entry that carries its own gap.

_SEG_ZSCORE_RESERVOIR_PER_CHANNEL: int = 4_000_000


def _segmented_layout(metadata: SimulationMetadata) -> str:
    """`"amplitude6_xyz_seg"` when the run stores the fine amplitudes, else pooled."""
    return (
        "amplitude6_xyz_seg"
        if bool(getattr(metadata.preprocessing, "store_amplitudes", False))
        else "matrix9_xyz_seg"
    )


def _simulate_and_pack_segmented_chunked(
    thetas: np.ndarray,
    sim_ctx: Any,
    pack_ctx: Any,
    key_base: Any,
    sim_chunk_size: int,
    *,
    with_amplitudes: bool,
    apply_zscore: bool,
    glitch_rng: np.random.Generator | None = None,
    presence: np.ndarray | None = None,
    opts: SimRunOptions | None = None,
    pacer: Pacer | None = None,
    sim_t0: float | None = None,
    jit_state: dict | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Chunked fused draw+pack -> `(x, z_amp, glitch_mask, glitch_params)`.

    `x` is `(n, n_seg, 22, n_cg)` float32 and `z_amp` is
    `(n, n_seg, 6, n_fine)` float16 or None. The raw `S_bar`/`z` never reach the
    host: see the module note above.
    """
    from .simulate_segmented import sample_segmented_glitch_inputs
    from .pack_device import simulate_and_pack_segmented_jax

    n = int(thetas.shape[0])
    if n == 0:
        raise ValueError("_simulate_and_pack_segmented_chunked: empty thetas")
    nan_guard = opts is None or opts.nan_inf_guard
    print_jit = opts is None or opts.print_jit_compile_time

    n_chunks = (n + sim_chunk_size - 1) // sim_chunk_size
    xs: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    gms: list[np.ndarray] = []
    gps: list[np.ndarray] = []
    ####################################################################
    ###  One trace per (glitch present?, presence present?) pair; both  ###
    ###  are fixed for the whole loop, so in practice one. `sim_ctx` /  ###
    ###  `pack_ctx` are closed over (device arrays in plain dataclasses,###
    ###  so neither hashable nor pytrees), and `with_amplitudes` /      ###
    ###  `apply_zscore` are Python branches inside the callee, hence    ###
    ###  also closed over rather than passed.                          ###
    ###                                                                ###
    ###  NOTE the last chunk can be SHORT here (`stop = min(...)`), and ###
    ###  a different batch size is a different shape, so it costs one   ###
    ###  extra trace. The online producer never pays it: it enforces    ###
    ###  `shard_size % sim_chunk_size == 0`.                            ###
    ####################################################################
    def _seg_fn(has_gi: bool, has_pres: bool) -> Any:
        def _build():
            def _call(k, th, gm=None, gp=None, pr=None):
                return simulate_and_pack_segmented_jax(
                    k, th, sim_ctx, pack_ctx,
                    glitch_inputs=None if gm is None else (gm, gp),
                    presence=pr,
                    with_amplitudes=with_amplitudes, apply_zscore=apply_zscore,
                )
            return _call
        return _hot_path_jit(
            sim_ctx,
            ("seg", has_gi, has_pres, bool(with_amplitudes), bool(apply_zscore)),
            _build,
        )
    ####################################################################
    for i in range(n_chunks):
        start = i * sim_chunk_size
        stop = min(start + sim_chunk_size, n)
        chunk = thetas[start:stop]
        key = jax.random.fold_in(key_base, i)
        gi = (
            None if glitch_rng is None
            else sample_segmented_glitch_inputs(sim_ctx, glitch_rng, stop - start)
        )
        pres = None if presence is None else presence[start:stop]
        announce = (
            i == 0 and print_jit and sim_t0 is not None
            and jit_state is not None and not jit_state.get("announced", False)
        )
        if announce:
            _banner(
                "sim", sim_t0,
                "jit-compiling simulate_and_pack_segmented_jax ..."
                + ("" if _jit_hot_path_enabled() else " (SIMRETURN_JIT_HOT_PATH=0: eager)"),
            )
            _jit_t0 = time.time()
        _f = _seg_fn(gi is not None, pres is not None)
        x, za = _f(
            key, chunk,
            *((gi.mask, gi.params) if gi is not None else (None, None)),
            pres,
        )
        x = np.asarray(x)
        za = None if za is None else np.asarray(za)
        if announce:
            _banner("sim", sim_t0, f"jit done (compile={time.time()-_jit_t0:.1f}s)")
            jit_state["announced"] = True
        if nan_guard:
            # `z_amp` is float16 and SATURATES rather than going non-finite, so
            # check for inf explicitly there: a saturated amplitude is G5's
            # dtype-saturation failure, not a rounding detail.
            if not np.isfinite(x).all():
                bad = int(np.flatnonzero(~np.isfinite(x).reshape(x.shape[0], -1).all(1))[0])
                raise RuntimeError(
                    f"segmented sim: non-finite packed data in chunk {i} "
                    f"(sample {start + bad}); theta={chunk[bad].tolist()}"
                )
            if za is not None and not np.isfinite(za).all():
                bad = int(np.flatnonzero(~np.isfinite(za).reshape(za.shape[0], -1).all(1))[0])
                raise RuntimeError(
                    f"segmented sim: float16 amplitude saturated to inf in chunk "
                    f"{i} (sample {start + bad}); theta={chunk[bad].tolist()}"
                )
        xs.append(x)
        if za is not None:
            zs.append(za)
        if gi is not None:
            gms.append(np.asarray(gi.mask))
            gps.append(np.asarray(gi.params))
        if pacer is not None:
            pacer.tick(stop - start)
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(zs, axis=0) if zs else None,
        np.concatenate(gms, axis=0) if gms else None,
        np.concatenate(gps, axis=0) if gps else None,
    )


def _bootstrap_zscore_segmented(
    metadata: SimulationMetadata,
    sim_ctx: Any,
    pack_ctx_raw: Any,
    rng: np.random.Generator,
    key_base: Any,
    n_bootstrap: int,
    sim_chunk_size: int,
    *,
    glitch_rng: np.random.Generator | None = None,
    opts: SimRunOptions | None = None,
    sim_t0: float | None = None,
    jit_state: dict | None = None,
) -> ZScore:
    """STREAMED z-score bootstrap over the 22 shared channels.

    `pack_ctx_raw` must be a `DevicePackContext` built WITHOUT a z-score, since
    this is what computes it.

    Why a reservoir instead of `ZScore.from_data` on the whole batch: the 22 data
    nodes are shared across all `n_seg` segments and all `n_cg` bins (see
    `segmented_node_id`), so each channel's population is
    `n_bootstrap x n_seg x n_cg` values (5.7e7 at 10000 x 35 x 162). Holding
    that costs GBs, and estimating a median from all of it is pointless: the
    standard error of a median over the reservoir's 4e6 samples
    (`_SEG_ZSCORE_RESERVOIR_PER_CHANNEL`) is 6e-4 sigma. So each chunk
    contributes a uniform random subsample and the statistics are computed
    once at the end, over the same distribution the full array would have
    given.

    The THETA statistics are exact (theta is `(n_bootstrap, theta_dim)`,
    trivially small)
    and are computed on the PRIOR-NORMALIZED theta when
    `preprocessing.normalize_params` is on, because that is the quantity the
    shard loop z-scores. Computing them on raw theta and applying them to
    normalized theta would offset every parameter by its prior centre.
    """
    theta_dim = metadata.schema.theta_dim
    n_seg = metadata.segments.n_seg
    n_cg = metadata.freq.n_cg
    thetas = sample_prior(metadata.schema, n_bootstrap, rng).astype(np.float32)
    theta_stats_on = (
        metadata.schema.normalize(thetas).astype(np.float32)
        if metadata.preprocessing.normalize_params else thetas
    )

    pacer = None
    if opts is not None and sim_t0 is not None:
        pacer = Pacer(total=n_bootstrap, tag="bootstrap-seg",
                      every_seconds=opts.pacer_every_seconds)
        pacer.t0 = sim_t0

    per_sample_vals = n_seg * n_cg
    keep_frac = min(
        1.0, _SEG_ZSCORE_RESERVOIR_PER_CHANNEL / float(n_bootstrap * per_sample_vals)
    )
    sub_rng = np.random.default_rng(0xB007)
    reservoir: list[np.ndarray] = []

    n_chunks = (n_bootstrap + sim_chunk_size - 1) // sim_chunk_size
    for i in range(n_chunks):
        start = i * sim_chunk_size
        stop = min(start + sim_chunk_size, n_bootstrap)
        x, _, _, _ = _simulate_and_pack_segmented_chunked(
            thetas[start:stop], sim_ctx, pack_ctx_raw,
            jax.random.fold_in(key_base, i), stop - start,
            with_amplitudes=False, apply_zscore=False,
            glitch_rng=glitch_rng, opts=opts, pacer=pacer,
            sim_t0=sim_t0, jit_state=jit_state,
        )
        # (n, n_seg, 22, n_cg) -> (22, n * n_seg * n_cg), then subsample columns
        flat = np.moveaxis(x, -2, 0).reshape(N_POOLED_CHANNELS_SEG, -1)
        if keep_frac < 1.0:
            take = max(1, int(round(keep_frac * flat.shape[1])))
            idx = sub_rng.choice(flat.shape[1], size=take, replace=False)
            flat = flat[:, idx]
        reservoir.append(flat)

    data_vals = np.concatenate(reservoir, axis=1)          # (22, M)
    kind = metadata.preprocessing.zscore_kind
    # The amplitude layout adds 6 IDENTITY nodes (mean 0, std 1) so that
    # `segmented_amplitude_node_id` resolves everywhere and any consumer that
    # inverts the z-score over the whole joint vector leaves `z_amp` alone.
    # It is deliberately not standardised.
    n_amp_nodes = (
        N_AMPLITUDE_CHANNELS_SEG
        if metadata.preprocessing.store_amplitudes else 0
    )
    n_nodes = theta_dim + N_POOLED_CHANNELS_SEG + n_amp_nodes
    mean = np.zeros(n_nodes, dtype=np.float32)
    std = np.ones(n_nodes, dtype=np.float32)
    # `preprocessing.zscore_min_std`, default 1e-2.
    # It BINDS on `det/tr^3` (see PreprocessingConfig), so it is a config knob
    # rather than a literal, and `recheck_min_std` reports whether it bound.
    min_std = float(metadata.preprocessing.zscore_min_std)
    for j in range(theta_dim):
        v = theta_stats_on[:, j]
        if kind == "robust":
            mean[j] = float(np.median(v))
            std[j] = float(max(1.4826 * np.median(np.abs(v - mean[j])), min_std))
        else:
            mean[j] = float(np.mean(v))
            std[j] = float(max(np.std(v), min_std))
    for c in range(N_POOLED_CHANNELS_SEG):
        v = data_vals[c]
        if kind == "robust":
            mean[theta_dim + c] = float(np.median(v))
            std[theta_dim + c] = float(
                max(1.4826 * np.median(np.abs(v - mean[theta_dim + c])), min_std)
            )
        else:
            mean[theta_dim + c] = float(np.mean(v))
            std[theta_dim + c] = float(max(np.std(v), min_std))
    # `mean`/`std` were allocated zeros/ones, so the amplitude nodes are already
    # the identity; assert it rather than trusting the initialiser.
    if n_amp_nodes:
        a0 = theta_dim + N_POOLED_CHANNELS_SEG
        assert np.all(mean[a0:] == 0.0) and np.all(std[a0:] == 1.0)
    zs = ZScore(mean=mean, std=std, min_std=min_std, kind=kind)

    if opts is not None and sim_t0 is not None:
        _banner("sim", sim_t0,
                f"bootstrap stats (segmented, kind={kind}): "
                f"{data_vals.shape[1]:,} values/channel "
                f"(reservoir keep_frac={keep_frac:.3g})")
        _banner("sim", sim_t0,
                f"  data mean={np.array2string(mean[theta_dim:], precision=2)}")
        _banner("sim", sim_t0,
                f"  data std ={np.array2string(std[theta_dim:], precision=2)}")
    return zs


def _write_segmented_test_shards_and_obs_bundle(
    root: Path,
    metadata: SimulationMetadata,
    sim_ctx: Any,
    pack_ctx: Any,
    zs: Any,
    node_id: np.ndarray,
    test_cfg: TestShardsConfig,
    *,
    layout: str,
    sim_chunk_size: int,
    apply_zscore: bool,
    opts: SimRunOptions,
    sim_t0: float,
    seed: int,
    jit_state: dict,
) -> None:
    """Segmented sibling of `_write_test_shards_and_obs_bundle_xyz`.

    Writes `<root>/shards/test/test_000.npz` and `<root>/reference/obs{i}.npz`.
    Without them the trainer's posterior monitor finds no obs source and
    disables itself.

    **Each obs file stores the data TWICE, and the two copies are not
    redundant.**

    * `x_raw`, `(n_seg, n_cg, 3, 3)` **complex128**: the coarse sample
      covariance per chunk, which is what the segmented reference Wishart
      consumes. complex128 is not negotiable: complex64 quantisation (~1e-7
      of the element magnitude) is far coarser than the smallest eigenvalue
      on the rank-deficient bins, and flips them to non-PSD.
    * `x`, the PACKED network input in the run's own layout (z-scored iff the
      run z-scores). Stored rather than recomputed because packing needs the
      whitener, the physics basis and the z-score applied in the packer's exact
      order; a second implementation in the inference env would be free to
      drift.

    **Presence.** obs 0..n-1 are all-present, so they are directly comparable
    with each other and with the non-segmented convention. One EXTRA obs is
    appended when `gap_n_chunks > 0`: `gap_n_chunks` chunks removed starting
    exactly on a noise-block boundary, at obs 0's theta. Putting the gap on a
    COPY of obs 0 is deliberate: obs 0 and the gapped obs then differ in
    NOTHING but the presence pattern, so it is a controlled comparison rather
    than a gap confounded with a different preset.
    """
    import jax

    from ..core.priors import sample_prior
    from ..core.reference_obs import (
        REFERENCE_PRESET_ORDER,
        hardcoded_obs_theta,
        obs_seed,
        prior_draw_obs_thetas,
    )
    import jax.numpy as jnp

    from .pack_device import simulate_and_pack_segmented_jax
    from .simulate_segmented import (
        sample_segmented_glitch_inputs,
        simulate_batch_segmented_jax,
    )

    n_seg = int(metadata.segments.n_seg)
    n_cg = int(metadata.freq.n_cg)
    theta_dim = int(metadata.schema.theta_dim)
    n_hardcoded = max(0, int(test_cfg.n_hardcoded))
    n_prior_draws = max(0, int(test_cfg.n_prior_draws))
    _order = preset_order(test_cfg)
    if n_hardcoded > len(_order):
        raise ValueError(
            f"test_shards.n_hardcoded={n_hardcoded} exceeds the number of "
            f"hardcoded presets ({len(_order)})."
        )
    glitch_active = int(getattr(sim_ctx, "glitch_n_max", 0)) > 0

    # ---- test shard: a plain prior batch, packed exactly like a train shard --
    n_test = max(1, int(test_cfg.n_samples))
    test_dir = root / "shards" / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    # Resume-aware. Every draw here is keyed on a FIXED seed (`seed + 31` for the
    # test shard, `obs_seed(i)` per obs), so rewriting is idempotent rather than
    # wrong; but a requeued run would still spend the time, and it would
    # rewrite files a concurrent diagnostics or eryn pass may be reading.
    if (test_dir / "test_000.npz").exists():
        _banner("sim", sim_t0, "test shards (segmented): present; skip")
    else:
        _banner("sim", sim_t0, f"test shards (segmented): {n_test} samples ...")
        rng_test = np.random.default_rng(seed + 31)
        thetas_test = sample_prior(metadata.schema, n_test, rng_test).astype(np.float32)
        x_t, z_amp_t, gm_t, gp_t = _simulate_and_pack_segmented_chunked(
            thetas_test, sim_ctx, pack_ctx, jax.random.PRNGKey(seed + 31),
            min(sim_chunk_size, n_test),
            with_amplitudes=(layout == "amplitude6_xyz_seg"),
            apply_zscore=apply_zscore,
            glitch_rng=(np.random.default_rng(seed + 32) if glitch_active else None),
            presence=None, opts=opts, pacer=None, sim_t0=sim_t0, jit_state=jit_state,
        )
        # RAW theta, matching `_write_test_shards_and_obs_bundle_xyz`.
        # The test shard is a (theta_true, x) PAIRS file for the probes and the
        # diagnostics, not a training shard: `mini_sbc_tarp_probe` and
        # `cli/diagnostics._load_test_pairs` both compare it against RAW
        # posterior draws, so a normalised or z-scored theta here would rank
        # raw draws against a transformed truth (every SBC p-value -> 0) and
        # make every TARP coverage meaningless.
        theta_test_out = thetas_test
        DatasetShard(
            theta=np.asarray(theta_test_out, dtype=np.float32), x=x_t,
            data_layout=layout, seed=int(seed + 31), split="test",
            channel=metadata.channels,
            p_glitch_applied=metadata.glitch.effective_per_sample_probability(
                metadata.t_chunk_seconds
            ),
            presence=np.ones((n_test, n_seg), dtype=bool),
            z_amp=z_amp_t, glitch_mask=gm_t, glitch_params=gp_t,
        ).save(test_dir / "test_000.npz")
        _banner("sim", sim_t0, f"test shards (segmented): wrote {test_dir/'test_000.npz'}")

    # ---- reference obs bundle ----------------------------------------------
    n_total = n_hardcoded + n_prior_draws
    if n_total == 0:
        _banner("sim", sim_t0, "reference obs bundle (segmented): skipped")
        return
    ref_dir = root / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    prior_thetas = _obs_bundle_prior_thetas(test_cfg, metadata.schema, n_prior_draws, seed)
    # The segmented obs bundle has NO theta-driven glitch path, and unlike the
    # stationary one it is not simply missing: a segmented run's glitches are
    # per-CHUNK with multiplicity up to n_max, so there is no one-glitch-per-
    # sample mapping for theta to carry in the first place. Refuse the
    # combination loudly rather than silently drawing glitches that do not match
    # `theta_true`.
    if glitch_active and _theta_driven_glitch(metadata):
        raise ValueError(
            "glitch.in_theta is true on a SEGMENTED run. The explicit-glitch "
            "schema carries exactly ONE (log_dv, log_beta) pair, while the "
            "segmented layout draws glitches per chunk with multiplicity up to "
            f"n_max={metadata.glitch.n_max}, so theta cannot describe the "
            "injected population and every per-observation check would be "
            "scored against the wrong truth. Use the stationary layout "
            "(segments.n_seg = 1) for an explicit-glitch run."
        )
    obs_glitch_active = glitch_active and bool(test_cfg.glitch_on_prior_draws)
    obs_glitch_rng = np.random.default_rng(seed + 7919) if obs_glitch_active else None
    gap_n = max(0, int(getattr(test_cfg, "gap_n_chunks", 2)))
    seg_per_block = n_seg // int(metadata.segments.n_block)

    # Designed observations, written at indices
    # [n_hardcoded + n_prior_draws, ...).
    from .designed_obs import (
        draw_glitch_inputs_with_target_count, resolve_designed_thetas,
    )

    designed = tuple(getattr(test_cfg, "designed", ()) or ())
    designed_thetas, _ = resolve_designed_thetas(
        designed, metadata.schema, master_seed=seed,
    ) if designed else (np.zeros((0, theta_dim), np.float32), {})
    n_designed = len(designed)
    n_all = n_total + n_designed
    n_files = n_all + (1 if gap_n > 0 else 0)
    _banner("sim", sim_t0,
            f"reference obs bundle (segmented): {n_hardcoded} hardcoded + "
            f"{n_prior_draws} prior-draw"
            + (f" + {n_designed} designed" if n_designed else "")
            + (f" + 1 gapped ({gap_n} chunks at a block boundary)" if gap_n else ""))
    for k, d in enumerate(designed):
        _banner("sim", sim_t0,
                f"  designed obs{n_total + k} = {d.name}"
                + (f"  theta_from={d.theta_from}" if d.theta_from else "")
                + (f"  overrides={sorted(d.theta_overrides)}" if d.theta_overrides else "")
                + (f"  force_glitched_chunks={d.force_glitched_chunks}"
                   if d.force_glitched_chunks is not None else "")
                + (f"  gap={d.gap_n_chunks}" if d.gap_n_chunks else "")
                + ("  EXCLUDED FROM AGGREGATES" if d.exclude_from_aggregate else ""))

    for i in range(n_files):
        if (ref_dir / f"obs{i}.npz").exists():
            continue          # resume-aware, see the test-shard note above
        gapped = gap_n > 0 and i == n_all
        design: Any = None
        if gapped:
            theta_i = np.asarray(hardcoded_obs_theta(metadata.schema, 0, order=_order),
                                 dtype=np.float32)
            preset_name = f"fiducial_gap{gap_n}_at_block_boundary"
        elif i < n_hardcoded:
            theta_i = np.asarray(hardcoded_obs_theta(metadata.schema, i, order=_order),
                                 dtype=np.float32)
            preset_name = _order[i]
        elif i < n_total:
            theta_i = prior_thetas[i - n_hardcoded].astype(np.float32)
            preset_name = _obs_bundle_prior_name(test_cfg, i - n_hardcoded)
        else:
            design = designed[i - n_total]
            theta_i = designed_thetas[i - n_total].astype(np.float32)
            preset_name = f"designed_{design.name}"

        presence = np.ones((1, n_seg), dtype=bool)
        # A designed entry may carry its OWN gap, so a "typical plus a gap"
        # observation can be one designed entry rather than needing the special
        # trailing file.
        this_gap = gap_n if gapped else int(getattr(design, "gap_n_chunks", 0) or 0)
        if this_gap > 0:
            # start ON a block boundary: block 1's first chunk. The noise-block
            # model puts a block boundary AT a gap, and the training-time gap
            # augmentation (`data/gaps.py`) is boundary-aligned half the time
            # by default, so the headline gapped obs is inside that
            # distribution rather than outside it.
            presence[0, seg_per_block:seg_per_block + this_gap] = False

        # Hardcoded fiducials stay glitch-free so the reference posterior is
        # well defined; prior-draw obs inherit the training glitch rate.
        gi_mask = np.zeros((1, n_seg, max(int(getattr(sim_ctx, "glitch_n_max", 0)), 0)),
                           dtype=np.bool_)
        gi_params = np.zeros(gi_mask.shape + (4,), dtype=np.float64)
        if obs_glitch_active and (n_hardcoded <= i < n_total):
            gi = sample_segmented_glitch_inputs(sim_ctx, obs_glitch_rng, 1)
            gi_mask = np.asarray(gi.mask, dtype=np.bool_)
            gi_params = np.asarray(gi.params, dtype=np.float64)
        elif obs_glitch_active and design is not None:
            # Designed entries are glitched like the training distribution unless
            # `force_glitched_chunks` conditions the AFFECTED-CHUNK COUNT, which is
            # what makes the multiplicity ladder a controlled experiment: the
            # per-chunk multiplicity and every per-glitch parameter keep their
            # training population, only the number of hit chunks is fixed.
            gi_mask, gi_params = draw_glitch_inputs_with_target_count(
                sim_ctx, obs_glitch_rng, n_seg=n_seg,
                target_glitched_chunks=design.force_glitched_chunks,
            )

        key_i = jax.random.PRNGKey(_obs_bundle_seed(test_cfg, i))
        # RAW covariance for the reference likelihood: the unpacked draw.
        S_raw = np.asarray(
            simulate_batch_segmented_jax(
                key_i, theta_i[None, :], sim_ctx,
                glitch_inputs=(gi_mask, gi_params) if glitch_active else None,
            )
        )[0].astype(np.complex128)                      # (n_seg, n_cg, 3, 3)
        # PACKED network input, from the SAME key so the two copies describe one
        # realisation rather than two.
        x_obs, z_amp_obs = simulate_and_pack_segmented_jax(
            key_i, jnp.asarray(theta_i[None, :]), sim_ctx, pack_ctx,
            glitch_inputs=((gi_mask, gi_params) if glitch_active else None),
            presence=presence,
            with_amplitudes=(layout == "amplitude6_xyz_seg"),
            apply_zscore=apply_zscore,
        )
        x_obs = np.asarray(x_obs)
        z_amp_obs = None if z_amp_obs is None else np.asarray(z_amp_obs)
        if this_gap > 0:
            S_raw = np.where(presence[0][:, None, None, None], S_raw, 0.0)

        payload = dict(
            theta_true=theta_i,
            x_raw=S_raw,
            x=np.asarray(x_obs[0], dtype=np.float32),
            presence=presence[0],
            obs_seed=np.int64(_obs_bundle_seed(test_cfg, i)),
            preset=np.array(preset_name, dtype="U64"),
            data_layout=np.array(layout, dtype="U32"),
            # PROVENANCE. `x` is the packed block WITH the z-score applied (it
            # is exactly the array the network trains on), so
            # `inference.sampling._preprocess_x_obs_segmented` must invert it
            # before handing the obs to scoresbibm, which z-scores `x_o` itself.
            # Recording the fact in the file makes this auditable instead of
            # implicit.
            x_zscored=np.bool_(bool(apply_zscore)),
            glitch_active=np.bool_(bool(gi_mask.any())),
            # Number of chunks carrying at least one glitch. Written for EVERY obs
            # so the glitch-multiplicity panel can bin without re-deriving it, and
            # so a forced count is auditable against what was asked for.
            n_glitched_chunks=np.int64(int(gi_mask[0].any(-1).sum())
                                      if gi_mask.size else 0),
            # Set by a designed entry with `exclude_from_aggregate`. Carried IN THE
            # ARTEFACT so a deliberately pathological observation (a prior-edge
            # truth, say) cannot be pooled into an aggregate score by a reader who
            # forgot.
            exclude_from_aggregate=np.bool_(
                bool(getattr(design, "exclude_from_aggregate", False))
            ),
            designed_name=np.array(
                str(getattr(design, "name", "")), dtype="U64"
            ),
            glitch_mask=gi_mask[0],
            glitch_params=gi_params[0],
        )
        if z_amp_obs is not None:
            payload["z_amp"] = np.asarray(z_amp_obs[0])
        np.savez(ref_dir / f"obs{i}.npz", **payload)
    _banner("sim", sim_t0,
            f"reference obs bundle (segmented): wrote {n_files} files to {ref_dir}")


def _generate_and_save_dataset_segmented(
    root: str | Path,
    metadata: SimulationMetadata,
    n_samples: int,
    split: str = "train",
    shard_size: int = 512,
    seed: int = 0,
    orbits_root: str | Path | None = None,
    sim_chunk_size: int | None = None,
    opts: SimRunOptions | None = None,
    checks_cfg: ChecksConfig | None = None,
    test_shards_cfg: TestShardsConfig | None = None,
    eryn_cfg: EryRunConfig | None = None,
) -> int:
    """Segmented orchestrator. See the module note above for the design.

    Writes `matrix9_xyz_seg` or `amplitude6_xyz_seg` shards depending on
    `preprocessing.store_amplitudes`. Resume-aware on the same terms as the
    other two paths: existing shards are counted, the z-score is loaded rather
    than recomputed, and the prior stream is fast-forwarded so a resumed run
    produces the same samples it would have without the interruption.
    """
    from .physics_channels import build_segmented_channel_bases
    from .pack_device import (
        build_device_pack_context,
        segmented_amplitude_node_id,
        segmented_node_id,
    )
    from .segment_checks import (
        SegmentCheckThresholds,
        enforce,
        run_segment_checks,
        write_summary,
    )
    from .simulate_segmented import build_segmented_simulator_context

    sim_t0 = time.time()
    if opts is None:
        opts = SimRunOptions()
    jit_state: dict = {"announced": False}

    sim_chunk_size = int(sim_chunk_size) if sim_chunk_size is not None else int(shard_size)
    if sim_chunk_size <= 0:
        raise ValueError(f"sim_chunk_size must be positive, got {sim_chunk_size}")
    if shard_size % sim_chunk_size != 0:
        raise ValueError(
            f"shard_size ({shard_size}) must be a multiple of sim_chunk_size "
            f"({sim_chunk_size})."
        )

    metadata.validate_segments()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    orbits_root = Path(orbits_root) if orbits_root is not None else root

    n_seg = metadata.segments.n_seg
    n_block = metadata.segments.n_block
    n_cg = metadata.freq.n_cg
    theta_dim = metadata.schema.theta_dim
    layout = _segmented_layout(metadata)
    with_amp = layout == "amplitude6_xyz_seg"

    _banner("sim", sim_t0,
            f"config (segmented): theta_dim={theta_dim}  n_seg={n_seg}  "
            f"n_block={n_block}  n_cg={n_cg}  layout={layout}")
    _banner("sim", sim_t0,
            f"chunk grid: T_chunk={metadata.t_chunk_seconds:g}s  "
            f"T_total={metadata.t_total_seconds:g}s  "
            f"f=[{metadata.freq.f_min:g}, {metadata.freq.f_max:g}] Hz  "
            f"n_fine={metadata.freq.effective_n_fine()}")

    write_metadata_sidecar(root, metadata)

    # ---- cold path ---------------------------------------------------------
    _banner("sim", sim_t0, "building segmented context (fine chunk grid) ...")
    models = make_noise_signal_models(metadata, orbits_root=orbits_root)
    sim_ctx = build_segmented_simulator_context(models, metadata)
    bases = build_segmented_channel_bases(models, metadata)
    w_coarse, b_coarse = bases["coarse"]
    w_fine, _ = bases["fine"]

    # Both whiteners ship with the run: the FINE one is the only normalisation
    # the amplitude block ever receives (it is not z-scored), so a run artefact
    # without it cannot be inverted.
    w_coarse.save(root / "matrix_whitening.npz")
    w_fine.save(root / "matrix_whitening_fine.npz")
    # The physics channel basis is ALSO a run artefact, not just a packer input.
    # It carries `lam_ratio` (lambda_min/lambda_max of C_noise_ref per bin), which
    # the embedder needs for its null-VALIDITY companion channel and which is
    # NOT derivable in the simformer env (it is an eigenvalue of a `backgrounds`
    # covariance). Without it on disk the embedder zeroes that channel and warns,
    # and the network is left to infer from frequency where the null-mode
    # projection means anything at all.
    b_coarse.save(root / "physics_basis_coarse.npz")
    if with_amp:
        _, b_fine = bases["fine"]
        b_fine.save(root / "physics_basis_fine.npz")
    _banner("sim", sim_t0,
            f"saved coarse + fine MatrixWhitening (diag_floor="
            f"{w_coarse.diag_floor:.0e}) and the physics channel basis")

    # ---- cold-path gate: structural failures BLOCK --------------------------
    if checks_cfg is not None and checks_cfg.enabled:
        _banner("sim", sim_t0, "running segmented cold-path gate ...")
        thresholds = SegmentCheckThresholds.from_dict(
            getattr(checks_cfg, "thresholds", None)
        )
        # The channel checks need a real packed block, so pack a small prior
        # batch first: `run_segment_checks` SKIPS them rather than passing
        # vacuously when `packed_x` is absent, and a skipped G5 is exactly the
        # kind of silent hole this gate exists to close.
        gate_theta = sample_prior(metadata.schema, 32, np.random.default_rng(seed + 11))
        # `with_amplitudes=with_amp`, NOT False: when the run stores the
        # amplitude block, that block is float16, whose ceiling is 65504 rather
        # than float32's 3.4e38, so it is the ONLY half of the layout where
        # saturation is a live hazard. The float16 round-trip test
        # (`tests/test_amplitude_layout_build.py`) bounds the round-trip error,
        # not the values themselves.
        gate_x, gate_za, _, _ = _simulate_and_pack_segmented_chunked(
            gate_theta.astype(np.float32), sim_ctx,
            build_device_pack_context(
                w_coarse, b_coarse, whitening_fine=w_fine if with_amp else None,
            ),
            jax.random.PRNGKey(seed + 12), min(32, sim_chunk_size),
            with_amplitudes=with_amp, apply_zscore=False,
            glitch_rng=(
                np.random.default_rng(seed + 13) if sim_ctx.glitch_n_max > 0 else None
            ),
            opts=opts, sim_t0=sim_t0, jit_state=jit_state,
        )
        results, summary = run_segment_checks(
            metadata, sim_ctx, w_coarse, b_coarse, bases["C_noise_coarse"],
            thresholds=thresholds, packed_x=gate_x,
            packed_amplitude=gate_za if with_amp else None, seed=seed,
        )
        write_summary(root / "checks" / "segment_checks.json", summary)
        n_bad = sum(1 for r in results if not r.passed)
        _banner("sim", sim_t0,
                f"gate: {len(results)} checks, {n_bad} failure(s); "
                f"wrote checks/segment_checks.json")
        enforce(results)

    if opts.free_disk_check:
        try:
            usage = shutil.disk_usage(root)
            per = (theta_dim + n_seg * N_POOLED_CHANNELS_SEG * n_cg) * 4
            if with_amp:
                per += n_seg * 6 * metadata.freq.effective_n_fine() * 2
            _banner("sim", sim_t0,
                    f"disk: free={_fmt_bytes(usage.free)} / "
                    f"required~={_fmt_bytes(n_samples * per)} "
                    f"({_fmt_bytes(per)}/sample, {layout})")
        except OSError:
            pass

    # ---- resume accounting -------------------------------------------------
    shard_dir = root / "shards" / split
    shard_dir.mkdir(parents=True, exist_ok=True)
    start_shard = len(sorted(shard_dir.glob("*.npz")))
    start_sample = start_shard * shard_size
    if start_sample >= n_samples:
        return start_sample

    rng = np.random.default_rng(seed)
    key_boot, key_loop = jax.random.split(jax.random.PRNGKey(seed + 17), 2)
    glitch_active = sim_ctx.glitch_n_max > 0

    # ---- z-score -----------------------------------------------------------
    node_id = (
        segmented_amplitude_node_id(
            theta_dim, n_seg, n_cg, metadata.freq.effective_n_fine()
        )
        if with_amp else segmented_node_id(theta_dim, n_seg, n_cg)
    )
    stats_path = root / ZSCORE_STATS_FILENAME
    pack_ctx_raw = build_device_pack_context(
        w_coarse, b_coarse, whitening_fine=w_fine if with_amp else None,
    )
    if stats_path.exists():
        data = np.load(stats_path)
        zs = ZScore(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
            min_std=float(data["min_std"]),
            kind=metadata.preprocessing.zscore_kind,
        )
        want = theta_dim + N_POOLED_CHANNELS_SEG + (
            N_AMPLITUDE_CHANNELS_SEG if with_amp else 0
        )
        if zs.mean.shape[0] != want:
            raise RuntimeError(
                f"Existing {ZSCORE_STATS_FILENAME} has {zs.mean.shape[0]} nodes but "
                f"the segmented run expects {want} (theta_dim + 22"
                f"{' + 6 amplitude' if with_amp else ''}). Switching "
                "`preprocessing.store_amplitudes` on an existing run root needs a "
                "fresh z-score, not a resume."
            )
        _banner("sim", sim_t0, f"loaded z-score stats from {stats_path.name}")
    else:
        if start_shard > 0:
            raise RuntimeError(
                f"Shards exist in {shard_dir} but {ZSCORE_STATS_FILENAME} is "
                "missing — refusing to resume."
            )
        pp = metadata.preprocessing
        _banner("sim", sim_t0,
                f"streamed bootstrap z-score pass (segmented): n={pp.n_bootstrap} ...")
        zs = _bootstrap_zscore_segmented(
            metadata, sim_ctx, pack_ctx_raw, rng, key_boot,
            pp.n_bootstrap, sim_chunk_size,
            glitch_rng=(np.random.default_rng(seed + 4099) if glitch_active else None),
            opts=opts, sim_t0=sim_t0, jit_state=jit_state,
        )
        _save_zscore_stats(stats_path, zs, node_id)

    # G5's min_std check, RE-RUN now that the z-score exists: at gate time
    # above it necessarily reports SKIPPED (no ZScore yet). STATISTICAL, so a
    # binding floor warns and the run continues, including on a resume where
    # the stats were loaded rather than recomputed.
    if checks_cfg is not None and checks_cfg.enabled:
        from .segment_checks import recheck_min_std

        _r = recheck_min_std(
            root / "checks" / "segment_checks.json", zs,
            SegmentCheckThresholds.from_dict(getattr(checks_cfg, "thresholds", None)),
        )
        _banner("sim", sim_t0,
                f"g5_min_std_not_binding: {'PASS' if _r.passed else 'WARN'} "
                f"({_r.detail}; nodes={_r.value})")

    # The packer that the shard loop uses folds the z-score in on device.
    pack_ctx = build_device_pack_context(
        w_coarse, b_coarse, whitening_fine=w_fine if with_amp else None,
        z_score=zs if metadata.preprocessing.z_score_data else None,
        theta_dim=theta_dim,
    )
    apply_zscore = metadata.preprocessing.z_score_data

    # Fast-forward the prior stream so a resumed run continues it rather than
    # repeating it. The bootstrap consumed `n_bootstrap` draws when it ran, but
    # on a resume it did not, so replay exactly what this invocation skipped.
    if start_sample > 0:
        _ = sample_prior(metadata.schema, start_sample, rng)

    sample_idx = start_sample
    shard_idx = start_shard

    checksums_jsonl_path: Path | None = None
    if checks_cfg is not None and checks_cfg.enabled and checks_cfg.shard_checksum_manifest:
        checksums_jsonl_path = root / "checks" / "checksums.jsonl"
        checksums_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    # --- test shards + reference obs bundle ---------------------------------
    # Without them the trainer's posterior monitor finds no obs source and
    # disables itself.
    if test_shards_cfg is not None and test_shards_cfg.enabled:
        _write_segmented_test_shards_and_obs_bundle(
            root, metadata, sim_ctx, pack_ctx, zs, node_id, test_shards_cfg,
            layout=layout, sim_chunk_size=sim_chunk_size,
            apply_zscore=apply_zscore, opts=opts, sim_t0=sim_t0,
            seed=seed, jit_state=jit_state,
        )
    if eryn_cfg is not None and getattr(eryn_cfg, "enabled", False):
        # `sim_ctx` is passed so the reference and the simulator share ONE
        # `C_bar` implementation (`simulate_segmented.block_C_bar_jax`; the
        # structural check is `tests/test_wishart_segmented.py`).
        if metadata.glitch.n_max and metadata.glitch.resolved_rate_hz(
            metadata.t_chunk_seconds
        ) > 0.0:
            msg = ("segmented eryn: the run injects glitches but the reference "
                   "is the CENTRAL Wishart, which does not marginalise them. "
                   "The posteriors would be biased by the glitch power. Set "
                   "`eryn.enabled: false` or run glitch-free.")
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            _banner("sim", sim_t0, "WARNING: " + msg)
        else:
            _run_eryn_reference(
                root, metadata, eryn_cfg, sim_t0=sim_t0,
                orbits_root=Path(orbits_root or root),
                sim_ctx_for_eryn=sim_ctx,
            )

    _banner("sim", sim_t0,
            f"main shard loop (segmented): writing shards {shard_idx}.. "
            f"({n_samples - sample_idx} samples remaining)")
    shard_pacer = Pacer(
        total=n_samples, tag="shards-seg", every_seconds=opts.pacer_every_seconds,
    )
    shard_pacer.t0 = sim_t0
    shard_pacer._done = sample_idx
    glitch_rng_main = np.random.default_rng(seed + 257) if glitch_active else None

    while sample_idx < n_samples:
        this_shard = min(shard_size, n_samples - sample_idx)
        thetas = sample_prior(metadata.schema, this_shard, rng).astype(np.float32)
        x, z_amp, gmask, gparams = _simulate_and_pack_segmented_chunked(
            thetas, sim_ctx, pack_ctx, jax.random.fold_in(key_loop, shard_idx),
            sim_chunk_size,
            with_amplitudes=with_amp, apply_zscore=apply_zscore,
            glitch_rng=glitch_rng_main, presence=None,
            opts=opts, pacer=None, sim_t0=sim_t0, jit_state=jit_state,
        )
        theta_out = thetas
        if metadata.preprocessing.normalize_params:
            theta_out = metadata.schema.normalize(thetas).astype(np.float32)
        if apply_zscore:
            theta_out = zs(theta_out, node_id[:theta_dim]).astype(np.float32)
        shard = DatasetShard(
            theta=np.asarray(theta_out, dtype=np.float32),
            x=x,
            data_layout=layout,
            seed=seed,
            split=split,
            channel=metadata.channels,
            # PER CHUNK: glitches are drawn per chunk, not per record, so
            # `t_chunk_seconds` is the exposure this probability refers to.
            p_glitch_applied=metadata.glitch.effective_per_sample_probability(
                metadata.t_chunk_seconds
            ),
            # All-present: the gap pattern is a TRAINING-TIME augmentation
            # (`data/gaps.py`), not a property of the shard.
            presence=np.ones((this_shard, n_seg), dtype=bool),
            z_amp=z_amp,
            glitch_mask=gmask,
            glitch_params=gparams,
        )
        shard.validate(metadata)
        shard_path = shard_dir / f"{shard_idx:06d}.npz"
        shard.save(shard_path)
        if checksums_jsonl_path is not None:
            row = check_shard_checksum(shard_path, shard.theta, shard.x)
            with checksums_jsonl_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        sample_idx += this_shard
        shard_idx += 1
        shard_pacer.tick(this_shard)

    _banner("sim", sim_t0, f"done (segmented): wrote {sample_idx} samples to {root}")
    return sample_idx
