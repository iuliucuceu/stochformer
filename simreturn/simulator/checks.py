"""Physics + data sanity checks on the simulated dataset.

Two layers:

- **Primitives** that do the math but do not touch disk: `whitened_gaussianity`
  (a KS test of standardised residuals) plus helpers used by the wrappers
  below.
- **Wrappers** prefixed `check_*` that orchestrate a check end-to-end (reads
  ctx/models, runs the primitive, saves a plot/JSON to the run root). These
  are gated by per-flag fields on `ChecksConfig` and dispatched from
  `run_post_sim_checks`. All wrappers are no-ops when their flag is False.

Output layout:
    <root>/figs/                       # PNGs
    <root>/checks/                     # JSON / JSONL / CSV summaries

Heavy wrappers (`check_fiducial_simulation_plot`, `check_whitened_gaussianity_block`,
`check_per_bin_snr_plot`, `check_whittle_at_fiducial`, `check_mbhb_injection`) need
the live `SimulatorContext` + backgrounds models so they only run inside
`generate_and_save_dataset`'s scope. Light wrappers (`check_theta_marginal_histograms`,
`check_zscore_convergence`, `check_coarse_grain_dof_plot`, `check_shard_checksum`)
are pure numpy/matplotlib and stay env-neutral.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class GaussianityChecksOpts:
    n_samples: int = 1000
    at_fiducial: bool = True
    at_random: bool = True


@dataclass
class ZscoreConvergenceOpts:
    plot: bool = True
    every: int = 1024


@dataclass
class ChecksConfig:
    """Sim-side opt-in physics/data checks.

    `enabled` is a master gate; each sub-flag must additionally be `True`
    for that check to run. All sub-flags default `False` so an unmodified
    config produces no checks output.
    """

    enabled: bool = False
    fiducial_simulation_plot: bool = False
    whitened_gaussianity: GaussianityChecksOpts | None = None
    per_bin_snr_plot: bool = False
    zscore_convergence: ZscoreConvergenceOpts | None = None
    theta_marginal_histograms: bool = False
    shard_checksum_manifest: bool = False
    whittle_likelihood_at_fiducial: bool = False
    coarse_grain_dof_plot: bool = False
    # MBHB cold-path gate: verifies the duration budget against phentax over the
    # configured mass/spin box, that the transient is band-contained, and reports
    # the injected-SNR distribution + where in the band it sits. Inert when the MBHB
    # is disabled. It catches a duration budget that is too small before a run
    # rather than after it.
    mbhb_injection: bool = False
    # The segmented cold-path gate's accepted budgets, carried verbatim from the
    # YAML's `checks.thresholds` block so what was accepted is recorded in the
    # run artefacts rather than in the source. Parsed into a
    # `SegmentCheckThresholds` at the point of use, which is also what validates
    # the key names: an unknown key RAISES there rather than being ignored.
    thresholds: dict | None = None
    # `block_structural_warn_statistical` (default) is the only policy the gate
    # implements; the key exists in the YAML so the intent is explicit, and an
    # unrecognised value must not be silently downgraded to "warn about
    # everything".
    on_failure: str = "block_structural_warn_statistical"


def parse_checks_config(block: dict | None) -> ChecksConfig:
    """Parse the YAML `checks:` sub-block into a `ChecksConfig`."""
    if not block or not block.get("enabled", False):
        return ChecksConfig()

    on_failure = str(block.get("on_failure", "block_structural_warn_statistical"))
    if on_failure != "block_structural_warn_statistical":
        raise ValueError(
            f"checks.on_failure={on_failure!r} is not implemented; the only "
            "policy the segmented gate applies is "
            "'block_structural_warn_statistical'. Accepting an unknown value "
            "here would silently downgrade a blocking check to a warning."
        )

    def _g(name: str, factory):
        v = block.get(name)
        if isinstance(v, dict):
            return factory(**{k: v[k] for k in factory.__dataclass_fields__ if k in v})
        if v is True:
            return factory()
        return None

    return ChecksConfig(
        enabled=True,
        fiducial_simulation_plot=bool(block.get("fiducial_simulation_plot", False)),
        whitened_gaussianity=_g("whitened_gaussianity", GaussianityChecksOpts),
        per_bin_snr_plot=bool(block.get("per_bin_snr_plot", False)),
        zscore_convergence=_g("zscore_convergence", ZscoreConvergenceOpts),
        theta_marginal_histograms=bool(block.get("theta_marginal_histograms", False)),
        shard_checksum_manifest=bool(block.get("shard_checksum_manifest", False)),
        whittle_likelihood_at_fiducial=bool(block.get("whittle_likelihood_at_fiducial", False)),
        coarse_grain_dof_plot=bool(block.get("coarse_grain_dof_plot", False)),
        mbhb_injection=bool(block.get("mbhb_injection", False)),
        thresholds=(
            dict(block["thresholds"]) if isinstance(block.get("thresholds"), dict)
            else None
        ),
        on_failure=on_failure,
    )


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

@dataclass
class GaussianityCheckResult:
    ks_stat: float
    ks_pvalue: float
    mean_residual: float
    std_residual: float
    n_bins_tested: int


def whitened_gaussianity(
    log_periodogram: np.ndarray,
    log_model_psd: np.ndarray,
    n_fine_per_cg: np.ndarray,
) -> GaussianityCheckResult:
    """KS test on the log-residual distribution per coarse bin.

    log_periodogram : (N, n_cg) or (n_cg,)
    log_model_psd   : (n_cg,) log10 of the *model* PSD at the same parameters
    n_fine_per_cg   : (n_cg,) number of fine bins per coarse bin (DOF proxy)

    Returns the KS statistic of the standardised residuals against N(0, 1).
    """
    try:
        from scipy.stats import kstest
    except ImportError as e:
        raise ImportError("scipy is required for whitened_gaussianity") from e

    log_periodogram = np.atleast_2d(np.asarray(log_periodogram, dtype=np.float64))
    log_model_psd = np.asarray(log_model_psd, dtype=np.float64)
    N = np.asarray(n_fine_per_cg, dtype=np.float64)

    # Expected mean/std of log10(Gamma(shape=N, scale=S/N)) for each bin.
    # Approximation (Bartlett): ln(Gamma(N, S/N)) ~ N(ln(S) - digamma(N) + ln(N), psi'(N)).
    # In log10: mean_shift = (psi(N) - ln(N))/ln(10), var = psi'(N)/ln(10)^2.
    from scipy.special import digamma, polygamma

    mean_shift = (digamma(N) - np.log(N)) / np.log(10.0)
    var = polygamma(1, N) / (np.log(10.0) ** 2)
    std = np.sqrt(var)

    residuals = (log_periodogram - log_model_psd[None, :] - mean_shift[None, :]) / std[None, :]
    flat = residuals.ravel()
    stat, p = kstest(flat, "norm")
    return GaussianityCheckResult(
        ks_stat=float(stat),
        ks_pvalue=float(p),
        mean_residual=float(np.mean(flat)),
        std_residual=float(np.std(flat)),
        n_bins_tested=int(flat.size),
    )


def _ensure_dirs(root: Path) -> tuple[Path, Path]:
    figs = root / "figs"
    chks = root / "checks"
    figs.mkdir(parents=True, exist_ok=True)
    chks.mkdir(parents=True, exist_ok=True)
    return figs, chks


# ---------------------------------------------------------------------------
# Context-type dispatch: runs both X (SimulatorContext, fine-Cholesky) and
# XYZ (DirectWishartContext, direct-coarse-Wishart) paths through the same
# check wrappers. Each helper duck-types the ctx by checking for the
# direct-Wishart-only attribute names.
# ---------------------------------------------------------------------------

def _is_direct_wishart_ctx(ctx: Any) -> bool:
    """True iff `ctx` is a `DirectWishartContext` (the direct-coarse-Wishart XYZ hot path).

    The duck check is robust to either context type: SimulatorContext has
    `models`/`fine_freqs`/`signal_response_ref` (fine-grid attrs); the XYZ
    DirectWishartContext has `cg_models` and `cg_signal_response_ref` and
    NO fine-grid attrs.
    """
    return hasattr(ctx, "cg_models") and hasattr(ctx, "cg_signal_response_ref")


def _simulate_one_realisation(
    theta: np.ndarray,
    ctx: Any,
    key: Any,
    *,
    glitch_inputs: Any = None,
) -> np.ndarray:
    """Single-sample simulator dispatch.

    Returns:
        - X (SimulatorContext, single-channel ctx.channels): (n_cg,) float32
          log10 X-channel periodogram.
        - X (multi-channel SimulatorContext): (n_cg, 3, 3) complex128.
        - XYZ (DirectWishartContext): (n_cg, 3, 3) complex128 sample covariance.

    `glitch_inputs` (fine-grid only): optional ``GlitchInputs`` with leading
    axis ``1`` (single sample). When None, the call defaults to the
    all-False mask of the ctx's slot shape (no glitch).
    """
    theta_2d = np.asarray(theta, dtype=np.float32)[None, :]
    if _is_direct_wishart_ctx(ctx):
        from .simulate_direct_wishart import simulate_batch_direct_wishart_jax
        return np.asarray(simulate_batch_direct_wishart_jax(key, theta_2d, ctx))[0]
    from .simulate import simulate_batch_jax
    return np.asarray(
        # "zero": a check is a diagnostic at a stated theta, so the per-link
        # coordinates the schema marginalises are held at the arm-symmetric
        # point rather than drawn. Explicit because the simulator refuses to
        # assume it (`simulate.resolve_perlink_latents`).
        simulate_batch_jax(key, theta_2d, ctx, glitch_inputs=glitch_inputs,
                           perlink_latents="zero")
    )[0]


def _compute_C_total_cg(theta: np.ndarray, ctx: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return `(C_noise_cg, C_signal_cg)` complex (n_cg, 3, 3) for either ctx type.

    For X (`SimulatorContext`): evaluate fine-grid backgrounds models, then
    take the plain mean over each coarse bin's fine bins (`snr._coarse_grain_cov`).
    For XYZ (`DirectWishartContext`): evaluate the coarse-grid models directly
    (no fine grid); same canonical recipe `reference/wishart.py` uses.

    Both branches return Hermitian PSD matrices in TDI 2.0 / channels coords.
    """
    if _is_direct_wishart_ctx(ctx):
        from .galaxy import cornish_robson_psd_numpy
        from .noise import schema_to_bg_noise_thetas

        theta_gal, theta_oms_bg, theta_tm_bg = schema_to_bg_noise_thetas(
            ctx.schema, theta, jax_mode=False,
        )
        C_oms = np.asarray(ctx.cg_models.noise_oms.compute_covariances(theta_oms_bg))
        C_tm = np.asarray(ctx.cg_models.noise_tm.compute_covariances(theta_tm_bg))
        C_noise_cg = C_oms + C_tm
        log_A, log_fr1, log_frk = (
            float(theta_gal[0]), float(theta_gal[1]), float(theta_gal[2]),
        )
        S_gal_cg = cornish_robson_psd_numpy(
            np.asarray(ctx.cg_freqs),
            10.0 ** log_A, 10.0 ** log_fr1, 10.0 ** log_frk,
            alpha=ctx.galaxy_alpha, fr2=ctx.galaxy_fr2,
        )
        R_signal_cg = np.asarray(ctx.cg_signal_response_ref)  # (n_cg, 3, 3)
        C_signal_cg = R_signal_cg * S_gal_cg[:, None, None]
        return C_noise_cg, C_signal_cg

    # X-path (fine-grid → coarse-grain): defer to snr.py's helper.
    from .snr import _coarse_grain_cov, _compute_noise_signal_covariances

    C_noise_fine, C_signal_fine = _compute_noise_signal_covariances(theta, ctx)
    return _coarse_grain_cov(C_noise_fine, ctx), _coarse_grain_cov(C_signal_fine, ctx)


def _save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2))


def _ctx_has_active_glitches(ctx: Any) -> bool:
    """True iff `ctx` is a fine-grid SimulatorContext with a non-trivial injector."""
    if _is_direct_wishart_ctx(ctx):
        return False
    return int(getattr(ctx, "glitch_n_max", 0) or 0) > 0


def _draw_check_glitch_inputs(
    ctx: Any, n_samples: int, t_obs_seconds: float, *, seed: int = 0,
) -> Any:
    """Host-side glitch draw for the checks block.

    Returns a `GlitchInputs` namedtuple with EVERY slot active (one glitch per
    sample) so the side-by-side plots see a deterministic "always glitched"
    population: easier to read than the run-config-rate version, where the
    Poisson mask can leave most samples glitch-free and dilutes the signal.

    For shapelet families we tap directly into the prior bounds so the
    forced-on slots always carry physically-valid (τ, log Δv̇, β, mosa) draws.
    """
    from .glitch import GlitchInputs, N_GLITCH_PARAMS, ShapeletInjector

    n_max = max(int(getattr(ctx, "glitch_n_max", 1) or 1), 1)
    injector = ctx.glitch_injector
    rng = np.random.default_rng(seed)

    if isinstance(injector, ShapeletInjector):
        priors = injector.priors
        tau_high = priors.tau_high if priors.tau_high is not None else float(t_obs_seconds)
        n_total = n_samples * n_max
        params_flat = np.zeros((n_total, N_GLITCH_PARAMS), dtype=np.float64)
        params_flat[:, 0] = rng.uniform(priors.tau_low, tau_high, size=n_total)
        params_flat[:, 1] = rng.uniform(priors.log_dv_low, priors.log_dv_high, size=n_total)
        params_flat[:, 2] = rng.uniform(priors.beta_low, priors.beta_high, size=n_total)
        params_flat[:, 3] = rng.choice(
            np.asarray(injector.mosa_ids, dtype=np.float64), size=n_total,
        )
        params = params_flat.reshape(n_samples, n_max, N_GLITCH_PARAMS)
        mask = np.ones((n_samples, n_max), dtype=np.bool_)
        return GlitchInputs(mask=mask, params=params)

    # Generic fallback: use the injector's sampler and force-on the mask.
    gi = injector.sample_params(rng, n_samples, float(t_obs_seconds))
    forced_mask = np.ones((n_samples, n_max), dtype=np.bool_)
    return GlitchInputs(mask=forced_mask, params=gi.params)


def _chunked_simulate(
    thetas: np.ndarray,
    ctx: Any,
    key_base: Any,
    sim_chunk_size: int,
    *,
    glitch_rng: np.random.Generator | None = None,
    t_obs_seconds: float | None = None,
) -> np.ndarray:
    """Run the appropriate batch simulator in fixed-size slices.

    Dispatches on `ctx` type (`SimulatorContext` → `simulate_batch_jax`,
    `DirectWishartContext` → `simulate_batch_direct_wishart_jax`). Output
    dtype matches the simulator: float32 for X-channel, complex128 for
    multi-channel runs (both fine-Cholesky and direct-Wishart).

    `glitch_rng` (fine-grid only): when provided AND `ctx.glitch_n_max > 0`,
    glitches are drawn host-side per chunk and threaded into
    `simulate_batch_jax`; passing `None` produces an all-False mask so the
    output is the glitch-free background. Caller selects which mode by
    presence of the rng.

    Memory: per-chunk `(B, n_fine, 3, 3)` complex128 Cholesky for the X
    fine path is the ceiling (GiB-scale at `B = 128` on a large fine grid).
    Direct-Wishart has no fine grid, so memory is `(B, n_cg, 3, 3)`, small:
    chunking is only protective for the X path here.
    """
    import jax

    n = int(thetas.shape[0])
    if n == 0:
        raise ValueError("_chunked_simulate: empty thetas")
    sim_chunk_size = max(1, int(sim_chunk_size))
    n_padded = ((n + sim_chunk_size - 1) // sim_chunk_size) * sim_chunk_size
    pad_n = n_padded - n
    if pad_n > 0:
        last = thetas[n - 1:n]
        padding = np.broadcast_to(last, (pad_n,) + thetas.shape[1:])
        padded = np.concatenate([thetas, padding], axis=0)
    else:
        padded = thetas

    is_xyz_ctx = _is_direct_wishart_ctx(ctx)
    if is_xyz_ctx:
        from .simulate_direct_wishart import simulate_batch_direct_wishart_jax as _sim
        out_dtype = np.complex128
        injector = None
        n_max = 0
    else:
        from .simulate import simulate_batch_jax as _sim
        # Multi-channel fine-grid returns complex; single-channel returns float32.
        # Some tests pass `ctx=None` or a minimal stub; default to
        # single-channel/no-glitch in those cases.
        from .channels import is_single_channel
        channels = getattr(ctx, "channels", "X") if ctx is not None else "X"
        out_dtype = np.float32 if is_single_channel(channels) else np.complex128
        injector = getattr(ctx, "glitch_injector", None) if ctx is not None else None
        n_max = int(getattr(ctx, "glitch_n_max", 0) or 0) if ctx is not None else 0

    have_glitches = (
        injector is not None
        and n_max > 0
        and glitch_rng is not None
        and t_obs_seconds is not None
    )
    # Only pass `glitch_inputs` kwarg when the ctx actually has glitch
    # machinery wired (real `SimulatorContext` with n_max>=1). Some tests
    # stub `simulate_batch_jax` without the `glitch_inputs` kwarg; preserve that.
    pass_glitch_kwarg = ctx is not None and n_max > 0

    n_chunks = n_padded // sim_chunk_size
    out_chunks: list[np.ndarray] = []
    for i in range(n_chunks):
        start = i * sim_chunk_size
        chunk = padded[start:start + sim_chunk_size]
        key = jax.random.fold_in(key_base, i)
        if is_xyz_ctx:
            x = np.asarray(_sim(key, chunk, ctx), dtype=out_dtype)
        elif pass_glitch_kwarg:
            if have_glitches:
                gi = injector.sample_params(glitch_rng, sim_chunk_size, t_obs_seconds)
            else:
                from .glitch import GlitchInputs as _GI
                gi = _GI(
                    mask=np.zeros((sim_chunk_size, n_max), dtype=np.bool_),
                    params=np.zeros((sim_chunk_size, n_max, 4), dtype=np.float64),
                )
            x = np.asarray(_sim(key, chunk, ctx, glitch_inputs=gi), dtype=out_dtype)
        else:
            x = np.asarray(_sim(key, chunk, ctx), dtype=out_dtype)
        out_chunks.append(x)
    return np.concatenate(out_chunks, axis=0)[:n]


def _model_log10_psd_at_theta(theta: np.ndarray, ctx: Any, channel_idx: int = 0) -> np.ndarray:
    """Coarse-grid log10 model PSD for a single theta. Used by the gaussianity check.

    Builds the total covariance via the same path the simulator uses (cold path,
    one-shot), then takes the channel diagonal. Works for both context types
    via `_compute_C_total_cg`.
    """
    C_noise_cg, C_signal_cg = _compute_C_total_cg(theta, ctx)
    S = np.real(C_noise_cg[:, channel_idx, channel_idx]
                + C_signal_cg[:, channel_idx, channel_idx])
    return np.log10(np.maximum(S, 1e-100))


# ---------------------------------------------------------------------------
# Light (env-neutral) checks
# ---------------------------------------------------------------------------

def check_shard_checksum(shard_path: Path, theta: np.ndarray, x: np.ndarray) -> dict:
    """Hash one shard's (theta, x) into a JSONL row dict.

    Used incrementally by the writers' checksum hooks (`_apply_zscore_and_save`
    and its XYZ and segmented siblings; each shard appends one line to
    `<root>/checks/checksums.jsonl`).
    """
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(theta, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(x, dtype=np.float32).tobytes())
    return {
        "path": str(shard_path.name),
        "n_samples": int(theta.shape[0]),
        "sha256": h.hexdigest(),
    }


def check_zscore_convergence(
    bootstrap_x: np.ndarray,
    bootstrap_theta: np.ndarray,
    *,
    every: int = 1024,
    save_root: Path,
    whitening: Any = None,
) -> dict:
    """Plot running mean/std of x and per-param theta across the bootstrap batch.

    Useful to know whether `n_bootstrap` is right-sized: stats should
    visually flatten well before the run total. Output:
        <root>/figs/zscore_convergence.png
        <root>/checks/zscore_convergence.json   (final mean/std)

    Channel dispatch:
      - `bootstrap_x` real (X-channel): plot one global running x mean/std
        and per-param theta mean/std (legacy single-data-block layout).
      - `bootstrap_x` complex (XYZ direct-Wishart): the bootstrap is the
        raw `(N, n_cg, 3, 3)` sample covariance; we apply matrix prewhitening +
        the LINEAR 9-channel decomposition (`to_9channel`) + band-order via the
        supplied `whitening`, i.e. the z-score nodes of a `cross_channel_repr:
        linear` run (3 auto + 3 cross with re/im paired). A `coherence` run
        stores the scale-free channels instead, which this plot does not show.
        Per-channel running mean/std is plotted on nine panels.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs, chks = _ensure_dirs(save_root)
    n = int(bootstrap_x.shape[0])
    if n < every:
        every = max(1, n // 4)
    idx = np.arange(every, n + 1, every)

    is_xyz = np.iscomplexobj(bootstrap_x)
    if is_xyz:
        if whitening is None:
            raise ValueError(
                "check_zscore_convergence: complex bootstrap_x requires "
                "`whitening=MatrixWhitening(...)` to apply matrix prewhitening "
                "+ 9-channel + band-order before computing convergence stats."
            )
        # Preprocess: whiten -> 9-channel natural -> band-aligned -> (N, 9, n_cg).
        from ..data.whitening import to_band_order
        S_tilde = whitening.whiten(bootstrap_x)            # (N, n_cg, 3, 3) complex
        u_natural = whitening.to_9channel(S_tilde)          # (N, 9, n_cg) float32
        u_banded = to_band_order(u_natural)
        # Per-channel running mean/std flattened over (N, n_cg) within channel.
        cum_mean_x = np.array([
            u_banded[:k].reshape(k, 9, -1).mean(axis=(0, 2)) for k in idx
        ])                                                  # (n_idx, 9)
        cum_std_x = np.array([
            u_banded[:k].reshape(k, 9, -1).std(axis=(0, 2)) for k in idx
        ])
    else:
        cum_mean_x = np.array([float(bootstrap_x[:k].mean()) for k in idx])
        cum_std_x = np.array([float(bootstrap_x[:k].std()) for k in idx])

    theta_dim = bootstrap_theta.shape[1]
    cum_mean_theta = np.array([bootstrap_theta[:k].mean(axis=0) for k in idx])
    cum_std_theta = np.array([bootstrap_theta[:k].std(axis=0) for k in idx])

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    if is_xyz:
        for ch in range(9):
            axes[0, 0].plot(idx, cum_mean_x[:, ch], lw=0.8, label=f"ch{ch}")
            axes[0, 1].plot(idx, cum_std_x[:, ch], lw=0.8)
        axes[0, 0].set_ylabel("running mean(x) per channel (banded)")
        axes[0, 1].set_ylabel("running std(x) per channel (banded)")
        axes[0, 0].legend(fontsize=6, ncol=3)
    else:
        axes[0, 0].plot(idx, cum_mean_x); axes[0, 0].set_ylabel("running mean(x)")
        axes[0, 1].plot(idx, cum_std_x); axes[0, 1].set_ylabel("running std(x)")
    for j in range(theta_dim):
        axes[1, 0].plot(idx, cum_mean_theta[:, j], lw=0.8)
        axes[1, 1].plot(idx, cum_std_theta[:, j], lw=0.8)
    axes[1, 0].set_ylabel(r"running mean($\theta$) per param")
    axes[1, 1].set_ylabel(r"running std($\theta$) per param")
    for ax in axes.ravel():
        ax.set_xlabel("bootstrap samples")
    fig.tight_layout()
    fig.savefig(figs / "zscore_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_bootstrap": n,
        "data_layout": "matrix9_xyz" if is_xyz else "periodogram_1ch",
        "x_mean_final": (
            cum_mean_x[-1].tolist() if is_xyz else float(cum_mean_x[-1])
        ),
        "x_std_final": (
            cum_std_x[-1].tolist() if is_xyz else float(cum_std_x[-1])
        ),
        "theta_mean_final": cum_mean_theta[-1].tolist(),
        "theta_std_final": cum_std_theta[-1].tolist(),
    }
    _save_json(chks / "zscore_convergence.json", summary)
    return summary


def check_theta_marginal_histograms(
    shards_dir: Path,
    schema: Any,
    *,
    save_root: Path,
    bins: int = 40,
    max_shards: int = 64,
) -> dict:
    """Per-param theta histograms vs prior bounds, loaded from <root>/shards/<split>/.

    `max_shards` caps the IO; prior coverage stabilises well within ~64
    shards. If shards are *normalized* (theta in [-1, 1]), the histograms
    are plotted against [-1, 1]; otherwise against the schema bounds.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs, chks = _ensure_dirs(save_root)
    paths = sorted(shards_dir.glob("*.npz"))[:max_shards]
    if not paths:
        return {"skipped": True, "reason": f"no shards in {shards_dir}"}

    thetas = []
    for p in paths:
        with np.load(p, allow_pickle=False) as npz:
            thetas.append(np.asarray(npz["theta"], dtype=np.float32))
    theta_all = np.concatenate(thetas, axis=0)
    is_normalized = float(theta_all.min()) >= -1.05 and float(theta_all.max()) <= 1.05
    low_arr, high_arr = schema.prior_low_high()

    d = theta_all.shape[1]
    n_cols = min(d, 4)
    n_rows = int(np.ceil(d / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 2.4 * n_rows))
    axes = np.atleast_2d(axes)
    for j in range(d):
        ax = axes[j // n_cols, j % n_cols]
        ax.hist(theta_all[:, j], bins=bins, histtype="step", density=True)
        if is_normalized:
            ax.axvspan(-1, 1, alpha=0.05, color="grey")
            ax.set_xlim(-1.1, 1.1)
        else:
            ax.axvspan(low_arr[j], high_arr[j], alpha=0.05, color="grey")
            ax.set_xlim(low_arr[j], high_arr[j])
        ax.set_title(schema.names[j], fontsize=9)
    for j in range(d, n_rows * n_cols):
        axes[j // n_cols, j % n_cols].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "theta_marginals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_shards_scanned": len(paths),
        "n_samples": int(theta_all.shape[0]),
        "is_normalized": bool(is_normalized),
    }


def check_coarse_grain_dof_plot(ctx: Any, *, save_root: Path) -> dict:
    """`n_fine_per_cg` vs `n_fine_per_cg_physical` across coarse bins."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs, chks = _ensure_dirs(save_root)
    cg_freqs = np.asarray(ctx.cg_freqs)
    n_count = np.asarray(ctx.n_fine_per_cg)
    n_phys = np.asarray(ctx.n_fine_per_cg_physical)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(cg_freqs, n_count, label="ctx.n_fine_per_cg (simulator count)", lw=1.0)
    ax.plot(cg_freqs, n_phys, label="ctx.n_fine_per_cg_physical (Welch DOF)", lw=1.0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("coarse-bin centre freq [Hz]")
    ax.set_ylabel("DOF per coarse bin")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "coarse_grain_dof.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_count_min": int(n_count.min()), "n_count_max": int(n_count.max()),
        "n_phys_min": int(n_phys.min()), "n_phys_max": int(n_phys.max()),
        "ratio_count_over_phys": (
            (n_count.astype(np.float64) / np.maximum(n_phys.astype(np.float64), 1.0))
            .tolist()
        ),
    }
    _save_json(chks / "coarse_grain_dof.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Heavy (sim-env) checks: need ctx + models
# ---------------------------------------------------------------------------

def check_fiducial_simulation_plot(
    ctx: Any, *, theta_fid: np.ndarray, save_root: Path, channel_idx: int = 0,
    glitch_inputs: Any = None,
    filename_suffix: str = "",
) -> dict:
    """One realisation at the fiducial overlaid on the theory PSD.

    Channel dispatch:
      - X (`SimulatorContext` + single channel): legacy 1D log10 plot.
      - XYZ (`DirectWishartContext`, or fine-Cholesky multi-channel): 3x3 panel
        of the raw sample covariance (3 log10 auto + 3 real off + 3 imag off)
        with the model `C_total(theta_fid)` overlaid as a red dashed reference.

    `glitch_inputs` (fine-grid only): when provided, the single realisation is
    drawn with this glitch loaded. Combined with `filename_suffix`, the
    orchestrator emits ``simulator_check_fiducial.png`` for the background
    and ``simulator_check_fiducial_glitched.png`` for the same realisation
    with a forced glitch.
    """
    import jax
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs, chks = _ensure_dirs(save_root)
    is_xyz = _is_direct_wishart_ctx(ctx)
    is_multi_channel = is_xyz or getattr(ctx, "channels", "X") in ("XYZ", "AET")

    x_one = _simulate_one_realisation(
        theta_fid, ctx, jax.random.PRNGKey(0), glitch_inputs=glitch_inputs,
    )

    if not is_multi_channel:
        # Legacy X / A (single-channel) path.
        log_psd_model = _model_log10_psd_at_theta(
            theta_fid, ctx, channel_idx=channel_idx,
        )
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(ctx.cg_freqs, x_one, lw=0.6, label="realisation")
        ax.plot(ctx.cg_freqs, log_psd_model, lw=1.2, color="tab:orange",
                label="theory PSD")
        ax.set_xscale("log")
        ax.set_xlabel("freq [Hz]"); ax.set_ylabel(r"$\log_{10}$ PSD")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(
            figs / f"simulator_check_fiducial{filename_suffix}.png",
            dpi=150, bbox_inches="tight",
        )
        plt.close(fig)
        return {
            "x_min": float(x_one.min()), "x_max": float(x_one.max()),
            "model_psd_min": float(log_psd_model.min()),
            "model_psd_max": float(log_psd_model.max()),
            "channel": "single",
        }

    # Multi-channel path: 3x3 panel via simreturn.viz.xyz_periodogram.
    from ..viz.xyz_periodogram import plot_xyz_periodogram_panel
    C_noise_cg, C_signal_cg = _compute_C_total_cg(theta_fid, ctx)
    C_total_cg = C_noise_cg + C_signal_cg
    title = "One realisation at fiducial (raw 3x3 sample covariance)"
    if filename_suffix:
        title = title + f"  [{filename_suffix.lstrip('_')}]"
    fig = plot_xyz_periodogram_panel(
        x_one, ctx.cg_freqs, expected=C_total_cg, title=title,
    )
    fig.savefig(
        figs / f"simulator_check_fiducial{filename_suffix}.png",
        dpi=150, bbox_inches="tight",
    )
    plt.close(fig)

    diag_real = np.real(np.diagonal(x_one, axis1=-2, axis2=-1))  # (n_cg, 3)
    return {
        "channel": "multi-channel",
        "diag_real_min": float(diag_real.min()),
        "diag_real_max": float(diag_real.max()),
        "off_re_max_abs": float(np.max(np.abs(np.real([
            x_one[:, 0, 1], x_one[:, 0, 2], x_one[:, 1, 2],
        ])))),
        "off_im_max_abs": float(np.max(np.abs(np.imag([
            x_one[:, 0, 1], x_one[:, 0, 2], x_one[:, 1, 2],
        ])))),
    }


def _x_or_diag_log10(x_realisation: np.ndarray, channel_idx: int) -> np.ndarray:
    """Return per-bin log10 PSD for one channel from a simulator output.

    Handles both shapes the simulator can emit:
      - (N, n_cg) float32: single-channel log10 (X-path single-channel branch).
        The `channel_idx` argument is ignored; the input IS the channel.
      - (N, n_cg, 3, 3) complex: multi-channel sample covariance. Take
        `np.real(x[:, :, k, k])` and log10 with the standard 1e-100 floor.
    """
    x = np.asarray(x_realisation)
    if x.ndim == 2 and not np.iscomplexobj(x):
        return np.asarray(x, dtype=np.float64)
    if x.ndim != 4 or x.shape[-2:] != (3, 3):
        raise ValueError(f"unsupported simulator output shape {x.shape}")
    diag = np.real(x[:, :, channel_idx, channel_idx])
    return np.log10(np.maximum(diag, 1e-100))


def check_whitened_gaussianity_block(
    ctx: Any, *,
    schema: Any,
    theta_fid: np.ndarray,
    save_root: Path,
    n_samples: int = 1000,
    at_fiducial: bool = True,
    at_random: bool = True,
    rng_seed: int = 17,
    sim_chunk_size: int = 128,
    glitch_rng: np.random.Generator | None = None,
    filename_suffix: str = "",
) -> dict:
    """KS-test the gaussianity of standardised residuals at fiducial + random θ.

    Two flavours:
      - `at_fiducial`: simulate `n_samples` draws at one θ; standardise against
        that θ's model PSD; KS one population.
      - `at_random`: simulate one draw per random prior θ; standardise each
        against its own model PSD; KS the pooled population.

    Channel dispatch:
      - Single-channel run (X / A): one log10 PSD population, one KS pair.
      - Multi-channel run (XYZ / AET, fine-Cholesky or direct-coarse-Wishart):
        the same Bartlett log-Gamma KS test is applied **independently on each
        of the 3 auto channels** (XX, YY, ZZ) since each diagonal of a
        complex-Wishart sample is Gamma-distributed bin-by-bin. Off-diagonals
        carry no clean N(0,1) reduction without further derivation; we report
        the mean (≈ 0) and std of their real and imaginary parts as a softer
        sanity.

    `sim_chunk_size` caps the live simulator-side memory (`(B, n_fine, 3, 3)`
    for the fine-Cholesky path; `(B, n_cg, 3, 3)` for direct-Wishart).
    """
    import jax
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..core.priors import sample_prior

    figs, chks = _ensure_dirs(save_root)
    n_fine_per_cg = np.asarray(ctx.n_fine_per_cg)
    n_samples = max(1, int(n_samples))
    keybase = jax.random.PRNGKey(rng_seed)

    is_xyz = _is_direct_wishart_ctx(ctx)
    is_multi_channel = is_xyz or getattr(ctx, "channels", "X") in ("XYZ", "AET")
    channels_to_test = [0, 1, 2] if is_multi_channel else [0]
    channel_labels = ["XX", "YY", "ZZ"] if is_multi_channel else ["x"]

    out: dict[str, Any] = {"channels_tested": channel_labels}

    # Simulate fiducial-cluster + per-theta-random batches once and reuse.
    t_obs = float(getattr(ctx, "t_obs_seconds", 0.0))
    if at_fiducial:
        thetas_fid = np.broadcast_to(theta_fid[None, :], (n_samples, theta_fid.shape[0])).copy()
        x_fid = _chunked_simulate(
            thetas_fid, ctx, keybase, sim_chunk_size,
            glitch_rng=glitch_rng, t_obs_seconds=t_obs,
        )
    if at_random:
        rng = np.random.default_rng(rng_seed + 1)
        thetas_rand = sample_prior(schema, n_samples, rng).astype(np.float32)
        x_rand = _chunked_simulate(
            thetas_rand, ctx, jax.random.fold_in(keybase, 1), sim_chunk_size,
            glitch_rng=glitch_rng, t_obs_seconds=t_obs,
        )

    from scipy.special import digamma, polygamma
    from scipy.stats import kstest

    N = n_fine_per_cg.astype(np.float64)
    mean_shift = (digamma(N) - np.log(N)) / np.log(10.0)
    std_g = np.sqrt(polygamma(1, N) / (np.log(10.0) ** 2))

    # Per-channel KS results
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x_grid = np.linspace(-4, 4, 200)
    ax.plot(x_grid, np.exp(-0.5 * x_grid ** 2) / np.sqrt(2 * np.pi),
            lw=0.8, color="k", label="N(0,1)")

    for ch_idx, lab in zip(channels_to_test, channel_labels):
        ch_out: dict[str, Any] = {}

        if at_fiducial:
            log_p_fid = _x_or_diag_log10(x_fid, ch_idx)
            log_psd_fid = _model_log10_psd_at_theta(theta_fid, ctx, channel_idx=ch_idx)
            res_fid = whitened_gaussianity(log_p_fid, log_psd_fid, n_fine_per_cg)
            ch_out["at_fiducial"] = {
                "ks_stat": res_fid.ks_stat, "ks_pvalue": res_fid.ks_pvalue,
                "mean_residual": res_fid.mean_residual, "std_residual": res_fid.std_residual,
                "n_bins": res_fid.n_bins_tested,
            }
            r_fid_flat = (
                (log_p_fid.astype(np.float64) - log_psd_fid - mean_shift) / std_g
            ).ravel()
            ax.hist(
                r_fid_flat, bins=80, histtype="step", density=True,
                label=f"fid {lab}" if is_multi_channel else "fiducial",
            )

        if at_random:
            log_p_rand = _x_or_diag_log10(x_rand, ch_idx)
            residuals_all = []
            for i in range(n_samples):
                log_psd_i = _model_log10_psd_at_theta(
                    thetas_rand[i], ctx, channel_idx=ch_idx,
                )
                r = (log_p_rand[i] - log_psd_i - mean_shift) / std_g
                residuals_all.append(r)
            flat = np.concatenate(residuals_all, axis=0)
            stat, p = kstest(flat, "norm")
            ch_out["at_random"] = {
                "ks_stat": float(stat), "ks_pvalue": float(p),
                "mean_residual": float(flat.mean()), "std_residual": float(flat.std()),
                "n_bins": int(flat.size),
            }
            ax.hist(
                flat, bins=80, histtype="step", density=True,
                label=f"prior {lab}" if is_multi_channel else "random prior",
            )

        out[lab] = ch_out

    ax.set_xlabel("standardised residual"); ax.set_ylabel("density")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(
        figs / f"whitened_gaussianity{filename_suffix}.png",
        dpi=150, bbox_inches="tight",
    )
    plt.close(fig)

    # Multi-channel: also report off-diagonal mean (zero-mean by symmetry).
    if is_multi_channel:
        x_for_off = x_rand if at_random else x_fid
        if np.iscomplexobj(x_for_off):
            off_pairs = [(0, 1), (0, 2), (1, 2)]
            off_summary = {}
            for (i, j) in off_pairs:
                re = np.real(x_for_off[:, :, i, j])
                im = np.imag(x_for_off[:, :, i, j])
                off_summary[f"S_{i}{j}"] = {
                    "re_mean": float(re.mean()), "re_std": float(re.std()),
                    "im_mean": float(im.mean()), "im_std": float(im.std()),
                }
            out["off_diagonals"] = off_summary

    _save_json(chks / f"whitened_gaussianity{filename_suffix}.json", out)
    return out


def check_per_bin_snr_plot(
    ctx: Any, *, theta_fid: np.ndarray, save_root: Path, channel_idx: int = 0,
    glitch_overlay_params: np.ndarray | None = None,
) -> dict:
    """Per-coarse-bin SNR² contributions and total SNR at the fiducial θ.

    Channel dispatch:
      - Single-channel ctx: one curve at `channel_idx`.
      - Multi-channel (XYZ / AET): three curves (X, Y, Z) overlaid; the JSON
        summary reports per-channel `snr_total` and the largest of the three.

    `glitch_overlay_params` (fine-grid only, shape ``(4,)`` =
    ``(tau, log_dv, beta, mosa_id)``): if provided AND the ctx has the
    glitch machinery wired, overlay the per-bin match-filter SNR² of that
    injected glitch on top of the galactic-SNR curves. Uses
    ``compute_expected_glitch_snr_per_bin`` so the overlay is fully
    consistent with the simulator's ``δz = TF · Δν̃ / √t_obs`` convention.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .snr import compute_expected_snr

    figs, chks = _ensure_dirs(save_root)
    is_xyz = _is_direct_wishart_ctx(ctx)
    is_multi_channel = is_xyz or getattr(ctx, "channels", "X") in ("XYZ", "AET")

    # Pre-compute glitch SNR overlay if requested (only fine-grid multi-channel).
    glitch_overlay: dict[str, np.ndarray] | None = None
    if (
        glitch_overlay_params is not None
        and not is_xyz
        and _ctx_has_active_glitches(ctx)
    ):
        glitch_overlay = compute_expected_glitch_snr_per_bin(
            ctx, glitch_overlay_params, theta_fid,
        )

    if not is_multi_channel:
        snr = compute_expected_snr(theta_fid, ctx, channel_idx=channel_idx)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(snr["freqs"], snr["snr_per_bin"], lw=0.8, label="galactic")
        if glitch_overlay is not None:
            ax.plot(
                glitch_overlay["freqs"],
                glitch_overlay["snr_per_bin"][channel_idx],
                lw=0.8, color="tab:red", label="injected glitch",
            )
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("freq [Hz]"); ax.set_ylabel("per-bin SNR²")
        ax.set_title(f"total SNR = {snr['snr']:.2f}", fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figs / "per_bin_snr.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        summary = {
            "snr_total": float(snr["snr"]),
            "n_signal_dominated_bins": int(np.sum(snr["snr_per_bin"] > 1.0)),
            "n_bins": int(snr["snr_per_bin"].shape[0]),
            "channel": "single",
        }
        if glitch_overlay is not None:
            summary["injected_glitch_snr_total"] = float(
                glitch_overlay["snr_total"][channel_idx]
            )
        _save_json(chks / "per_bin_snr.json", summary)
        return summary

    # Multi-channel: report SNR for each diagonal (XX / YY / ZZ).
    labels = ("XX", "YY", "ZZ")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    per_channel: dict[str, dict] = {}
    for k, lab in enumerate(labels):
        snr = compute_expected_snr(theta_fid, ctx, channel_idx=k)
        ax.plot(snr["freqs"], snr["snr_per_bin"], lw=0.8, label=f"gal {lab}")
        per_channel[lab] = {
            "snr_total": float(snr["snr"]),
            "n_signal_dominated_bins": int(np.sum(snr["snr_per_bin"] > 1.0)),
        }
    if glitch_overlay is not None:
        for k, lab in enumerate(labels):
            ax.plot(
                glitch_overlay["freqs"],
                glitch_overlay["snr_per_bin"][k],
                lw=0.8, ls="--", label=f"glitch {lab}",
            )
            per_channel[lab]["injected_glitch_snr_total"] = float(
                glitch_overlay["snr_total"][k]
            )
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("freq [Hz]"); ax.set_ylabel("per-bin SNR²")
    ax.set_title(
        "per-channel SNR² | total: "
        + "  ".join(f"{k}={per_channel[k]['snr_total']:.2f}" for k in labels),
        fontsize=9,
    )
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figs / "per_bin_snr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "channel": "multi-channel",
        "per_channel": per_channel,
        "n_bins": int(snr["snr_per_bin"].shape[0]),
        "snr_total_max": float(max(per_channel[k]["snr_total"] for k in labels)),
    }
    _save_json(chks / "per_bin_snr.json", summary)
    return summary


def compute_expected_glitch_snr_per_bin(
    ctx: Any,
    glitch_params: np.ndarray,
    theta_fid: np.ndarray,
) -> dict[str, np.ndarray]:
    """Match-filter SNR of an injected glitch on the coarse grid.

    Computes per-bin ``2 |δz_k|² / C_k(f) × N_j`` for each TDI channel, where
    ``δz`` is the simulator's exact injection (TF · Δν̃ / √t_obs averaged
    onto the coarse grid) and ``C_k(f)`` is the per-bin TOTAL covariance at
    ``theta_fid``. Summing over bins gives SNR², so ``snr_total`` is the SNR
    itself.

    Inputs:
        ctx: a fine-grid SimulatorContext with an active shapelet injector
            (link-12 or general-link family).
        glitch_params: ``(4,)`` array ``(tau, log_dv, beta, mosa_id)``.
        theta_fid: ``(theta_dim,)`` fiducial θ used for the noise PSD divisor.

    Returns dict with:
        ``freqs (n_cg,)``, ``snr_per_bin (3, n_cg)``, ``snr_total (3,)``.
    """
    import jax
    import jax.numpy as jnp

    from .glitch import shapelet_ft_jax

    fine_freqs = np.asarray(ctx.fine_freqs)
    tau, log_dv, beta, mosa = (
        float(glitch_params[0]), float(glitch_params[1]),
        float(glitch_params[2]), float(glitch_params[3]),
    )
    t_obs = float(ctx.t_obs_seconds)
    cb = np.asarray(ctx.glitch_injector.channel_basis_mat)

    dnu = np.asarray(shapelet_ft_jax(jnp.asarray(fine_freqs), tau, log_dv, beta))
    # Per-MOSA transfer straight off the injector, so this check follows whichever
    # family the run configured. `ShapeletInjector` returns its link-12 closed
    # form at `self.T_arm`; `GeneralLinkShapeletInjector` returns
    # column `mosa` of the general unequal-arm matrix.
    tf_xyz = np.asarray(ctx.glitch_injector.tf_xyz_for_mosa(fine_freqs, mosa))
    dz_xyz_fine = tf_xyz * dnu[None, :] / np.sqrt(t_obs)             # (3, n_fine)
    dz_chan_fine = cb @ dz_xyz_fine                                  # (3, n_fine)

    # Per-fine-bin |δz|² then segment-mean onto coarse: same path the
    # simulator's periodogram takes.
    abs2_fine = np.real(dz_chan_fine * np.conj(dz_chan_fine))        # (3, n_fine)
    n_cg = ctx.cg_freqs.shape[0]
    n_fine_per_cg = np.asarray(ctx.n_fine_per_cg, dtype=np.float64)
    abs2_cg = np.zeros((3, n_cg), dtype=np.float64)
    assign = np.asarray(ctx.cg_assignment)
    for ch in range(3):
        np.add.at(abs2_cg[ch], assign, abs2_fine[ch])
    abs2_cg /= np.maximum(n_fine_per_cg[None, :], 1.0)

    # Noise+galaxy PSD on coarse grid at the fiducial θ, per channel diagonal.
    C_noise_cg, C_signal_cg = _compute_C_total_cg(theta_fid, ctx)
    C_total_cg = C_noise_cg + C_signal_cg
    C_diag = np.real(np.diagonal(C_total_cg, axis1=-2, axis2=-1)).T   # (3, n_cg)
    C_diag = np.maximum(C_diag, 1e-100)

    # Factor 2: the STANDARD matched-filter SNR is `SNR^2 = 4 int |h|^2/S df`, which
    # on the periodogram footing is `2 * sum_f dz^H C^-1 dz` (see the convention
    # block in `simulator/snr.py`); the quadratic form alone is `SNR^2 / 2`, i.e.
    # sqrt(2) low.
    #
    # NOTE the glitch's own amplitude carries a SEPARATE, deliberate 1/sqrt(2) offset
    # folded into its `log_dv` prior (`glitch.py`, kept so existing glitch shards
    # stay reproducible),
    # so a glitch SNR and an MBHB SNR at equal `sum |dz|^2/C` describe transients whose
    # physical amplitudes differ by sqrt(2). Say so wherever both are reported.
    snr_per_bin = 2.0 * abs2_cg / C_diag * n_fine_per_cg[None, :]
    snr_total = np.sqrt(snr_per_bin.sum(axis=-1))
    return {
        "freqs": np.asarray(ctx.cg_freqs),
        "snr_per_bin": snr_per_bin,
        "snr_total": snr_total,
    }


def check_whittle_at_fiducial(
    ctx: Any, models: Any, metadata: Any, *,
    theta_fid: np.ndarray, save_root: Path,
    orbits_root: Path | str | None = None,
    glitch_inputs: Any = None,
    filename_suffix: str = "",
) -> dict:
    """Evaluate the reference loglikelihood at the fiducial; sanity-check
    finiteness and per-parameter sensitivity.

    Uses the canonical coarse-grid recipe (`reference.wishart.build_
    reference_loglikelihood`), the same closure the sim-side eryn pass uses, so
    the check verifies exactly the path that goes into MCMC. The
    `loglikelihood` closure dispatches internally on `metadata.channels`:
    Whittle/Gamma on the (0,0) diagonal for X / A; full-Wishart on the (n_cg,
    3, 3) complex sample covariance for XYZ / AET. This wrapper simulates one
    realisation (via the run's actual hot-path simulator: fine-Cholesky for
    X, direct-Wishart for XYZ) and feeds the matching observation format.
    """
    import jax

    from ..reference.wishart import build_reference_loglikelihood

    figs, chks = _ensure_dirs(save_root)  # noqa: F841 (figs unused; kept for parity)
    if orbits_root is None:
        orbits_root = save_root
    # This is a noise+galaxy finiteness sanity check on glitch-free fiducials, so
    # it stays on the central "background" likelihood regardless of the run's
    # reference.likelihood selection.
    loglike, _bundle = build_reference_loglikelihood(
        metadata, orbits_root, likelihood="background",
    )

    # Channel-aware simulator dispatch.
    x_fid = _simulate_one_realisation(
        theta_fid, ctx, jax.random.PRNGKey(0), glitch_inputs=glitch_inputs,
    )
    ll_truth = float(loglike(theta_fid, x_fid))

    # Per-param ±1% gradient sanity.
    deltas = []
    for j in range(theta_fid.shape[0]):
        bumped = theta_fid.copy()
        bumped[j] += 0.01 * max(abs(theta_fid[j]), 1.0)
        try:
            deltas.append(float(loglike(bumped, x_fid)) - ll_truth)
        except Exception:
            deltas.append(float("nan"))

    summary = {
        "channels": str(metadata.channels),
        "draw_method": getattr(metadata, "simulator_draw_method",
                               "fine_cholesky_coarse_grain"),
        "loglike_at_truth": ll_truth,
        "loglike_finite": bool(np.isfinite(ll_truth)),
        "perturb_logL_deltas": deltas,
    }
    _save_json(chks / f"whittle_at_fiducial{filename_suffix}.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_post_sim_checks(
    root: Path,
    metadata: Any,
    ctx: Any,
    models: Any,
    *,
    bootstrap_theta: np.ndarray | None = None,
    bootstrap_x: np.ndarray | None = None,
    cfg: ChecksConfig,
    sim_t0: float | None = None,
    sim_chunk_size: int = 128,
    whitening: Any = None,
) -> dict:
    """Dispatch the enabled `check_*` wrappers; collect all summaries.

    Called by `_generate_and_save_dataset_fine_cholesky` (X path) and by
    `_generate_and_save_dataset_xyz` (XYZ path, direct-coarse-Wishart). Each
    individual check wrapper duck-types the ctx via `_is_direct_wishart_ctx`
    and produces channel-appropriate output.

    `whitening` is required when `bootstrap_x` is complex (XYZ): the z-score
    convergence check applies matrix prewhitening + the linear 9-channel
    decomposition + band-order before computing per-channel running stats.
    """
    from ..core.pacer import banner as _banner
    from ..core.reference_obs import fiducial_theta

    if not cfg.enabled:
        return {"skipped": True, "reason": "checks.enabled=False"}

    summaries: dict[str, Any] = {}

    # MBHB gate first: it RAISES on a bad duration budget, and there is no point
    # producing plots for a run that must not start.
    if getattr(cfg, "mbhb_injection", False):
        try:
            summaries["mbhb_injection"] = check_mbhb_injection(root, metadata, ctx)
            mb = summaries["mbhb_injection"]
            if not mb.get("skipped") and sim_t0 is not None:
                # LABEL THE SNR HONESTLY. With `mbhb.snr_target` on, this probe
                # distribution is the PRE-RESCALE one at the config's reference
                # `log10_DL`, not what gets injected, and the banner says so as the
                # JSON does: a probe SNR range printed next to the configured SNR box
                # reads as a mislabelled SNR. The realised values live in each
                # shard's / obs's `mbhb_snr` field.
                box = mb["snr"].get("target_box")
                if box is None:
                    snr_str = (
                        f"injected SNR {mb['snr']['min']:.1f}..{mb['snr']['max']:.1f} "
                        f"(median {mb['snr']['median']:.1f})"
                    )
                else:
                    snr_str = (
                        f"SNR BEFORE RESCALING {mb['snr']['min']:.1f}.."
                        f"{mb['snr']['max']:.1f} (median {mb['snr']['median']:.1f}); "
                        f"INJECTED SNR is drawn {box['kind']} in "
                        f"[{box['low']:.0f}, {box['high']:.0f}] per sample "
                        f"(see `mbhb_snr` in the shards)"
                    )
                _banner("checks", sim_t0,
                        f"mbhb: {snr_str}; "
                        f"power>4mHz <= {mb['band']['frac_power_above_4mHz_max']:.2e}; "
                        f"{mb['band_occupancy_loudest']['n_coarse_bins_touched']}"
                        f"/{mb['band_occupancy_loudest']['n_cg']} coarse bins touched")
        except Exception:
            # A duration-budget failure MUST stop the run: it means some waveform
            # would be truncated. Re-raise rather than recording a warning.
            raise
    schema = metadata.schema
    theta_fid = fiducial_theta(schema)

    # Glitch-mixed runs additionally re-run each sim-dependent check on a
    # forced-glitch population, saving side-by-side outputs with the
    # `_glitched` suffix. The baseline (no-glitch) panels keep their existing
    # filenames so historical runs / dashboards don't break.
    rate_hz = metadata.glitch.resolved_rate_hz(metadata.freq.t_obs_seconds)
    glitches_active = rate_hz > 0.0 and _ctx_has_active_glitches(ctx)

    def _say(msg: str) -> None:
        if sim_t0 is not None:
            _banner("checks", sim_t0, msg)

    if cfg.coarse_grain_dof_plot:
        _say("coarse-grain DOF plot ...")
        summaries["coarse_grain_dof"] = check_coarse_grain_dof_plot(ctx, save_root=root)

    if cfg.theta_marginal_histograms:
        _say("theta marginal histograms ...")
        for split in ("train", "test"):
            shards_dir = root / "shards" / split
            if shards_dir.exists():
                summaries[f"theta_marginals_{split}"] = check_theta_marginal_histograms(
                    shards_dir, schema, save_root=root,
                )

    if cfg.zscore_convergence is not None and bootstrap_x is not None and bootstrap_theta is not None:
        _say("z-score convergence plot ...")
        summaries["zscore_convergence"] = check_zscore_convergence(
            np.asarray(bootstrap_x), np.asarray(bootstrap_theta),
            every=cfg.zscore_convergence.every, save_root=root,
            whitening=whitening,
        )

    if cfg.fiducial_simulation_plot:
        _say("fiducial simulation plot ...")
        summaries["fiducial_simulation"] = check_fiducial_simulation_plot(
            ctx, theta_fid=theta_fid, save_root=root,
        )
        if glitches_active:
            _say("fiducial simulation plot (glitched overlay) ...")
            gi_one = _draw_check_glitch_inputs(
                ctx, n_samples=1, t_obs_seconds=metadata.freq.t_obs_seconds,
                seed=11,
            )
            summaries["fiducial_simulation_glitched"] = check_fiducial_simulation_plot(
                ctx, theta_fid=theta_fid, save_root=root,
                glitch_inputs=gi_one,
                filename_suffix="_glitched",
            )

    if cfg.per_bin_snr_plot:
        _say("per-bin SNR plot ...")
        overlay_params = None
        if glitches_active:
            # Pick a "median" glitch from the prior box (τ=t_obs/2, log Δv̇ mid,
            # β=√(low·high) geometric mean) so the overlay is reproducible.
            from .glitch import ShapeletInjector

            inj = ctx.glitch_injector
            if isinstance(inj, ShapeletInjector):
                priors = inj.priors
                tau_hi = (priors.tau_high if priors.tau_high is not None
                          else float(metadata.freq.t_obs_seconds))
                tau_mid = 0.5 * (priors.tau_low + tau_hi)
                ldv_mid = 0.5 * (priors.log_dv_low + priors.log_dv_high)
                beta_mid = float(np.sqrt(priors.beta_low * priors.beta_high))
                overlay_params = np.array(
                    [tau_mid, ldv_mid, beta_mid, float(inj.mosa_ids[0])],
                    dtype=np.float64,
                )
        summaries["per_bin_snr"] = check_per_bin_snr_plot(
            ctx, theta_fid=theta_fid, save_root=root,
            glitch_overlay_params=overlay_params,
        )

    if cfg.whitened_gaussianity is not None:
        _say(
            f"whitened gaussianity block (n={cfg.whitened_gaussianity.n_samples}, "
            f"sim_chunk_size={sim_chunk_size}) ..."
        )
        summaries["whitened_gaussianity"] = check_whitened_gaussianity_block(
            ctx, schema=schema, theta_fid=theta_fid, save_root=root,
            n_samples=cfg.whitened_gaussianity.n_samples,
            at_fiducial=cfg.whitened_gaussianity.at_fiducial,
            at_random=cfg.whitened_gaussianity.at_random,
            sim_chunk_size=sim_chunk_size,
        )
        if glitches_active:
            _say("whitened gaussianity block (glitched, expected to FAIL the KS test) ...")
            summaries["whitened_gaussianity_glitched"] = check_whitened_gaussianity_block(
                ctx, schema=schema, theta_fid=theta_fid, save_root=root,
                n_samples=cfg.whitened_gaussianity.n_samples,
                at_fiducial=cfg.whitened_gaussianity.at_fiducial,
                at_random=cfg.whitened_gaussianity.at_random,
                sim_chunk_size=sim_chunk_size,
                glitch_rng=np.random.default_rng(2027),
                filename_suffix="_glitched",
            )

    if cfg.whittle_likelihood_at_fiducial:
        _say("Whittle likelihood at fiducial ...")
        summaries["whittle_at_fiducial"] = check_whittle_at_fiducial(
            ctx, models, metadata, theta_fid=theta_fid, save_root=root,
            orbits_root=root,
        )
        if glitches_active:
            _say("Whittle likelihood at fiducial (glitched) ...")
            gi_one = _draw_check_glitch_inputs(
                ctx, n_samples=1, t_obs_seconds=metadata.freq.t_obs_seconds,
                seed=29,
            )
            summaries["whittle_at_fiducial_glitched"] = check_whittle_at_fiducial(
                ctx, models, metadata, theta_fid=theta_fid, save_root=root,
                orbits_root=root,
                glitch_inputs=gi_one,
                filename_suffix="_glitched",
            )

    _ensure_dirs(root)
    _save_json(root / "checks" / "summary.json", summaries)
    if sim_t0 is not None:
        _banner("checks", sim_t0, f"done ({len(summaries)} checks); see {root / 'checks'}")
    return summaries


# ---------------------------------------------------------------------------
# MBHB injection check (cold path)
# ---------------------------------------------------------------------------

def check_mbhb_injection(
    root: Path,
    metadata: Any,
    ctx: Any,
    *,
    n_probe: int = 64,
    seed: int = 0,
) -> dict:
    """Cold-path gate on the MBHB injection. Inert when the MBHB is disabled.

    Three things, all of them cheap:

    1. **The duration budget**, verified against phentax over the corners of the
       configured `(Mc, q, chi)` box. `calibrate_duration_model` RAISES if
       `pre_safety` or `post_merger_support_m` is too small, reporting the value
       actually required. A budget that is too small lets a waveform start before
       the record, which loses real signal AND leaves a step discontinuity.
    2. **Band containment**: what fraction of the injected `|delta_z|^2` lands
       ABOVE the analysis band's `f_max` (it should be negligible) and below
       `f_low`. Catches a `dt` that aliases, or a taper that is not doing its job.
    3. **The injected-SNR distribution** and where in the band the transient sits,
       which is the information needed to judge the `log10_DL` box and to
       know which coarse bins are contaminated.

    Writes `checks/mbhb_injection.json`. Returns the summary dict.
    """
    from ..core.pacer import banner as _banner

    if not getattr(metadata, "mbhb", None) or not metadata.mbhb.enabled:
        return {"skipped": True, "reason": "mbhb disabled"}

    inj = getattr(ctx, "mbhb_injector", None)
    if inj is None or int(getattr(ctx, "mbhb_n_max", 0)) == 0:
        return {"skipped": True, "reason": "no MBHB injector on the context"}

    from .mbhb import MBHBInputs
    from .mbhb_waveform import P, calibrate_duration_model, mc_q_to_m1_m2
    from .snr import mbhb_matched_filter_snr_fine, mbhb_snr_per_coarse_bin

    out: dict[str, Any] = {}
    priors = inj.priors
    pri = priors.resolved()

    # --- 1. duration budget ------------------------------------------------
    mc = pri["log10_Mc"]
    mc_lo = 10.0 ** float(mc.fixed if mc.is_fixed else mc.low)
    mc_hi = 10.0 ** float(mc.fixed if mc.is_fixed else mc.high)
    qp = pri["log10_q"]
    q_lo = 10.0 ** float(qp.fixed if qp.is_fixed else qp.low)
    c1, c2 = pri["chi1"], pri["chi2"]

    def _chi_max(spec):
        return abs(float(spec.fixed)) if spec.is_fixed else max(
            abs(float(spec.low)), abs(float(spec.high))
        )

    chi_max = max(_chi_max(c1), _chi_max(c2))
    out["duration"] = calibrate_duration_model(
        inj._gen, mc_low=mc_lo, mc_high=max(mc_hi, mc_lo * 1.000001),
        q_low=q_lo, chi_abs_max=chi_max,
        pre_safety=priors.pre_safety, post_factor_m=priors.post_factor_m,
    )
    out["duration"]["configured_pre_safety"] = float(priors.pre_safety)
    out["duration"]["configured_post_factor_m"] = float(priors.post_factor_m)

    # --- 2 + 3. inject a probe population ---------------------------------
    rng = np.random.default_rng(int(seed))
    theta = priors.sample(rng, int(n_probe), metadata.freq.t_obs_seconds)
    inputs = MBHBInputs(
        mask=np.ones((int(n_probe), 1), dtype=bool), params=theta[:, None, :].copy()
    )
    dz = np.asarray(inj.delta_z_batch(inputs))

    out["finite"] = bool(np.all(np.isfinite(dz)))

    # band containment: the fine grid spans exactly [f_min, f_max], so anything
    # the waveform put outside is already gone. What we CAN check is how much
    # power sits in the top/bottom decade of the band, which is where aliasing or
    # a failed taper would show up.
    freqs = np.asarray(inj.spec.fine_freqs())
    p = (np.abs(dz) ** 2).sum(axis=1)                       # (n, n_fine)
    tot = p.sum(axis=1)
    good = tot > 0
    f_low = float(priors.f_low_hz)
    above = p[:, freqs > 4.0e-3].sum(axis=1)
    below = p[:, freqs < f_low].sum(axis=1)
    out["band"] = {
        "frac_power_above_4mHz_max": float((above[good] / tot[good]).max()) if good.any() else 0.0,
        "frac_power_below_f_low_max": float((below[good] / tot[good]).max()) if good.any() else 0.0,
        "f_low_hz": f_low,
        "f_max_hz": float(metadata.freq.f_max),
        "nyquist_hz": float(0.5 / metadata.mbhb.dt_seconds),
    }

    # INJECTED-SNR DISTRIBUTION, PER OBSERVATION.
    #
    # Each probe waveform is scored against a covariance built at its OWN stochastic
    # theta, drawn from the prior alongside it. A fixed fiducial theta cannot stand
    # in: the transient puts much of its SNR^2 below 1 mHz, where the galactic
    # foreground dominates the instrument noise, so at FIXED MBHB parameters the SNR
    # varies by large factors across prior theta draws.
    #
    # `snr` is the STANDARD matched-filter SNR (`snr.py` convention block).
    from ..core.priors import sample_prior
    from .snr import total_covariance_fine

    theta_bg = sample_prior(metadata.schema, int(n_probe), np.random.default_rng(int(seed) + 1))
    snr = np.empty(int(n_probe), dtype=np.float64)
    for i in range(int(n_probe)):
        C_i = total_covariance_fine(np.asarray(theta_bg[i], dtype=np.float64), ctx)
        snr[i] = float(mbhb_matched_filter_snr_fine(dz[i], C_i)[0])
        del C_i
    out["snr"] = {
        "n_probe": int(n_probe),
        "convention": "standard matched filter, sqrt(4 int |h|^2/S df)",
        "denominator": "total stochastic covariance (noise+galaxy+cosmo) at each "
                       "probe's OWN prior theta",
        "min": float(snr.min()), "median": float(np.median(snr)),
        "max": float(snr.max()),
        "q05": float(np.quantile(snr, 0.05)), "q95": float(np.quantile(snr, 0.95)),
    }
    if metadata.mbhb.snr_target_enabled:
        lo, hi, kind = metadata.mbhb.snr_target_box()
        out["snr"]["target_box"] = {"low": lo, "high": hi, "kind": kind}
        out["snr"]["note"] = (
            "snr_target is ON, so the SIMULATED amplitudes are rescaled per sample to "
            "hit that box; the distribution above is the UNRESCALED prior draw and is "
            "reported to show what the raw log10_DL prior would have produced."
        )
    # The loudest probe drives the band-occupancy report below; keep its covariance.
    C = total_covariance_fine(
        np.asarray(theta_bg[int(np.argmax(snr))], dtype=np.float64), ctx
    )

    # where in the band: cumulative SNR^2 of the LOUDEST probe
    k = int(np.argmax(snr))
    per_bin = mbhb_snr_per_coarse_bin(dz[k], C, ctx.cg_assignment,
                                     metadata.freq.n_cg)
    cum = np.cumsum(per_bin) / max(per_bin.sum(), 1e-300)
    f_rep = metadata.freq.coarse_freqs()
    n_cg = int(metadata.freq.n_cg)
    out["band_occupancy_loudest"] = {
        f"f_at_{int(100*q)}pct": float(f_rep[min(int(np.searchsorted(cum, q)), n_cg - 1)])
        for q in (0.5, 0.9, 0.99)
    }
    out["band_occupancy_loudest"]["n_coarse_bins_touched"] = int(
        (per_bin > 1e-6 * per_bin.max()).sum()
    )
    out["band_occupancy_loudest"]["n_cg"] = n_cg

    d = root / "checks"
    d.mkdir(parents=True, exist_ok=True)
    (d / "mbhb_injection.json").write_text(json.dumps(out, indent=2, default=float))
    return out
