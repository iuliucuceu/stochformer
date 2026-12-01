"""DEPRECATED (2026-11-06): the direct coarse-grid Wishart draw (`simulator.draw_method:
direct_coarse_wishart`), superseded by the fine-grid Cholesky draw; last used by
run23; known issues: no glitch support (build_direct_wishart_context raises on a
glitch rate). See DEPRECATED.md.

Direct coarse-grid complex-Wishart draw.

An alternative to the fine-grid Cholesky-then-coarse-grain draw
(`simulate.py`): a single-step draw on the coarse grid,

    S_j ~ ComplexWishart_{k_j}(C_j(θ) / k_j),  j = 1..n_cg

with `k_j = ctx.n_fine_per_cg[j]` (the fine-grid simulator's count of fine
bins per coarse bin, `simulate.fine_to_coarse_assignment`). Algorithmically:

    L_j = chol(C_j + ε_j I)        # ε_j = reg_eps · trace(C_j)/3 (per-bin)
    A_j = Bartlett-Cholesky of complex Wishart_{k_j}(I, p=3)
        = lower-triangular complex 3x3 with
            A_{ii} = sqrt(Gamma(k_j - i, 1))    (real, positive)
            A_{ij} = CN(0, 1)                    (i > j)
    S_j = L_j (A_j A_j^H) L_j^H / k_j

This is mathematically equivalent to drawing `k_j` complex normals
ε ~ CN(0, C_j), forming `S_j = (1/k_j) Σ ε ε^H`, but uses only 9 random
scalars per coarse bin per draw (3 chi-squared, 3 complex normal) instead
of `3 * k_j` complex normals · memory becomes O(n_cg) instead of
O(n_cg * k_max) and the hot path stays JIT-friendly.

The Cholesky regularization (`reg_eps · trace(C)/3 · I`) is a defensive
numerical floor only · set deliberately tiny (1e-12) so that
`E[S] ≈ C(θ)` to within float64 precision and the eryn Wishart loglik
(which evaluates the un-regularized `C(θ)`) is unbiased. The
`MatrixWhitening` prewhitener on the network side has its OWN
`regularization_eps` (default 1e-6) acting on a different matrix
(`C_noise(θ_noise=0)`) at a different time (cold-path build); the two
are not coupled. Matching the whitener's 1e-6 here would leak the
regularizer into the data and bias the eryn-XYZ OMS posterior towards the
prior wall at f ≲ 1e-3 Hz.

Selected by `simulator.draw_method: direct_coarse_wishart`; the default
`fine_cholesky_coarse_grain` dispatches to `simulate.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.metadata import ChannelSet, SimulationMetadata
from ..core.parameters import ParameterSchema
from .channels import channel_index, is_single_channel


# Default Cholesky regularization for the per-bin `chol(C + ε·trace(C)/3·I)`.
# Chosen as a numerical floor only: it must be SMALL enough that the implied
# `E[S] = C + εI` per bin agrees with the eryn loglik's un-regularized model
# C to within float64 precision (so the loglik chi-2 holds across the band),
# and BIG enough that c128 Cholesky stays well-defined at the worst bin
# condition (cond ~ 1e9 at f_min=3e-5 Hz). 1e-12 sits comfortably between
# those bounds: `c128_eps × cond_max ~ 1e-7`, and the regularizer adds 1e-12
# of the trace. Matching MatrixWhitening's 1e-6 would leak the regularizer into
# the data and bias the XYZ OMS posterior; the two regs are independent.
DEFAULT_REGULARIZATION_EPS: float = 1e-12


@dataclass
class DirectWishartContext:
    """Cold-path artefacts for the direct-coarse-Wishart draw.

    Mirrors the field layout of `simulate.SimulatorContext` but keeps the
    backgrounds models on the COARSE grid (no fine-grid backgrounds models
    at all: direct-Wishart never evaluates `C(f)` at fine bins). `k_seg`
    (alias `n_fine_per_cg`) is the fine-grid simulator's count of fine bins
    per coarse bin, used only as the Wishart DOF, never to build a
    fine-grid covariance.

    `regularization_eps` is a numerical floor for the per-bin Cholesky of
    `C(θ) + ε·trace(C)/3·I` (default 1e-12). It is INDEPENDENT of the
    `MatrixWhitening` prewhitener's own `regularization_eps`: the two act
    on different matrices (`C_total(θ)` vs `C_noise(0)`) and at different
    times (per draw vs once cold-path). Keep this small so the simulator's
    `E[S] ≈ C(θ)` to float64 precision; the prewhitener's reg is the knob
    for shaping the network's null-direction dynamic range.
    """

    cg_models: Any                 # SimulatorModels on cg_freqs
    schema: ParameterSchema
    cg_signal_response_ref: Any    # jax array (n_cg, 3, 3) complex
    cg_freqs: np.ndarray           # numpy (n_cg,) float64, diagnostics
    k_seg: np.ndarray              # numpy (n_cg,) int64, Wishart DOF
    k_seg_jax: Any                 # jax (n_cg,) float64, Wishart DOF (jittable)
    n_fine_per_cg_physical: np.ndarray  # numpy (n_cg,) int64, Welch reference (diagnostic)
    t_obs_seconds: float
    galaxy_alpha: float
    galaxy_fr2: float
    channels: ChannelSet
    regularization_eps: float = DEFAULT_REGULARIZATION_EPS
    cosmo_f_ref: float = 1.0e-3  # cosmo power-law ref freq; inert w/o a cosmo schema group

    @property
    def n_fine_per_cg(self) -> np.ndarray:
        """Alias for `k_seg` so check wrappers and SNR helpers see the same
        attribute name regardless of context type. `k_seg` IS the count of
        simulator fine bins per coarse bin (the Wishart DOF), the same number
        `SimulatorContext.n_fine_per_cg` carries.
        """
        return self.k_seg


def build_direct_wishart_context(
    metadata: SimulationMetadata,
    orbits_root: str | Path,
    regularization_eps: float = DEFAULT_REGULARIZATION_EPS,
) -> DirectWishartContext:
    """Cold-path context construction for the direct-Wishart hot path.

    Builds the backgrounds OMS+TM noise + galactic-signal models on the
    coarse grid (NOT the fine grid: direct-Wishart skips the fine grid
    entirely), then derives `k_seg = ctx.n_fine_per_cg` from the fine-grid
    simulator's own fine -> coarse map (`simulate.fine_to_coarse_assignment`),
    the count `simulate.py` uses as DOF, so training data and the eryn
    reference share it.

    The full-physical-fine-bin-count under-sampling guard from
    `simulate.build_simulator_context` (`derive_n_fine` warning) is
    re-applied here so the user is told identically when their grid is
    below the physical Fourier count. Raises on a glitch rate (no glitch
    support) and when any bin has `k_seg < 3`.
    """
    import warnings
    import jax.numpy as jnp
    from dataclasses import replace as _dc_replace

    from .coarse_grain import derive_n_fine, physical_fine_bins_per_coarse_bin
    from .noise import precompute_signal_response
    from .simulate import _counts, fine_to_coarse_assignment
    from .templates import make_noise_signal_models_on_grid

    # Glitches need a fine-grid draw. Fail loudly if a config combines
    # glitches with this draw method rather than silently dropping them.
    rate_hz = metadata.glitch.resolved_rate_hz(metadata.freq.t_obs_seconds)
    if rate_hz > 0.0:
        raise ValueError(
            "Glitch injection is not supported on the direct-Wishart draw "
            "method in v1 (project plan: fine-grid path only). Set "
            "`simulator.draw_method='fine_cholesky_coarse_grain'` to enable "
            "glitches, or clear `glitch.rate_hz` / `glitch.p_glitch` to keep "
            "the direct-Wishart path."
        )

    cg_freqs = metadata.freq.coarse_freqs().astype(np.float64)
    cg_models = make_noise_signal_models_on_grid(metadata, cg_freqs, orbits_root=orbits_root)
    cg_signal_response_ref, _ = precompute_signal_response(cg_models)

    # Resolve the simulator's fine grid (lazy: defaults to physical Fourier
    # count if metadata.freq.n_fine is None) so we can compute k_seg = count
    # of fine bins per coarse bin.
    if metadata.freq.n_fine is None and not metadata.freq.is_segmented_grid:
        n_fine_eff = derive_n_fine(cg_freqs, metadata.freq.t_obs_seconds)
        freq_resolved = _dc_replace(metadata.freq, n_fine=n_fine_eff)
    else:
        freq_resolved = metadata.freq
    fine_freqs = freq_resolved.fine_freqs().astype(np.float64)
    # The fine-grid simulator's own map, so k_seg == its n_fine_per_cg on every
    # grid scheme (the exact partition on hybrid_fourier; the midpoint map on
    # log / linear).
    cg_assignment = fine_to_coarse_assignment(freq_resolved, fine_freqs)
    k_seg = _counts(cg_assignment, cg_freqs.shape[0])
    n_fine_per_cg_physical = physical_fine_bins_per_coarse_bin(
        cg_freqs, metadata.freq.t_obs_seconds
    )

    # Same under-sampling guard wording as simulate.build_simulator_context
    n_fine_used = int(fine_freqs.shape[0])
    n_fine_phys = derive_n_fine(cg_freqs, metadata.freq.t_obs_seconds)
    if n_fine_used < n_fine_phys:
        pct = 100.0 * n_fine_used / max(n_fine_phys, 1)
        max_phys_Nj = int(n_fine_per_cg_physical.max())
        mean_count = int(k_seg.mean())
        warnings.warn(
            "Direct-Wishart simulator k_seg is BELOW the physical Fourier count — "
            f"n_fine={n_fine_used:,} vs physical={n_fine_phys:,} "
            f"({pct:.1f}% of physical). Wishart DOF per coarse bin "
            f"≈ {mean_count} (count of our fine bins) rather than the "
            f"Welch-theoretic maximum ≈ {max_phys_Nj}. Direct-Wishart uses the "
            "count consistently with reference/wishart.py and simulator/snr.py.",
            stacklevel=2,
        )

    # Hard rejection: ComplexWishart_k(C/k, p=3) is degenerate when k < p,
    # and the Bartlett diagonal Gamma(k-i, 1) hits k-i=0 for i=2 when k=2.
    # A hand-set n_fine that small is a load-bearing physics failure.
    if int(k_seg.min()) < 3:
        bad = int(np.argmin(k_seg))
        raise ValueError(
            f"Direct-Wishart requires k_seg >= 3 in every coarse bin "
            f"(complex Wishart needs DOF >= dimension). Got k_seg.min()={int(k_seg.min())} "
            f"at bin {bad} (f={cg_freqs[bad]:.3e} Hz). Increase n_fine or n_cg."
        )

    return DirectWishartContext(
        cg_models=cg_models,
        schema=metadata.schema,
        cg_signal_response_ref=jnp.asarray(cg_signal_response_ref),
        cg_freqs=cg_freqs,
        k_seg=k_seg,
        k_seg_jax=jnp.asarray(k_seg, dtype=jnp.float64),
        n_fine_per_cg_physical=n_fine_per_cg_physical,
        t_obs_seconds=float(metadata.freq.t_obs_seconds),
        galaxy_alpha=float(metadata.galaxy.alpha),
        galaxy_fr2=float(metadata.galaxy.fr2),
        cosmo_f_ref=float(metadata.cosmo.f_ref),
        channels=metadata.channels,
        regularization_eps=float(regularization_eps),
    )


# ---------------------------------------------------------------------------
# Bartlett-Cholesky factor of a complex Wishart_{k}(I, p=3) sample
# ---------------------------------------------------------------------------

# The (i, j) pairs (i > j) for the strict-lower-triangle of a 3x3 matrix,
# in the order the Bartlett draw fills them: (1,0), (2,0), (2,1).
_LOWER_PAIRS: tuple[tuple[int, int], ...] = ((1, 0), (2, 0), (2, 1))


def _bartlett_complex_wishart_chol(key: Any, k_seg_jax: Any, n_cg: int) -> Any:
    """Draw the lower-triangular Bartlett factor A: (n_cg, 3, 3) complex.

    `A_j A_j^H ~ ComplexWishart_{k_j}(I, p=3)` per coarse bin.

    Parameters
    ----------
    key
        JAX PRNG key.
    k_seg_jax
        (n_cg,) float64 jax array of per-bin DOF (== ctx.n_fine_per_cg).
    n_cg
        Static int, number of coarse bins.

    Returns
    -------
    A : (n_cg, 3, 3) complex128, lower-triangular per bin.
    """
    import jax
    import jax.numpy as jnp

    # Diagonal: A_{ii}^2 ~ Gamma(k_j - i, scale=1)   (i = 0, 1, 2)
    # See module docstring for the derivation; jax.random.gamma uses scale=1.
    key_diag, key_off = jax.random.split(key, 2)
    i_axis = jnp.arange(3, dtype=jnp.float64)                            # (3,)
    diag_alpha = jnp.maximum(k_seg_jax[:, None] - i_axis[None, :], 1.0)  # (n_cg, 3)
    diag_squared = jax.random.gamma(key_diag, diag_alpha)                # (n_cg, 3) real
    A_diag = jnp.sqrt(diag_squared).astype(jnp.complex128)               # (n_cg, 3) complex

    # Strict-lower-triangle: 3 i.i.d. CN(0, 1) per bin (one per pair in _LOWER_PAIRS).
    key_re, key_im = jax.random.split(key_off, 2)
    off_re = jax.random.normal(key_re, (n_cg, 3)) * jnp.sqrt(0.5)
    off_im = jax.random.normal(key_im, (n_cg, 3)) * jnp.sqrt(0.5)
    A_off = (off_re + 1j * off_im).astype(jnp.complex128)                # (n_cg, 3) complex

    # Assemble: build the strict-lower components as a (n_cg, 3, 3) matrix
    # via index-set scatter on a fresh zero buffer (jit-friendly).
    A = jnp.zeros((n_cg, 3, 3), dtype=jnp.complex128)
    # Diagonals
    A = A.at[:, 0, 0].set(A_diag[:, 0])
    A = A.at[:, 1, 1].set(A_diag[:, 1])
    A = A.at[:, 2, 2].set(A_diag[:, 2])
    # Strict lower (i > j)
    for k, (i, j) in enumerate(_LOWER_PAIRS):
        A = A.at[:, i, j].set(A_off[:, k])
    return A


# ---------------------------------------------------------------------------
# End-to-end single-sample / batch hot path
# ---------------------------------------------------------------------------

def _single_sample_direct_wishart_jax(
    key: Any,
    theta: Any,
    ctx: DirectWishartContext,
) -> Any:
    """One direct-Wishart draw: returns (n_cg, 3, 3) complex sample covariance."""
    import jax.numpy as jnp

    from .noise import compute_total_covariance

    C_cg = compute_total_covariance(
        ctx.cg_models, theta,
        ctx.cg_signal_response_ref, None, ctx.schema,
        alpha=ctx.galaxy_alpha, fr2=ctx.galaxy_fr2, cosmo_f_ref=ctx.cosmo_f_ref,
        jax_mode=True,
    )                                                          # (n_cg, 3, 3) complex

    # Per-bin Cholesky regularization (matches MatrixWhitening's policy).
    trace = jnp.real(jnp.einsum("nii->n", C_cg)) / 3.0          # (n_cg,)
    eps_per_bin = jnp.maximum(trace * ctx.regularization_eps, 1e-100)
    eps_diag = eps_per_bin[:, None, None] * jnp.eye(3, dtype=jnp.complex128)[None, :, :]
    L = jnp.linalg.cholesky(C_cg + eps_diag)                    # (n_cg, 3, 3) lower complex

    # Bartlett factor: A A^H ~ ComplexWishart_{k}(I, p=3) per bin.
    n_cg = ctx.cg_freqs.shape[0]
    A = _bartlett_complex_wishart_chol(key, ctx.k_seg_jax, n_cg)  # (n_cg, 3, 3)

    # M = A A^H, then S = L M L^H / k. Each einsum is a small batched 3x3 chain.
    M = jnp.einsum("nij,nkj->nik", A, jnp.conjugate(A))         # (n_cg, 3, 3) HPD
    LH = jnp.conjugate(jnp.swapaxes(L, -1, -2))                 # (n_cg, 3, 3)
    LM = jnp.einsum("nij,njk->nik", L, M)                       # (n_cg, 3, 3)
    S_unscaled = jnp.einsum("nij,njk->nik", LM, LH)             # (n_cg, 3, 3)
    S = S_unscaled / ctx.k_seg_jax[:, None, None]
    return S


def simulate_batch_direct_wishart_jax(
    key: Any,
    thetas: np.ndarray | Any,
    ctx: DirectWishartContext,
) -> Any:
    """Batch direct-Wishart simulation.

    Returns:
        - single-channel ("X" / "A"): (N, n_cg) float32 log10-periodogram:
          extracts Re S[:, idx, idx] and applies log10 with the same
          1e-100 floor as `simulate.simulate_batch_jax`, so single-channel
          configs can use this draw too.
        - multi-channel ("XYZ" / "AET"): (N, n_cg, 3, 3) complex sample
          covariance. The downstream prewhitening + 9-channel decomposition
          is the caller's job (see `simreturn.data.whitening`).
    """
    import jax
    import jax.numpy as jnp

    thetas = jnp.asarray(thetas, dtype=jnp.float64)
    N = thetas.shape[0]
    keys = jax.random.split(key, N)

    S_cg_batch = jax.vmap(
        lambda k, th: _single_sample_direct_wishart_jax(k, th, ctx)
    )(keys, thetas)

    if is_single_channel(ctx.channels):
        idx = channel_index(ctx.channels)
        diag = jnp.real(S_cg_batch[:, :, idx, idx])
        diag = jnp.maximum(diag, 1e-100)
        x = jnp.log10(diag).astype(jnp.float32)
        return x
    return S_cg_batch


def simulate_batch_direct_wishart_numpy(
    seeds: np.ndarray,
    thetas: np.ndarray,
    ctx: DirectWishartContext,
) -> np.ndarray:
    """Numpy wrapper for callers that want plain arrays.

    Only `seeds[0]` seeds the batch (one PRNG key, split per sample).
    """
    import jax

    key = jax.random.PRNGKey(int(seeds[0]) if len(seeds) else 0)
    out = simulate_batch_direct_wishart_jax(key, thetas, ctx)
    return np.asarray(out)
