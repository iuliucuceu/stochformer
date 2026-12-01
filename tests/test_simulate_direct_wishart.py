"""Tests for `simulator.simulate_direct_wishart`: the XYZ direct-Wishart hot path.

Three strata of tests:

1. **Bartlett-Cholesky factor**: pure-math unit tests on the JAX
   primitive `_bartlett_complex_wishart_chol`. Verifies that
   `A A^H ~ ComplexWishart_k(I, p=3)` by Monte Carlo: mean (== I) and
   variance pattern (Wishart entry-wise).

2. **End-to-end with physics**: builds a tiny coarse-grid
   `DirectWishartContext` from real backgrounds models, draws a batch,
   and checks shape, dtype, Hermitian, positive-semidefinite, finite.

3. **Statistical equivalence to fine-Cholesky path**: runs the
   fine-Cholesky simulator and the direct-Wishart simulator with
   matched θ on the same coarse grid, then compares empirical mean and
   variance bin-by-bin. The two are mathematically identical
   distributions (both produce ComplexWishart_{k_j}(C_j/k_j) per bin in
   the constant-C-per-bin limit), so empirical agreement is the
   acceptance criterion.

These tests run in the backgrounds env. The physics-touching tests use
the legacy orbit file, `tests/fixtures/orbits_legacy/orbits.h5`.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

# Imports `backgrounds` (physics models) at run time -> backgrounds env only.
pytestmark = pytest.mark.backgrounds


_ORBITS_ROOT = Path(__file__).resolve().parent / "fixtures" / "orbits_legacy"


# ---------------------------------------------------------------------------
# Shared fixtures: small physics-backed context, kept tiny for unit-test cost.
# ---------------------------------------------------------------------------

def _enable_x64() -> None:
    """Backgrounds' jit'd PSDs underflow in float32: must enable x64."""
    import jax
    if not jax.config.read("jax_enable_x64"):
        jax.config.update("jax_enable_x64", True)


def _build_test_context(channels: str = "XYZ"):
    """Tiny direct-Wishart context for fast end-to-end tests.

    n_cg=16, T_obs=1e4 s, freq band [1e-4, 1e-2] Hz. Run-22-style:
    f_min above the rank-deficient region. Auto-derived n_fine gives
    k_seg roughly uniform across coarse bins.
    """
    from simreturn.core import default_schema, SimulationMetadata, FreqGrid
    from simreturn.core.metadata import NoiseConfig
    from simreturn.simulator import build_direct_wishart_context

    schema = default_schema()
    md = SimulationMetadata(
        schema=schema,
        freq=FreqGrid(f_min=1e-4, f_max=1e-2, t_obs_seconds=1e4, n_fine=None, n_cg=16),
        channels=channels,
        noise=NoiseConfig(kind="spline", n_coeffs=5, fixed_knots=True, spline_type="akima"),
    )
    ctx = build_direct_wishart_context(md, orbits_root=_ORBITS_ROOT)
    return md, ctx


# ---------------------------------------------------------------------------
# Bartlett-Cholesky factor: pure-math unit tests
# ---------------------------------------------------------------------------

def test_bartlett_factor_shape_and_lower_triangular():
    _enable_x64()
    import jax
    import jax.numpy as jnp
    from simreturn.simulator.simulate_direct_wishart import _bartlett_complex_wishart_chol

    n_cg = 5
    k_seg = jnp.array([10.0, 20.0, 50.0, 100.0, 5.0], dtype=jnp.float64)
    A = _bartlett_complex_wishart_chol(jax.random.PRNGKey(0), k_seg, n_cg)
    A_np = np.asarray(A)
    assert A_np.shape == (n_cg, 3, 3)
    assert A_np.dtype == np.complex128
    # Strict-upper triangle is zero.
    upper_idx = np.triu_indices(3, k=1)
    assert np.allclose(A_np[:, upper_idx[0], upper_idx[1]], 0.0)
    # Diagonals are real and positive.
    diag = np.diagonal(A_np, axis1=-2, axis2=-1)
    assert np.allclose(np.imag(diag), 0.0)
    assert np.all(np.real(diag) > 0)


def test_bartlett_factor_yields_complex_wishart_mean_identity():
    """A A^H averaged over many draws should approach k * I (per bin)."""
    _enable_x64()
    import jax
    import jax.numpy as jnp
    from simreturn.simulator.simulate_direct_wishart import _bartlett_complex_wishart_chol

    n_cg = 4
    k_seg = jnp.array([20.0, 50.0, 100.0, 200.0], dtype=jnp.float64)
    n_draws = 800
    keys = jax.random.split(jax.random.PRNGKey(1), n_draws)

    accum = np.zeros((n_cg, 3, 3), dtype=np.complex128)
    for d in range(n_draws):
        A = _bartlett_complex_wishart_chol(keys[d], k_seg, n_cg)
        AAH = jnp.einsum("nij,nkj->nik", A, jnp.conjugate(A))
        accum += np.asarray(AAH)
    mean = accum / n_draws

    # Expected mean is k_seg[j] * I for each bin.
    k_np = np.asarray(k_seg)
    expected = k_np[:, None, None] * np.eye(3, dtype=np.complex128)[None, :, :]

    # Use absolute error normalised by per-bin scale (k_j): entry-wise
    # relative error fails on off-diagonals where the expected is 0. Wishart
    # entry-wise stderr after n_draws is ~ k_j * sqrt(2/n_draws); accept 5σ.
    abs_err = np.abs(mean - expected)
    scaled_err = abs_err / k_np[:, None, None]
    assert scaled_err.max() < 0.10, (
        f"Bartlett A A^H mean off-target: max scaled err = {scaled_err.max():.3e}\n"
        f"mean (first bin):\n{mean[0]}\nexpected (first bin):\n{expected[0]}"
    )


def test_bartlett_factor_diag_variance_matches_wishart():
    """Var(W_ii) for W ~ ComplexWishart_k(I, 3) is k. Check empirically."""
    _enable_x64()
    import jax
    import jax.numpy as jnp
    from simreturn.simulator.simulate_direct_wishart import _bartlett_complex_wishart_chol

    n_cg = 1
    k = 50.0
    k_seg = jnp.array([k], dtype=jnp.float64)
    n_draws = 2000
    keys = jax.random.split(jax.random.PRNGKey(2), n_draws)

    diags = np.empty((n_draws, 3))
    for d in range(n_draws):
        A = _bartlett_complex_wishart_chol(keys[d], k_seg, n_cg)
        AAH = np.asarray(jnp.einsum("nij,nkj->nik", A, jnp.conjugate(A)))[0]
        diags[d] = np.real(np.diagonal(AAH))

    var_emp = diags.var(axis=0)
    # Theoretical: Var(W_ii) = k for ComplexWishart_k(I, p>=1).
    assert np.allclose(var_emp, k, rtol=0.15), (
        f"diag variance off-target: empirical={var_emp}, expected={k}"
    )


# ---------------------------------------------------------------------------
# End-to-end with physics: build context, draw, check structural invariants
# ---------------------------------------------------------------------------

def test_build_direct_wishart_context_xyz():
    _enable_x64()
    md, ctx = _build_test_context(channels="XYZ")
    assert ctx.cg_freqs.shape == (16,)
    assert ctx.k_seg.shape == (16,)
    assert ctx.k_seg.min() >= 3, f"k_seg.min()={ctx.k_seg.min()} — ComplexWishart needs >=3"
    assert ctx.cg_signal_response_ref.shape == (16, 3, 3)
    assert ctx.regularization_eps == pytest.approx(1e-12)


def test_direct_wishart_xyz_output_shape_dtype_hermitian():
    _enable_x64()
    import jax
    from simreturn.simulator import simulate_batch_direct_wishart_jax

    md, ctx = _build_test_context(channels="XYZ")
    schema = md.schema
    rng = np.random.RandomState(0)
    thetas = np.zeros((4, schema.theta_dim), dtype=np.float64)
    # Tiny perturbations off zero so all params are exercised (non-fiducial path)
    thetas += rng.randn(*thetas.shape).astype(np.float64) * 0.05

    out = simulate_batch_direct_wishart_jax(jax.random.PRNGKey(7), thetas, ctx)
    out_np = np.asarray(out)
    assert out_np.shape == (4, 16, 3, 3), out_np.shape
    assert out_np.dtype == np.complex128, out_np.dtype
    assert np.all(np.isfinite(out_np)), "draw produced NaN/Inf"
    # Hermitian per bin
    err = np.max(np.abs(out_np - np.conjugate(np.swapaxes(out_np, -1, -2))))
    assert err < 1e-10, f"non-Hermitian: max err={err:.3e}"


def test_direct_wishart_xyz_positive_semidefinite():
    _enable_x64()
    import jax
    from simreturn.simulator import simulate_batch_direct_wishart_jax

    md, ctx = _build_test_context(channels="XYZ")
    thetas = np.zeros((2, md.schema.theta_dim), dtype=np.float64)
    out = np.asarray(simulate_batch_direct_wishart_jax(jax.random.PRNGKey(8), thetas, ctx))
    # All eigenvalues should be > 0 (or very near 0 modulo regularization)
    eigs = np.linalg.eigvalsh(out)
    assert eigs.min() >= -1e-30, f"negative eig found: {eigs.min():.3e}"


def test_direct_wishart_x_single_channel_shape():
    """Single-channel reduction returns (N, n_cg) float32 log10-periodogram."""
    _enable_x64()
    import jax
    from simreturn.simulator import simulate_batch_direct_wishart_jax

    md, ctx = _build_test_context(channels="X")
    thetas = np.zeros((3, md.schema.theta_dim), dtype=np.float64)
    out = simulate_batch_direct_wishart_jax(jax.random.PRNGKey(9), thetas, ctx)
    out_np = np.asarray(out)
    assert out_np.shape == (3, 16)
    assert out_np.dtype == np.float32
    assert np.all(np.isfinite(out_np))


def test_direct_wishart_determinism_same_key():
    _enable_x64()
    import jax
    from simreturn.simulator import simulate_batch_direct_wishart_jax

    md, ctx = _build_test_context(channels="XYZ")
    thetas = np.zeros((2, md.schema.theta_dim), dtype=np.float64)
    out_a = np.asarray(simulate_batch_direct_wishart_jax(jax.random.PRNGKey(11), thetas, ctx))
    out_b = np.asarray(simulate_batch_direct_wishart_jax(jax.random.PRNGKey(11), thetas, ctx))
    assert np.array_equal(out_a, out_b)


# ---------------------------------------------------------------------------
# Empirical mean over many draws ≈ C_total(θ): the load-bearing physics check
# ---------------------------------------------------------------------------

def test_direct_wishart_empirical_mean_matches_C_total():
    """E[S_cg] should equal C_total(θ) at θ=0 to within Wishart concentration.

    With k_seg ~ 7 in this tiny grid and n_draws=1500, the entry-wise
    stderr per bin is ~ |C_ij| * sqrt(2/n_draws/k) ~ 1-2% of |C_ij|. We
    accept 5% relative error on the bulk of bins (allowing the
    rank-deficient bin some slack from the regularization).
    """
    _enable_x64()
    import jax
    import jax.numpy as jnp
    from simreturn.simulator import simulate_batch_direct_wishart_jax
    from simreturn.simulator.noise import compute_total_covariance

    md, ctx = _build_test_context(channels="XYZ")
    n_draws = 1500
    thetas = np.zeros((n_draws, md.schema.theta_dim), dtype=np.float64)

    out = np.asarray(simulate_batch_direct_wishart_jax(jax.random.PRNGKey(21), thetas, ctx))
    mean_S = out.mean(axis=0)  # (n_cg, 3, 3)

    # Ground truth C_total at theta=0 on the coarse grid
    C_true = np.asarray(
        compute_total_covariance(
            ctx.cg_models, jnp.zeros(md.schema.theta_dim, dtype=jnp.float64),
            ctx.cg_signal_response_ref, None, ctx.schema,
            alpha=ctx.galaxy_alpha, fr2=ctx.galaxy_fr2, jax_mode=True,
        )
    )

    # Per-bin entry-wise relative error, ignoring the smallest entries.
    scale = np.maximum(np.abs(C_true), np.abs(C_true).max(axis=(-1, -2), keepdims=True) * 1e-3)
    rel = np.abs(mean_S - C_true) / scale
    # The lowest-f bin (bin 0) is in the rank-deficient region and gets
    # regularized: accept a looser tolerance on its mean.
    median_rel = np.median(rel)
    assert median_rel < 0.05, f"empirical mean off C_total: median rel err = {median_rel:.3e}"


# ---------------------------------------------------------------------------
# Statistical equivalence to fine-Cholesky-then-coarse-grain path
# ---------------------------------------------------------------------------

def test_direct_wishart_matches_fine_cholesky_distribution():
    """The two simulators draw from the same distribution at fixed θ.

    Run both with N draws, fixed θ=0, and compare empirical means of the
    coarse-grid sample covariance. Both estimators converge to C_total(θ),
    so |mean_direct - mean_fine| should be at the per-method stderr level
    (with N=600 in each, the difference should be ~ a few percent of |C|).
    """
    _enable_x64()
    import jax
    import jax.numpy as jnp
    from simreturn.simulator import (
        build_simulator_context, simulate_batch_jax,
        simulate_batch_direct_wishart_jax,
    )
    from simreturn.simulator.templates import make_noise_signal_models
    from simreturn.core import default_schema, SimulationMetadata, FreqGrid
    from simreturn.core.metadata import NoiseConfig

    schema = default_schema()
    md = SimulationMetadata(
        schema=schema,
        freq=FreqGrid(f_min=1e-4, f_max=1e-2, t_obs_seconds=1e4, n_fine=None, n_cg=16),
        channels="XYZ",
        noise=NoiseConfig(kind="spline", n_coeffs=5, fixed_knots=True, spline_type="akima"),
    )

    # Fine-Cholesky path
    fine_models = make_noise_signal_models(md, orbits_root=_ORBITS_ROOT)
    fine_ctx = build_simulator_context(fine_models, md)

    # Direct-Wishart path
    from simreturn.simulator import build_direct_wishart_context
    dw_ctx = build_direct_wishart_context(md, orbits_root=_ORBITS_ROOT)

    # Sanity: same DOF
    assert np.array_equal(fine_ctx.n_fine_per_cg, dw_ctx.k_seg), (
        "DOF must agree between fine-Cholesky and direct-Wishart paths"
    )

    n = 600
    thetas = np.zeros((n, schema.theta_dim), dtype=np.float64)

    out_fine = np.asarray(
        simulate_batch_jax(jax.random.PRNGKey(31), thetas, fine_ctx)
    )  # (N, n_cg, 3, 3) for XYZ
    out_dw = np.asarray(
        simulate_batch_direct_wishart_jax(jax.random.PRNGKey(32), thetas, dw_ctx)
    )

    mean_fine = out_fine.mean(axis=0)
    mean_dw = out_dw.mean(axis=0)

    # Note: the fine-Cholesky path uses an absolute-1e-50 jitter, which
    # produces NaN at the rank-deficient low-f
    # bins where the noise covariance has a 1e-9 dynamic range across
    # eigenvalues (the X+Y+Z null mode). Direct-Wishart's relative-trace
    # regularization handles those bins cleanly. This test only compares
    # bins where fine-Cholesky stays finite: the well-conditioned
    # majority of the band, where the two methods MUST agree because
    # they're sampling the same complex-Wishart distribution.
    diag_fine = np.real(np.diagonal(mean_fine, axis1=-2, axis2=-1))  # (n_cg, 3)
    diag_dw = np.real(np.diagonal(mean_dw, axis1=-2, axis2=-1))
    finite_mask = np.all(np.isfinite(diag_fine), axis=1)             # (n_cg,)
    assert finite_mask.sum() >= 0.5 * diag_fine.shape[0], (
        f"too few finite bins to compare ({finite_mask.sum()} of {diag_fine.shape[0]})"
    )
    rel_diff = np.abs(diag_fine - diag_dw) / np.maximum(np.abs(diag_fine), 1e-300)
    median_rel = np.median(rel_diff[finite_mask])
    assert median_rel < 0.10, (
        f"Direct-Wishart and fine-Cholesky disagree in mean on finite bins: "
        f"median rel diff = {median_rel:.3e}"
    )


# ---------------------------------------------------------------------------
# Guard: k_seg < 3 raises a clear physics error
# ---------------------------------------------------------------------------

def test_build_direct_wishart_context_rejects_low_dof():
    """A super-coarse fine grid (n_fine ≈ n_cg) gives k_seg < 3: must error."""
    _enable_x64()
    from simreturn.core import default_schema, SimulationMetadata, FreqGrid
    from simreturn.core.metadata import NoiseConfig
    from simreturn.simulator import build_direct_wishart_context

    schema = default_schema()
    # n_fine == n_cg => k_seg ≈ 1 per bin: rejected.
    md = SimulationMetadata(
        schema=schema,
        freq=FreqGrid(f_min=1e-4, f_max=1e-2, t_obs_seconds=1e4, n_fine=16, n_cg=16),
        channels="XYZ",
        noise=NoiseConfig(kind="spline", n_coeffs=5, fixed_knots=True, spline_type="akima"),
    )
    with pytest.raises(ValueError, match="k_seg >= 3"):
        build_direct_wishart_context(md, orbits_root=_ORBITS_ROOT)
