"""Tests for the L1 explicit-glitch non-central complex Wishart likelihood.

Covers:
  1. ₀F̃₁ moment identity:  E_{A~central CW₃(N,C)}[₀F̃₁(N;C⁻¹MC⁻¹A)] = exp(tr(C⁻¹M))
     (a Monte-Carlo validation), via the series form, with rank-2 M.
  2. rank-1 collapse: the Schur series and the Bessel form agree with the scalar
     ₀F₁ when λ₂=0, including large λ (log-stability).
  3. log_0f1_bessel robustness: small-λ / high-N gives ≈ λ/N (no -inf underflow).
  4. M=0 reduction: noncentral_wishart_loglikelihood(M=0) == central wishart_loglikelihood.
  5. M_cg builder == direct fine-grid matched-filter SNR² (tr(C⁻¹M) = ρ²).
  6. L1 reference loglik: jit/vmap, detects the glitch, profile peaks at truth.

All require the backgrounds env; gate on importorskip.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

# Imports `backgrounds.analysis`/`backgrounds.utils` at run time -> backgrounds env only.
pytestmark = pytest.mark.backgrounds


def _G_series(n, x, y, K=200):
    """Reference rank-2 ₀F̃₁ Schur series (host, slow, exact at moderate λ)."""
    def poch(a, k):
        o = 1.0
        for j in range(k):
            o *= (a + j)
        return o
    def H(a, b):
        return (math.factorial(a + 1) * math.factorial(a - b) * math.factorial(b)
                / math.factorial(a + 1 - b))
    def schur(a, b, x, y):
        if abs(x - y) < 1e-12:
            return (a - b + 1) * x ** (a + b)
        return (x ** (a + 1) * y ** b - x ** b * y ** (a + 1)) / (x - y)
    tot = 0.0
    small = 0
    for k in range(K + 1):
        blk = 0.0
        for a in range(k, -1, -1):
            b = k - a
            if b > a:
                break
            if (a + 1) * np.log(max(x, y, 1e-300)) > 600:
                continue
            blk += schur(a, b, x, y) / (H(a, b) * poch(n, a) * poch(n - 1, b))
        tot += blk
        if abs(blk) < 1e-16 * abs(tot) + 1e-300:
            small += 1
            if small >= 3:
                break
        else:
            small = 0
    return tot


def test_0f1_rank1_collapse_and_bessel():
    pytest.importorskip("backgrounds")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from simreturn.reference.noncentral_wishart import (
        log_0f1_tilde_rank2, log_0f1_bessel,
    )
    # rank-1 (λ₂=0): series and Bessel agree with each other across magnitudes.
    for N in (8.0, 60.0):
        for x in (0.5, 5.0, 50.0, 500.0):
            s = float(log_0f1_tilde_rank2(jnp.array([N]), jnp.array([x]), jnp.array([0.0]))[0])
            b = float(log_0f1_bessel(jnp.array([N]), jnp.array([x]))[0])
            assert abs(s - b) < 1e-6 * max(abs(b), 1.0), (N, x, s, b)


def test_0f1_bessel_small_lambda_high_order_no_underflow():
    """small λ / high N must give ≈ λ/N (NOT -inf from ive underflow)."""
    pytest.importorskip("backgrounds")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from simreturn.reference.noncentral_wishart import log_0f1_bessel
    N = jnp.array([174.0, 174.0, 2000.0])
    lam = jnp.array([0.7, 1e-3, 5.0])
    out = np.asarray(log_0f1_bessel(N, lam))
    assert np.all(np.isfinite(out)), out
    # log 0F1(N;λ) ≈ λ/N for λ ≪ N
    approx = np.asarray(lam) / np.asarray(N)
    assert np.allclose(out, approx, rtol=0.05, atol=1e-5), (out, approx)


def test_0f1_moment_identity_rank2():
    """E_{A~central CW₃(N,C)}[₀F̃₁(N; C⁻¹MC⁻¹A)] = exp(tr(C⁻¹M)) (rank-2 M)."""
    pytest.importorskip("backgrounds")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from simreturn.reference.noncentral_wishart import (
        log_0f1_tilde_rank2, _w_eigenvalues_rank2,
    )
    rng = np.random.default_rng(0)
    def rhpd(p, s=1.0):
        G = (rng.standard_normal((p, p)) + 1j * rng.standard_normal((p, p))) / np.sqrt(2)
        return s * (G @ G.conj().T + p * np.eye(p))
    N = 12
    C = rhpd(3)
    t1 = np.array([rng.standard_normal() + 1j * rng.standard_normal(),
                   rng.standard_normal() + 1j * rng.standard_normal(), 0.0])
    t2 = np.array([rng.standard_normal() + 1j * rng.standard_normal(),
                   rng.standard_normal() + 1j * rng.standard_normal(), 0.0])
    M = 0.15 * (np.outer(t1, t1.conj()) + np.outer(t2, t2.conj()))
    Cinv = np.linalg.inv(C)
    target = np.exp(np.trace(Cinv @ M).real)
    L = np.linalg.cholesky(C)
    ns = 8000
    As = np.stack([
        L @ ((Z := (rng.standard_normal((3, N)) + 1j * rng.standard_normal((3, N))) / np.sqrt(2))
             @ Z.conj().T) @ L.conj().T
        for _ in range(ns)
    ])
    l1, l2 = _w_eigenvalues_rank2(
        jnp.broadcast_to(jnp.asarray(Cinv), (ns, 3, 3)),
        jnp.broadcast_to(jnp.asarray(M), (ns, 3, 3)), jnp.asarray(As),
    )
    vals = np.asarray(jnp.exp(log_0f1_tilde_rank2(jnp.full(ns, float(N)), l1, l2, k_max=48)))
    mc = vals.mean()
    se = vals.std() / np.sqrt(ns)
    assert abs(mc - target) < 5 * se, (mc, target, se)


def test_series_mode_finite_at_dof_one():
    """DOF=1 bins must stay finite in 'series' mode (rank-2 ₀F̃₁ is singular at
    N=1; the loglik routes those bins to the rank-1 Bessel)."""
    pytest.importorskip("backgrounds")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from simreturn.reference.noncentral_wishart import noncentral_wishart_loglikelihood
    rng = np.random.default_rng(7)
    def rhpd(p, s=1.0):
        G = (rng.standard_normal((p, p)) + 1j * rng.standard_normal((p, p))) / np.sqrt(2)
        return s * (G @ G.conj().T + p * np.eye(p))
    ncg = 8
    C = jnp.asarray(np.stack([rhpd(3) for _ in range(ncg)]))
    # mix of DOF=1 and higher-DOF bins
    dof = jnp.asarray(np.array([1, 1, 2, 3, 1, 5, 1, 10], dtype=float))
    Shat = jnp.asarray(np.stack([rhpd(3, 0.5) for _ in range(ncg)]))
    A = Shat * dof[:, None, None]
    # rank-2 M in the XY block
    t1 = np.array([1 + 0.5j, 0.3 - 0.2j, 0.0]); t2 = np.array([0.2j, 0.7, 0.0])
    M = jnp.asarray(np.broadcast_to(0.3 * (np.outer(t1, t1.conj()) + np.outer(t2, t2.conj())),
                                    (ncg, 3, 3)).copy())
    for method in ("series", "bessel"):
        ll = float(noncentral_wishart_loglikelihood(C, A, dof, M, method=method, k_max=48))
        assert np.isfinite(ll), (method, ll)


def test_noncentral_reduces_to_central_when_M_zero():
    pytest.importorskip("backgrounds")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from backgrounds.analysis import wishart_loglikelihood
    from simreturn.reference.noncentral_wishart import noncentral_wishart_loglikelihood
    rng = np.random.default_rng(1)
    def rhpd(p, s=1.0):
        G = (rng.standard_normal((p, p)) + 1j * rng.standard_normal((p, p))) / np.sqrt(2)
        return s * (G @ G.conj().T + p * np.eye(p))
    ncg = 20
    C = jnp.asarray(np.stack([rhpd(3) for _ in range(ncg)]))
    dof = jnp.asarray(rng.integers(5, 30, ncg).astype(float))
    Shat = jnp.asarray(np.stack([rhpd(3, 0.5) for _ in range(ncg)]))
    A = Shat * dof[:, None, None]
    M0 = jnp.zeros((ncg, 3, 3), dtype=jnp.complex128)
    for method in ("bessel", "series"):
        ll_nc = float(noncentral_wishart_loglikelihood(C, A, dof, M0, method=method, k_max=48))
        ll_c = float(wishart_loglikelihood(C, Shat, dof))
        assert abs(ll_nc - ll_c) < 1e-9 * abs(ll_c), (method, ll_nc, ll_c)


def _explicit_glitch_metadata(n_cg=24, n_fine=4000):
    from simreturn.core.metadata import (
        SimulationMetadata, FreqGrid, NoiseConfig, GalaxyConfig, GlitchConfig,
        OrbitsConfig, PreprocessingConfig,
    )
    from simreturn.core.parameters import default_schema, with_glitch_group, glitch_group
    schema = with_glitch_group(default_schema("spline"), glitch_group())
    return SimulationMetadata(
        schema=schema,
        freq=FreqGrid(3e-5, 2.9e-2, n_fine=n_fine, n_cg=n_cg, t_obs_seconds=1e6),
        channels="XYZ", noise=NoiseConfig(kind="spline"), galaxy=GalaxyConfig(),
        glitch=GlitchConfig(rate_hz=1e-6, n_max=1, family="muratore_shapelet",
                            params={"mosa_set": [12]}, in_theta=True),
        orbits=OrbitsConfig(kind="equal_arm"),
        preprocessing=PreprocessingConfig(n_bootstrap=16),
    )


def test_M_cg_matches_direct_matched_filter_snr2():
    """tr(C⁻¹ M_cg) (coarse) == Σ_f δz† C_f⁻¹ δz (fine matched-filter SNR²)."""
    pytest.importorskip("backgrounds")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from simreturn.simulator.templates import (
        make_noise_signal_models, make_noise_signal_models_on_grid, resolve_t_arm_seconds,
    )
    from simreturn.simulator.simulate import _assign_fine_to_cg
    from simreturn.simulator.noise import compute_total_covariance, precompute_signal_response
    from simreturn.simulator.glitch import (
        channel_basis_mat_for, shapelet_ft_jax, tdi2_link12_xyz_jax,
    )
    from simreturn.reference.noncentral_wishart import build_glitch_noncentrality
    from backgrounds.utils import sym_matrix_inv

    md = _explicit_glitch_metadata()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        models = make_noise_signal_models(md, orbits_root=root)
        fine = md.freq.fine_freqs()
        cg = md.freq.coarse_freqs()
        assign = _assign_fine_to_cg(fine, cg)
        T_arm = resolve_t_arm_seconds(md.orbits)
        cgm = make_noise_signal_models_on_grid(md, cg, orbits_root=root)
        sig_cg, _ = precompute_signal_response(cgm)
        sig_f, _ = precompute_signal_response(models)
        th = (np.array(md.schema.low) + np.array(md.schema.high)) / 2
        m_cg_fn, _, _ = build_glitch_noncentrality(
            fine, assign, len(cg), T_arm=T_arm,
            channel_basis_mat=channel_basis_mat_for("XYZ"),
            t_obs=md.freq.t_obs_seconds, beta_low=1.0, beta_high=1e5, n_beta=256,
        )
        C_cg = compute_total_covariance(cgm, jnp.asarray(th), jnp.asarray(sig_cg), None,
                                        md.schema, alpha=md.galaxy.alpha, fr2=md.galaxy.fr2)
        C_f = compute_total_covariance(models, jnp.asarray(th), jnp.asarray(sig_f), None,
                                       md.schema, alpha=md.galaxy.alpha, fr2=md.galaxy.fr2)
        Cinv_cg, _ = sym_matrix_inv(C_cg)
        Cinv_f, _ = sym_matrix_inv(C_f)
        for LOG_DV, LOG_BETA in [(-32.0, 3.0), (-28.0, 3.0)]:
            M = np.asarray(m_cg_fn(jnp.float64(LOG_DV), jnp.float64(LOG_BETA)))
            snr2_M = float(np.real(np.einsum("nij,nji->n", np.asarray(Cinv_cg), M)).sum())
            dnu = np.asarray(shapelet_ft_jax(jnp.asarray(fine), 0.0, LOG_DV, 10 ** LOG_BETA))
            tf = np.asarray(tdi2_link12_xyz_jax(jnp.asarray(fine), T_arm))
            dz = tf * dnu[None, :] / np.sqrt(md.freq.t_obs_seconds)
            snr2_d = float(np.real(np.einsum("if,fij,jf->", np.conj(dz), np.asarray(Cinv_f), dz)))
            assert abs(snr2_M - snr2_d) < 1e-2 * snr2_d, (LOG_DV, snr2_M, snr2_d)


@pytest.mark.parametrize("glitch_mode", ["exact", "central_augmented"])
def test_l1_reference_loglik_detects_and_recovers_glitch(glitch_mode):
    """L1 closure jit/vmaps, beats the no-glitch model, and peaks at the true log_dv."""
    pytest.importorskip("backgrounds")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from simreturn.simulator.templates import make_noise_signal_models
    from simreturn.simulator.simulate import build_simulator_context, simulate_batch_jax
    from simreturn.simulator.glitch import glitch_inputs_from_theta
    from simreturn.reference.wishart import build_reference_loglikelihood

    md = _explicit_glitch_metadata()
    schema = md.schema
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        models = make_noise_signal_models(md, orbits_root=root)
        ctx = build_simulator_context(models, md)
        th = (np.array(schema.low) + np.array(schema.high)) / 2
        th[schema.index_of("log_dv")] = -30.0
        th[schema.index_of("log_beta")] = 3.0
        th = th.astype(np.float32)
        gi = glitch_inputs_from_theta(schema, th[None, :], md.freq.t_obs_seconds,
                                      np.random.default_rng(0))
        x = np.asarray(simulate_batch_jax(jax.random.PRNGKey(7), th[None, :], ctx,
                                          glitch_inputs=(gi.mask, gi.params)))[0].astype(np.complex128)
        loglik, _ = build_reference_loglikelihood(md, orbits_root=root, glitch_mode=glitch_mode)
        f = jax.jit(jax.vmap(loglik, in_axes=(0, None)))
        th_nog = th.copy().astype(np.float64)
        th_nog[schema.index_of("log_dv")] = -40.0
        ll_true = float(loglik(jnp.asarray(th.astype(np.float64)), jnp.asarray(x)))
        ll_nog = float(loglik(jnp.asarray(th_nog), jnp.asarray(x)))
        assert np.isfinite(ll_true) and ll_true > ll_nog
        # log_dv profile peaks at the truth
        grid = np.linspace(-34, -26, 17)
        ths = np.tile(th.astype(np.float64), (len(grid), 1))
        ths[:, schema.index_of("log_dv")] = grid
        lls = np.asarray(f(jnp.asarray(ths), jnp.asarray(x)))
        assert np.all(np.isfinite(lls))
        assert abs(grid[int(np.argmax(lls))] - (-30.0)) <= 1.0


def test_glitch_matched_filter_snr_matches_trace():
    """`glitch_matched_filter_snr_per_bin(C,M)` == Re tr(C^-1 M) per bin.

    This pins the SNR diagnostic (obs-ensemble readout, review finding #2) to the
    L1 likelihood's own `-tr(C^-1 M)` glitch-penalty term: same quantity, no
    second formula that could drift.
    """
    import jax
    jax.config.update("jax_enable_x64", True)
    from simreturn.reference.noncentral_wishart import glitch_matched_filter_snr_per_bin

    rng = np.random.default_rng(0)
    n = 9
    A = rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3))
    C = np.einsum("kij,klj->kil", A, np.conjugate(A)) + 3.0 * np.eye(3)[None]  # Hermitian PD
    v = rng.normal(size=(n, 3, 1)) + 1j * rng.normal(size=(n, 3, 1))
    M = np.einsum("kil,kjl->kij", v, np.conjugate(v))                          # Hermitian PSD rank-1

    snr2 = np.asarray(glitch_matched_filter_snr_per_bin(C, M))
    ref = np.array([np.real(np.trace(np.linalg.inv(C[k]) @ M[k])) for k in range(n)])
    assert np.allclose(snr2, ref, rtol=1e-8, atol=1e-10)
    assert np.all(snr2 >= -1e-10)  # PSD non-centrality => non-negative SNR^2
