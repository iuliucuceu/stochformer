"""The reference model covariance is the BIN MEAN of the simulator's fine-grid C.

`reference/bin_mean.py` integrates each coarse bin with a discrete Gauss rule on
the bin's own Fourier points, split at spline knots, on a node grid whose ends are
the fine grid's (so the spline's edge knots are the simulator's). Pinned here:
the rule's exactness, the agreement with the brute-force fine sum, the knots, and
that the reference likelihood is the Wishart of that mean with the simulator's DOF.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.mark.parametrize("q", [1, 2, 3, 4])
@pytest.mark.parametrize("m", [1, 2, 3, 5, 17, 400])
@pytest.mark.parametrize("spacing", ["linear", "geom"])
def test_discrete_gauss_rule_reproduces_polynomial_means(q, m, spacing):
    from simreturn.reference.bin_mean import discrete_gauss_rule

    x = (np.linspace(2.0e-3, 2.3e-3, m) if spacing == "linear"
         else np.geomspace(2.0e-3, 2.3e-3, m))
    nodes, w = discrete_gauss_rule(x, q)
    assert np.isclose(w.sum(), 1.0, rtol=0, atol=1e-14) and np.all(w > 0)
    if m <= q:
        assert np.array_equal(nodes, x)                   # the points themselves
    else:
        assert nodes.size == q and nodes.min() > x[0] and nodes.max() < x[-1]
    span = (x[-1] - x[0]) or 1.0                          # m = 1: a single point
    t = (x - x.mean()) / span
    tn = (nodes - x.mean()) / span
    for deg in range(2 * q if m > q else 12):
        assert abs(w @ tn ** deg - np.mean(t ** deg)) < 1e-13, (deg,)


def _spline_hybrid_metadata():
    from simreturn.core import GalaxyConfig, GlitchConfig, NoiseConfig, SimulationMetadata, default_schema
    from simreturn.core.metadata import FreqGrid, PreprocessingConfig

    # Short band, same scheme as the production grids; default (log-spaced) knots, so
    # interior knots land inside multi-point bins and must be split at.
    return SimulationMetadata(
        schema=default_schema(noise_kind="spline"),
        freq=FreqGrid(f_min=3.0e-5, f_max=4.0e-3, t_obs_seconds=1.0e6, n_cg=120,
                      cg_scheme="hybrid_fourier"),
        channels="XYZ", tdi_gen="2.0", noise=NoiseConfig(kind="spline"),
        galaxy=GalaxyConfig(), glitch=GlitchConfig(),
        preprocessing=PreprocessingConfig(n_bootstrap=64),
    )


@pytest.mark.backgrounds
def test_bin_mean_is_the_brute_force_fine_mean_and_keeps_the_simulators_knots():
    pytest.importorskip("backgrounds", reason="needs backgrounds env")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from simreturn.core.priors import sample_prior
    from simreturn.reference.bin_mean import build_bin_mean_covariance
    from simreturn.simulator.noise import compute_total_covariance, precompute_signal_response
    from simreturn.simulator.simulate import fine_to_coarse_assignment
    from simreturn.simulator.templates import make_noise_signal_models

    md = _spline_hybrid_metadata()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cov = build_bin_mean_covariance(md, root)          # raises if the build check fails
        mf = make_noise_signal_models(md, orbits_root=root)   # the SIMULATOR's models
    assert cov.check_max_rel <= 1e-9 and cov.check_max_white_over_gate <= 1.0
    assert cov.knots_hz.size > 0
    part = md.freq.hybrid_partition()
    # Every knot that falls inside a multi-point bin must have split it.
    inside = [k for k in cov.knots_hz
              if np.any((part.edges[:-1] < k) & (k < part.edges[1:]) & (part.n_per_bin > 1))]
    assert inside, "fixture no longer puts a knot inside a bin"
    assert cov.node_freqs[0] == part.fine_freqs[0] and cov.node_freqs[-1] == part.fine_freqs[-1]
    for comp in ("noise_oms", "noise_tm"):
        a, b = getattr(cov.models, comp), getattr(mf, comp)
        assert a.x_min == b.x_min and a.x_max == b.x_max
        assert np.allclose(np.asarray(a.logf_knots), np.asarray(b.logf_knots), rtol=0, atol=1e-14)

    fine = md.freq.fine_freqs()
    asg = jnp.asarray(fine_to_coarse_assignment(md.freq, fine))
    sf = jnp.asarray(precompute_signal_response(mf)[0])
    N = jnp.asarray(cov.n_per_bin, jnp.float64)

    def brute(th):
        Cf = compute_total_covariance(mf, th, sf, None, md.schema, alpha=cov.alpha,
                                      fr2=cov.fr2, cosmo_f_ref=cov.cosmo_f_ref, jax_mode=True)
        return jax.ops.segment_sum(Cf, asg, num_segments=cov.n_cg) / N[:, None, None]

    # Independent thetas (not the build's check set), with a 10x margin over both gates.
    from simreturn.reference.bin_mean import (
        CHECK_RTOL_REL, CHECK_RTOL_WHITE, ROUNDING_K, _whitened_error)

    th = jnp.asarray(np.asarray(sample_prior(md.schema, 4, np.random.default_rng(5)), np.float64))
    want = np.asarray(jax.vmap(brute)(th))
    got = np.asarray(jax.vmap(cov)(th))
    rel = np.linalg.norm(got - want, axis=(-2, -1)) / np.linalg.norm(want, axis=(-2, -1))
    gate = CHECK_RTOL_WHITE + ROUNDING_K * np.finfo(float).eps * np.linalg.cond(want)
    assert rel.max() < 10 * CHECK_RTOL_REL, rel.max()
    assert (_whitened_error(got, want) / gate).max() < 10.0
    assert cov.node_freqs.size < fine.size                # still a reduction


@pytest.mark.backgrounds
def test_reference_loglik_is_the_wishart_of_the_bin_mean():
    pytest.importorskip("backgrounds", reason="needs backgrounds env")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from backgrounds.analysis import wishart_loglikelihood

    from simreturn.core.priors import sample_prior
    from simreturn.reference.wishart import build_reference_loglikelihood
    from simreturn.simulator.noise import compute_total_covariance, precompute_signal_response
    from simreturn.simulator.simulate import build_simulator_context, simulate_batch_jax
    from simreturn.simulator.templates import make_noise_signal_models

    md = _spline_hybrid_metadata()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mf = make_noise_signal_models(md, orbits_root=root)
        ctx = build_simulator_context(mf, md)
        th = np.asarray(sample_prior(md.schema, 3, np.random.default_rng(7)), np.float64)
        S = np.asarray(simulate_batch_jax(jax.random.PRNGKey(0), th[:1], ctx))[0]
        loglik, bundle = build_reference_loglikelihood(md, orbits_root=root)
    assert np.array_equal(bundle.k_seg, ctx.n_fine_per_cg)
    sf = jnp.asarray(precompute_signal_response(mf)[0])
    asg = jnp.asarray(ctx.cg_assignment)
    N = jnp.asarray(ctx.n_fine_per_cg, jnp.float64)
    for t in th:
        Cf = compute_total_covariance(mf, jnp.asarray(t), sf, None, md.schema,
                                      alpha=md.galaxy.alpha, fr2=md.galaxy.fr2,
                                      cosmo_f_ref=md.cosmo.f_ref, jax_mode=True)
        Cb = jax.ops.segment_sum(Cf, asg, num_segments=md.freq.n_cg) / N[:, None, None]
        want = float(wishart_loglikelihood(Cb, jnp.asarray(S), N))
        got = float(loglik(jnp.asarray(t), jnp.asarray(S)))
        assert abs(got - want) < 1e-5, (got, want)       # nats, on |logL| ~ 1e5
    with pytest.raises(AttributeError, match="bin mean"):
        bundle.models


@pytest.mark.backgrounds
def test_direct_wishart_sims_keep_the_point_covariance():
    """`direct_coarse_wishart` draws Wishart_k(C(f_cg)) from COARSE-grid models, so for
    those sims the exact reference covariance is C(f_cg) itself (coarse knots too)."""
    pytest.importorskip("backgrounds", reason="needs backgrounds env")
    import dataclasses
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from simreturn.reference.wishart import build_reference_loglikelihood
    from simreturn.simulator.noise import compute_total_covariance, precompute_signal_response
    from simreturn.simulator.simulate_direct_wishart import build_direct_wishart_context
    from simreturn.simulator.templates import make_noise_signal_models_on_grid
    from tests.test_reference_loglikelihood import _tiny_metadata

    md = dataclasses.replace(_tiny_metadata(channels="XYZ", noise_kind="analytic"),
                             simulator_draw_method="direct_coarse_wishart")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, bundle = build_reference_loglikelihood(md, orbits_root=root)
        dw = build_direct_wishart_context(md, root)
        cg = md.freq.coarse_freqs().astype(np.float64)
        mc = make_noise_signal_models_on_grid(md, cg, orbits_root=root)
    th = jnp.asarray((md.schema.prior_low_high()[0] + md.schema.prior_low_high()[1]) / 2)
    want = np.asarray(compute_total_covariance(
        mc, th, jnp.asarray(precompute_signal_response(mc)[0]), None, md.schema,
        alpha=md.galaxy.alpha, fr2=md.galaxy.fr2, cosmo_f_ref=md.cosmo.f_ref, jax_mode=True))
    assert np.array_equal(np.asarray(bundle.cov(th)), want)
    assert np.array_equal(bundle.k_seg, dw.k_seg)
