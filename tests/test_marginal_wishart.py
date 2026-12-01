"""Tests for the L2 glitch-marginal (Laplace / Gauss-Newton) reference likelihood.

  1. y_schema_without_glitch drops the glitch group (θ=15 -> θ=13).
  2. The L2 loglik jit/vmaps and is finite on the fine-data obs.
  3. x_0 = truth: the galaxy marginal peaks exactly at the true galaxy params
     (the single-Gauss-Newton accuracy check).
  4. x_0 near truth (a converged global-ML fit): still recovers within a bin
     (large x_0 offsets need cold re-linearization, by design).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


def _md(n_cg=24, n_fine=4000):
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


def test_y_schema_without_glitch():
    from simreturn.reference.marginal_wishart import y_schema_without_glitch
    md = _md()
    ys = y_schema_without_glitch(md.schema)
    assert ys.theta_dim == 13
    assert "glitch" not in ys.groups
    assert "log_dv" not in ys.names and "log_beta" not in ys.names


@pytest.mark.parametrize("x0_offset", [(0.0, 0.0), (0.2, -0.05)])
def test_l2_marginal_recovers_galaxy(x0_offset):
    pytest.importorskip("backgrounds")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from simreturn.simulator.templates import make_noise_signal_models
    from simreturn.simulator.simulate import build_simulator_context, simulate_fine_data_jax
    from simreturn.simulator.glitch import glitch_inputs_from_theta
    from simreturn.reference.marginal_wishart import (
        build_l2_marginal_loglikelihood, y_schema_without_glitch,
    )

    md = _md()
    schema = md.schema
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        models = make_noise_signal_models(md, orbits_root=root)
        ctx = build_simulator_context(models, md)
        th = (np.array(schema.low) + np.array(schema.high)) / 2
        TAU = 0.4 * md.freq.t_obs_seconds
        LOG_DV, LOG_BETA = -29.0, 3.0
        th[schema.index_of("log_dv")] = LOG_DV
        th[schema.index_of("log_beta")] = LOG_BETA
        th = th.astype(np.float32)
        gi = glitch_inputs_from_theta(schema, th[None, :], md.freq.t_obs_seconds,
                                      np.random.default_rng(0))
        gi.params[0, 0, 0] = TAU
        d = np.asarray(simulate_fine_data_jax(jax.random.PRNGKey(11), th[None, :], ctx,
                                              glitch_inputs=(gi.mask, gi.params)))[0]

        ys = y_schema_without_glitch(schema)
        y_true = np.array(th[:ys.theta_dim], dtype=np.float64)
        x0 = (TAU, LOG_DV + x0_offset[0], LOG_BETA + x0_offset[1])
        loglik, bundle = build_l2_marginal_loglikelihood(md, orbits_root=root, x0=x0, d_fine=d)
        assert bundle.R_cg.shape == (md.freq.n_cg, 3, 3)
        assert bundle.P_cg.shape == (2, md.freq.n_cg, 3, 3)
        assert bundle.Q_cg.shape == (2, 2, md.freq.n_cg, 3, 3)
        f = jax.jit(jax.vmap(loglik, in_axes=(0, None)))
        ll0 = float(loglik(jnp.asarray(y_true), None))
        assert np.isfinite(ll0)
        i = ys.index_of("log_Agal")
        grid = np.linspace(ys.low[i], ys.high[i], 21)
        ys_b = np.tile(y_true, (len(grid), 1))
        ys_b[:, i] = grid
        lls = np.asarray(f(jnp.asarray(ys_b), None))
        assert np.all(np.isfinite(lls))
        peak = grid[int(np.argmax(lls))]
        # x0=truth -> exact; small offset -> within ~2 bins
        tol = (grid[1] - grid[0]) * (0.5 if x0_offset == (0.0, 0.0) else 2.5)
        assert abs(peak - y_true[i]) <= tol, (x0_offset, peak, y_true[i])


# A medium and a LOUD glitch (the loud one guards a regression: a log-space
# Gauss-Newton x0 fit diverges for loud glitches and rails to the prior floor;
# the closed-form-amplitude + global beta scan must recover both).
@pytest.mark.parametrize("ldv_t, lb_t", [(-28.5, 2.8), (-25.0, 3.2)])
def test_global_glitch_ml_fit_recovers_injected(ldv_t, lb_t):
    """The data-driven global ML fit (L2 default x0, review finding #1) recovers
    a known injected glitch from d_fine, WITHOUT using the truth (x0 != truth).

    d_fine = g(x_true) + small noise; the fit's matched-filter tau scan +
    closed-form amplitude + beta grid at a REFERENCE background should land close
    to x_true. Close-to-truth is exactly what makes it a valid (non-truth-biased)
    Laplace expansion point.
    """
    pytest.importorskip("backgrounds")
    import jax
    jax.config.update("jax_enable_x64", True)
    from simreturn.reference.marginal_wishart import (
        global_glitch_ml_fit, _l2_grid_setup, _glitch_waveform_and_jacobian,
    )

    md = _md(n_cg=24, n_fine=6000)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # `_l2_grid_setup` returns a NamedTuple (`_L2Grid`); access by name so a
        # new field cannot break this call site positionally.
        grid = _l2_grid_setup(md, root)
        ff, T_arm, B, t_obs = (
            grid.fine_freqs, grid.T_arm, grid.channel_basis_mat, grid.t_obs)
        tau_t = 0.4 * t_obs
        g_t, _ = _glitch_waveform_and_jacobian(ff, T_arm, B, t_obs, (tau_t, ldv_t, lb_t),
                                               tf_xyz=grid.tf_xyz)
        rng = np.random.default_rng(1)
        d = g_t + 1e-3 * np.abs(g_t).max() * (
            rng.normal(size=g_t.shape) + 1j * rng.normal(size=g_t.shape))

        tau_h, ldv_h, lb_h = global_glitch_ml_fit(
            md, root, d, y0=None, n_tau_grid=1024, n_tau_refine=512)

        # x0 is a prior-mid start (not truth); recovery proves it is data-driven.
        assert abs(tau_h - tau_t) / t_obs < 5e-3, (tau_h, tau_t)
        assert abs(ldv_h - ldv_t) < 0.2, (ldv_h, ldv_t)
        assert abs(lb_h - lb_t) < 0.25, (lb_h, lb_t)
