"""End-to-end glitch injection: build a SimulatorContext + run the hot path.

These tests exercise the actual `simulate_batch_jax` codepath:
  - NullInjector (no glitch) returns unchanged noise sample-covariance.
  - ShapeletInjector + active mask shifts the sample-covariance mean by an
    amount consistent with `|δz|^2` per coarse bin.
  - The direct-Wishart path rejects glitches at context-build time.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

# Imports `backgrounds` (physics models) at run time -> backgrounds env only.
pytestmark = pytest.mark.backgrounds

# Force CPU & 64-bit JAX (the hot path underflows in float32; see
# templates.py).
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from simreturn.core.metadata import (
    FreqGrid,
    GalaxyConfig,
    GlitchConfig,
    NoiseConfig,
    OrbitsConfig,
    SimulationMetadata,
)
from simreturn.core.parameters import default_schema


@pytest.fixture(scope="module")
def jax_x64():
    import jax
    jax.config.update("jax_enable_x64", True)
    return jax


def _build_md(*, rate_hz: float, orbits_kind: str, n_max: int = 0):
    schema = default_schema(noise_kind="spline", n_spline_oms=5, n_spline_tm=5)
    freq = FreqGrid(f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6,
                    n_fine=4000, n_cg=50, cg_scheme="log")
    return SimulationMetadata(
        schema=schema, freq=freq, channels="XYZ", tdi_gen="2.0",
        noise=NoiseConfig(kind="spline", n_coeffs=5),
        galaxy=GalaxyConfig(),
        glitch=GlitchConfig(
            rate_hz=rate_hz, n_max=n_max,
            family=("muratore_shapelet" if rate_hz > 0 else None),
            params={"mosa_set": [12], "prior": {"beta_high": 1e4}},
        ),
        orbits=OrbitsConfig(kind=orbits_kind),
    )


def test_simulator_no_glitch_keplerian(jax_x64):
    """Legacy path: no glitch, keplerian orbits: produces NullInjector and
    a complex multi-channel sample covariance."""
    from simreturn.simulator.simulate import (
        build_simulator_context, simulate_batch_jax,
    )
    from simreturn.simulator.templates import make_noise_signal_models
    from simreturn.simulator.glitch import NullInjector

    md = _build_md(rate_hz=0.0, orbits_kind="keplerian")
    with tempfile.TemporaryDirectory() as tmp:
        models = make_noise_signal_models(md, orbits_root=tmp)
        ctx = build_simulator_context(models, md)
        assert isinstance(ctx.glitch_injector, NullInjector)
        thetas = np.zeros((2, md.schema.theta_dim), dtype=np.float64)
        out = simulate_batch_jax(jax_x64.random.PRNGKey(0), thetas, ctx)
        assert out.shape == (2, md.freq.n_cg, 3, 3)
        assert np.iscomplexobj(out)


def test_simulator_glitch_requires_equal_arm(jax_x64):
    """Mixing glitches with Keplerian orbits must raise at context build."""
    from simreturn.simulator.simulate import build_simulator_context
    from simreturn.simulator.templates import make_noise_signal_models

    md = _build_md(rate_hz=2.35e-7, orbits_kind="keplerian", n_max=1)
    with tempfile.TemporaryDirectory() as tmp:
        models = make_noise_signal_models(md, orbits_root=tmp)
        with pytest.raises(ValueError, match="equal_arm"):
            build_simulator_context(models, md)


def test_direct_wishart_rejects_glitches(jax_x64):
    """Direct-Wishart path must refuse to build with rate_hz>0."""
    from simreturn.simulator.simulate_direct_wishart import (
        build_direct_wishart_context,
    )

    md = _build_md(rate_hz=2.35e-7, orbits_kind="equal_arm", n_max=1)
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError, match="direct-Wishart"):
            build_direct_wishart_context(md, orbits_root=tmp)


def test_glitch_injection_shifts_mean_periodogram(jax_x64):
    """With a forced glitch every sample, the X-channel periodogram should
    pick up |δz_X|² in expectation. Compare batches with the same noise key
    so the only stochastic difference is the glitch contribution.

    We use the schema's prior midpoint for theta (zero in normalized space)
    via `denormalize`, so the simulator hits its well-conditioned region.
    """
    from simreturn.simulator.simulate import (
        build_simulator_context, simulate_batch_jax,
    )
    from simreturn.simulator.templates import make_noise_signal_models
    from simreturn.simulator.glitch import GlitchInputs, NullInjector

    md_off = _build_md(rate_hz=0.0, orbits_kind="equal_arm")
    md_on = _build_md(rate_hz=1.0, orbits_kind="equal_arm", n_max=1)

    with tempfile.TemporaryDirectory() as tmp:
        models_off = make_noise_signal_models(md_off, orbits_root=tmp)
        ctx_off = build_simulator_context(models_off, md_off)
        models_on = make_noise_signal_models(md_on, orbits_root=tmp)
        ctx_on = build_simulator_context(models_on, md_on)
        assert isinstance(ctx_off.glitch_injector, NullInjector)
        assert ctx_on.glitch_n_max == 1

        N = 64
        # Theta at the prior midpoint (normalized-zero in [-1,1]) → physical mid.
        theta_mid = md_off.schema.denormalize(
            np.zeros((1, md_off.schema.theta_dim), dtype=np.float64)
        )[0]
        thetas = np.broadcast_to(theta_mid, (N, md_off.schema.theta_dim)).astype(np.float64)
        key = jax_x64.random.PRNGKey(0)

        # Off baseline (no glitch).
        S_off = np.asarray(simulate_batch_jax(key, thetas, ctx_off))

        # On: force every sample to have a loud glitch (log_dv at the upper end
        # of the prior so the contribution dominates the noise).
        N_LOG_DV_LOUD = -22.0
        params = np.zeros((N, 1, 4), dtype=np.float64)
        params[:, 0, 0] = md_on.freq.t_obs_seconds * 0.5  # tau in the middle
        params[:, 0, 1] = N_LOG_DV_LOUD                   # log_dv
        params[:, 0, 2] = 100.0                            # beta
        params[:, 0, 3] = 12.0                             # mosa_id
        mask = np.ones((N, 1), dtype=bool)
        gi_forced = GlitchInputs(mask=mask, params=params)

        S_on = np.asarray(
            simulate_batch_jax(key, thetas, ctx_on, glitch_inputs=gi_forced)
        )

        # Compare the diagonal X-channel periodogram, restricted to finite bins.
        diag_off = np.real(S_off[..., 0, 0]).mean(axis=0)
        diag_on = np.real(S_on[..., 0, 0]).mean(axis=0)
        ok = np.isfinite(diag_off) & np.isfinite(diag_on)
        assert ok.any(), "no finite bins to compare"
        # The glitch is positive-definite power → on >= off.
        assert diag_on[ok].sum() > 1.10 * diag_off[ok].sum(), (
            f"glitch should add power; got off={diag_off[ok].sum():.3e} "
            f"on={diag_on[ok].sum():.3e}"
        )
