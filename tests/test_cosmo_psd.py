"""Cosmo power-law (Omega_GW) + the isotropic-response fix.

  1. cosmo_psd (numpy + jax) == backgrounds.signal.sgwb_psd to machine precision
     (the Omega_GW convention: Omega_GW=10**logOmega*(f/f0)**n_t).
  2. precompute_signal_response returns the pure response g_mat: nonzero across
     the band (NOT zeroed at high f by a galaxy.psd-underflow division).
  3. the g_mat response is a VALID isotropic-SGWB TDI response (Hermitian, PSD,
     real positive diagonal across the whole band): the property a high-f
     underflow destroys. (Independent invariants, not the circular
     `R == C_galaxy(0)/galaxy.psd` check, whose two sides both derive from g_mat.)
  4. a cosmo contribution reaches C_total at high f (where an underflow zeroes it).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

# Imports `backgrounds.signal` at run time -> backgrounds conda env only.
pytestmark = pytest.mark.backgrounds


def test_cosmo_psd_matches_backgrounds_sgwb_psd():
    pytest.importorskip("backgrounds")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from backgrounds.signal import sgwb_psd
    from simreturn.simulator.cosmo import cosmo_psd_numpy, cosmo_psd_jax, DEFAULT_F_MIN_SHIFT

    f = np.geomspace(3e-5, 2.9e-2, 400)
    for log10_omega, n_t, f_ref in [(-11.0, 0.667, 1e-3), (-9.0, -1.5, 1e-3), (-13.0, 2.0, 2e-3)]:
        ours = cosmo_psd_numpy(f, log10_omega, n_t, f_ref=f_ref)
        theirs = np.asarray(sgwb_psd(f, spec_index=n_t, freq0=f_ref,
                                     omega_gw=10 ** log10_omega, fmin=DEFAULT_F_MIN_SHIFT))
        assert np.allclose(ours, theirs, rtol=1e-12), (log10_omega, n_t)
        ours_j = np.asarray(cosmo_psd_jax(jnp.asarray(f), log10_omega, n_t, f_ref=f_ref))
        assert np.allclose(ours_j, theirs, rtol=1e-12)


def _models(n_cg=200):
    from simreturn.core import (
        SimulationMetadata, FreqGrid, NoiseConfig, GalaxyConfig, CosmoConfig,
    )
    from simreturn.core.metadata import OrbitsConfig, PreprocessingConfig
    from simreturn.core.parameters import default_schema, with_cosmo_group, cosmo_group
    from simreturn.simulator.templates import make_noise_signal_models_on_grid
    md = SimulationMetadata(
        schema=with_cosmo_group(default_schema("spline"), cosmo_group()),
        freq=FreqGrid(3e-5, 2.9e-2, t_obs_seconds=1e6, n_fine=6000, n_cg=n_cg, cg_scheme="log"),
        channels="XYZ", noise=NoiseConfig(kind="spline"), galaxy=GalaxyConfig(alpha=1.56, fr2=6.7e-4),
        cosmo=CosmoConfig(f_ref=1e-3), orbits=OrbitsConfig(kind="equal_arm"),
        preprocessing=PreprocessingConfig(n_bootstrap=64),
    )
    tmp = tempfile.mkdtemp()
    return md, make_noise_signal_models_on_grid(md, md.freq.coarse_freqs(), orbits_root=tmp)


def test_response_is_g_mat_no_highf_cutoff():
    """R == the pure g_mat: nonzero across the band, NOT zeroed at high f."""
    pytest.importorskip("backgrounds")
    import jax
    jax.config.update("jax_enable_x64", True)
    from simreturn.simulator.noise import precompute_signal_response

    md, models = _models()
    cg = md.freq.coarse_freqs()
    R = np.asarray(precompute_signal_response(models)[0])
    g = np.asarray(models.signal_model.g_mat)
    assert R.shape == g.shape and R.dtype == np.complex128
    assert np.allclose(R, g)                                  # R IS g_mat
    Rxx = np.real(R[:, 0, 0])
    # the old bug zeroed R above ~1.6e-2 Hz; it must now be nonzero there
    hi = cg > 1.8e-2
    assert np.all(Rxx[hi] != 0.0), "response wrongly zeroed at high f"

    # INDEPENDENT physical invariants on the response itself. (A backward-compat
    # check `R == C_galaxy(0)/galaxy.psd` would be circular: both sides derive
    # from the same g_mat.) A valid isotropic-SGWB TDI response must be
    # Hermitian PSD with a real, strictly-positive diagonal across the WHOLE
    # band: exactly the property a high-f underflow destroys.
    R_H = np.conjugate(np.swapaxes(R, -1, -2))
    scale = float(np.max(np.abs(R)))
    assert np.allclose(R, R_H, atol=1e-9 * scale, rtol=1e-9)          # Hermitian
    for k in range(3):
        diag_k = R[:, k, k]
        assert np.all(np.real(diag_k) > 0.0), f"diagonal {k} not positive across band"
        assert np.allclose(np.imag(diag_k), 0.0, atol=1e-9 * scale)   # diagonal real
    eigmin = np.linalg.eigvalsh(0.5 * (R + R_H)).min(axis=-1)
    assert np.all(eigmin > -1e-9 * scale), "response not PSD in some bin"


def test_cosmo_contribution_restored_at_high_f():
    """At a high-f bin where galaxy.psd UNDERFLOWS to 0 (the root cause: the old
    `C_galaxy(0)/galaxy.psd` response became 0/floor = 0 there, zeroing EVERY
    signal), the pure g_mat response is still positive, so a cosmo contribution
    reaches C_total at that bin."""
    pytest.importorskip("backgrounds")
    import jax
    jax.config.update("jax_enable_x64", True)
    from simreturn.simulator.noise import precompute_signal_response
    from simreturn.simulator.cosmo import cosmo_psd_numpy

    md, models = _models()
    cg = md.freq.coarse_freqs()
    j = int(np.argmin(np.abs(cg - 2.5e-2)))                  # past the old cutoff
    R_new = np.real(np.asarray(precompute_signal_response(models)[0])[:, 0, 0])
    # Independent root-cause fact: the galaxy PSD really does underflow below a
    # 1e-100 floor at this high-f bin, which is what would zero a floored
    # response (and hence the cosmo contribution) there.
    gp = np.asarray(models.signal_model._simreturn_galaxy.psd(cg))
    assert gp[j] < 1e-100
    S_cosmo = cosmo_psd_numpy(cg, -9.0, 1.0, f_ref=md.cosmo.f_ref)
    assert S_cosmo[j] > 0.0                                  # cosmo PSD alive at high f
    cosmo_new = R_new[j] * S_cosmo[j]
    assert R_new[j] > 0.0 and cosmo_new > 0.0 and np.isfinite(cosmo_new)
