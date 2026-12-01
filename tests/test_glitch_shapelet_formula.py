"""JAX shapelet + TDI 2.0 link-12 transfer agreement with the Muratore artifact.

The artifact's NumPy `tdi_shapelet_link12_frequency_domain` (in its
`glitch_shapelet_analytical_waveform.py`) is the physics source of truth. We replicate
it inline (the artifact imports `bbhx`, which we don't have in our env) and compare
against the JAX port to machine precision.
"""

from __future__ import annotations

import numpy as np
import pytest


def _ref_shapelet_ft(freqs, tau, log_dv, beta, c):
    """Verbatim continuous-FT formula from the artifact (line 319)."""
    tpf = 2.0 * np.pi * freqs
    return (
        -2.0 * np.exp(log_dv) * beta / (1j * c * tpf)
        * np.exp(-1j * tau * tpf)
        / (-1j + beta * tpf) ** 2
    )


def _ref_tdi2_link12_xyz(freqs, T_arm):
    """Verbatim TDI 2.0 transfer (link 12 → X, Y, Z=0). Artifact line 335."""
    tpf = 2.0 * np.pi * freqs * T_arm
    tfx = np.exp(-8j * tpf) * (-1.0 + np.exp(4j * tpf)) ** 2
    tfy = 8.0 * np.exp(-4j * tpf) * np.sin(2.0 * tpf) * np.sin(tpf)
    tfz = np.zeros_like(tfx)
    return np.stack([tfx, tfy, tfz], axis=0)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_jax_shapelet_matches_reference(seed):
    import jax
    jax.config.update("jax_enable_x64", True)

    from simreturn.simulator.glitch import shapelet_ft_jax, tdi2_link12_xyz_jax
    from simreturn.simulator.templates import C_LIGHT_M_PER_S

    rng = np.random.default_rng(seed)
    tau = rng.uniform(0, 1e6)
    log_dv = rng.uniform(-35, -20)
    beta = rng.uniform(1, 1e5)
    T_arm = 8.339102379953
    freqs = np.geomspace(1e-4, 0.5, 4000)

    ref_dnu = _ref_shapelet_ft(freqs, tau, log_dv, beta, C_LIGHT_M_PER_S)
    ref_tf = _ref_tdi2_link12_xyz(freqs, T_arm)
    ref_xyz = ref_tf * ref_dnu[None, :]

    dnu = np.asarray(shapelet_ft_jax(freqs, tau, log_dv, beta))
    tf = np.asarray(tdi2_link12_xyz_jax(freqs, T_arm))
    mine_xyz = tf * dnu[None, :]

    np.testing.assert_allclose(mine_xyz, ref_xyz, atol=0, rtol=1e-12)


def test_tdi_z_channel_zero():
    import jax
    jax.config.update("jax_enable_x64", True)

    from simreturn.simulator.glitch import tdi2_link12_xyz_jax

    freqs = np.geomspace(1e-4, 0.5, 256)
    tf = np.asarray(tdi2_link12_xyz_jax(freqs, 8.3))
    assert np.all(tf[2] == 0.0)


def test_shapelet_amplitude_scaling_with_log_dv():
    """Shapelet linearly scales with exp(log_dv): test by varying log_dv."""
    import jax
    jax.config.update("jax_enable_x64", True)

    from simreturn.simulator.glitch import shapelet_ft_jax

    freqs = np.geomspace(1e-4, 0.5, 64)
    tau, beta = 5e5, 100.0
    d0 = np.asarray(shapelet_ft_jax(freqs, tau, -30.0, beta))
    d1 = np.asarray(shapelet_ft_jax(freqs, tau, -29.0, beta))
    ratio = d1 / d0
    expected = np.exp(-29.0 + 30.0)  # e^1
    np.testing.assert_allclose(np.abs(ratio), expected, rtol=1e-12)
