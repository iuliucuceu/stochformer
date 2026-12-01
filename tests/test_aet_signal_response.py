"""The AET isotropic-signal response must be the rotation of the XYZ one.

Regression test for a double-rotation defect: passing
`tdi_tf_func=compute_aet_tf` AND `tdi_var="aet"` to
`backgrounds.signal.GeneralSignalModel` applies `aet_mat` twice, because
`compute_tdi_kernel` rotates on top of whatever design matrix the transfer
function already produced. The symptom is a T channel with a FULL signal
response instead of a null one. See `simulator/channels.py::tdi_var_for`.

Marked `backgrounds` because it needs the `backgrounds` package and an orbits
file; run it with `scripts/run_backgrounds_tests.sh`.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

# A = (Z - X)/sqrt2, E = (X - 2Y + Z)/sqrt6, T = (X + Y + Z)/sqrt3.
# Must match `backgrounds.tdi.aet_mat`.
_S2, _S6, _S3 = np.sqrt(2.0), np.sqrt(6.0), np.sqrt(3.0)
AET_MAT = np.array([
    [-1.0 / _S2, 0.0, 1.0 / _S2],
    [1.0 / _S6, -2.0 / _S6, 1.0 / _S6],
    [1.0 / _S3, 1.0 / _S3, 1.0 / _S3],
])


def _models(tmp_path, channels: str, orbits_kind: str):
    import jax

    jax.config.update("jax_enable_x64", True)
    from simreturn.core.metadata import (
        CosmoConfig, FreqGrid, GalaxyConfig, NoiseConfig, OrbitsConfig,
        SimulationMetadata,
    )
    from simreturn.core.parameters import default_schema
    from simreturn.simulator.templates import make_noise_signal_models

    meta = SimulationMetadata(
        schema=default_schema(noise_kind="analytic"),
        freq=FreqGrid(f_min=1e-4, f_max=2.0e-2, t_obs_seconds=1.0e6, n_fine=64, n_cg=16),
        channels=channels,
        tdi_gen="2.0",
        t0_seconds=0.0,
        noise=NoiseConfig(kind="analytic"),
        galaxy=GalaxyConfig(),
        cosmo=CosmoConfig(),
        orbits=OrbitsConfig(kind=orbits_kind, duration_years=0.5, dt_seconds=86400.0),
    )
    return make_noise_signal_models(meta, orbits_root=str(tmp_path), skymap_nside=4)


@pytest.mark.parametrize("orbits_kind", ["equal_arm", "keplerian"])
def test_aet_signal_response_is_the_rotation_of_xyz(tmp_path, orbits_kind):
    g_xyz = np.asarray(_models(tmp_path, "XYZ", orbits_kind).signal_model.g_mat)
    g_aet = np.asarray(_models(tmp_path, "AET", orbits_kind).signal_model.g_mat)

    rot = np.einsum("ik,fkl,jl->fij", AET_MAT, g_xyz, AET_MAT)
    scale = np.abs(g_xyz).max()
    assert np.allclose(g_aet, rot, rtol=1e-8, atol=1e-10 * scale), (
        "AET signal response is not the rotation of the XYZ one -- the "
        "aet_mat double-rotation is back. See simulator/channels.py::tdi_var_for."
    )


@pytest.mark.parametrize(
    "orbits_kind,max_ratio",
    [("equal_arm", 1e-10), ("keplerian", 1e-4)],
)
def test_t_channel_signal_response_is_null_at_low_frequency(tmp_path, orbits_kind, max_ratio):
    """The whole physical point: T is signal-insensitive where fL << 1.

    Under the double rotation T's response comes out EQUAL to A's (ratio 1.00),
    so any threshold below 1 catches the regression. The two thresholds differ
    because the residual is PHYSICS, not tolerance:

        [f < 1 mHz, this grid]
            equal_arm   max T/A signal response  ~1e-13   (exactly null)
            keplerian   max T/A signal response   5.8e-6  (arms differ by
                                                           3.6e-3 fractionally)

    So under frozen unequal arms T is null to ~1 part in 1e5 in POWER for an
    isotropic signal, not to machine precision. That is the quantitative version
    of "T is not really a null channel".
    """
    models = _models(tmp_path, "AET", orbits_kind)
    g = np.asarray(models.signal_model.g_mat)
    f = np.asarray(models.freqs)
    lo = f < 1.0e-3
    ratio = np.real(g[lo, 2, 2]) / np.real(g[lo, 0, 0])
    assert ratio.max() < max_ratio, f"T/A signal response {ratio.max():.3e} too large"


@pytest.mark.parametrize("orbits_kind", ["equal_arm", "keplerian"])
def test_noise_response_was_never_affected(tmp_path, orbits_kind):
    """Control: the noise path has no `tdi_var`, so it must already agree."""
    import numpy as _np

    m_xyz = _models(tmp_path, "XYZ", orbits_kind)
    m_aet = _models(tmp_path, "AET", orbits_kind)
    theta = _np.zeros(1)
    for attr in ("noise_oms", "noise_tm"):
        c_xyz = _np.asarray(getattr(m_xyz, attr).compute_covariances(theta))
        c_aet = _np.asarray(getattr(m_aet, attr).compute_covariances(theta))
        rot = _np.einsum("ik,fkl,jl->fij", AET_MAT, c_xyz, AET_MAT)
        assert _np.allclose(c_aet, rot, rtol=1e-8, atol=1e-12 * _np.abs(c_xyz).max()), attr
