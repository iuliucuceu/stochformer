"""The whitening reference theta must be the NOMINAL noise, not zero amplitude.

Regression test for a per-link (Model A) hazard: starting
`whitening_reference_theta` from `np.zeros` is correct for spline coefficients
(0 = mission-spec ASD) but means ZERO NOISE for the per-link
LINEAR amplitudes, whose nominal values are 15.0 (OMS) and 3.0 (TM). Clipped at
`noise._AMP_FLOOR = 1e-3` that is a reference covariance 8.35 decades below
nominal.

Pure schema/numpy, no `backgrounds` needed.
"""
from __future__ import annotations

import numpy as np

from simreturn.core.metadata import (
    CosmoConfig, FreqGrid, GalaxyConfig, NoiseConfig, OrbitsConfig,
    PreprocessingConfig, SimulationMetadata,
)
from simreturn.core.parameters import default_schema, with_perlink_group
from simreturn.simulator.templates import whitening_reference_theta


def _meta(schema, components=("noise", "galaxy")):
    return SimulationMetadata(
        schema=schema,
        freq=FreqGrid(f_min=1e-4, f_max=2.0e-2, t_obs_seconds=1.0e6, n_fine=64, n_cg=16),
        channels="XYZ",
        noise=NoiseConfig(kind="analytic"),
        galaxy=GalaxyConfig(),
        cosmo=CosmoConfig(),
        orbits=OrbitsConfig(),
        preprocessing=PreprocessingConfig(whitening_components=tuple(components)),
    )


def test_perlink_amplitudes_reference_at_face_values():
    base = default_schema(noise_kind="analytic")
    base = type(base)(specs=tuple(
        s for s in base.specs if s.group not in {"inst_oms_analytic", "inst_tm_analytic"}
    ))
    schema = with_perlink_group(base, kind="analytic")
    theta, prov = whitening_reference_theta(_meta(schema), schema)
    names = [s.name for s in schema.specs]

    for i, n in enumerate(names):
        if n.startswith("a_oms_"):
            assert theta[i] == 15.0, f"{n} reference {theta[i]}, expected the 15.0 face value"
        elif n.startswith("a_tm_"):
            assert theta[i] == 3.0, f"{n} reference {theta[i]}, expected the 3.0 face value"
    assert prov["theta_ref"] == theta.tolist()
    # The failure mode this guards: any per-link amplitude left at 0 is not
    # "nominal", it is 8.35 decades of missing noise.
    assert not np.any(
        [theta[i] == 0.0 for i, n in enumerate(names) if n.startswith(("a_oms_", "a_tm_"))]
    )


def test_spline_schema_reference_is_unchanged_zeros():
    """A spline-only schema must stay bit-identical to the np.zeros path."""
    schema = default_schema(noise_kind="spline", n_spline_oms=5, n_spline_tm=5)
    theta, _ = whitening_reference_theta(_meta(schema), schema)
    names = [s.name for s in schema.specs]
    for i, n in enumerate(names):
        if n.startswith("c_oms") or n.startswith("c_tm"):
            assert theta[i] == 0.0, f"{n} moved off zero"
