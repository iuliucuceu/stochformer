"""Metadata extensions for glitches + orbits: round-trip + back-compat + helpers."""

from __future__ import annotations

import math

import pytest

from simreturn.core.metadata import (
    FreqGrid,
    GalaxyConfig,
    GlitchConfig,
    NoiseConfig,
    OrbitsConfig,
    SimulationMetadata,
)
from simreturn.core.parameters import default_schema


def test_glitch_config_defaults_and_round_trip():
    g = GlitchConfig()
    assert g.rate_hz == 0.0 and g.n_max == 0
    assert g.family is None
    g2 = GlitchConfig.from_dict(g.to_dict())
    assert g2 == g


def test_glitch_config_new_fields_round_trip():
    g = GlitchConfig(
        rate_hz=2.35e-7, n_max=1, family="muratore_shapelet",
        params={"mosa_set": [12]},
    )
    g2 = GlitchConfig.from_dict(g.to_dict())
    assert g2 == g


def test_glitch_legacy_p_glitch_resolves_to_rate_hz():
    """`p_glitch=0.2` with `rate_hz=0` → rate_hz ≈ -ln(0.8)/t_obs."""
    g = GlitchConfig(p_glitch=0.2)
    t_obs = 1.0e6
    expected = -math.log(0.8) / t_obs
    assert math.isclose(g.resolved_rate_hz(t_obs), expected, rel_tol=1e-12)


def test_glitch_effective_probability():
    g = GlitchConfig(rate_hz=2.35e-7)
    t_obs = 1.0e6
    p = g.effective_per_sample_probability(t_obs)
    expected = 1.0 - math.exp(-2.35e-7 * t_obs)
    assert math.isclose(p, expected, rel_tol=1e-12)


def test_orbits_config_round_trip():
    o = OrbitsConfig(kind="equal_arm", duration_years=2.0, dt_seconds=86400.0)
    o2 = OrbitsConfig.from_dict(o.to_dict())
    assert o2 == o


def test_simulation_metadata_old_json_loads_with_keplerian_default():
    """Legacy metadata JSON has no `orbits` key; default to `keplerian`."""
    old = {
        "schema": default_schema(n_spline_oms=5, n_spline_tm=5).to_dict(),
        "freq": {
            "f_min": 1e-4, "f_max": 5e-2, "t_obs_seconds": 1e6, "n_cg": 400,
        },
        "channels": "XYZ",
        "glitch": {"p_glitch": 0.0, "family": None, "params": {}},
    }
    md = SimulationMetadata.from_dict(old)
    assert md.orbits.kind == "keplerian"
    assert md.glitch.rate_hz == 0.0
    assert md.glitch.p_glitch == 0.0
