"""Config-driven reference-likelihood selector.

The reference (eryn/dynesty) MCMC likelihood is declarable in the sim config
via a `reference:` block (config-facing wording: background /
background_with_glitch / background_with_glitch_marginalized), carried on
SimulationMetadata.reference, and resolved onto the internal glitch_mode by
reference.wishart._resolve_glitch_mode. Default "background" reproduces the
legacy central Wishart, so runs without the block are unchanged.

Array-only (no Haiku / no backgrounds model build); runs in either env.
"""

from __future__ import annotations

import os
import pathlib

import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

_CFGDIR = pathlib.Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "configs" / "sim"


# --- ReferenceConfig round-trip + validation ------------------------------

def test_reference_config_roundtrip_and_validation():
    from simreturn.core.metadata import REFERENCE_LIKELIHOODS, ReferenceConfig

    rc = ReferenceConfig.from_dict({"likelihood": "background_with_glitch", "glitch_mode": "series"})
    assert rc.likelihood == "background_with_glitch" and rc.glitch_mode == "series"
    assert ReferenceConfig.from_dict(rc.to_dict()) == rc
    # default
    assert ReferenceConfig.from_dict({}).likelihood == "background"
    assert set(REFERENCE_LIKELIHOODS) == {
        "background", "background_with_glitch", "background_with_glitch_marginalized",
    }
    with pytest.raises(ValueError, match="likelihood"):
        ReferenceConfig.from_dict({"likelihood": "bogus"})
    with pytest.raises(ValueError, match="glitch_mode"):
        ReferenceConfig.from_dict({"glitch_mode": "nope"})


def test_simulation_metadata_reference_roundtrip_and_backcompat():
    from simreturn.cli.common import load_yaml, materialise_metadata
    from simreturn.core.metadata import SimulationMetadata

    md = materialise_metadata(load_yaml(str(_CFGDIR / "run29_glitch_explicit.yaml")))
    assert md.reference.likelihood == "background_with_glitch"
    # full JSON round-trip preserves the reference block
    md2 = SimulationMetadata.from_dict(md.to_dict())
    assert md2.reference == md.reference
    # back-compat: a metadata dict WITHOUT a reference block defaults to background
    d = md.to_dict()
    del d["reference"]
    assert SimulationMetadata.from_dict(d).reference.likelihood == "background"


def test_materialise_metadata_reads_reference_block():
    from simreturn.cli.common import load_yaml, materialise_metadata

    cases = {
        "run29_glitch_explicit": "background_with_glitch",
        "run30_cosmo": "background",
        "run25_glitch": "background",   # no reference block -> default
    }
    for name, want in cases.items():
        md = materialise_metadata(load_yaml(str(_CFGDIR / f"{name}.yaml")))
        assert md.reference.likelihood == want, (name, md.reference.likelihood)


# --- _resolve_glitch_mode mapping (pure; no model build) ------------------

def _md(name):
    from simreturn.cli.common import load_yaml, materialise_metadata
    return materialise_metadata(load_yaml(str(_CFGDIR / f"{name}.yaml")))


def test_resolve_glitch_mode_from_metadata_default():
    from simreturn.reference.wishart import _resolve_glitch_mode

    # run29 declares background_with_glitch + has a glitch schema group -> exact.
    assert _resolve_glitch_mode(_md("run29_glitch_explicit"), None, None) == "exact"
    # run30 declares background -> central (None).
    assert _resolve_glitch_mode(_md("run30_cosmo"), None, None) is None
    # run25 has no reference block -> default background -> None.
    assert _resolve_glitch_mode(_md("run25_glitch"), None, None) is None


def test_resolve_glitch_mode_explicit_overrides():
    from simreturn.reference.wishart import _resolve_glitch_mode

    md29 = _md("run29_glitch_explicit")
    md30 = _md("run30_cosmo")
    # explicit likelihood wins
    assert _resolve_glitch_mode(md29, "background", None) is None
    assert _resolve_glitch_mode(md29, "background_with_glitch", "series") == "series"
    # legacy glitch_mode kwarg still drives it
    assert _resolve_glitch_mode(md25 := _md("run25_glitch"), None, "exact") == "exact"
    assert _resolve_glitch_mode(md25, None, None) is None
    # background_with_glitch needs a glitch schema group (run30 is cosmo-only)
    with pytest.raises(ValueError, match="glitch.*schema group"):
        _resolve_glitch_mode(md30, "background_with_glitch", None)
    # L2 is not built here
    with pytest.raises(NotImplementedError, match="marginal_wishart"):
        _resolve_glitch_mode(md29, "background_with_glitch_marginalized", None)
    # unknown name
    with pytest.raises(ValueError, match="Unknown reference likelihood"):
        _resolve_glitch_mode(md29, "bogus", None)
