"""`glitch.clean_fraction`: records with no glitch in any chunk.

At 0.8 glitches per 8 h chunk the Poisson process alone makes a clean record a
~1e-12 event, so a glitch-free observation would sit outside the training
support. The knob adds a record-level Bernoulli. Pinned here: the config reaches
metadata (a CLI parser that re-lists GlitchConfig's fields silently drops new
keys), the fraction is honoured, 0.0 is byte-identical to the stream without the
knob, and a forced-count caller can opt out.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.core.metadata import GlitchConfig


def test_round_trip_and_default_dict_unchanged():
    g = GlitchConfig.from_dict({"rate_hz": 1e-5, "n_max": 4, "clean_fraction": 0.2})
    assert g.clean_fraction == 0.2
    assert GlitchConfig.from_dict(g.to_dict()) == g
    legacy = GlitchConfig.from_dict({"rate_hz": 1e-5, "n_max": 4})
    assert legacy.clean_fraction == 0.0
    assert "clean_fraction" not in legacy.to_dict()   # old metadata.json unchanged


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_out_of_range_is_refused(bad):
    with pytest.raises(ValueError):
        GlitchConfig.from_dict({"clean_fraction": bad})


def test_cli_parser_delegates_to_from_dict():
    """The key must survive `materialise_metadata`, not be dropped by a re-listing."""
    import yaml

    from simreturn.cli.common import materialise_metadata

    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run81.yaml"))
    assert materialise_metadata(cfg).glitch.clean_fraction == 0.2
    cfg["glitch"].pop("clean_fraction")
    assert materialise_metadata(cfg).glitch.clean_fraction == 0.0


def test_refused_on_a_stationary_config():
    import yaml

    from simreturn.cli.common import materialise_metadata

    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run71.yaml"))
    cfg["glitch"]["clean_fraction"] = 0.2
    with pytest.raises(ValueError, match="segmented"):
        materialise_metadata(cfg)


class _FakeInjector:
    """`sample_params` with the shapes the real injector returns."""

    def __init__(self, n_max=4, rate=0.8):
        self.n_max, self.rate = n_max, rate

    def sample_params(self, rng, n, t_obs):
        from simreturn.simulator.glitch import GlitchInputs

        k = np.minimum(rng.poisson(self.rate, size=n), self.n_max)
        mask = np.arange(self.n_max)[None, :] < k[:, None]
        params = rng.normal(size=(n, self.n_max, 4))
        return GlitchInputs(mask=mask, params=params)


def _ctx(p_clean, n_seg=35):
    from types import SimpleNamespace

    return SimpleNamespace(
        glitch_injector=_FakeInjector(), n_seg=n_seg, t_chunk_seconds=28800.0,
        glitch_clean_fraction=p_clean,
    )


@pytest.mark.backgrounds
def test_fraction_zero_is_byte_identical_and_fraction_is_honoured():
    from simreturn.simulator.simulate_segmented import sample_segmented_glitch_inputs

    a = sample_segmented_glitch_inputs(_ctx(0.0), np.random.default_rng(3), 50)
    b = _FakeInjector().sample_params(np.random.default_rng(3), 50 * 35, 28800.0)
    assert np.array_equal(a.mask, np.asarray(b.mask).reshape(a.mask.shape))
    assert np.array_equal(a.params, np.asarray(b.params).reshape(a.params.shape))

    n = 20000
    gi = sample_segmented_glitch_inputs(_ctx(0.2), np.random.default_rng(4), n)
    clean = ~gi.mask.any(axis=(1, 2))
    assert abs(clean.mean() - 0.2) < 5 * np.sqrt(0.16 / n)

    off = sample_segmented_glitch_inputs(
        _ctx(0.2), np.random.default_rng(4), n, apply_clean_fraction=False,
    )
    assert (~off.mask.any(axis=(1, 2))).mean() < 1e-3
