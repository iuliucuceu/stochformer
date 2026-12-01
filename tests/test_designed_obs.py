"""Designed reference observations: explicit truths and forced glitch multiplicity.

The failure these guard against is silent: hardcoded presets can put most truths at
exactly the prior centre and one exactly ON a prior bound with nothing in the pipeline
saying so, and the numbers just come out uninformative. So the tests here are mostly
about the machinery REFUSING to be quietly wrong: unknown keys rejected rather than
ignored, out-of-support overrides rejected, forward references rejected, and a forced
glitch count that either hits its target or raises.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.simulator.designed_obs import (
    DesignedObs,
    draw_glitch_inputs_with_target_count,
    parse_designed_obs,
    resolve_designed_thetas,
)


class _Spec:
    def __init__(self, name, low, high, prior="uniform", loc=None, scale=None):
        self.name, self.low, self.high = name, low, high
        self.prior, self.loc, self.scale = prior, loc, scale


class _Schema:
    """Minimal schema: `resolve_designed_thetas` reads specs + `sample_prior`."""

    def __init__(self):
        self.specs = [
            _Spec("log_Agal", -44.0, -41.0),
            _Spec("log_fr1", -3.5, -2.0),
            _Spec("log10_omega_cosmo", -13.0, -8.0),
            _Spec("d_oms_blk0", -1.0, 1.0, "normal", 0.0, 0.2),
        ]
        self.theta_dim = len(self.specs)

    @property
    def names(self):
        return [s.name for s in self.specs]


@pytest.fixture()
def schema():
    return _Schema()


# ------------------------------------------------------------------- parsing


def test_parse_empty_is_empty_tuple():
    assert parse_designed_obs(None) == ()
    assert parse_designed_obs([]) == ()


def test_parse_basic_entry():
    (d,) = parse_designed_obs([{"name": "a", "theta_overrides": {"log_Agal": -42.0}}])
    assert d.name == "a"
    assert d.theta_overrides == {"log_Agal": -42.0}
    assert d.theta_from is None and d.force_glitched_chunks is None
    assert d.gap_n_chunks == 0 and d.exclude_from_aggregate is False


def test_parse_rejects_unknown_keys():
    """A typo must be an error. If `force_glitched_chunks` were misspelled and
    ignored, the multiplicity ladder would be rungs of identical height."""
    with pytest.raises(ValueError, match="unknown key"):
        parse_designed_obs([{"name": "a", "force_glitch_chunks": 10}])


def test_parse_rejects_a_mapping_instead_of_a_list():
    with pytest.raises(ValueError, match="must be a LIST"):
        parse_designed_obs({"name": "a"})


def test_parse_rejects_duplicate_names():
    with pytest.raises(ValueError, match="duplicate designed-obs name"):
        parse_designed_obs([{"name": "a"}, {"name": "a"}])


def test_parse_rejects_forward_theta_from():
    """`theta_from` must point BACKWARDS, which makes a cycle impossible and
    resolution a single pass."""
    with pytest.raises(ValueError, match="must name an EARLIER"):
        parse_designed_obs([{"name": "a", "theta_from": "b"}, {"name": "b"}])
    with pytest.raises(ValueError, match="must name an EARLIER"):
        parse_designed_obs([{"name": "a", "theta_from": "a"}])


def test_parse_accepts_backward_theta_from():
    d = parse_designed_obs([{"name": "a"}, {"name": "b", "theta_from": "a"}])
    assert d[1].theta_from == "a"


def test_designed_obs_validates_its_own_fields():
    with pytest.raises(ValueError, match="non-empty `name`"):
        DesignedObs(name="   ")
    with pytest.raises(ValueError, match="force_glitched_chunks must be >= 0"):
        DesignedObs(name="a", force_glitched_chunks=-1)
    with pytest.raises(ValueError, match="gap_n_chunks must be >= 0"):
        DesignedObs(name="a", gap_n_chunks=-2)


# ------------------------------------------------------------------ resolving


def test_unspecified_coordinates_are_DRAWN_not_centred(schema):
    """The whole point. Filling unspecified coordinates with the prior centre is
    what made the legacy preset set test 24 of 27 dimensions at one point."""
    d = parse_designed_obs([{"name": "a", "theta_overrides": {"log_Agal": -42.2}}])
    th, _ = resolve_designed_thetas(d, schema, master_seed=0)
    assert th.shape == (1, 4)
    assert th[0, 0] == pytest.approx(-42.2)
    centres = np.array([-42.5, -2.75, -10.5, 0.0])
    assert not np.allclose(th[0, 1:], centres[1:]), (
        "unspecified coordinates landed on the prior centre; they must be drawn"
    )


def test_two_entries_without_overrides_are_different_observations(schema):
    d = parse_designed_obs([{"name": "a"}, {"name": "b"}])
    th, _ = resolve_designed_thetas(d, schema, master_seed=0)
    assert not np.allclose(th[0], th[1])


def test_resolution_is_deterministic_in_the_master_seed(schema):
    d = parse_designed_obs([{"name": "a", "theta_overrides": {"log_fr1": -3.0}}])
    a, _ = resolve_designed_thetas(d, schema, master_seed=7)
    b, _ = resolve_designed_thetas(d, schema, master_seed=7)
    c, _ = resolve_designed_thetas(d, schema, master_seed=8)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_theta_from_copies_exactly_then_applies_overrides(schema):
    d = parse_designed_obs([
        {"name": "base", "theta_overrides": {"log_Agal": -42.2}},
        {"name": "same", "theta_from": "base"},
        {"name": "tweaked", "theta_from": "base",
         "theta_overrides": {"log_fr1": -2.5}},
    ])
    th, by_name = resolve_designed_thetas(d, schema, master_seed=3)
    np.testing.assert_array_equal(th[0], th[1])
    # the ladder rung differs from its base in EXACTLY the overridden coordinate
    assert th[2, 1] == pytest.approx(-2.5)
    changed = ~np.isclose(th[2], th[0])
    assert changed.sum() == 1 and changed[1], (
        "theta_from + overrides changed more than the named coordinate"
    )
    assert set(by_name) == {"base", "same", "tweaked"}


def test_override_outside_the_prior_is_rejected(schema):
    """A truth outside the prior makes SBC and every coverage statistic
    meaningless, so it must not be silently accepted."""
    d = parse_designed_obs([{"name": "a", "theta_overrides": {"log_Agal": -50.0}}])
    with pytest.raises(ValueError, match="outside its prior support"):
        resolve_designed_thetas(d, schema, master_seed=0)


def test_override_ON_the_bound_is_allowed(schema):
    """Deliberately: the prior-edge observation is a designed case, and an
    accidental one is among the most informative pathologies."""
    d = parse_designed_obs([{"name": "edge", "theta_overrides": {"log_fr1": -2.0}}])
    th, _ = resolve_designed_thetas(d, schema, master_seed=0)
    assert th[0, 1] == pytest.approx(-2.0)


def test_unknown_parameter_name_is_rejected(schema):
    d = parse_designed_obs([{"name": "a", "theta_overrides": {"not_a_param": 1.0}}])
    with pytest.raises(ValueError, match="not in the schema"):
        resolve_designed_thetas(d, schema, master_seed=0)


# --------------------------------------------------------- forced multiplicity


class _Ctx:
    """Stand-in for the segmented simulator context: the glitch draw only needs
    `glitch_n_max`, and `sample_segmented_glitch_inputs` is monkeypatched."""

    glitch_n_max = 4
    n_seg = 35
    glitch_rate_hz = 2.7777777777777776e-05
    t_chunk_seconds = 28800.0


def _fake_sampler(p_chunk, n_seg=35, n_max=4):
    """A Bernoulli-per-chunk stand-in with the right shapes.

    Accepts `apply_clean_fraction` (passed with the clean-fraction knob) and
    ignores it: the stand-in has no clean fraction to apply.
    """
    def sample(ctx, rng, n, *, apply_clean_fraction=True):
        hit = rng.random((n, n_seg)) < p_chunk
        mask = np.zeros((n, n_seg, n_max), bool)
        mask[..., 0] = hit
        params = np.zeros((n, n_seg, n_max, 4))
        params[..., 3] = 12.0
        class GI:
            pass
        gi = GI(); gi.mask, gi.params = mask, params
        return gi
    return sample


def test_target_zero_short_circuits(monkeypatch):
    """P(0 glitched chunks) = 1.6e-12, so a target of 0 must NOT be waited for."""
    import simreturn.simulator.simulate_segmented as ss
    monkeypatch.setattr(ss, "sample_segmented_glitch_inputs",
                        _fake_sampler(0.551), raising=True)
    mask, params = draw_glitch_inputs_with_target_count(
        _Ctx(), np.random.default_rng(0), n_seg=35, target_glitched_chunks=0,
    )
    assert mask.shape == (1, 35, 4) and not mask.any()
    assert params.shape == (1, 35, 4, 4)


def test_target_none_is_the_ordinary_draw(monkeypatch):
    import simreturn.simulator.simulate_segmented as ss
    monkeypatch.setattr(ss, "sample_segmented_glitch_inputs",
                        _fake_sampler(0.551), raising=True)
    mask, _ = draw_glitch_inputs_with_target_count(
        _Ctx(), np.random.default_rng(1), n_seg=35, target_glitched_chunks=None,
    )
    n = int(mask[0].any(-1).sum())
    assert 5 < n < 35, f"unconditioned draw gave {n} glitched chunks"


@pytest.mark.parametrize("target", [10, 19, 26])
def test_forced_count_is_exact(monkeypatch, target):
    import simreturn.simulator.simulate_segmented as ss
    monkeypatch.setattr(ss, "sample_segmented_glitch_inputs",
                        _fake_sampler(0.551), raising=True)
    mask, _ = draw_glitch_inputs_with_target_count(
        _Ctx(), np.random.default_rng(2), n_seg=35, target_glitched_chunks=target,
    )
    assert int(mask[0].any(-1).sum()) == target


def test_unreachable_target_raises_rather_than_silently_missing(monkeypatch):
    """An unreachable target must be an error. Returning the closest draw would
    make a ladder rung silently the wrong height."""
    import simreturn.simulator.simulate_segmented as ss
    monkeypatch.setattr(ss, "sample_segmented_glitch_inputs",
                        _fake_sampler(0.551), raising=True)
    with pytest.raises(RuntimeError, match="could not draw an observation"):
        draw_glitch_inputs_with_target_count(
            _Ctx(), np.random.default_rng(3), n_seg=35,
            target_glitched_chunks=35, max_tries=50,
        )


def test_target_above_n_seg_is_rejected(monkeypatch):
    import simreturn.simulator.simulate_segmented as ss
    monkeypatch.setattr(ss, "sample_segmented_glitch_inputs",
                        _fake_sampler(0.551), raising=True)
    with pytest.raises(ValueError, match="exceeds n_seg"):
        draw_glitch_inputs_with_target_count(
            _Ctx(), np.random.default_rng(4), n_seg=35, target_glitched_chunks=40,
        )


def test_n_obs_counts_the_designed_entries():
    from simreturn.simulator.offline_writer import TestShardsConfig

    base = TestShardsConfig(n_hardcoded=1, n_prior_draws=8)
    assert base.n_obs == 9
    with_designed = TestShardsConfig(
        n_hardcoded=1, n_prior_draws=8,
        designed=parse_designed_obs([{"name": f"d{i}"} for i in range(7)]),
    )
    assert with_designed.n_obs == 16
