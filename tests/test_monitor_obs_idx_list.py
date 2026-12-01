"""`posterior_monitor.obs_idx` accepts a scalar OR a list.

A run can need two monitored observations at once, answering different
questions:

  * a CLEAN observation (obs 0) carries a continuity trace and an exact
    glitch-free Fisher target;
  * a REPRESENTATIVE glitched observation describes the regime the network is
    actually in: the Fisher information gain from block-level nonstationarity can
    be ~1x at a clean observation and much larger at a glitched one, so a
    clean-only trace is blind to the run's headline capability.

The hard back-compat requirement these tests pin: a SCALAR `obs_idx` must keep
producing UNPREFIXED column names (`post_std_log_Agal`, not
`obs0_post_std_log_Agal`), because `CalibTracker` with `calib_metric: sbc`,
`viz.history` and three existing reports all read those names.
"""

from __future__ import annotations

import pytest

from simreturn.cli.train import _parse_obs_idx


# ------------------------------------------------------------------ parsing


@pytest.mark.parametrize(
    "value,expected",
    [
        (0, 0),
        (9, 9),
        ("7", 7),
        ([0, 9], (0, 9)),
        ((0, 9), (0, 9)),
        ([7], 7),               # a single-element list IS the scalar run
        ([0, 9, 0], (0, 9)),    # de-duplicated, order preserved
        ([9, 0], (9, 0)),       # order is the caller's, not sorted
    ],
)
def test_parse_obs_idx(value, expected):
    assert _parse_obs_idx(value) == expected


def test_parse_obs_idx_scalar_stays_scalar_type():
    """Not just equal to 0: an int, so the prefix logic sees a scalar."""
    out = _parse_obs_idx(0)
    assert isinstance(out, int) and not isinstance(out, tuple)


def test_parse_obs_idx_rejects_empty_list():
    with pytest.raises(ValueError, match="empty list"):
        _parse_obs_idx([])


# ------------------------------------------------- the prefix rule in the loop


def _resolve_prefixes(value):
    """Mirror of the loop's prefix derivation, which is what the columns depend on.

    Kept as a tiny reimplementation rather than importing the loop body because
    the loop's version sits inside `train()` alongside JAX state; if the two ever
    diverge, `test_prefix_rule_matches_the_loop_source` below catches it.
    """
    idxs = (tuple(int(v) for v in value)
            if isinstance(value, (list, tuple)) else (int(value),))
    prefixed = len(idxs) > 1
    return [f"obs{i}_" if prefixed else "" for i in idxs]


def test_scalar_gives_unprefixed_columns():
    assert _resolve_prefixes(0) == [""]
    assert _resolve_prefixes(9) == [""]
    assert _resolve_prefixes([7]) == [""]


def test_two_indices_give_prefixed_columns():
    assert _resolve_prefixes([0, 9]) == ["obs0_", "obs9_"]
    assert _resolve_prefixes([9, 0, 11]) == ["obs9_", "obs0_", "obs11_"]


def test_prefix_rule_matches_the_loop_source():
    """Guard against the loop and this test drifting apart.

    Asserts the loop still derives `_mon_prefixed` from `len(_mon_idxs) > 1` and
    still applies the prefix as `f"obs{_oi}_"`. A rename is fine; a change of RULE
    must break this test.
    """
    import inspect

    from simreturn.training import loop as loop_mod

    src = inspect.getsource(loop_mod)
    assert "_mon_prefixed = len(_mon_idxs) > 1" in src, (
        "the loop no longer derives the prefix flag from the index count"
    )
    assert 'f"obs{_oi}_" if _mon_prefixed else ""' in src, (
        "the loop no longer applies the obs{i}_ prefix as this test assumes"
    )
    assert 'row.update({f"{_pfx}{k}": v for k, v in widths.items()})' in src, (
        "the loop no longer prefixes the monitor's columns"
    )


def test_loop_keeps_the_single_observation_aliases():
    """`monitor_obs_x` / `monitor_theta_true` are still defined, because the
    probe block and the 'is the monitor live' checks read them."""
    import inspect

    from simreturn.training import loop as loop_mod

    src = inspect.getsource(loop_mod)
    assert "monitor_obs_x = monitor_specs[0][1] if monitor_specs else None" in src
    assert "monitor_theta_true = monitor_specs[0][2] if monitor_specs else None" in src


def test_config_default_is_still_a_bare_int():
    """The default must stay scalar so an unmodified config is unchanged."""
    from simreturn.training.config import TrainConfig

    fields = TrainConfig.__dataclass_fields__
    assert fields["posterior_check_obs_idx"].default == 0
