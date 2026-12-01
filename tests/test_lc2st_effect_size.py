"""The L-C2ST v2 effect size: the PRIMARY output, so it gets its own pins.

Why this is the primary output and not the rejection rate: at production n_cal
the test detects a few hundredths of a nat at 80% power, so EVERY trained network
rejects. A binary verdict cannot tell a good network from a broken one; the
statistic can. Effect size, never the p-value.

What is pinned, all pure numpy:
  * the width <-> KL inversion is exact on both sides of c = 1;
  * a statistic INSIDE the null is reported as an upper bound, never as an effect;
  * a statistic BEYOND the ladder is reported as a lower bound, and flagged
    saturated near the statistic's hard 0.25 ceiling;
  * the narrow and wide branches bracket the answer, because at equal KL an
    over-confident posterior gives a LARGER statistic than an under-confident one;
  * missing inputs produce "not available", never an invented number.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.inference.lc2st_controls import Corruption, effect_size, kl_to_width_pct


M = 17


H0_STAT = 0.001


def _stat(kl: float, narrow: bool, *, h0: float = H0_STAT, k: float = 0.3,
          boost: float = 1.3) -> float:
    """A SATURATING statistic, like the real one.

    The L-C2ST statistic is mean((d - 0.5)^2) with d a probability, so it is
    bounded by 0.25. A fixture linear in KL would run past 0.30 on the large
    rungs, which no real ladder can do, and make a 0.245 statistic look INSIDE
    the ladder. This form is ~linear at small KL and approaches 0.25. The narrow
    branch is `boost` x stronger per nat: at equal KL an over-confident posterior
    gives a larger statistic than an under-confident one.
    """
    kk = k * (boost if narrow else 1.0)
    return h0 + (0.25 - h0) * (1.0 - np.exp(-kk * kl))


def _rows(real_stat: float, *, h0: float = H0_STAT, sd_h0: float = 0.0001):
    rows = {"H0": {"kind": "none", "value": 1.0, "kl_nats": 0.0, "stat_median": h0,
                   "stat_per_seed": list(h0 + sd_h0 * np.linspace(-1.5, 1.5, 12))}}
    for c in (0.6, 0.8, 0.9, 0.95, 0.98, 1.02, 1.05, 1.1, 1.25, 1.5):
        kl = Corruption("w", "width", c).kl_nats(M)
        rows[f"width_{c}"] = {"kind": "width", "value": c, "kl_nats": kl,
                              "stat_median": _stat(kl, narrow=c < 1)}
    rows["real"] = {"kind": "real", "value": 1.0, "kl_nats": None,
                    "stat_median": real_stat,
                    "stat_per_seed": list(real_stat + 1e-4 * np.linspace(-1, 1, 12))}
    return rows


@pytest.mark.parametrize("c", [0.5, 0.8, 0.9, 0.95, 0.99, 1.01, 1.05, 1.1, 1.25, 2.0])
def test_width_kl_inversion_is_exact(c):
    kl = Corruption("w", "width", c).kl_nats(M)
    side = "narrow" if c < 1 else "wide"
    assert kl_to_width_pct(kl, M, side=side) == pytest.approx(100 * abs(1 - c), abs=1e-9)


def test_zero_kl_is_zero_width_error():
    assert kl_to_width_pct(0.0, M) == 0.0


def test_an_interior_statistic_is_placed_on_both_branches():
    # Between the 1.05 (KL 0.042) and 1.1 (KL 0.165) rungs, where the fixture is
    # near-linear, so log-log interpolation should recover it to a few percent.
    true_kl = 0.08
    rows = _rows(real_stat=_stat(true_kl, narrow=False))    # on the WIDE branch
    es = effect_size(rows, M)
    assert es["available"] and es["resolved"]
    assert not es["lower_bound"] and not es["upper_bound"]
    assert es["kl_wide"] == pytest.approx(true_kl, rel=0.05)
    # the narrow branch is stronger per nat, so the same statistic means FEWER nats
    assert es["kl_narrow"] < es["kl_wide"]
    assert es["kl_lo"] == es["kl_narrow"] and es["kl_hi"] == es["kl_wide"]
    assert es["excess_sigma"] > 2.0


def test_a_statistic_inside_the_null_is_only_an_upper_bound():
    rows = _rows(real_stat=0.001 + 0.00005)                 # 0.5 sigma of the null
    es = effect_size(rows, M)
    assert not es["resolved"]
    assert es["upper_bound"], "an unresolved effect must never be quoted as a number"


def test_a_statistic_beyond_the_ladder_is_a_lower_bound_and_saturated():
    rows = _rows(real_stat=0.245)
    largest = max(r["stat_median"] for r in rows.values() if r["kind"] == "width")
    assert largest < 0.245, "fixture sanity: the real stat must exceed every rung"
    es = effect_size(rows, M)
    assert es["lower_bound"]
    assert es["saturated"], "0.245 is within 10% of the 0.25 ceiling"
    kl_largest = max(r["kl_nats"] for r in rows.values() if r["kind"] == "width")
    assert es["kl_hi"] <= kl_largest + 1e-12


def test_missing_rows_do_not_invent_a_number():
    es = effect_size({"H0": {"stat_median": 0.001}}, M)
    assert es["available"] is False
    assert "reason" in es


def test_a_non_monotone_ladder_is_handled():
    """Seed noise can make one rung's statistic dip below a smaller rung's.
    The interpolation must be monotone (cumulative max), not crash or invert."""
    rows = _rows(real_stat=0.01)
    rows["width_0.9"]["stat_median"] = rows["width_0.95"]["stat_median"] * 0.9
    es = effect_size(rows, M)
    assert es["available"] and np.isfinite(es["kl_lo"]) and np.isfinite(es["kl_hi"])
