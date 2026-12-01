"""The posterior-vs-reference cooldown trigger.

A record test on the EMA-smoothed val loss resolves the true drift only weakly over
its window: with the loss trend fixed and only the val noise redrawn, it fires over
a very wide range of steps, or not at all. This trigger reads the posterior's width
against the eryn reference and fires on a TARGET, which is far tighter and always
fires.

These pin the pieces that decide a training horizon, so they are checked against
numbers rather than against themselves.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.training.reference_metric import (
    ObsWhitener,
    PosteriorStopTracker,
    _geometric_width,
    reference_gate_ok,
    score_snapshot,
)


def _whitener(p=4, obs_idx=0, null_mean=1.0):
    return ObsWhitener(obs_idx=obs_idx, mu=np.zeros(p), Li=np.eye(p),
                       null_mean=null_mean, null_sd=0.0)


# --- the width statistic ---------------------------------------------------

def test_width_is_one_on_the_reference_itself():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(200_000, 4))
    assert _geometric_width(ref, _whitener()) == pytest.approx(1.0, abs=5e-3)


def test_width_scales_with_an_isotropic_inflation():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200_000, 4))
    assert _geometric_width(1.25 * x, _whitener()) == pytest.approx(1.25, rel=5e-3)


def test_width_is_the_geometric_mean_over_directions():
    """A single blown-up direction moves it by its 1/p-th root, not by itself:
    that is the whole reason it is used instead of ||Cov - I||_F, which a
    near-degenerate block dominates."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200_000, 4))
    x[:, 0] *= 16.0
    assert _geometric_width(x, _whitener()) == pytest.approx(2.0, rel=1e-2)


def test_width_is_invariant_to_the_parameter_units():
    """The whitener carries the reference's scale, so rescaling a parameter in the
    schema cannot move the metric."""
    rng = np.random.default_rng(3)
    ref = rng.normal(size=(100_000, 3)) * np.array([1e-3, 1.0, 1e5])
    mu, Li = ref.mean(0), np.linalg.inv(np.linalg.cholesky(np.cov(ref.T)))
    wh = ObsWhitener(0, mu, Li, 1.0, 0.0)
    net = mu + 1.3 * (ref[:50_000] - mu)
    assert _geometric_width(net, wh) == pytest.approx(1.3, rel=2e-2)


def test_score_snapshot_takes_the_median_and_normalises_by_the_null():
    rng = np.random.default_rng(4)
    whs = [_whitener(obs_idx=i, null_mean=0.98) for i in (0, 1, 2)]
    thetas = {i: rng.normal(size=(20_000, 4)) * s for i, s in zip((0, 1, 2), (1.1, 1.3, 1.5))}
    out = score_snapshot(thetas, whs)
    assert out["post_width_n_obs"] == 3
    assert out["post_width_ratio"] == pytest.approx(1.3 / 0.98, rel=2e-2)
    assert set(out) >= {"post_width_obs0", "post_width_obs1", "post_width_obs2"}


def test_score_snapshot_skips_observations_with_no_draw():
    whs = [_whitener(obs_idx=i) for i in (0, 1)]
    rng = np.random.default_rng(5)
    out = score_snapshot({0: rng.normal(size=(5000, 4))}, whs)
    assert out["post_width_n_obs"] == 1


# --- the eryn gate ---------------------------------------------------------

def test_gate_excludes_run54_obs5_and_obs9_and_keeps_obs0():
    """Real chain numbers (test data): obs5 and obs9 are not posteriors and must
    not be allowed to set a training horizon."""
    assert reference_gate_ok({"ess": 268234.6, "tau_max": 4.77, "n_steps": 10000})[0]
    assert not reference_gate_ok({"ess": 1531.0, "tau_max": 835.9, "n_steps": 10000})[0]
    assert not reference_gate_ok({"ess": 2516.0, "tau_max": 508.8, "n_steps": 10000})[0]


def test_gate_prefers_the_drivers_own_verdict():
    ok, why = reference_gate_ok({"converged": False, "gate_reasons": ["ESS 1531 < 20000"],
                                 "ess": 1e9, "tau_max": 1.0})
    assert not ok and "1531" in why


# --- the stopping rule -----------------------------------------------------

# A real null-normalised width ratio series (test data): median over the 8
# gate-passing observations, every 10k steps from 100000 to 390000.
RUN54_W = [1.5706, 1.5260, 1.5166, 1.4883, 1.4722, 1.4343, 1.4524, 1.4271,
           1.4382, 1.4103, 1.3847, 1.3826, 1.3762, 1.3578, 1.3525, 1.3651,
           1.3417, 1.3812, 1.3285, 1.3270, 1.3393, 1.3171, 1.3017, 1.3360,
           1.3026, 1.3154, 1.3009, 1.3065, 1.3004, 1.2960]
RUN54_STEPS = list(range(100_000, 400_000, 10_000))
assert len(RUN54_W) == len(RUN54_STEPS) == 30


def _feed(tr, ws=RUN54_W, ss=RUN54_STEPS):
    for s, w in zip(ss, ws):
        if tr.update(s, w):
            return s
    return None


def test_target_rule_fires_where_the_run54_curve_crosses_it():
    assert _feed(PosteriorStopTracker(mode="target", target=0.40, patience=2)) == 210_000
    assert _feed(PosteriorStopTracker(mode="target", target=0.35, patience=2)) == 290_000
    assert _feed(PosteriorStopTracker(mode="target", target=0.32, patience=2)) == 320_000
    # A val-loss record test on the same series fires ~100k steps later than the
    # 0.35 target.


def test_target_rule_needs_consecutive_probes():
    """One lucky probe below the target must not end the constant phase; the test
    series crosses 0.35 at 240000 and bounces back to 0.365 at the next probe."""
    one = _feed(PosteriorStopTracker(mode="target", target=0.35, patience=1))
    two = _feed(PosteriorStopTracker(mode="target", target=0.35, patience=2))
    assert one is not None and two is not None and one < two


def test_min_steps_guards_the_early_phase():
    tr = PosteriorStopTracker(mode="target", target=10.0, patience=1, min_steps=250_000)
    assert _feed(tr) == 250_000, "a target met from the first probe still waits for min_steps"


def test_the_rule_fires_only_once():
    tr = PosteriorStopTracker(mode="target", target=0.40, patience=2)
    assert _feed(tr) == 210_000
    assert tr.update(400_000, 1.05) is False, "already fired"
    assert tr.fired_step == 210_000


def test_rate_mode_needs_a_full_window_first():
    tr = PosteriorStopTracker(mode="rate", window=8, min_rate=0.015, patience=2,
                              min_steps=0)
    for s, w in list(zip(RUN54_STEPS, RUN54_W))[:6]:
        assert tr.update(s, w) is False
    assert tr.fired_step is None


def test_rate_mode_fires_on_the_run54_curve():
    got = _feed(PosteriorStopTracker(mode="rate", window=8, min_rate=0.015,
                                     patience=2, min_steps=100_000))
    assert got == 280_000


def test_a_still_improving_curve_never_fires_either_rule():
    ss = list(range(100_000, 400_000, 10_000))
    ws = [1.0 + 3.0 * (s / 1e5) ** -1.5 for s in ss]     # steep, no plateau
    assert _feed(PosteriorStopTracker(mode="target", target=0.05, patience=2), ws, ss) is None
    assert _feed(PosteriorStopTracker(mode="rate", window=8, min_rate=0.015,
                                      patience=2), ws, ss) is None


def test_non_finite_or_missing_probes_are_ignored():
    tr = PosteriorStopTracker(mode="target", target=0.40, patience=2)
    assert tr.update(200_000, None) is False
    assert tr.update(200_000, float("nan")) is False
    assert tr.steps == []


def test_state_round_trips_across_a_resume():
    tr = PosteriorStopTracker(mode="target", target=0.35, patience=2)
    for s, w in list(zip(RUN54_STEPS, RUN54_W))[:15]:
        tr.update(s, w)
    other = PosteriorStopTracker(mode="target", target=0.35, patience=2)
    other.load_state_dict(tr.state_dict())
    assert other.steps == tr.steps and other.wait == tr.wait
    a = _feed(tr, RUN54_W[15:], RUN54_STEPS[15:])
    b = _feed(other, RUN54_W[15:], RUN54_STEPS[15:])
    assert a == b == 290_000


def test_the_target_rule_is_tighter_than_the_rate_rule_under_probe_noise():
    """The reason `target` is the default, re-derived here rather than asserted.

    Same power-law trend, same 3.6% per-probe scatter, 200
    replicates: the target rule's firing step must have a materially smaller
    spread than the rate rule's, and must always fire.
    """
    ss = np.array(RUN54_STEPS, float)
    x = np.log(np.array(RUN54_W) - 1.0)
    co = np.polyfit(np.log(ss), x, 1)
    trend = np.polyval(co, np.log(ss))
    rng = np.random.default_rng(0)

    def spread(tr_factory):
        fired = []
        for _ in range(200):
            ws = 1.0 + np.exp(trend + rng.normal(0, 0.0356, len(trend)))
            f = _feed(tr_factory(), list(ws), RUN54_STEPS)
            fired.append(np.nan if f is None else f)
        arr = np.asarray(fired, float)
        ok = arr[np.isfinite(arr)]
        return np.percentile(ok, 95) - np.percentile(ok, 5), np.mean(~np.isfinite(arr))

    tgt_spread, tgt_never = spread(
        lambda: PosteriorStopTracker(mode="target", target=0.35, patience=2))
    rate_spread, rate_never = spread(
        lambda: PosteriorStopTracker(mode="rate", window=8, min_rate=0.015, patience=2))
    assert tgt_never == 0.0
    assert tgt_spread <= 0.6 * rate_spread, (
        f"target 90% spread {tgt_spread:.0f} vs rate {rate_spread:.0f} steps")
