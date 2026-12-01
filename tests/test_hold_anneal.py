"""The hold-anneal schedule and the val divergence guard, the one remaining
stopping rule.

warmup -> HOLD at peak -> ANNEAL to the floor -> TAIL at the floor -> hard cap,
with the anneal's geometry chosen ad hoc per task rather than triggered.

That is a measured decision, not a stylistic one:

  * a full anneal is worth far more than the constant phase: it cuts the excess
    posterior width about threefold in a stretch the constant phase would need
    millions of steps to match;
  * but WHERE it starts barely matters;
  * and a dynamic trigger leaves a wide window of pure schedule luck, set by the
    val noise.

So these tests pin the things that actually cost something if they break: that
the anneal completes inside the cap, that the degenerate case is the plain cosine,
and (with the val patience tier, the tail rate test and the TARP gate retired)
that the one remaining val criterion is a divergence guard which leaves a healthy
run alone.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.training.config import TrainConfig
from simreturn.training.during_training import ValDivergenceStop
from simreturn.training.loop import HoldAnnealController, _make_lr_schedule


def _cfg(**kw):
    base = dict(lr_schedule_kind="hold_anneal", learning_rate=3e-4,
                min_learning_rate=0.0, warmup_steps=2048, hold_steps=100_000,
                anneal_steps=200_000, num_steps=1_000_000)
    base.update(kw)
    return TrainConfig(**base)


# --- geometry --------------------------------------------------------------

def test_the_four_phases_are_where_the_config_says():
    h = HoldAnnealController(_cfg())
    assert (h.phase(0), h.phase(2047)) == ("warmup", "warmup")
    assert (h.phase(2048), h.phase(99_999)) == ("hold", "hold")
    assert (h.phase(100_000), h.phase(299_999)) == ("anneal", "anneal")
    assert (h.phase(300_000), h.phase(999_999)) == ("tail", "tail")
    assert h.anneal_end == 300_000


def test_warmup_lives_inside_the_hold_and_reaches_the_peak():
    h = HoldAnnealController(_cfg())
    assert h.lr(0) == pytest.approx(0.0)
    assert h.lr(1024) == pytest.approx(1.5e-4, rel=1e-6)
    assert h.lr(2048) == pytest.approx(3e-4, rel=1e-12)
    assert h.lr(99_999) == pytest.approx(3e-4, rel=1e-12)


def test_the_anneal_reaches_the_floor_exactly_and_the_tail_stays_there():
    h = HoldAnnealController(_cfg(min_learning_rate=1e-6))
    assert h.lr(300_000) == pytest.approx(1e-6, rel=1e-9)
    assert h.lr(700_000) == pytest.approx(1e-6, rel=1e-9)
    xs = np.arange(100_000, 300_001, 331)
    ys = np.array([h.lr(int(x)) for x in xs])
    assert np.all(np.diff(ys) <= 1e-15), "the anneal must be monotone"


def test_the_anneal_shapes_differ_where_they_should():
    mids = {}
    for shape in ("one_minus_sqrt", "cosine", "linear"):
        h = HoldAnnealController(_cfg(anneal_shape=shape))
        mids[shape] = h.lr(200_000) / 3e-4
        assert h.lr(300_000) == pytest.approx(0.0, abs=1e-15)
    assert mids["one_minus_sqrt"] == pytest.approx(1 - 0.5 ** 0.5, abs=1e-9)
    assert mids["cosine"] == pytest.approx(0.5, abs=1e-9)
    assert mids["linear"] == pytest.approx(0.5, abs=1e-9)
    # (1-sqrt) must sit BELOW both at the midpoint: that is its whole point.
    assert mids["one_minus_sqrt"] < mids["cosine"]


def test_the_degenerate_case_is_the_old_cosine():
    """`hold = warmup`, `anneal = num_steps - warmup`, cosine shape. If this
    drifts, the claim that the design cannot be worse than a cosine is void."""
    n, w = 200_000, 2048
    h = HoldAnnealController(_cfg(hold_steps=w, anneal_steps=n - w, num_steps=n,
                                  anneal_shape="cosine", min_learning_rate=1e-5,
                                  learning_rate=1.5e-4))
    legacy = _make_lr_schedule(TrainConfig(learning_rate=1.5e-4,
                                           min_learning_rate=1e-5,
                                           warmup_steps=w, num_steps=n))
    for step in (w, 50_000, 100_000, 150_000, 199_999):
        assert h.lr(step) == pytest.approx(float(legacy(step)), rel=2e-3), step


def test_the_static_schedule_matches_the_host_driven_controller():
    """The loop drives the LR from the controller via `inject_hyperparams`; the
    pure-function form exists for anything asking outside the loop. They must
    not be allowed to disagree."""
    c = _cfg(min_learning_rate=1e-6)
    h, s = HoldAnnealController(c), _make_lr_schedule(c)
    for step in (0, 1000, 2048, 50_000, 100_000, 175_000, 299_999, 300_000, 800_000):
        assert float(s(step)) == pytest.approx(h.lr(step), rel=1e-5, abs=1e-12), step


# --- the configuration errors that cost a run ------------------------------

def test_an_anneal_that_cannot_finish_is_refused():
    """A truncated anneal, made unrepresentable."""
    with pytest.raises(ValueError, match="could not complete"):
        HoldAnnealController(_cfg(hold_steps=900_000, anneal_steps=200_000,
                                  num_steps=1_000_000))


def test_a_hold_shorter_than_the_warmup_is_refused():
    with pytest.raises(ValueError, match="warmup"):
        HoldAnnealController(_cfg(hold_steps=1000, warmup_steps=2048))


def test_a_missing_anneal_is_refused():
    with pytest.raises(ValueError, match="anneal_steps"):
        HoldAnnealController(_cfg(anneal_steps=0))


def test_an_unknown_shape_is_refused():
    with pytest.raises(ValueError, match="anneal_shape"):
        HoldAnnealController(_cfg(anneal_shape="exponential"))


def test_the_schedule_is_a_pure_function_of_the_step():
    """No trigger state, so a requeue reproduces it exactly, which is why the
    controller needs no resume handling at all."""
    h = HoldAnnealController(_cfg())
    h.load_state_dict({"anything": 1})
    assert h.lr(150_000) == pytest.approx(HoldAnnealController(_cfg()).lr(150_000))


# --- the val divergence guard ----------------------------------------------
#
# What these pin is mostly what the guard must NOT do. It replaced a rule set
# that ended runs 55-58 at their exact anneal ends, so the failure mode to guard
# against is "fires on a healthy run", not "fails to fire".


def _feed(tr, vals, step0=0, dstep=1000):
    """Feed a val series and return the last step."""
    for i, v in enumerate(vals):
        tr.update(step0 + i * dstep, float(v))
    return step0 + (len(vals) - 1) * dstep


def _noisy(rng, level, rel_sd, n, drift_per_val=0.0, sd=None):
    """A val series: constant `level`, optional drift, Gaussian noise.

    `sd` pins the noise in ABSOLUTE units, for the cases that shift the level and
    need the noise to stay put; otherwise it is `rel_sd * level`.
    """
    s = float(rel_sd * level) if sd is None else float(sd)
    return [level + i * drift_per_val + rng.normal(0, s) for i in range(n)]


def test_a_flat_but_noisy_val_curve_does_not_stop_the_run():
    """THE regression test. A converged-looking, drifting-nowhere val curve is
    exactly what a rate test stops on, while the excess posterior width can still
    be halving."""
    rng = np.random.default_rng(0)
    tr = ValDivergenceStop()
    last = _feed(tr, _noisy(rng, 11.8, 0.010, 400))
    assert tr.should_stop(last) is False


def test_a_still_improving_val_curve_does_not_stop_the_run():
    rng = np.random.default_rng(1)
    tr = ValDivergenceStop()
    last = _feed(tr, _noisy(rng, 12.0, 0.010, 400, drift_per_val=-0.002))
    assert tr.should_stop(last) is False


def test_a_genuine_collapse_stops_the_run():
    """The FM/dual overfit collapse this guard exists for: val walks away from
    its own best and stays away."""
    rng = np.random.default_rng(2)
    tr = ValDivergenceStop(patience=20, window=40, k_sigma=2.0)
    _feed(tr, _noisy(rng, 0.24, 0.013, 200))
    assert tr.should_stop(199_000) is False
    last = _feed(tr, _noisy(rng, 0.60, 0.013, 60), step0=200_000)
    assert tr.should_stop(last) is True
    assert "DIVERGENCE" in tr.reason


def test_the_bar_means_the_same_thing_on_a_ddsm_and_an_fm_loss():
    """Scale-freeness, the property the retired absolute `tail_min_rate` lacked:
    the SAME relative degradation must produce the SAME verdict on 11.8 nats and
    on 0.236 nats. Two objectives' relative val scatter is about the same; only
    the LEVEL differs."""
    verdicts = []
    for level in (11.8, 0.236):
        rng = np.random.default_rng(3)
        tr = ValDivergenceStop(patience=10, window=40, k_sigma=2.0)
        _feed(tr, _noisy(rng, level, 0.010, 120))
        last = _feed(tr, _noisy(rng, level * 1.10, 0.010, 40), step0=120_000)
        verdicts.append(tr.should_stop(last))
    assert verdicts == [True, True]


def test_a_bad_stretch_that_recovers_resets_the_counter():
    """sbi's vfpe rule, and the reason it is a counter and not a latch: a run
    that wanders above its best and comes back has not diverged.

    Recovery is EMA-limited, not instant: at `ema_decay = 0.9` a 10% excursion is
    still 6% of the way out after 5 validations. The excursion here is 10
    validations against a patience of 20, so the guard never gets close to
    firing, which is the point."""
    rng = np.random.default_rng(4)
    tr = ValDivergenceStop(patience=20, window=40, k_sigma=2.0)
    _feed(tr, _noisy(rng, 1.0, 0.005, 120, sd=0.005))
    _feed(tr, _noisy(rng, 1.10, 0.005, 10, sd=0.005), step0=120_000)
    assert 0 < tr.bad_count < 20
    assert tr.should_stop(130_000) is False
    _feed(tr, _noisy(rng, 1.0, 0.005, 40, sd=0.005), step0=131_000)
    assert tr.bad_count == 0


def test_the_guard_abstains_until_it_has_a_scale():
    """An sd from three points is a number, not a scale. Below `_MIN_FOR_SIGMA`
    raw draws the guard must not count a bad validation at all."""
    tr = ValDivergenceStop(patience=1, window=40, k_sigma=2.0)
    _feed(tr, [1.0, 5.0, 5.0, 5.0])
    assert tr.excess_threshold() is None
    assert tr.bad_count == 0
    assert tr.should_stop(3000) is False


def test_min_steps_blocks_an_early_verdict():
    rng = np.random.default_rng(5)
    tr = ValDivergenceStop(patience=5, window=40, k_sigma=2.0, min_steps=200_000)
    _feed(tr, _noisy(rng, 1.0, 0.005, 40))
    last = _feed(tr, _noisy(rng, 2.0, 0.005, 20), step0=40_000)
    assert tr.bad_count >= 5 and tr.should_stop(last) is False
    assert tr.should_stop(200_000) is True


def test_a_relative_floor_can_be_put_under_the_sigma_bar():
    """A val series quiet enough that 2 sd is a physically meaningless excess."""
    rng = np.random.default_rng(6)
    quiet = ValDivergenceStop(patience=5, window=40, k_sigma=2.0)
    floored = ValDivergenceStop(patience=5, window=40, k_sigma=2.0,
                               min_rel_delta=0.05)
    for tr in (quiet, floored):
        r = np.random.default_rng(6)
        _feed(tr, _noisy(r, 1.0, 0.0002, 40))
        _feed(tr, _noisy(r, 1.002, 0.0002, 20), step0=40_000)
    assert quiet.should_stop(60_000) is True
    assert floored.should_stop(60_000) is False


def test_the_sigma_is_measured_on_the_raw_series_not_the_ema():
    """The EMA is the same noise correlated down by its own decay, so a scale
    read off it understates what the excess has to clear and would fire the
    guard early. On a white series the successive-difference estimator must
    recover the true sd of the RAW draws, not the smaller EMA one."""
    rng = np.random.default_rng(7)
    tr = ValDivergenceStop(window=400, ema_decay=0.9)
    _feed(tr, _noisy(rng, 10.0, 0.02, 400))
    raw_sd = float(np.std(np.asarray(tr.hist_raw[-400:]), ddof=1))
    ema_sd = float(np.std(np.asarray(tr.hist_vals[-400:]), ddof=1))
    assert tr.sigma() == pytest.approx(raw_sd, rel=0.15)
    assert ema_sd < 0.6 * raw_sd


def test_the_scale_is_not_inflated_by_the_jump_it_has_to_detect():
    """A plain trailing sd straddling two levels grows to ~half the jump, so the
    bar `k_sigma * sd` outruns the excess and the detector switches itself off
    exactly when it should fire. The successive-difference scale must be
    essentially unchanged by one step change."""
    rng = np.random.default_rng(10)
    tr = ValDivergenceStop(window=200)
    _feed(tr, _noisy(rng, 1.0, 0.0, 200, sd=0.01))
    before = tr.sigma()
    assert before == pytest.approx(0.01, rel=0.2)
    _feed(tr, _noisy(rng, 2.0, 0.0, 100, sd=0.01), step0=200_000)
    assert tr.sigma() == pytest.approx(before, rel=0.2)
    # what a plain trailing sd would have said, for contrast: ~half the jump,
    # i.e. a bar `k_sigma * sd` that the excess can never clear.
    naive = float(np.std(np.asarray(tr.hist_raw[-200:]), ddof=1))
    assert naive > 20 * tr.sigma()


def test_the_state_round_trips_across_a_resume():
    rng = np.random.default_rng(8)
    tr = ValDivergenceStop(patience=5, window=40, k_sigma=2.0)
    _feed(tr, _noisy(rng, 1.0, 0.01, 60))
    other = ValDivergenceStop(patience=5, window=40, k_sigma=2.0)
    other.load_state_dict(tr.state_dict())
    assert other.best == tr.best and other.best_step == tr.best_step
    assert other.bad_count == tr.bad_count
    assert other.hist_raw == tr.hist_raw and other.hist_steps == tr.hist_steps
    assert other.sigma() == pytest.approx(tr.sigma())


def test_a_latched_tarp_stop_in_an_old_sidecar_is_ignored():
    """An older sidecar can carry `tarp_stop: True` (a latched "calibrated"
    verdict). Resuming one must NOT resurrect a criterion that was deleted,
    and the guard must be free to keep the run going."""
    rng = np.random.default_rng(9)
    legacy = ValDivergenceStop()
    _feed(legacy, _noisy(rng, 11.8, 0.010, 260))
    state = legacy.state_dict()
    state.update(tarp_stop=True, tarp_stat="var",
                 tarp_reason="c_hat 0.971 +- 0.040: calibrated")

    resumed = ValDivergenceStop()
    resumed.load_state_dict(state)
    assert not hasattr(resumed, "tarp_stop")
    assert resumed.should_stop(260_000) is False


def test_the_raw_series_is_left_padded_so_it_stays_index_aligned():
    """Trackers written before the raw series existed have `hist_steps` but no
    `hist_raw`; without the pad the two are permanently offset and every later
    sd reads the wrong window."""
    tr = ValDivergenceStop()
    tr.load_state_dict({"hist_steps": [1000, 2000, 3000], "hist_vals": [3.0] * 3})
    assert len(tr.hist_raw) == 3 and all(np.isnan(x) for x in tr.hist_raw)
    tr.update(4000, 3.0)
    assert len(tr.hist_raw) == len(tr.hist_steps) == 4


def test_non_finite_val_is_ignored():
    tr = ValDivergenceStop()
    _feed(tr, [1.0, 2.0])
    tr.update(3000, float("nan"))
    tr.update(4000, None)
    assert tr.hist_steps == [0, 1000]


def test_the_logged_rate_decides_nothing_but_is_still_reported():
    """`val_rate_per_10k` is the trace any future stopping rule would have to be
    calibrated on, so it survives the retirement of the rule that used it."""
    tr = ValDivergenceStop(window=40)
    _feed(tr, [12.0 - 0.001 * i for i in range(60)])
    rate = tr.rate_per_10k()
    assert rate is not None and rate < 0
    assert tr.should_stop(59_000) is False
