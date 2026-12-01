"""BestTracker val-loss plateau (patience) early-stop: the online stop signal.

Online training has no train/val overfitting gap (no sample reuse), so the
ratio criterion never fires; the plateau criterion stops when the smoothed
val-loss stops improving. Pure dataclass logic; CPU sweep.
"""

from __future__ import annotations

import pytest

from simreturn.training.during_training import BestTracker


def test_plateau_fires_after_patience_nonimproving_validations():
    bt = BestTracker(
        val_error_ratio=100.0, stop_early_count=10**9,   # ratio disabled
        val_plateau_patience=3, val_plateau_min_delta=0.0, val_plateau_ema_decay=0.0,
    )
    # Improving val-loss: patience counter stays 0, never stops.
    for i, vl in enumerate([1.0, 0.9, 0.8, 0.7]):
        bt.update(step=i * 1000, train_loss=vl, val_loss=vl)
        assert not bt.should_stop()
    assert bt.plateau_wait == 0 and bt.plateau_best == 0.7
    # Plateaued (no improvement) for `patience` consecutive validations -> stop.
    bt.update(step=5000, train_loss=0.7, val_loss=0.70); assert not bt.should_stop()
    bt.update(step=6000, train_loss=0.7, val_loss=0.71); assert not bt.should_stop()
    bt.update(step=7000, train_loss=0.7, val_loss=0.72)
    assert bt.should_stop()
    assert "plateau" in bt.last_stop_reason


def test_plateau_min_delta_requires_meaningful_improvement():
    # 1% min_delta: a 0.5% improvement does NOT reset the counter.
    bt = BestTracker(val_error_ratio=100.0, stop_early_count=10**9,
                     val_plateau_patience=2, val_plateau_min_delta=0.01,
                     val_plateau_ema_decay=0.0)
    bt.update(step=0, train_loss=1.0, val_loss=1.0)        # best=1.0, wait=0
    bt.update(step=1, train_loss=1.0, val_loss=0.995)      # 0.5% < 1% -> wait=1
    assert not bt.should_stop()
    bt.update(step=2, train_loss=1.0, val_loss=0.992)      # still < 1% below best -> wait=2 -> stop
    assert bt.should_stop()


def test_plateau_disabled_by_default_no_false_stop():
    bt = BestTracker()  # patience=0 -> plateau off; ratio default 1.1
    for i in range(200):
        bt.update(step=i, train_loss=1.0, val_loss=1.0)   # ratio 1.0 < 1.1
    assert not bt.should_stop()


def test_ratio_stop_still_works_offline():
    bt = BestTracker(val_error_ratio=1.2, stop_early_count=2)
    for i in range(5):
        bt.update(step=i, train_loss=1.0, val_loss=2.0)   # ratio 2.0 > 1.2
    assert bt.should_stop()
    assert "ratio" in bt.last_stop_reason


# --- selection rules ---------------------------------------------------------

def test_val_expected_blocks_train_loss_best_on_log_only_steps():
    """With log_every < validation_every, log-only steps carry val_loss=None and
    must not fall through to the train-loss branch, which would silently
    overwrite checkpoint_best with a train-selected model."""
    bt = BestTracker(val_error_ratio=100.0, stop_early_count=10**9, val_expected=True)
    assert bt.update(step=1000, train_loss=5.0, val_loss=4.0)     # real val best
    # Log-only step with a much lower TRAIN loss: must NOT be a new best.
    assert not bt.update(step=1500, train_loss=1.0, val_loss=None)
    assert bt.best_step == 1000
    # Next validation still selects on val.
    assert bt.update(step=2000, train_loss=1.0, val_loss=3.9)
    assert bt.best_step == 2000


def test_val_less_runs_still_use_train_loss_proxy():
    bt = BestTracker(val_error_ratio=100.0, stop_early_count=10**9)  # val_expected=False
    assert bt.update(step=100, train_loss=2.0, val_loss=None)
    assert bt.update(step=200, train_loss=1.5, val_loss=None)
    assert bt.best_step == 200


def test_select_on_ema_ignores_lucky_raw_dips():
    """A single 2.6-SEM dip in the raw val-loss must not set checkpoint_best
    when selection runs on the smoothed value."""
    bt = BestTracker(
        val_error_ratio=100.0, stop_early_count=10**9,
        select_on_ema=True, val_plateau_ema_decay=0.9,
    )
    vals = [12.0, 11.9, 11.8, 10.5, 11.7, 11.6]  # 10.5 = lucky draw at step 3000
    for i, vl in enumerate(vals):
        bt.update(step=i * 1000, train_loss=vl, val_loss=vl)
    # The EMA decreases monotonically here, so the best step is the LAST
    # validation, not the raw-minimum step 3000.
    assert bt.best_step == 5000
    assert bt.min_val_loss == pytest.approx(bt.val_ema)


def test_calib_tracker_tie_goes_to_latest_step():
    """The mini-TARP metric is quantised to 1/n_trials, so exact ties are
    common; first-wins would park the calib checkpoint early in the run."""
    from simreturn.training.during_training import CalibTracker

    ct = CalibTracker(metric="tarp", min_step=0)
    assert ct.update(60000, {"tarp_excess_50": 0.0, "tarp_excess_90": 0.025})
    assert not ct.update(80000, {"tarp_excess_50": 0.0625, "tarp_excess_90": 0.0625})
    assert ct.update(240000, {"tarp_excess_50": 0.0, "tarp_excess_90": 0.025})  # tie
    assert ct.best_step == 240000
