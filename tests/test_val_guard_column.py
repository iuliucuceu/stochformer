"""`stopping.val_guard_column`.

The divergence guard reads `val_loss`, the validated weights, which are the EMA
once `use_ema_for_sampling` is on. Late in a long run that column can sit above
the live one, and the drift alone can then stop a run while `val_loss_raw` still
falls. "live" feeds the guard `val_loss_raw` instead. It keeps the guard's
purpose: the collapse curves the guard is calibrated to catch are live-column
series.
"""
from __future__ import annotations

import pytest

from simreturn.cli.train import _build_train_config, _parse_val_guard_column
from simreturn.training.loop import _val_guard_input


def test_ema_column_is_the_validated_loss():
    assert _val_guard_input(14.0, {"val_loss_raw": 13.0}, "ema") == 14.0


def test_live_column_reads_the_raw_loss_when_it_exists():
    assert _val_guard_input(14.0, {"val_loss_raw": 13.0}, "live") == 13.0


def test_live_column_falls_back_when_validation_already_used_live_weights():
    # EMA off or before its warmup: no `val_loss_raw`, and `val_loss` IS live.
    assert _val_guard_input(14.0, {}, "live") == 14.0


def test_no_validation_this_step_passes_none_through():
    assert _val_guard_input(None, {"val_loss_raw": 13.0}, "live") is None
    assert _val_guard_input(None, {}, "ema") is None


def test_parse_default_and_live_and_refuses_a_typo():
    assert _parse_val_guard_column("ema") == "ema"
    assert _parse_val_guard_column("LIVE") == "live"
    with pytest.raises(ValueError, match="val_guard_column"):
        _parse_val_guard_column("raw")


def test_config_default_is_the_old_behaviour():
    base = {"data_root": "runs/x", "training": {"stopping": {}}}
    assert _build_train_config(base).val_guard_column == "ema"
    base["training"]["stopping"]["val_guard_column"] = "live"
    assert _build_train_config(base).val_guard_column == "live"
