"""The two stratified panels must actually be CALLED, not merely configurable.

A panel that is configured but never invoked lets a diagnostics run complete,
write its report and say nothing, which reads as "no effect" rather than "not
measured". These tests pin the call sites.

They are source-level assertions rather than an end-to-end run because the real
path needs a checkpoint and a test shard.
"""

from __future__ import annotations

import inspect

import pytest

from simreturn.cli import diagnostics as D


def _run_src() -> str:
    return inspect.getsource(D)


# ------------------------------------------------------------------ the configs


def test_panel_configs_parse_from_the_run50_block():
    import yaml

    from pathlib import Path

    p = (Path(__file__).resolve().parents[1]
         / "tests/fixtures/configs/train/run50_segmented_glitch.yaml")
    block = yaml.safe_load(p.read_text())["training"]["diagnostics"]
    cfg = D.parse_diagnostics_config(block)
    assert cfg.segment_count_panel.enabled
    assert cfg.glitch_multiplicity_panel.enabled
    assert list(cfg.segment_count_panel.n_present) == [35, 34, 33, 32]
    assert list(cfg.segment_count_panel.n_present_extrapolation) == [30, 25]
    assert len(cfg.glitch_multiplicity_panel.bins) == 5


def test_panels_default_to_off():
    """A non-segmented run must not pay for either panel by accident."""
    cfg = D.parse_diagnostics_config({"enabled": True})
    assert cfg.segment_count_panel.enabled is False
    assert cfg.glitch_multiplicity_panel.enabled is False


def test_in_distribution_and_extrapolation_stay_separate():
    """Merging them would conflate a calibration claim with an extrapolation
    probe. `gaps.max_run = 3` means training covers 32-35 present chunks and
    nothing below, so 30 and 25 are a different kind of measurement."""
    cfg = D.parse_diagnostics_config(
        {"segment_count_panel": {"enabled": True, "n_present": [35, 32],
                                 "n_present_extrapolation": [20]}})
    assert list(cfg.segment_count_panel.n_present) == [35, 32]
    assert list(cfg.segment_count_panel.n_present_extrapolation) == [20]
    assert 20 not in list(cfg.segment_count_panel.n_present)


# --------------------------------------------------------------- the call sites


def test_glitch_multiplicity_panel_is_invoked():
    src = _run_src()
    assert "cfg.glitch_multiplicity_panel.enabled" in src, "the panel is never checked"
    assert "glitch_multiplicity_panel(" in src, "the panel is never called"
    assert "glitched_chunk_counts(" in src, "the glitch counts are never read"


def test_segment_count_panel_is_invoked():
    src = _run_src()
    assert "cfg.segment_count_panel.enabled" in src
    assert "segment_count_panel(" in src
    assert "n_present_extrapolation=" in src, (
        "the extrapolation rows are not passed through, so they would be scored "
        "as if they were in-distribution"
    )


def test_multiplicity_panel_reuses_the_sbc_draws():
    """It must be free. If it re-samples, the panel silently doubles the most
    expensive stage of the suite."""
    src = _run_src()
    i = src.index("cfg.glitch_multiplicity_panel.enabled")
    body = src[i:i + 2500]
    assert "sbc_draws" in body, "the panel does not reuse the SBC draws"
    assert "sample_posterior" not in body, "the panel re-samples; it must not"


def test_missing_draws_is_reported_not_silently_skipped():
    src = _run_src()
    i = src.index("cfg.glitch_multiplicity_panel.enabled")
    body = src[i:i + 2500]
    assert "sbc_draws is None" in body
    assert 'skipped.append("glitch_multiplicity_panel")' in body, (
        "a skipped panel must reach the manifest, or an absent panel reads as a "
        "null result"
    )


@pytest.mark.parametrize("panel", ["glitch_multiplicity_panel", "segment_count_panel"])
def test_a_failing_panel_does_not_kill_the_suite(panel):
    """Both sit AFTER the SBC/TARP sweeps, the most expensive stage. A raise there
    would throw away the summary tables, the C2ST rows and the report along with
    the panel."""
    src = _run_src()
    i = src.index(f"cfg.{panel}.enabled")
    body = src[i:i + 3500]
    assert "except Exception" in body, f"{panel} is not wrapped"
    assert f'skipped.append("{panel}")' in body


def test_segment_count_panel_only_runs_on_segmented_schemas():
    src = _run_src()
    i = src.index("cfg.segment_count_panel.enabled")
    assert "is_segmented" in src[i:i + 200], (
        "the panel masks CHUNKS out of x; on a non-segmented layout that is "
        "meaningless and would fail obscurely"
    )
