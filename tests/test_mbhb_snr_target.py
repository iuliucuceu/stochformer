"""SNR-targeted MBHB amplitudes. Config surface + the rescaling algebra.

The physics-heavy end-to-end check (real phentax waveform, real covariance, verify
the realised SNR hits the target and that re-simulating at the DERIVED log10_DL
reproduces delta_z) needs the `backgrounds` env and a built context, so it is not a
unit test.

What is unit-testable without the simulator is the part most likely to rot: the
prior box, the draw, and the exact `1/D_L` bookkeeping.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.core.metadata import MBHBConfig
from simreturn.simulator.mbhb import (
    MBHBInputs,
    draw_target_snrs,
    rescale_delta_z_to_target_snr,
)
from simreturn.simulator.mbhb_waveform import P


# ------------------------------------------------------------------------- config

def _cfg(**kw):
    d = {"family": "phentax_imrphenomthm", "rate_hz": 1e-7, "n_max": 1}
    d.update(kw)
    return MBHBConfig.from_dict(d)


def test_snr_target_off_by_default():
    assert _cfg().snr_target_enabled is False


def test_snr_target_box_and_round_trip():
    m = _cfg(snr_target={"low": 50.0, "high": 800.0})
    assert m.snr_target_enabled
    assert m.snr_target_box() == (50.0, 800.0, "log_uniform")
    assert MBHBConfig.from_dict(m.to_dict()).snr_target_box() == m.snr_target_box()


@pytest.mark.parametrize("bad", [
    {"low": 800.0, "high": 50.0},
    {"low": 0.0, "high": 800.0},
    {"low": -1.0, "high": 800.0},
    {"low": 50.0, "high": 800.0, "kind": "gaussian"},
])
def test_bad_boxes_raise(bad):
    with pytest.raises(ValueError):
        _cfg(snr_target=bad).snr_target_box()


# --------------------------------------------------------------------------- draws

def test_log_uniform_draw_spans_the_box():
    t = draw_target_snrs(np.random.default_rng(0), 200_000, 50.0, 800.0)
    assert t.min() >= 50.0 and t.max() <= 800.0
    # log-uniform => the median is the GEOMETRIC centre, not the arithmetic one.
    assert np.median(t) == pytest.approx(np.sqrt(50.0 * 800.0), rel=0.02)
    # equal weight per octave
    lo = np.mean(t < np.sqrt(50.0 * 200.0))
    assert lo == pytest.approx(0.25, abs=0.01)


def test_uniform_draw_is_uniform():
    t = draw_target_snrs(np.random.default_rng(0), 200_000, 50.0, 800.0, "uniform")
    assert np.median(t) == pytest.approx(425.0, rel=0.02)


def test_draw_is_reproducible_from_the_seed():
    a = draw_target_snrs(np.random.default_rng(7), 64, 50.0, 800.0)
    b = draw_target_snrs(np.random.default_rng(7), 64, 50.0, 800.0)
    assert np.array_equal(a, b)


def test_unknown_kind_raises():
    with pytest.raises(ValueError, match="unknown snr_target kind"):
        draw_target_snrs(np.random.default_rng(0), 4, 1.0, 2.0, "beta")


# ----------------------------------------------------------------- rescale algebra

class _FakeCtx:
    """Stands in for a SimulatorContext: only `total_covariance_fine` is consulted.

    These tests exercise the HOST reference path (`device=False`), which is where the
    rescaling algebra lives in readable form. The device path
    (`mbhb_snr_batch_jax`) needs real models on a real fine grid, so its parity
    against this one is checked outside the unit tests.
    """


def test_rescale_hits_the_target_and_records_the_derived_distance(monkeypatch):
    n_fine, n = 32, 3
    C = np.tile(np.eye(3, dtype=np.complex128), (n_fine, 1, 1)) * 2.0
    monkeypatch.setattr(
        "simreturn.simulator.snr.total_covariance_fine",
        lambda theta, ctx: C,
    )
    rng = np.random.default_rng(0)
    dz = (rng.normal(size=(n, 3, n_fine)) + 1j * rng.normal(size=(n, 3, n_fine)))
    mask = np.zeros((n, 1), dtype=bool)
    mask[[0, 2], 0] = True                       # sample 1 inactive
    params = np.zeros((n, 1, 11), dtype=np.float64)
    params[:, 0, P["log10_DL"]] = 4.0
    inputs = MBHBInputs(mask=mask, params=params)
    target = np.array([120.0, 999.0, 60.0])      # entry 1 must be ignored

    from simreturn.simulator.snr import mbhb_matched_filter_snr_fine

    dz_out, snr_out, snr_unit = rescale_delta_z_to_target_snr(
        dz, inputs, np.zeros((n, 15)), _FakeCtx(), target, device=False,
    )

    # Active samples land exactly on their target.
    for i in (0, 2):
        got = float(mbhb_matched_filter_snr_fine(dz_out[i], C)[0])
        assert got == pytest.approx(target[i], rel=1e-10)
        assert snr_out[i] == pytest.approx(target[i], rel=1e-12)
        # log10_DL bookkeeping: amplitude ~ 1/D_L, so scaling UP moves D_L DOWN.
        scale = target[i] / snr_unit[i]
        assert params[i, 0, P["log10_DL"]] == pytest.approx(4.0 - np.log10(scale))

    # Inactive sample untouched in every respect.
    assert snr_out[1] == 0.0
    assert snr_unit[1] == 0.0
    assert np.array_equal(dz_out[1], dz[1])
    assert params[1, 0, P["log10_DL"]] == 4.0


def test_rescale_is_a_pure_amplitude_change(monkeypatch):
    """Only the scale may change: phase and frequency shape must be preserved."""
    n_fine = 16
    C = np.tile(np.eye(3, dtype=np.complex128), (n_fine, 1, 1))
    monkeypatch.setattr(
        "simreturn.simulator.snr.total_covariance_fine", lambda theta, ctx: C,
    )
    rng = np.random.default_rng(1)
    dz = (rng.normal(size=(1, 3, n_fine)) + 1j * rng.normal(size=(1, 3, n_fine)))
    inputs = MBHBInputs(
        mask=np.ones((1, 1), dtype=bool), params=np.zeros((1, 1, 11)),
    )
    out, _, _ = rescale_delta_z_to_target_snr(
        dz, inputs, np.zeros((1, 15)), _FakeCtx(), np.array([77.0]), device=False,
    )
    ratio = out[0] / dz[0]
    assert np.allclose(ratio, ratio.flat[0])          # one real scalar everywhere
    assert np.isclose(np.imag(ratio.flat[0]), 0.0)


def test_zero_amplitude_on_an_active_sample_raises(monkeypatch):
    """A silent zero here would mean a waveform bug, so it must be loud."""
    n_fine = 8
    C = np.tile(np.eye(3, dtype=np.complex128), (n_fine, 1, 1))
    monkeypatch.setattr(
        "simreturn.simulator.snr.total_covariance_fine", lambda theta, ctx: C,
    )
    inputs = MBHBInputs(
        mask=np.ones((1, 1), dtype=bool), params=np.zeros((1, 1, 11)),
    )
    with pytest.raises(RuntimeError, match="unit SNR"):
        rescale_delta_z_to_target_snr(
            np.zeros((1, 3, n_fine), dtype=np.complex128), inputs,
            np.zeros((1, 15)), _FakeCtx(), np.array([50.0]), device=False,
        )


def test_target_length_mismatch_raises(monkeypatch):
    n_fine = 8
    C = np.tile(np.eye(3, dtype=np.complex128), (n_fine, 1, 1))
    monkeypatch.setattr(
        "simreturn.simulator.snr.total_covariance_fine", lambda theta, ctx: C,
    )
    inputs = MBHBInputs(
        mask=np.ones((2, 1), dtype=bool), params=np.zeros((2, 1, 11)),
    )
    with pytest.raises(ValueError, match="target_snr"):
        rescale_delta_z_to_target_snr(
            np.ones((2, 3, n_fine), dtype=np.complex128), inputs,
            np.zeros((2, 15)), _FakeCtx(), np.array([50.0]), device=False,
        )


# ------------------------------------------------------------------ shard contract

def test_shard_rejects_a_malformed_mbhb_snr():
    """A per-slot or transposed SNR array must not sail through into the shards."""
    from simreturn.core import FreqGrid, SimulationMetadata, default_schema
    from simreturn.core.contracts import DatasetShard

    n, n_cg = 4, 8
    md = SimulationMetadata(
        schema=default_schema(),
        freq=FreqGrid(f_min=3e-5, f_max=2.9e-2, n_cg=n_cg),
        channels="XYZ",
    )
    kw = dict(
        theta=np.zeros((n, md.schema.theta_dim), dtype=np.float32),
        x=np.zeros((n, 9, n_cg), dtype=np.float32),
        seed=0, channel="XYZ", data_layout="matrix9_xyz",
        p_glitch_applied=0.0,
    )
    DatasetShard(**kw, mbhb_snr=np.zeros(n, dtype=np.float32)).validate(md)   # ok
    with pytest.raises(ValueError, match="mbhb_snr must have shape"):
        DatasetShard(**kw, mbhb_snr=np.zeros((n, 1), dtype=np.float32)).validate(md)
    with pytest.raises(ValueError, match="non-negative"):
        DatasetShard(
            **kw, mbhb_snr=np.full(n, -1.0, dtype=np.float32),
        ).validate(md)


def test_shard_mbhb_snr_round_trips(tmp_path):
    from simreturn.core import FreqGrid, SimulationMetadata, default_schema
    from simreturn.core.contracts import DatasetShard

    n, n_cg = 3, 8
    md = SimulationMetadata(
        schema=default_schema(),
        freq=FreqGrid(f_min=3e-5, f_max=2.9e-2, n_cg=n_cg),
        channels="XYZ",
    )
    snr = np.array([0.0, 137.5, 642.25], dtype=np.float32)
    s = DatasetShard(
        theta=np.zeros((n, md.schema.theta_dim), dtype=np.float32),
        x=np.zeros((n, 9, n_cg), dtype=np.float32),
        seed=0, channel="XYZ", data_layout="matrix9_xyz",
        p_glitch_applied=0.0, mbhb_snr=snr,
    )
    s.validate(md)
    p = tmp_path / "s.npz"
    s.save(p)
    back = DatasetShard.load(p)
    assert np.array_equal(back.mbhb_snr, snr)
