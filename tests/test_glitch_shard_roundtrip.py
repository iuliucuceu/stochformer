"""DatasetShard round-trip with per-sample glitch metadata + backwards-compat load."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np

from simreturn.core.contracts import DatasetShard


def test_shard_no_glitch_round_trip():
    s = DatasetShard(
        theta=np.zeros((4, 3), dtype=np.float32),
        x=np.zeros((4, 10), dtype=np.float32),
        seed=42, channel="X", p_glitch_applied=0.0,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "shard.npz"
        s.save(path)
        s2 = DatasetShard.load(path)
        assert s2.glitch_mask is None
        assert s2.glitch_params is None
        np.testing.assert_array_equal(s2.theta, s.theta)


def test_shard_with_glitch_round_trip():
    mask = np.array([[True], [False], [True], [False]], dtype=bool)
    params = np.array(
        [
            [[1.0, -22.0, 100.0, 12.0]],
            [[0.0, 0.0, 0.0, 0.0]],
            [[3.0, -25.0, 50.0, 12.0]],
            [[0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    s = DatasetShard(
        theta=np.zeros((4, 3), dtype=np.float32),
        x=np.zeros((4, 10), dtype=np.float32),
        seed=42, channel="XYZ", p_glitch_applied=0.21,
        glitch_mask=mask, glitch_params=params,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "shard.npz"
        s.save(path)
        s2 = DatasetShard.load(path)
        np.testing.assert_array_equal(s2.glitch_mask, mask)
        np.testing.assert_allclose(s2.glitch_params, params)


def test_shard_legacy_npz_loads_without_glitch_fields():
    """An old (pre-glitch-metadata) shard must load with mask/params = None."""
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        theta=np.zeros((2, 3), dtype=np.float32),
        x=np.zeros((2, 10), dtype=np.float32),
        seed=np.int64(7),
        channel=np.array("X", dtype="U8"),
        p_glitch_applied=np.float32(0.0),
        split=np.array("train", dtype="U8"),
        data_layout=np.array("periodogram_1ch", dtype="U32"),
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "old.npz"
        path.write_bytes(buf.getvalue())
        s_old = DatasetShard.load(path)
        assert s_old.glitch_mask is None
        assert s_old.glitch_params is None
        assert s_old.channel == "X"
