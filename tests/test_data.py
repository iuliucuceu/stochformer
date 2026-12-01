"""Data-module tests: shards, z-score, preprocessing. Both envs."""

from __future__ import annotations

import pickle
import tempfile
from pathlib import Path

import numpy as np

from simreturn.core import DatasetShard, default_schema, write_metadata_sidecar, SimulationMetadata, FreqGrid
from simreturn.data import OfflineShardReader, PreprocessConfig, ZScore, apply_preprocessing


def test_z_score_pickles_cleanly():
    mean = np.array([0.0, 1.0, -2.0])
    std = np.array([0.5, 1.0, 2.0])
    # kind + min_std are load-bearing (robust vs moment; clip reproduction); the
    # __getstate__/__setstate__ round-trip must carry them, not just mean/std.
    z = ZScore(mean=mean, std=std, min_std=5e-3, kind="robust")
    z2 = pickle.loads(pickle.dumps(z))
    assert np.allclose(z.mean, z2.mean)
    assert np.allclose(z.std, z2.std)
    assert z2.kind == "robust"
    assert z2.min_std == 5e-3


def test_z_score_round_trip_numpy():
    node_id = np.array([0, 0, 1, 1, 2, 2])
    data = np.random.RandomState(0).randn(32, 6).astype(np.float32)
    z = ZScore.from_data(data, node_id)
    # Stats match an independent per-node numpy oracle (each id pools its cols).
    # The round-trip identity inverse(forward(d))==d alone holds for ANY
    # (mean, std), so it cannot catch a wrong-axis mean or a std<->max mix-up.
    for i in range(3):
        cols = data[:, node_id == i]
        assert np.isclose(z.mean[i], cols.mean(), atol=1e-5)
        assert np.isclose(z.std[i], max(cols.std(), z.min_std), atol=1e-5)
    z_data = z(data, node_id)
    # Z-scored data has per-node mean ~ 0, std ~ 1.
    for i in range(3):
        zc = z_data[:, node_id == i]
        assert np.isclose(zc.mean(), 0.0, atol=1e-5)
        assert np.isclose(zc.std(), 1.0, atol=1e-4)
    assert np.allclose(z.inverse(z_data, node_id), data, atol=1e-5)


def test_preprocess_ref_subtract():
    x = np.ones(10, dtype=np.float32)
    ref = np.linspace(-1, 1, 10, dtype=np.float32)
    cfg = PreprocessConfig(ref_log_psd=ref)
    out = apply_preprocessing(x, cfg)
    assert np.allclose(out, x - ref)


def test_offline_shard_reader():
    with tempfile.TemporaryDirectory() as tmp:
        schema = default_schema()
        md = SimulationMetadata(
            schema=schema, freq=FreqGrid(1e-4, 5e-2, n_fine=100, n_cg=64),
        )
        write_metadata_sidecar(tmp, md)
        for i in range(3):
            theta = np.zeros((16, schema.theta_dim), dtype=np.float32)
            x = np.zeros((16, 64), dtype=np.float32)
            s = DatasetShard(theta=theta, x=x, seed=i, channel="X", p_glitch_applied=0.0)
            s.save(Path(tmp) / "shards" / "train" / f"{i:06d}.npz")
        reader = OfflineShardReader(tmp, split="train", shuffle=False, repeat=False)
        batches = list(reader.iter_batches(batch_size=8))
        total = sum(b["theta"].shape[0] for b in batches)
        assert total == 48


def test_offline_shard_reader_ragged_tail_and_alignment():
    """repeat=False must flush the trailing PARTIAL batch (the remainder branch
    that never fires when total % batch_size == 0), and (with shuffle=False)
    yield every on-disk row exactly once, IN ORDER, with theta<->x kept aligned.
    The base test uses all-zeros data + an exact division, so it checks neither
    the remainder flush nor batch CONTENTS."""
    with tempfile.TemporaryDirectory() as tmp:
        schema = default_schema()
        md = SimulationMetadata(
            schema=schema, freq=FreqGrid(1e-4, 5e-2, n_fine=100, n_cg=64),
        )
        write_metadata_sidecar(tmp, md)
        rows_per_shard, n_shards = 16, 3          # 48 rows total
        for i in range(n_shards):
            gid = (i * rows_per_shard + np.arange(rows_per_shard)).astype(np.float32)
            theta = np.zeros((rows_per_shard, schema.theta_dim), dtype=np.float32)
            x = np.zeros((rows_per_shard, 64), dtype=np.float32)
            theta[:, 0] = gid                     # distinctive per-row global id
            x[:, 0] = -gid                        # paired with theta to catch a mix-up
            DatasetShard(theta=theta, x=x, seed=i, channel="X", p_glitch_applied=0.0).save(
                Path(tmp) / "shards" / "train" / f"{i:06d}.npz")
        reader = OfflineShardReader(tmp, split="train", shuffle=False, repeat=False)
        batches = list(reader.iter_batches(batch_size=10))   # 48/10 -> 10,10,10,10,8
        sizes = [b["theta"].shape[0] for b in batches]
        assert sizes == [10, 10, 10, 10, 8]                  # remainder branch fired
        theta_all = np.concatenate([b["theta"] for b in batches], axis=0)
        x_all = np.concatenate([b["x"] for b in batches], axis=0)
        assert theta_all.shape[0] == rows_per_shard * n_shards == 48
        # Every on-disk row exactly once, in order, theta<->x aligned.
        np.testing.assert_array_equal(theta_all[:, 0], np.arange(48, dtype=np.float32))
        np.testing.assert_array_equal(x_all[:, 0], -np.arange(48, dtype=np.float32))
