"""Smoke: training emits the gnorm/unorm/loss_ema columns + boot summary.

Runs in the simformer env only (training touches Haiku/JAX).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _force_f32_for_training():
    """`simulator.offline_writer` import (transitive in other tests) flips
    `jax_enable_x64=True`. Haiku conv layers in the simformer train at f32,
    so the cross-dtype combo blows up `lax.conv_general_dilated`. Restore
    f32 for the duration of these training tests.
    """
    import jax
    prior = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", prior)


def _write_zscore_sidecar(root: Path, theta_dim: int, n_cg: int) -> None:
    """Write the unit z-score sidecar that `_load_zscore_sidecar` expects.

    Mirrors the band-shared single-data-block format from
    `simulator/offline_writer.py:_per_token_node_id`: `theta_dim + 1`
    stats with `node_id = [0..theta_dim-1, theta_dim, ..., theta_dim]`.
    """
    n_total = theta_dim + n_cg
    mean = np.zeros(theta_dim + 1, dtype=np.float32)
    std = np.ones(theta_dim + 1, dtype=np.float32)
    node_id = np.empty(n_total, dtype=np.int64)
    node_id[:theta_dim] = np.arange(theta_dim, dtype=np.int64)
    node_id[theta_dim:] = theta_dim
    np.savez(root / "zscore_stats.npz",
             mean=mean, std=std, min_std=np.float32(1e-2), node_id=node_id)


def _write_tiny_shards(root: Path, schema, n_cg: int, n_shards: int = 3) -> None:
    """Write a few tiny preprocessed shards under <root>/shards/train/."""
    from simreturn.core import DatasetShard, sample_prior

    rng = np.random.default_rng(0)
    for i in range(n_shards):
        theta = sample_prior(schema, 32, rng).astype(np.float32)
        x = (rng.standard_normal((32, n_cg))).astype(np.float32)
        DatasetShard(
            theta=theta, x=x, seed=i, channel="X",
            p_glitch_applied=0.0, split="train",
        ).save(root / "shards" / "train" / f"{i:06d}.npz")


def test_train_emits_gnorm_and_ema(capsys):
    from simreturn.core import (
        FreqGrid,
        GalaxyConfig,
        GlitchConfig,
        NoiseConfig,
        SimulationMetadata,
        default_schema,
        write_metadata_sidecar,
    )
    from simreturn.data import OfflineShardReader
    from simreturn.training import TrainConfig, train

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"
        root.mkdir(parents=True, exist_ok=True)
        schema = default_schema(n_spline_oms=5, n_spline_tm=5)
        n_cg = 32
        freq = FreqGrid(1e-4, 2.8e-2, n_fine=200, n_cg=n_cg)
        md = SimulationMetadata(
            schema=schema, freq=freq, channels="X", tdi_gen="2.0",
            noise=NoiseConfig(n_coeffs=5, fixed_knots=True),
            galaxy=GalaxyConfig(), glitch=GlitchConfig(p_glitch=0.0),
        )
        write_metadata_sidecar(root, md)
        _write_tiny_shards(root, schema, n_cg)
        _write_zscore_sidecar(root, schema.theta_dim, n_cg)

        ref = np.linspace(-41, -40, n_cg).astype(np.float32)
        np.save(root / "ref_log_psd.npy", ref)
        reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
        cfg = TrainConfig(
            data_root=str(root),
            save_dir=str(root / "ckpt"),
            num_steps=20, batch_size=16,
            embedder_cls_name="GlobalUNet1DEmbedder",
            embedder_kwargs={"channels": (8, 16, 32)},
            token_dim=32, num_heads=2, num_layers=1, attn_size=8,
            n_bootstrap=32, log_every=5, checkpoint_every=10,
        )
        ckpt = train(cfg, reader, md, ref_log_psd=ref)
        assert ckpt.step == 20

        # JSONL must have the new columns finite.
        rows = [
            json.loads(l) for l in
            (root / "ckpt" / "training_history.jsonl").read_text().splitlines() if l.strip()
        ]
        assert rows, "training_history.jsonl is empty"
        for row in rows:
            for key in ("gnorm", "unorm", "loss_ema", "steps_per_s"):
                assert key in row, f"missing column {key!r}"
                assert np.isfinite(row[key]), f"{key} not finite: {row[key]}"

        # Boot summary printed at least one [train t=...] line.
        captured = capsys.readouterr().out
        assert "[train t=" in captured
        assert "params=" in captured  # param-count line
        assert "jit-compiling update_step" in captured
        assert "jit done" in captured
