"""A NaN/Inf training loss aborts cleanly without overwriting checkpoint_best.pkl.

Runs in the simformer env only.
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
    """See test_logging_smoke._force_f32_for_training; the simulator import
    elsewhere flips x64 globally and breaks the simformer's f32 conv layers."""
    import jax
    prior = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", prior)


def _setup(root: Path, n_cg: int = 32):
    from simreturn.core import (
        DatasetShard,
        FreqGrid,
        GalaxyConfig,
        GlitchConfig,
        NoiseConfig,
        SimulationMetadata,
        default_schema,
        sample_prior,
        write_metadata_sidecar,
    )

    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    md = SimulationMetadata(
        schema=schema,
        freq=FreqGrid(1e-4, 2.8e-2, n_fine=200, n_cg=n_cg),
        channels="X", tdi_gen="2.0",
        noise=NoiseConfig(n_coeffs=5, fixed_knots=True),
        galaxy=GalaxyConfig(), glitch=GlitchConfig(p_glitch=0.0),
    )
    write_metadata_sidecar(root, md)
    rng = np.random.default_rng(0)
    for i in range(3):
        theta = sample_prior(schema, 32, rng).astype(np.float32)
        x = (rng.standard_normal((32, n_cg))).astype(np.float32)
        DatasetShard(
            theta=theta, x=x, seed=i, channel="X",
            p_glitch_applied=0.0, split="train",
        ).save(root / "shards" / "train" / f"{i:06d}.npz")

    n_total = schema.theta_dim + n_cg
    node_id = np.empty(n_total, dtype=np.int64)
    node_id[:schema.theta_dim] = np.arange(schema.theta_dim, dtype=np.int64)
    node_id[schema.theta_dim:] = schema.theta_dim
    np.savez(
        root / "zscore_stats.npz",
        mean=np.zeros(schema.theta_dim + 1, dtype=np.float32),
        std=np.ones(schema.theta_dim + 1, dtype=np.float32),
        min_std=np.float32(1e-2),
        node_id=node_id,
    )
    np.save(root / "ref_log_psd.npy", np.linspace(-41, -40, n_cg).astype(np.float32))
    return md, schema


def test_nan_loss_aborts_with_debug_shard():
    """Inject a shard with NaN x values; the trainer must raise + write a debug file."""
    from simreturn.core import DatasetShard
    from simreturn.data import OfflineShardReader
    from simreturn.training import TrainConfig, train

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"
        root.mkdir(parents=True, exist_ok=True)
        md, schema = _setup(root)

        # Overwrite shard 0 with NaN-filled x; the trainer's first batch hits it
        # immediately because shuffle=False.
        n_cg = md.freq.n_cg
        DatasetShard(
            theta=np.zeros((32, schema.theta_dim), dtype=np.float32),
            x=np.full((32, n_cg), np.nan, dtype=np.float32),
            seed=0, channel="X",
            p_glitch_applied=0.0, split="train",
        ).save(root / "shards" / "train" / "000000.npz")

        save_dir = root / "ckpt"
        save_dir.mkdir(parents=True, exist_ok=True)
        sentinel_path = save_dir / "checkpoint_best.pkl"
        sentinel_path.write_bytes(b"SENTINEL_DO_NOT_OVERWRITE")
        sentinel_mtime = sentinel_path.stat().st_mtime

        reader = OfflineShardReader(root, split="train", shuffle=False, repeat=True)
        cfg = TrainConfig(
            data_root=str(root),
            save_dir=str(save_dir),
            num_steps=20, batch_size=16,
            embedder_cls_name="GlobalUNet1DEmbedder",
            embedder_kwargs={"channels": (8, 16, 32)},
            token_dim=32, num_heads=2, num_layers=1, attn_size=8,
            n_bootstrap=32, log_every=1, checkpoint_every=10,
        )

        with pytest.raises(RuntimeError, match="non-finite loss"):
            train(cfg, reader, md, ref_log_psd=np.load(root / "ref_log_psd.npy"))

        # Sentinel checkpoint_best.pkl untouched.
        assert sentinel_path.read_bytes() == b"SENTINEL_DO_NOT_OVERWRITE"
        assert sentinel_path.stat().st_mtime == sentinel_mtime

        # debug_naninf_step*.npz exists.
        debug_files = list(save_dir.glob("debug_naninf_step*.npz"))
        assert debug_files, f"no debug_naninf_*.npz in {save_dir}"
