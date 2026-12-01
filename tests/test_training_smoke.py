"""Smoke test: train 30 steps on a fabricated dataset and round-trip the checkpoint.

Runs in the simformer env only (training touches Haiku/JAX).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402


def test_training_smoke():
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
    from simreturn.data import OfflineShardReader
    from simreturn.training import TrainConfig, load_checkpoint, train
    from simreturn.training.checkpoint import rebuild_apply_fn

    with tempfile.TemporaryDirectory() as tmp:
        schema = default_schema(n_spline_oms=5, n_spline_tm=5)
        freq = FreqGrid(1e-4, 2.8e-2, n_fine=1000, n_cg=64)
        md = SimulationMetadata(
            schema=schema, freq=freq, channels="X", tdi_gen="2.0",
            noise=NoiseConfig(n_coeffs=5, fixed_knots=True),
            galaxy=GalaxyConfig(), glitch=GlitchConfig(p_glitch=0.0),
        )
        root = Path(tmp) / "run"
        write_metadata_sidecar(root, md)
        rng = np.random.default_rng(0)
        for i in range(3):
            theta = sample_prior(schema, 64, rng).astype(np.float32)
            x = (-30 + rng.standard_normal((64, 64))).astype(np.float32)
            DatasetShard(
                theta=theta, x=x, seed=i, channel="X",
                p_glitch_applied=0.0, split="train",
            ).save(root / "shards" / "train" / f"{i:06d}.npz")

        ref = np.linspace(-41, -40, 64).astype(np.float32)
        np.save(root / "ref_log_psd.npy", ref)
        # Synthetic zscore sidecar (theta_dim + 1 = legacy single-shared-data-id
        # layout). The real offline writer produces this from the bootstrap
        # pass; the smoke test fabricates it directly so it can skip the sim.
        td = schema.theta_dim
        np.savez(
            root / "zscore_stats.npz",
            mean=np.zeros(td + 1, dtype=np.float32),
            std=np.ones(td + 1, dtype=np.float32),
            min_std=np.float32(1e-2),
            node_id=np.concatenate([np.arange(td, dtype=np.int64),
                                    np.full(64, td, dtype=np.int64)]),
        )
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
        ckpt2 = load_checkpoint(root / "ckpt" / "checkpoint_final.pkl")
        assert ckpt2.simulation_metadata.schema.theta_dim == schema.theta_dim
        assert ckpt2.data_layout == "periodogram_1ch"
        assert ckpt2.matrix_whitening is None
        _, apply_fn = rebuild_apply_fn(ckpt2)
        assert callable(apply_fn)


def test_training_smoke_xyz():
    """XYZ sibling: XYZ shards + XYZ embedder + matrix_whitening checkpoint.

    Same scope as `test_training_smoke` but uses the XYZ layout end to end:
    direct_coarse_wishart `simulator_draw_method`, (n, 9, n_cg) shards,
    `theta_dim + 6` z-score, `XYZGlobalUNet1DEmbedder`. No actual sim: the
    test fabricates the dataset directly.
    """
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
    from simreturn.data import MatrixWhitening, OfflineShardReader
    from simreturn.training import TrainConfig, load_checkpoint, train
    from simreturn.training.checkpoint import rebuild_apply_fn

    with tempfile.TemporaryDirectory() as tmp:
        schema = default_schema(n_spline_oms=5, n_spline_tm=5)
        n_cg = 32
        freq = FreqGrid(1e-4, 2.8e-2, n_fine=1000, n_cg=n_cg)
        md = SimulationMetadata(
            schema=schema, freq=freq, channels="XYZ", tdi_gen="2.0",
            noise=NoiseConfig(n_coeffs=5, fixed_knots=True),
            galaxy=GalaxyConfig(), glitch=GlitchConfig(p_glitch=0.0),
            simulator_draw_method="direct_coarse_wishart",
        )
        root = Path(tmp) / "run"
        write_metadata_sidecar(root, md)

        # Synthetic shards in band-aligned 9-channel layout.
        rng = np.random.default_rng(0)
        for i in range(3):
            theta = sample_prior(schema, 32, rng).astype(np.float32)
            x = rng.standard_normal((32, 9, n_cg)).astype(np.float32) * 0.5
            DatasetShard(
                theta=theta, x=x, seed=i, channel="XYZ",
                p_glitch_applied=0.0, split="train",
                data_layout="matrix9_xyz",
            ).save(root / "shards" / "train" / f"{i:06d}.npz")

        # Synthetic MatrixWhitening (identity-ish: just needs to round-trip).
        L_ref = np.broadcast_to(
            np.eye(3, dtype=np.complex128), (n_cg, 3, 3)
        ).copy()
        np.savez(
            root / "matrix_whitening.npz",
            L_ref=L_ref,
            cg_freqs=freq.coarse_freqs(),
            theta_noise_ref=np.zeros(10, dtype=np.float64),
            regularization_eps=np.array(1e-6, dtype=np.float64),
        )

        # Six-data-band z-score sidecar (theta_dim + 6 entries).
        td = schema.theta_dim
        np.savez(
            root / "zscore_stats.npz",
            mean=np.zeros(td + 6, dtype=np.float32),
            std=np.ones(td + 6, dtype=np.float32),
            min_std=np.float32(1e-2),
            node_id=np.concatenate([
                np.arange(td, dtype=np.int64),
                np.full(n_cg, td + 0, dtype=np.int64),       # auto X
                np.full(n_cg, td + 1, dtype=np.int64),       # auto Y
                np.full(n_cg, td + 2, dtype=np.int64),       # auto Z
                np.full(2 * n_cg, td + 3, dtype=np.int64),   # cross XY
                np.full(2 * n_cg, td + 4, dtype=np.int64),   # cross XZ
                np.full(2 * n_cg, td + 5, dtype=np.int64),   # cross YZ
            ]),
        )

        reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
        cfg = TrainConfig(
            data_root=str(root),
            save_dir=str(root / "ckpt"),
            num_steps=20, batch_size=8,
            embedder_cls_name="XYZGlobalUNet1DEmbedder",
            # n_cg=32 in this smoke → pin K=2 (32 % 2 == 0). Default K=5
            # would fail the divisibility check for this small grid.
            embedder_kwargs={"channels": (8, 16, 32), "n_freq_subbands": 2},
            token_dim=32, num_heads=2, num_layers=1, attn_size=8,
            n_bootstrap=16, log_every=5, checkpoint_every=10,
        )
        ckpt = train(cfg, reader, md)
        assert ckpt.step == 20
        # Reload and verify XYZ-specific fields survived the pickle round-trip.
        ckpt2 = load_checkpoint(root / "ckpt" / "checkpoint_final.pkl")
        assert ckpt2.simulation_metadata.simulator_draw_method == "direct_coarse_wishart"
        assert ckpt2.data_layout == "matrix9_xyz"
        assert isinstance(ckpt2.matrix_whitening, MatrixWhitening)
        assert ckpt2.matrix_whitening.L_ref.shape == (n_cg, 3, 3)
        # Six-token transformer scope.
        assert ckpt2.token_metadata.n_tokens == schema.theta_dim + 6
        assert len(ckpt2.token_metadata.band_ranges) == 6
        _, apply_fn = rebuild_apply_fn(ckpt2)
        assert callable(apply_fn)
