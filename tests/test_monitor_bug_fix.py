"""The posterior monitor.

Two contracts:

1. When `<data_root>/reference/obs{i}.npz` exists with raw `x_raw` +
   `theta_true`, the monitor produces `post_std_<param>` AND
   `post_mean_resid_<param>` rows (no error swallowing).
2. When neither the canonical obs bundle nor a raw test shard exists, the
   monitor disables itself with one boot-time log line, and the JSONL
   has no `post_*` columns at all (no silent `post_monitor_err_msg`).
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
    """Match test_logging_smoke: keep f32 so Haiku conv layers don't
    cross-dtype-blow-up after another test imported `simulator.offline_writer`."""
    import jax
    prior = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", prior)


def _write_zscore_sidecar(root: Path, theta_dim: int, n_cg: int) -> None:
    n_total = theta_dim + n_cg
    mean = np.zeros(theta_dim + 1, dtype=np.float32)
    std = np.ones(theta_dim + 1, dtype=np.float32)
    node_id = np.empty(n_total, dtype=np.int64)
    node_id[:theta_dim] = np.arange(theta_dim, dtype=np.int64)
    node_id[theta_dim:] = theta_dim
    np.savez(root / "zscore_stats.npz",
             mean=mean, std=std, min_std=np.float32(1e-2), node_id=node_id)


def _write_tiny_shards(root: Path, schema, n_cg: int, n_shards: int = 3) -> None:
    from simreturn.core import DatasetShard, sample_prior

    rng = np.random.default_rng(0)
    for i in range(n_shards):
        theta = sample_prior(schema, 32, rng).astype(np.float32)
        x = (rng.standard_normal((32, n_cg))).astype(np.float32)
        DatasetShard(
            theta=theta, x=x, seed=i, channel="X",
            p_glitch_applied=0.0, split="train",
        ).save(root / "shards" / "train" / f"{i:06d}.npz")


def _setup_run(root: Path, n_cg: int = 32):
    from simreturn.core import (
        FreqGrid,
        GalaxyConfig,
        GlitchConfig,
        NoiseConfig,
        SimulationMetadata,
        default_schema,
        write_metadata_sidecar,
    )

    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    freq = FreqGrid(1e-4, 2.8e-2, n_fine=200, n_cg=n_cg)
    md = SimulationMetadata(
        schema=schema, freq=freq, channels="X", tdi_gen="2.0",
        noise=NoiseConfig(n_coeffs=5, fixed_knots=True),
        galaxy=GalaxyConfig(), glitch=GlitchConfig(p_glitch=0.0),
    )
    write_metadata_sidecar(root, md)
    _write_tiny_shards(root, schema, n_cg)
    _write_zscore_sidecar(root, schema.theta_dim, n_cg)
    np.save(root / "ref_log_psd.npy", np.linspace(-41, -40, n_cg).astype(np.float32))
    return md, schema


def _train_short(root: Path, md, every: int = 5, num_steps: int = 11) -> Path:
    """Run a short trainer pointed at `root`; return the JSONL path."""
    from simreturn.data import OfflineShardReader
    from simreturn.training import TrainConfig, train

    reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
    cfg = TrainConfig(
        data_root=str(root),
        save_dir=str(root / "ckpt"),
        num_steps=num_steps, batch_size=16,
        embedder_cls_name="GlobalUNet1DEmbedder",
        embedder_kwargs={"channels": (8, 16, 32)},
        token_dim=32, num_heads=2, num_layers=1, attn_size=8,
        n_bootstrap=32, log_every=every, checkpoint_every=100,
        posterior_check_every=every,
        posterior_check_n_samples=8,
        posterior_check_obs_idx=0,
    )
    train(cfg, reader, md, ref_log_psd=np.load(root / "ref_log_psd.npy"))
    return root / "ckpt" / "training_history.jsonl"


def test_monitor_writes_post_std_rows_when_canonical_obs_exists(capsys):
    """Drop a synthetic canonical obs bundle; monitor must write post_std_*."""
    from simreturn.core.reference_obs import fiducial_theta

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"
        root.mkdir(parents=True, exist_ok=True)
        md, schema = _setup_run(root)

        # Synthesize a canonical obs bundle: raw x in [-50, -25] so it
        # passes `sample_posterior`'s contract guard. We don't need it to
        # actually be a true LISA realisation for this test: only the
        # range and shape contract matter.
        ref_dir = root / "reference"
        ref_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        x_raw = (-40 + rng.standard_normal(md.freq.n_cg)).astype(np.float32)
        theta_true = np.asarray(fiducial_theta(schema), dtype=np.float32)
        np.savez(ref_dir / "obs0.npz",
                 theta_true=theta_true, x_raw=x_raw, obs_seed=np.int64(42))

        history = _train_short(root, md, every=5, num_steps=11)
        rows = [json.loads(l) for l in history.read_text().splitlines() if l.strip()]
        # At step 5 and step 10 the monitor should have fired.
        monitor_rows = [r for r in rows if any(k.startswith("post_std_") for k in r)]
        assert len(monitor_rows) >= 1, (
            f"no monitor rows in JSONL ({len(rows)} rows total): {rows[:3]}"
        )
        for row in monitor_rows:
            for name in schema.names:
                assert f"post_std_{name}" in row
                assert np.isfinite(row[f"post_std_{name}"])
                # The monitor also adds mean residual columns when theta_true is provided.
                assert f"post_mean_resid_{name}" in row
                assert np.isfinite(row[f"post_mean_resid_{name}"])
            assert "post_monitor_err_msg" not in row, (
                "the broad try/except swallow path is gone in Phase 3"
            )

        captured = capsys.readouterr().out
        assert "posterior monitor obs source" in captured
        assert "theta_true" in captured  # bundle includes truth, log says so


def test_monitor_disabled_when_no_obs_source(capsys):
    """No reference/obs0.npz, no shards/test/test_000.npz → monitor disables itself."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"
        root.mkdir(parents=True, exist_ok=True)
        md, schema = _setup_run(root)
        # Note: deliberately do NOT create reference/ or shards/test/.

        history = _train_short(root, md, every=5, num_steps=11)
        rows = [json.loads(l) for l in history.read_text().splitlines() if l.strip()]
        # No row carries a post_std_ column.
        for row in rows:
            for name in schema.names:
                assert f"post_std_{name}" not in row
            assert "post_monitor_err_msg" not in row

        captured = capsys.readouterr().out
        assert "posterior monitor disabled" in captured
