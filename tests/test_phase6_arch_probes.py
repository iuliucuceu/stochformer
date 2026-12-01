"""σ_min margin warning + attention-mask preview + forward-process plot.

The σ_min margin test only needs the trainer; the attention-mask + forward-process
tests use the same smoke-checkpoint pattern as `test_diagnostics_driver.py`.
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
    import jax
    prior = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", prior)


# ---------------------------------------------------------------------------
# σ_min margin warning
# ---------------------------------------------------------------------------

def _setup_run(root: Path, n_cg: int = 32):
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
        x = rng.standard_normal((32, n_cg)).astype(np.float32)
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
        min_std=np.float32(1e-2), node_id=node_id,
    )
    np.save(root / "ref_log_psd.npy", np.linspace(-41, -40, n_cg).astype(np.float32))
    return md, schema


def test_sigma_min_margin_warns_when_ratio_high(capsys):
    """An NS bundle with very narrow per-param std → ratio σ_min/σ_post > 0.1 → warning."""
    from simreturn.data import OfflineShardReader
    from simreturn.training import TrainConfig, train
    from simreturn.training.probes import ProbesConfig

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"; root.mkdir(parents=True, exist_ok=True)
        md, schema = _setup_run(root)

        # Synthesize a tight-NS posterior: standard deviation per param = 1e-4
        # (deliberately ≪ σ_min=0.01 so margin trips).
        ns_dir = root / "reference"
        ns_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        ns_samples = rng.normal(scale=1e-4, size=(500, schema.theta_dim)).astype(np.float32)
        np.savez(ns_dir / "ns_obs0.npz", samples=ns_samples)

        reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
        cfg = TrainConfig(
            data_root=str(root), save_dir=str(root / "ckpt"),
            num_steps=1, batch_size=8,
            embedder_cls_name="GlobalUNet1DEmbedder",
            embedder_kwargs={"channels": (8, 16, 32)},
            token_dim=32, num_heads=2, num_layers=1, attn_size=8,
            n_bootstrap=32, log_every=1, checkpoint_every=100,
            sde_name="vesde", sigma_min=1e-2, sigma_max=10.0,
        )
        cfg.probes = ProbesConfig(sigma_min_margin_warning=True)
        train(cfg, reader, md, ref_log_psd=np.load(root / "ref_log_psd.npy"))

        out = capsys.readouterr().out
        assert "σ_min margin" in out
        assert "WARNING" in out
        assert "ratio > 0.1" in out


def test_sigma_min_margin_no_warning_with_wide_ns(capsys):
    """A wide-NS bundle should print the diagnostic but not the WARNING line."""
    from simreturn.data import OfflineShardReader
    from simreturn.training import TrainConfig, train
    from simreturn.training.probes import ProbesConfig

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"; root.mkdir(parents=True, exist_ok=True)
        md, schema = _setup_run(root)

        ns_dir = root / "reference"; ns_dir.mkdir(parents=True, exist_ok=True)
        # Wide NS (std ~ prior_std), so σ_min/σ_post ≪ 0.1 → no warning.
        wide = np.random.default_rng(0).normal(
            scale=10.0, size=(500, schema.theta_dim),
        ).astype(np.float32)
        np.savez(ns_dir / "ns_obs0.npz", samples=wide)

        reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
        cfg = TrainConfig(
            data_root=str(root), save_dir=str(root / "ckpt"),
            num_steps=1, batch_size=8,
            embedder_cls_name="GlobalUNet1DEmbedder",
            embedder_kwargs={"channels": (8, 16, 32)},
            token_dim=32, num_heads=2, num_layers=1, attn_size=8,
            n_bootstrap=32, log_every=1, checkpoint_every=100,
            sde_name="vesde", sigma_min=1e-4, sigma_max=10.0,
        )
        cfg.probes = ProbesConfig(sigma_min_margin_warning=True)
        train(cfg, reader, md, ref_log_psd=np.load(root / "ref_log_psd.npy"))

        out = capsys.readouterr().out
        assert "σ_min margin" in out
        assert "WARNING" not in out


# ---------------------------------------------------------------------------
# Attention-mask preview
# ---------------------------------------------------------------------------

def _setup_run_with_canonical_obs(root: Path, n_cg: int = 32, n_obs: int = 1) -> tuple:
    from simreturn.core import DatasetShard
    from simreturn.core.reference_obs import fiducial_theta

    md, schema = _setup_run(root, n_cg=n_cg)

    test_dir = root / "shards" / "test"; test_dir.mkdir(parents=True, exist_ok=True)
    n_test = 32
    rng = np.random.default_rng(1)
    from simreturn.core import sample_prior
    theta_test = sample_prior(schema, n_test, rng).astype(np.float32)
    x_test = (-40 + rng.standard_normal((n_test, n_cg))).astype(np.float32)
    DatasetShard(
        theta=theta_test, x=x_test, seed=99, channel="X",
        p_glitch_applied=0.0, split="test",
    ).save(test_dir / "test_000.npz")

    ref_dir = root / "reference"; ref_dir.mkdir(parents=True, exist_ok=True)
    theta_fid = np.asarray(fiducial_theta(schema), dtype=np.float32)
    for i in range(n_obs):
        x_obs = (-40 + rng.standard_normal(n_cg)).astype(np.float32)
        np.savez(ref_dir / f"obs{i}.npz",
                 theta_true=theta_fid, x_raw=x_obs, obs_seed=np.int64(42 + i))
    return md, schema


def _train_short(root: Path, md, save_dir: Path, num_steps: int = 4) -> None:
    from simreturn.data import OfflineShardReader
    from simreturn.training import TrainConfig, train

    reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
    cfg = TrainConfig(
        data_root=str(root), save_dir=str(save_dir),
        num_steps=num_steps, batch_size=8,
        embedder_cls_name="GlobalUNet1DEmbedder",
        embedder_kwargs={"channels": (8, 16, 32)},
        token_dim=32, num_heads=2, num_layers=1, attn_size=8,
        n_bootstrap=32, log_every=2, checkpoint_every=100,
    )
    train(cfg, reader, md, ref_log_psd=np.load(root / "ref_log_psd.npy"))


@pytest.mark.gpu  # renders a PDF per attention-mode; OOMs on the shared CPU box.
def test_attention_mask_preview_emits_pdf_per_mode():
    from simreturn.cli.diagnostics import (
        DiagnosticsConfig, _CornersCfg, _C2stCfg, _SbcCfg, _TarpCfg, run_diagnostics,
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"; root.mkdir(parents=True, exist_ok=True)
        save_dir = root / "ckpt"
        md, schema = _setup_run_with_canonical_obs(root, n_obs=1)
        _train_short(root, md, save_dir)

        cfg = DiagnosticsConfig(
            enabled=True, run_after_training=False, n_obs=1,
            sbc=_SbcCfg(n_trials=4, n_post=8),
            tarp=_TarpCfg(n_trials=4, n_post=8),
            c2st=_C2stCfg(n_samples=100, n_folds=3),
            corners=_CornersCfg(n_samples=32),
            attention_mask_preview=True,
            forward_process_plot=True,
        )
        run_diagnostics(save_dir, cfg, data_root=root)

        attn_dir = save_dir / "figs" / "attention_masks"
        assert attn_dir.exists()
        # At least the "full" mode should have rendered.
        modes = sorted(p.stem for p in attn_dir.glob("*.png"))
        assert "full" in modes, f"expected full mask PNG in {modes}"

        # Forward-process figure written too.
        assert (save_dir / "figs" / "forward_process.png").exists()
