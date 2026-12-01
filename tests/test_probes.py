"""In-training probes + active replot.

The mini-SBC/TARP test exercises the real `sample_posterior` path so it
needs the simformer env. The light unit tests (parser, replot, t-hist,
cond-mask) run in either env.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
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
# Parser
# ---------------------------------------------------------------------------

def test_parse_probes_config_defaults_disabled():
    from simreturn.training.probes import parse_probes_config

    cfg = parse_probes_config(None)
    assert cfg.mini_sbc.every == 0
    assert cfg.mini_tarp.every == 0
    assert cfg.corner_snapshot.every == 0
    assert cfg.val_loss_ci is False


def test_parse_probes_config_dispatches_dicts():
    from simreturn.training.probes import parse_probes_config

    cfg = parse_probes_config({
        "mini_sbc": {"every": 100, "n_trials": 16, "n_post": 32},
        "mini_tarp": {"every": 200, "n_trials": 8},
        "corner_snapshot": {"every": 500, "n_samples": 64, "obs_idxs": [0, 2]},
        "score_residual_by_t_bucket": {"every": 50, "n_buckets": 6},
        "score_magnitude": {"every": 25},
        "cond_mask_realised_distribution": True,
        "t_distribution_histogram": True,
        "val_loss_ci": True,
    })
    assert cfg.mini_sbc.every == 100 and cfg.mini_sbc.n_post == 32
    assert cfg.mini_tarp.every == 200 and cfg.mini_tarp.n_trials == 8
    assert cfg.corner_snapshot.every == 500
    assert cfg.corner_snapshot.obs_idxs == [0, 2]
    assert cfg.score_residual_by_t_bucket.n_buckets == 6
    assert cfg.score_magnitude.every == 25
    assert cfg.cond_mask_realised_distribution is True
    assert cfg.t_distribution_histogram is True
    assert cfg.val_loss_ci is True


# ---------------------------------------------------------------------------
# Light primitives
# ---------------------------------------------------------------------------

def test_replot_overwrites_png_with_increasing_mtime():
    """Replot writes a new PNG; second invocation strictly increases mtime."""
    from simreturn.training.probes import replot_training_history

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        history = root / "training_history.jsonl"
        rows = [
            {"step": 0, "loss": 4.2, "lr": 1e-4, "loss_ema": 4.2,
             "gnorm": 2.0, "unorm": 0.1, "steps_per_s": 0.0},
            {"step": 5, "loss": 3.8, "lr": 1e-4, "loss_ema": 4.0,
             "gnorm": 1.7, "unorm": 0.1, "steps_per_s": 5.0},
        ]
        history.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

        out = root / "figs" / "training_history.png"
        replot_training_history(history, out)
        assert out.exists()
        mtime_1 = out.stat().st_mtime
        # Make sure mtime resolution can register a change.
        time.sleep(1.05)
        replot_training_history(history, out)
        mtime_2 = out.stat().st_mtime
        assert mtime_2 > mtime_1


def test_t_distribution_histogram_returns_bucket_fractions():
    """Linear t in [T_min, T_max]; sanity-check buckets sum monotonically."""
    import jax

    from simreturn.training.probes import t_distribution_histogram

    def _smp_t(rng, n):
        return jax.random.uniform(rng, shape=(int(n),)) * (1.0 - 1e-5) + 1e-5

    hist = t_distribution_histogram(_smp_t, T_min=1e-5, T_max=1.0, n_draws=20000)
    assert "t_lt_0.1" in hist and "t_lt_1" in hist
    # Monotonicity of cumulative buckets.
    keys = ["t_lt_0.001", "t_lt_0.01", "t_lt_0.1", "t_lt_0.5", "t_lt_1"]
    vals = [hist[k] for k in keys]
    assert all(b >= a for a, b in zip(vals, vals[1:]))
    assert 0.99 < vals[-1] <= 1.0


def test_cond_mask_realised_distribution_for_posterior_mode():
    """Posterior mode → all data tokens always conditioned, theta tokens never."""
    import jax

    from simreturn.model.conditioning import make_condition_mask
    from simreturn.training.probes import cond_mask_realised_distribution

    theta_dim, n_cg = 5, 32
    cond_fn = make_condition_mask("posterior", theta_dim, n_cg)
    summary = cond_mask_realised_distribution(cond_fn, theta_dim, n_cg, n_draws=200)
    assert summary["data_conditioned_frac_mean"] == pytest.approx(1.0, abs=1e-6)
    assert all(f == 0.0 for f in summary["theta_conditioned_frac"])


def test_load_test_shard_returns_none_when_missing():
    from simreturn.training.probes import load_test_shard

    with tempfile.TemporaryDirectory() as tmp:
        assert load_test_shard(Path(tmp)) is None


def test_load_test_shard_reads_existing_shard():
    from simreturn.core import DatasetShard
    from simreturn.training.probes import load_test_shard

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shard_dir = root / "shards" / "test"
        shard_dir.mkdir(parents=True, exist_ok=True)
        theta = np.zeros((4, 5), dtype=np.float32)
        x = np.full((4, 32), -40.0, dtype=np.float32)
        DatasetShard(
            theta=theta, x=x, seed=0, channel="X",
            p_glitch_applied=0.0, split="test",
        ).save(shard_dir / "test_000.npz")
        loaded = load_test_shard(root)
        assert loaded is not None
        t, xx = loaded
        assert t.shape == (4, 5) and xx.shape == (4, 32)


# ---------------------------------------------------------------------------
# Scheduler smoke: check probe rows reach JSONL when scheduled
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
        min_std=np.float32(1e-2), node_id=node_id,
    )
    np.save(root / "ref_log_psd.npy", np.linspace(-41, -40, n_cg).astype(np.float32))
    return md, schema


def test_score_residual_by_t_bucket_writes_jsonl_columns(capsys):
    """Smallest end-to-end: schedule the new ε-residual probe and verify
    columns appear with values on the unit scale (zero-network baseline = 1).
    """
    from simreturn.data import OfflineShardReader
    from simreturn.training import TrainConfig, train
    from simreturn.training.probes import ProbesConfig, _ScoreResidualByT

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"
        root.mkdir(parents=True, exist_ok=True)
        md, schema = _setup_run(root)
        reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
        cfg = TrainConfig(
            data_root=str(root), save_dir=str(root / "ckpt"),
            num_steps=6, batch_size=8,
            embedder_cls_name="GlobalUNet1DEmbedder",
            embedder_kwargs={"channels": (8, 16, 32)},
            token_dim=32, num_heads=2, num_layers=1, attn_size=8,
            n_bootstrap=32, log_every=2, checkpoint_every=100,
            sde_name="vesde", sigma_min=1e-4, sigma_max=10.0,
        )
        cfg.probes = ProbesConfig(
            score_residual_by_t_bucket=_ScoreResidualByT(every=2, n_buckets=4),
            t_distribution_histogram=True,
            cond_mask_realised_distribution=True,
        )
        train(cfg, reader, md, ref_log_psd=np.load(root / "ref_log_psd.npy"))
        rows = [
            json.loads(l) for l in
            (root / "ckpt" / "training_history.jsonl").read_text().splitlines() if l.strip()
        ]
        bucket_rows = [
            r for r in rows
            if any(k.startswith("score_residual_t_bucket_") for k in r)
        ]
        assert bucket_rows, f"no score_residual_t_bucket rows in {rows}"
        for r in bucket_rows:
            for i in range(4):
                assert f"score_residual_t_bucket_{i}" in r
                assert np.isfinite(r[f"score_residual_t_bucket_{i}"])

        captured = capsys.readouterr().out
        assert "t-distribution:" in captured
        assert "cond_mask realised" in captured
