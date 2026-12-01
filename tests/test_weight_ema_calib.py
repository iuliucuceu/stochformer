"""Parameter (Polyak) weight EMA + calibration-checkpoint tracker
+ weight_decay plumbing. CPU-only; simformer_gw_sgwb env.

Guards:
  - weight EMA is OFF by default (ckpt.ema_params is None) -> back-compat.
  - when enabled, ema_params is populated (same tree structure as params) and
    LAGS the live weights (differs after a few steps); under a warmup longer than
    the run it tracks params exactly (decay forced to 0).
  - weight_decay plumbs into the optimizer (training runs).
  - use_ema_for_sampling round-trips onto the checkpoint training_config so
    inference.sampling.sample_posterior can pick up the EMA weights.
  - CalibTracker selects on the mini-SBC/TARP coverage metric, ignores rows that
    lack the probe columns, and respects min_step.
"""

from __future__ import annotations

import dataclasses
import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402


def _fabricate_run(tmp: str, schema, n_cg: int):
    from simreturn.core import (
        DatasetShard, FreqGrid, GalaxyConfig, GlitchConfig, NoiseConfig,
        SimulationMetadata, sample_prior, write_metadata_sidecar,
    )

    freq = FreqGrid(1e-4, 2.8e-2, n_fine=1000, n_cg=n_cg)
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
        x = (-30 + rng.standard_normal((64, n_cg))).astype(np.float32)
        DatasetShard(theta=theta, x=x, seed=i, channel="X",
                     p_glitch_applied=0.0, split="train").save(
            root / "shards" / "train" / f"{i:06d}.npz")
    ref = np.linspace(-41, -40, n_cg).astype(np.float32)
    np.save(root / "ref_log_psd.npy", ref)
    td = schema.theta_dim
    np.savez(
        root / "zscore_stats.npz",
        mean=np.zeros(td + 1, dtype=np.float32), std=np.ones(td + 1, dtype=np.float32),
        min_std=np.float32(1e-2),
        node_id=np.concatenate([np.arange(td, dtype=np.int64),
                                np.full(n_cg, td, dtype=np.int64)]),
    )
    return root, md, ref


def _run(tmp: str, **cfg_ov):
    from simreturn.core import default_schema
    from simreturn.data import OfflineShardReader
    from simreturn.training import train
    from simreturn.training.checkpoint import load_checkpoint
    from simreturn.training.config import SamplerConfig, TrainConfig

    n_cg = 64
    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    root, md, ref = _fabricate_run(tmp, schema, n_cg)
    reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
    base = TrainConfig(
        data_root=str(root), save_dir=str(root / "ckpt"),
        num_steps=6, batch_size=16, log_every=2,
        embedder_cls_name="GlobalUNet1DEmbedder", embedder_kwargs={"channels": (8, 16, 32)},
        token_dim=32, num_heads=2, num_layers=1, attn_size=8,
        sde_name="vesde", sigma_min=1e-4, sigma_max=10.0, scale_min=1e-5,
        n_bootstrap=32, checkpoint_every=6, normalize_params=True,
        objective="fm_velocity", path_kind="stochastic_interpolant",
        sampler=SamplerConfig(method="ode", num_steps=20, batch_size=16),
    )
    cfg = dataclasses.replace(base, **cfg_ov)
    train(cfg, reader, md, ref_log_psd=ref)
    return load_checkpoint(root / "ckpt" / "checkpoint_latest.pkl")


def _tree_allclose(a, b) -> bool:
    import jax
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(
        np.allclose(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb)
    )


def test_weight_ema_off_by_default():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _run(tmp)  # param_ema_decay default None
    assert ckpt.ema_params is None
    assert ckpt.training_config.get("param_ema_decay") is None


def test_weight_ema_enabled_populated_and_lags():
    import jax
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _run(tmp, param_ema_decay=0.9, param_ema_warmup_steps=0)
    assert ckpt.ema_params is not None
    assert (len(jax.tree_util.tree_leaves(ckpt.ema_params))
            == len(jax.tree_util.tree_leaves(ckpt.params)))
    # decay 0.9 over a handful of steps -> the EMA lags the live weights.
    assert not _tree_allclose(ckpt.ema_params, ckpt.params)


def test_weight_ema_warmup_tracks_params_exactly():
    # warmup longer than the whole run -> decay forced to 0 every step -> ema == params.
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _run(tmp, param_ema_decay=0.9, param_ema_warmup_steps=10_000)
    assert ckpt.ema_params is not None
    assert _tree_allclose(ckpt.ema_params, ckpt.params)


def test_weight_decay_trains():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _run(tmp, weight_decay=1e-3)
    import jax
    assert jax.tree_util.tree_leaves(ckpt.params)  # trained, params present


def test_use_ema_for_sampling_roundtrips():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _run(tmp, param_ema_decay=0.9, use_ema_for_sampling=True)
    assert ckpt.training_config.get("use_ema_for_sampling") is True
    assert ckpt.ema_params is not None


def test_weight_ema_restored_on_resume():
    """A resume RESTORES the saved EMA (does NOT reseed from params).

    Trick: resume with param_ema_decay=1.0 -> the EMA is FROZEN at whatever it was
    seeded with. If the resume restores the saved ema, the resumed run's final ema
    == the saved ema (and != the saved params, since the two differ). If it had
    (wrongly) reseeded from the resumed params, it would equal the params instead.
    """
    from simreturn.training.checkpoint import save_checkpoint
    with tempfile.TemporaryDirectory() as tmpA, tempfile.TemporaryDirectory() as tmpB:
        ckptA = _run(tmpA, param_ema_decay=0.9, param_ema_warmup_steps=0)
        assert ckptA.ema_params is not None
        assert not _tree_allclose(ckptA.ema_params, ckptA.params)
        src = Path(tmpA) / "resume_src.pkl"
        save_checkpoint(src, ckptA)  # carries ema_params (ckptA.step == 6)
        # Resume (start_step=6) and train a few more steps with decay frozen at 1.0.
        ckptB = _run(tmpB, num_steps=12, param_ema_decay=1.0, param_ema_warmup_steps=0,
                     resume_from=str(src), resume_optimizer=False)
        assert ckptB.ema_params is not None
        assert _tree_allclose(ckptB.ema_params, ckptA.ema_params)   # restored + frozen
        assert not _tree_allclose(ckptB.ema_params, ckptA.params)   # NOT reseeded from params


def test_calib_tracker_selects_best_calibration():
    from simreturn.training.during_training import CalibTracker

    ct = CalibTracker(metric="tarp", min_step=100)
    assert ct.update(50, {"tarp_excess_50": 0.0, "tarp_excess_90": 0.0}) is False  # < min_step
    assert ct.update(200, {"tarp_excess_50": -0.3, "tarp_excess_90": -0.4}) is True
    assert ct.update(300, {"loss": 1.0}) is False                                  # no probe cols
    assert ct.update(400, {"tarp_excess_50": 0.05, "tarp_excess_90": -0.05}) is True
    assert ct.best_step == 400
    assert ct.update(500, {"tarp_excess_50": -0.5, "tarp_excess_90": 0.5}) is False  # worse

    # sbc_ks_<p> is a KS p-value (higher = better); badness = 1 - mean(p).
    cs = CalibTracker(metric="sbc")
    assert cs.update(10, {"sbc_ks_a": 0.2, "sbc_ks_b": 0.1}) is True   # 1-0.15=0.85
    assert cs.update(20, {"sbc_ks_a": 0.05, "sbc_ks_b": 0.05}) is False  # 1-0.05=0.95 (worse)
    assert cs.update(30, {"sbc_ks_a": 0.4}) is True                     # 1-0.4=0.60 (better)
    assert cs.best_step == 30
