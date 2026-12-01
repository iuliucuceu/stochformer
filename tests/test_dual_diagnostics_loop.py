"""Dual-head in-training diagnostics + EMA balance, end to end.

Trains a tiny dual model (a few steps) with the FM/dual by-t-bucket probe enabled
and asserts the loop emits, into training_history.jsonl:
  - the per-term loss breakdown (loss_velocity / loss_denoiser),
  - the per-head grad norms (gnorm_vel / gnorm_den),
  - the denoiser-residual + score-self-consistency by-t-bucket columns,
  - the objective-aware output magnitude (velocity_l2 / denoiser_l2, NOT score_l2),
  - the per-term EMA columns under dual_loss_balance="ema_norm",
and that under dual_loss_balance="static" the logged TOTAL == L_v + w*L_s
(the bit-identical-resume guard). CPU-only; simformer_gw_sgwb env.
"""

from __future__ import annotations

import dataclasses
import json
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


def _run_dual(tmp: str, **cfg_ov):
    from simreturn.core import default_schema
    from simreturn.data import OfflineShardReader
    from simreturn.training import train
    from simreturn.training.config import SamplerConfig, TrainConfig
    from simreturn.training.probes import ProbesConfig, _ScoreMag, _ScoreResidualByT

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
        objective="dual", path_kind="stochastic_interpolant",
        score_parameterization="denoiser",
        # No sampling probes -> the eps(t) sampler is not invoked here.
        sampler=SamplerConfig(method="ode", num_steps=20, batch_size=16),
    )
    cfg = dataclasses.replace(base, **cfg_ov)
    cfg.probes = ProbesConfig(
        score_residual_by_t_bucket=_ScoreResidualByT(every=2, n_buckets=4),
        score_magnitude=_ScoreMag(every=2),
    )
    train(cfg, reader, md, ref_log_psd=ref)
    rows = [json.loads(l) for l in (root / "ckpt" / "training_history.jsonl").read_text().splitlines() if l.strip()]
    return rows


def test_dual_diag_columns_and_ema():
    with tempfile.TemporaryDirectory() as tmp:
        rows = _run_dual(tmp)  # default dual_loss_balance="ema_norm"
    # per-term loss breakdown + per-head grad norms.
    assert any("loss_velocity" in r and "loss_denoiser" in r for r in rows)
    assert any("gnorm_vel" in r and "gnorm_den" in r for r in rows)
    # per-term EMA magnitudes (ema_norm only).
    assert any("dual_ema_v" in r and "dual_ema_s" in r for r in rows)
    # the dual by-t-bucket probes (velocity + denoiser + self-consistency).
    assert any(any(k.startswith("velocity_residual_t_bucket_") for k in r) for r in rows)
    assert any(any(k.startswith("denoiser_residual_t_bucket_") for k in r) for r in rows)
    assert any(any(k.startswith("score_selfconsistency_t_bucket_") for k in r) for r in rows)
    # objective-aware magnitude columns: velocity_l2 + denoiser_l2, NOT score_l2.
    assert any("velocity_l2" in r for r in rows)
    assert any("denoiser_l2" in r for r in rows)
    assert not any("score_l2" in r for r in rows)
    # the denoiser head receives meaningful (finite, nonzero) gradient.
    gd = [r["gnorm_den"] for r in rows if "gnorm_den" in r]
    assert gd and all(np.isfinite(v) for v in gd) and max(gd) > 0.0
    # logging-defect fix: under ema_norm, row["loss"] is the COMPARABLE static total
    # (loss_v + w*loss_s, w=1) so it is on the val_loss scale; the EMA-normalised
    # optimiser objective is preserved SEPARATELY as loss_optim (never conflated).
    have = [r for r in rows if "loss_velocity" in r]
    assert have
    for r in have:
        assert np.allclose(r["loss"], r["loss_velocity"] + r["loss_denoiser"], rtol=1e-5), r
        assert "loss_optim" in r


def test_dual_static_balance_total_is_sum():
    """dual_loss_balance='static' => logged total == L_v + w*L_s (w=1): the
    bit-identical-resume guard. And no EMA columns under static."""
    with tempfile.TemporaryDirectory() as tmp:
        rows = _run_dual(tmp, dual_loss_balance="static")
    have = [r for r in rows if "loss_velocity" in r]
    assert have
    for r in have:
        assert np.allclose(r["loss"], r["loss_velocity"] + r["loss_denoiser"], rtol=1e-4), r
    assert not any("dual_ema_v" in r for r in rows)
