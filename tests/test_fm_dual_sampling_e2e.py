"""End to end: train a tiny FM/dual/DSM model, then sample.

Exercises the full inference pipeline for the velocity-ODE (objective-aware
rebuild_apply_fn -> per-head network -> z-score handling -> conditioned-token
pinning -> denormalize), and confirms DSM sampling still routes to the untouched
scoresbibm score-SDE path. Mirrors test_training_smoke's fabricated X-channel
dataset. Runs in the simformer_gw_sgwb env; CPU-only; tiny + few steps.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

# 7 parametrised train->sample runs (~7 min on CPU): heavy -> GPU node.
pytestmark = pytest.mark.gpu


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


def _train_cfg(root, **ov):
    from simreturn.training.config import TrainConfig, SamplerConfig
    base = TrainConfig(
        data_root=str(root), save_dir=str(root / "ckpt"),
        num_steps=12, batch_size=16,
        embedder_cls_name="GlobalUNet1DEmbedder", embedder_kwargs={"channels": (8, 16, 32)},
        token_dim=32, num_heads=2, num_layers=1, attn_size=8,
        sde_name="vesde", sigma_min=1e-4, sigma_max=10.0, scale_min=1e-5,
        n_bootstrap=32, log_every=10, checkpoint_every=12,
        normalize_params=True,
        sampler=SamplerConfig(method="ode", num_steps=20, batch_size=16),
    )
    import dataclasses
    return dataclasses.replace(base, **ov)


@pytest.mark.parametrize("objective,path_kind,score_param,sampler_kind,expect", [
    # FM-velocity -> velocity-ODE (default).
    ("fm_velocity", "ot", "denoiser", None, "velocity_ode"),
    ("fm_velocity", "stochastic_interpolant", "denoiser", None, "velocity_ode"),
    # dual default sampler is the eps(t) interpolant SDE.
    ("dual", "stochastic_interpolant", "denoiser", None, "epsilon_interpolant"),
    ("dual", "vp_equiv", "raw", None, "epsilon_interpolant"),   # raw score head in eps(t)
    # dual explicit overrides via sampler.kind: velocity-ODE + the score-SDE reuse.
    ("dual", "vp_equiv", "denoiser", "velocity_ode", "velocity_ode"),
    ("dual", "vp_equiv", "denoiser", "score_sde", "score_sde"),
    ("dsm", "vp_equiv", "denoiser", None, "score_sde"),   # control: untouched score-SDE
])
def test_train_then_sample(objective, path_kind, score_param, sampler_kind, expect):
    from simreturn.data import OfflineShardReader
    from simreturn.core import default_schema
    from simreturn.training import train
    from simreturn.training.config import SamplerConfig
    from simreturn.training.checkpoint import load_checkpoint
    from simreturn.inference.sampling import sample_posterior, _effective_sampler_kind

    n_cg = 64
    with tempfile.TemporaryDirectory() as tmp:
        schema = default_schema(n_spline_oms=5, n_spline_tm=5)
        root, md, ref = _fabricate_run(tmp, schema, n_cg)
        reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
        cfg = _train_cfg(
            root, objective=objective, path_kind=path_kind,
            score_parameterization=score_param,
            sampler=SamplerConfig(method="ode", num_steps=20, batch_size=16,
                                  kind=sampler_kind),
        )
        ckpt = train(cfg, reader, md, ref_log_psd=ref)
        assert ckpt.step == 12

        ckpt2 = load_checkpoint(root / "ckpt" / "checkpoint_final.pkl")
        # sampler routing: DSM -> score_sde; FM -> velocity_ode; dual -> the
        # resolved sampler.kind (default eps(t), or the explicit override).
        assert _effective_sampler_kind(ckpt2) == expect
        # head_spec recorded on the checkpoint.
        hs = ckpt2.token_metadata.head_spec
        if objective == "dsm":
            assert hs in (None, "single_score")
        elif objective == "fm_velocity":
            assert hs == "velocity"
        else:
            assert hs == ("dual_denoiser" if score_param == "denoiser" else "dual_raw")

        # x_obs: raw log10 periodogram in the X-channel range [-50, -25].
        x_obs = (np.linspace(-41, -40, n_cg) + 0.1 * np.random.default_rng(1).standard_normal(n_cg)).astype(np.float32)
        ps = sample_posterior(ckpt2, x_obs, n_samples=24, rng=jax.random.PRNGKey(3))
        # The pipeline runs end-to-end and returns finite theta of the right shape.
        # (These models are trained for only 12 steps, so samples are NOT converged
        # to the posterior; we do NOT assert prior-box containment. Instead we check
        # the magnitude is commensurate with the physical scale (a broken
        # denormalize would give O(1e8+)), which guards the z-score/denormalize path.)
        assert ps.theta.shape == (24, schema.theta_dim)
        assert np.all(np.isfinite(ps.theta)), (objective, path_kind, expect)
        # Denormalize-correctness (convergence-independent): theta[:,0] is log_Agal
        # with physical centre ~ -42.5. A missing denormalize would leave it centred
        # near 0 (z-scored/normalised space); a working one shifts the whole cloud to
        # the physical decade. So its sample MEAN must be strongly negative. The
        # denormalize is sampler-independent (applied post-sampling), so the
        # DETERMINISTIC samplers fully guard it; the eps(t) SDE injects noise that
        # widens the (untrained, 12-step) cloud, so there we only assert finiteness.
        if expect != "epsilon_interpolant":
            assert -200.0 < float(ps.theta[:, 0].mean()) < -20.0, (
                objective, path_kind, expect, float(ps.theta[:, 0].mean()))
