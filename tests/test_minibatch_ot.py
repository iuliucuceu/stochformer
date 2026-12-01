"""Minibatch-OT / Multisample-FM coupling.

Pure-unit checks on the exact OT assignment (minimum-cost + marginal-preserving
permutation) plus an end-to-end check that `minibatch_ot` training runs for the
eligible (objective, path) combos and that the gating raises for the ineligible
ones (DSM; per-sample masks). CPU; simformer_gw_sgwb env.
"""

from __future__ import annotations

import dataclasses
import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


# --- pure-unit: the OT assignment -----------------------------------------

def test_ot_assignment_is_marginal_preserving_permutation():
    from simreturn.model.objectives import minibatch_ot_assignment

    rng = np.random.default_rng(0)
    B, d = 32, 5
    perm = minibatch_ot_assignment(rng.standard_normal((B, d)), rng.standard_normal((B, d)))
    # A permutation of 0..B-1 -> reordering an i.i.d. source preserves its marginal.
    assert sorted(perm.tolist()) == list(range(B))


def test_ot_assignment_reduces_transport_cost():
    from simreturn.model.objectives import minibatch_ot_assignment

    rng = np.random.default_rng(1)
    B, d = 64, 4
    src = rng.standard_normal((B, d))
    tgt = rng.standard_normal((B, d))
    perm = minibatch_ot_assignment(src, tgt)

    def cost(p):
        return float(np.sum((src[p] - tgt) ** 2))

    ot_cost = cost(perm)
    assert ot_cost <= cost(np.arange(B)) + 1e-9          # <= identity pairing
    for s in range(5):                                    # <= random permutations
        assert ot_cost <= cost(np.random.default_rng(10 + s).permutation(B)) + 1e-9
    assert ot_cost < cost(np.arange(B))                   # strictly better for generic data


# --- integration: minibatch_ot training + gating --------------------------

def _fabricate(tmp, schema, n_cg):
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


def _cfg(root, **ov):
    from simreturn.training.config import SamplerConfig, TrainConfig
    base = TrainConfig(
        data_root=str(root), save_dir=str(root / "ckpt"), num_steps=4, batch_size=16,
        embedder_cls_name="GlobalUNet1DEmbedder", embedder_kwargs={"channels": (8, 16, 32)},
        token_dim=32, num_heads=2, num_layers=1, attn_size=8,
        sde_name="vesde", sigma_min=1e-4, sigma_max=10.0, scale_min=1e-5,
        n_bootstrap=32, log_every=2, checkpoint_every=4, normalize_params=True,
        objective="fm_velocity", path_kind="stochastic_interpolant",
        conditioning_mode="posterior", minibatch_ot=True,
        sampler=SamplerConfig(method="ode", num_steps=10, batch_size=16),
    )
    return dataclasses.replace(base, **ov)


def _train(root, md, ref, **ov):
    from simreturn.data import OfflineShardReader
    from simreturn.training import train
    reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
    return train(_cfg(root, **ov), reader, md, ref_log_psd=ref)


@pytest.mark.parametrize("objective,path_kind", [
    ("fm_velocity", "stochastic_interpolant"),  # one-sided SI; coupling reorders the bridge eps
    ("fm_velocity", "ot"),                       # genuine OT-CFM: two-sided OT path, coupling on x0
    ("dual", "stochastic_interpolant"),          # dual SI; coupling reaches velocity + denoiser targets
])
def test_minibatch_ot_training_runs(objective, path_kind):
    from simreturn.core import default_schema
    with tempfile.TemporaryDirectory() as tmp:
        schema = default_schema(n_spline_oms=5, n_spline_tm=5)
        root, md, ref = _fabricate(tmp, schema, 64)
        ckpt = _train(root, md, ref, objective=objective, path_kind=path_kind)
        assert ckpt.step == 4


@pytest.mark.parametrize("bad", [
    dict(objective="dsm", path_kind="vp_equiv"),                            # DSM not eligible
    dict(objective="fm_velocity", conditioning_mode="structured_random"),   # per-sample mask
])
def test_minibatch_ot_gating_raises(bad):
    from simreturn.core import default_schema
    with tempfile.TemporaryDirectory() as tmp:
        schema = default_schema(n_spline_oms=5, n_spline_tm=5)
        root, md, ref = _fabricate(tmp, schema, 64)
        with pytest.raises(ValueError, match="minibatch_ot"):
            _train(root, md, ref, **bad)
