"""Bootstrap z-score extraction: stats correctness + joint layout.

The trainer loads stats from the zscore_stats.npz sidecar; these tests pin
bootstrap_z_score against an independent numpy oracle.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402

from simreturn.core import (  # noqa: E402
    DatasetShard,
    FreqGrid,
    NoiseConfig,
    GalaxyConfig,
    GlitchConfig,
    SimulationMetadata,
    default_schema,
    sample_prior,
    write_metadata_sidecar,
)
from simreturn.data.preprocess import PreprocessConfig  # noqa: E402
from simreturn.data.shards import OfflineShardReader  # noqa: E402
from simreturn.data.stats import ZScore  # noqa: E402


def _setup_tiny_dataset(tmp: Path) -> tuple[SimulationMetadata, np.ndarray]:
    """Write 4 shards of fabricated (theta, x) data so a reader has something to chew on."""
    schema = default_schema()
    md = SimulationMetadata(
        schema=schema, freq=FreqGrid(1e-4, 5e-2, n_fine=100, n_cg=32),
        noise=NoiseConfig(), galaxy=GalaxyConfig(), glitch=GlitchConfig(),
    )
    write_metadata_sidecar(tmp, md)
    rng = np.random.default_rng(0)
    for i in range(4):
        theta = sample_prior(schema, 32, rng).astype(np.float32)
        x = (-30 + rng.standard_normal((32, 32))).astype(np.float32)
        DatasetShard(
            theta=theta, x=x, seed=i, channel="X", p_glitch_applied=0.0,
        ).save(tmp / "shards" / "train" / f"{i:06d}.npz")
    return md, rng.integers(0, 100)


def test_bootstrap_z_score_stats_and_joint_layout():
    """bootstrap_z_score builds the joint as [theta || preprocessed-x] (NOT raw
    x), applies the ref subtraction, and returns a ZScore whose per-node
    (mean, std) match an INDEPENDENT numpy oracle.

    (The round-trip identity ``inverse(forward(j))==j`` holds for any
    (mean, std), and comparing x_preprocessed against the same
    apply_preprocessing call that produced it proves nothing; neither could
    catch a from_data computing the wrong mean/std or a joint built from the
    RAW x.)"""
    from simreturn.model.score_network import make_node_id  # requires haiku env
    from simreturn.training.bootstrap import bootstrap_z_score

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        md, _ = _setup_tiny_dataset(tmp_p)
        reader = OfflineShardReader(tmp_p, split="train", shuffle=False, repeat=False)

        ref = np.linspace(-41, -40, 32).astype(np.float32)
        pp = PreprocessConfig(ref_log_psd=ref)
        node_id = np.asarray(make_node_id(md.schema, 32, [(0, 32)]))
        theta_dim = md.schema.theta_dim

        zs, boot = bootstrap_z_score(reader, node_id, pp, n_bootstrap=64, enabled=True)
        assert isinstance(zs, ZScore)
        joint = boot["joint"]

        # (a) Joint layout: [theta || x_preprocessed], NOT raw x.
        assert np.allclose(joint[:, :theta_dim], boot["theta"])
        assert np.allclose(joint[:, theta_dim:], boot["x_preprocessed"])
        # (b) Preprocessing is the ref subtraction, checked WITHOUT re-calling
        #     apply_preprocessing (so it is a real, independent oracle).
        assert np.allclose(boot["x_preprocessed"], boot["x"] - ref)
        # (c) ZScore per-node stats match an independent per-node numpy oracle.
        for i in range(theta_dim):                    # each theta param: 1 column
            assert np.isclose(zs.mean[i], joint[:, i].mean(), atol=1e-4)
            assert np.isclose(zs.std[i], max(joint[:, i].std(), zs.min_std), atol=1e-4)
        data_node = int(node_id[theta_dim])           # all 32 data bins share one id
        data_vals = joint[:, theta_dim:]
        assert np.isclose(zs.mean[data_node], data_vals.mean(), atol=1e-4)
        assert np.isclose(zs.std[data_node], max(data_vals.std(), zs.min_std), atol=1e-4)
        # (d) Round-trip still holds under these stats.
        z = zs(joint, node_id)
        assert np.allclose(zs.inverse(z, node_id), joint, atol=1e-5)


def test_bootstrap_disabled_returns_unit_z_score():
    from simreturn.model.score_network import make_node_id
    from simreturn.training.bootstrap import bootstrap_z_score

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        md, _ = _setup_tiny_dataset(tmp_p)
        reader = OfflineShardReader(tmp_p, split="train", shuffle=False, repeat=False)

        node_id = np.asarray(make_node_id(md.schema, 32, [(0, 32)]))
        zs, _boot = bootstrap_z_score(reader, node_id, preprocess_cfg=None,
                                      n_bootstrap=32, enabled=False)
        # Unit z-score: mean zero, std one.
        assert np.allclose(zs.mean, 0.0)
        assert np.allclose(zs.std, 1.0)
