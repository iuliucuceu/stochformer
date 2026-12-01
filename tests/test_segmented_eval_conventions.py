"""The evaluation-side conventions of the segmented layouts, pinned.

None of the defects these tests cover is visible in a marginal statistic, which
is why they get their own file:

1. **The obs `x` is stored z-scored** while `scoresbibm` z-scores `x_o` itself,
   so `_preprocess_x_obs_segmented` must UNDO it. Otherwise the network is
   evaluated on a block far outside its training range, and every posterior the
   run reports (monitor, mini-SBC, mini-TARP, corners, `checkpoint_calib`, the
   whole post-training report) is drawn on that.
2. **The z-score node-id map is per-CHANNEL, not per-band.** `training/loop.py`
   uses `segmented_node_id`; `make_node_id` on a segmented layout emits one node
   per CHUNK, so channel statistics would be indexed by segment number and part of
   the data block clamped onto channel 0's statistics.
3. **The test shard holds RAW theta**, like every non-segmented writer. Stored
   normalised + z-scored, mini-SBC would rank raw posterior draws against
   normalised truths and report KS p = 0 for every parameter.
4. **Best/calib tracker state survives a requeue**, else `checkpoint_best` is
   re-selected inside each job segment and a requeued run loses its best
   checkpoint.

The tests build the smallest possible segmented checkpoint stub rather than
running the simulator, so they are CPU-only and fast.
"""

from __future__ import annotations

import json

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# a minimal segmented checkpoint stub
# ---------------------------------------------------------------------------

N_SEG = 4
N_BLOCK = 2
N_CG = 6
N_CH = 22


@pytest.fixture
def seg_ckpt():
    """Smallest checkpoint carrying everything the eval path reads."""
    from simreturn.core.contracts import ModelCheckpoint, TokenMetadata
    from simreturn.core.metadata import FreqGrid, SegmentConfig, SimulationMetadata
    from simreturn.data.stats import ZScore
    from simreturn.cli.common import materialise_schema

    import yaml

    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
    schema = materialise_schema(cfg)
    theta_dim = schema.theta_dim

    md = SimulationMetadata(
        schema=schema,
        freq=FreqGrid(f_min=1e-4, f_max=1e-2, t_obs_seconds=28800.0, n_cg=N_CG),
        segments=SegmentConfig(n_seg=N_SEG, n_block=N_BLOCK, t_chunk_seconds=28800.0),
        channels="XYZ",
    )
    # Per-channel z-score stats with deliberately awkward values: a near-zero
    # std (the `min_std` case, which is where the double z-score did its worst
    # damage) and non-zero means, so a wrong map or a missing inverse cannot
    # pass by accident.
    rng = np.random.default_rng(0)
    mean = np.concatenate([
        rng.normal(0, 0.01, theta_dim), rng.uniform(-0.3, 1.3, N_CH),
    ]).astype(np.float32)
    std = np.concatenate([
        np.full(theta_dim, 0.74), np.r_[np.full(N_CH - 1, 0.5), 0.01],
    ]).astype(np.float32)
    band_ranges = tuple(
        (s * N_CH * N_CG, (s + 1) * N_CH * N_CG) for s in range(N_SEG)
    )
    return ModelCheckpoint(
        params=None,
        token_metadata=TokenMetadata(
            embedder_cls_name="SegmentTokenEmbedder",
            n_tokens=theta_dim + N_SEG,
            token_dim=16,
            band_ranges=band_ranges,
            embedder_extra_kwargs={"n_seg": N_SEG, "n_block": N_BLOCK},
        ),
        simulation_metadata=md,
        diffusion_metadata=None,
        z_score=ZScore(mean=mean, std=std, min_std=1e-2),
        data_layout="matrix9_xyz_seg",
    )


# ---------------------------------------------------------------------------
# 1 + 2: the z-score inverse and the node-id map
# ---------------------------------------------------------------------------

def test_node_id_map_is_per_channel_not_per_band(seg_ckpt):
    """`resolve_node_id` must reproduce the PACKER's map, bit for bit."""
    from simreturn.data.segment_layout import segmented_node_id
    from simreturn.inference.sampling import resolve_node_id
    from simreturn.model.score_network import make_node_id

    theta_dim = seg_ckpt.simulation_metadata.schema.theta_dim
    expected = segmented_node_id(theta_dim, N_SEG, N_CG)
    got = resolve_node_id(seg_ckpt)
    assert np.array_equal(got, expected), "inference map != packer map"
    # 22 data nodes, shared across segments AND bins.
    assert np.unique(got[theta_dim:]).size == N_CH

    # And the per-band map really is wrong here, so this test cannot pass
    # vacuously once someone "simplifies" resolve_node_id back to make_node_id.
    band_ranges = [tuple(b) for b in seg_ckpt.token_metadata.band_ranges]
    per_band = np.asarray(
        make_node_id(seg_ckpt.simulation_metadata.schema, N_CG, band_ranges)
    )
    assert not np.array_equal(per_band, expected)
    assert np.unique(per_band[theta_dim:]).size == N_SEG


def test_preprocess_undoes_the_stored_z_score_exactly(seg_ckpt):
    """`_preprocess_x_obs_segmented` -> scoresbibm's z-score == the stored obs.

    The property that matters: whatever the packer did, the value the network
    finally sees must be the value it was trained on.
    """
    from simreturn.inference.sampling import (
        _preprocess_x_obs_segmented,
        resolve_node_id,
    )

    theta_dim = seg_ckpt.simulation_metadata.schema.theta_dim
    rng = np.random.default_rng(1)
    stored = rng.normal(0, 1.6, size=(N_SEG, N_CH, N_CG)).astype(np.float32)

    flat = _preprocess_x_obs_segmented(stored, seg_ckpt)
    assert flat.shape == (N_SEG * N_CH * N_CG,)

    nid = resolve_node_id(seg_ckpt)[theta_dim:]
    m = np.asarray(seg_ckpt.z_score.mean, dtype=np.float32)
    s = np.asarray(seg_ckpt.z_score.std, dtype=np.float32)
    re_z = (flat - m[nid]) / s[nid]
    np.testing.assert_allclose(re_z, stored.reshape(-1), rtol=1e-4, atol=1e-5)

    # It must actually have DONE something: passing the stored block through
    # unchanged is the bug, and on the min_std channel it is a 100x error.
    assert not np.allclose(flat, stored.reshape(-1), atol=1e-3)


def test_double_z_score_would_be_catastrophic(seg_ckpt):
    """Quantify the bug this file exists to prevent, so the number is pinned.

    Not a tautology: it asserts that skipping the inverse moves the network's
    input far out of its training distribution, which is why the defect is
    invisible to the loss and fatal to every posterior.
    """
    from simreturn.inference.sampling import resolve_node_id

    theta_dim = seg_ckpt.simulation_metadata.schema.theta_dim
    rng = np.random.default_rng(2)
    stored = rng.normal(0, 1.6, size=(N_SEG, N_CH, N_CG)).astype(np.float32)
    nid = resolve_node_id(seg_ckpt)[theta_dim:]
    m = np.asarray(seg_ckpt.z_score.mean, dtype=np.float32)
    s = np.asarray(seg_ckpt.z_score.std, dtype=np.float32)
    doubled = (stored.reshape(-1) - m[nid]) / s[nid]
    assert doubled.std() > 10 * stored.std(), (
        f"expected a >10x inflation, got {doubled.std() / stored.std():.1f}x"
    )


# ---------------------------------------------------------------------------
# 3: the test shard holds RAW theta
# ---------------------------------------------------------------------------

def _write_test_shard(tmp_path, theta, n_seg=N_SEG, n_cg=N_CG):
    d = tmp_path / "shards" / "test"
    d.mkdir(parents=True, exist_ok=True)
    n = theta.shape[0]
    np.savez(
        d / "test_000.npz",
        theta=theta.astype(np.float32),
        x=np.zeros((n, n_seg, N_CH, n_cg), dtype=np.float32),
        presence=np.ones((n, n_seg), dtype=bool),
        data_layout=np.array("matrix9_xyz_seg", dtype="U32"),
    )
    return tmp_path


def test_load_test_shard_accepts_raw_theta(tmp_path, seg_ckpt):
    from simreturn.core.priors import sample_prior
    from simreturn.training.probes import load_test_shard

    schema = seg_ckpt.simulation_metadata.schema
    raw = np.asarray(sample_prior(schema, 8, np.random.default_rng(3)))
    _write_test_shard(tmp_path, raw)
    theta, _ = load_test_shard(tmp_path, schema)
    np.testing.assert_allclose(theta, raw.astype(np.float32), rtol=1e-6)


def test_load_test_shard_rejects_normalised_theta(tmp_path, seg_ckpt):
    """A normalised-theta test shard must CRASH, not produce SBC p=0."""
    from simreturn.core.priors import sample_prior
    from simreturn.training.probes import load_test_shard

    schema = seg_ckpt.simulation_metadata.schema
    raw = np.asarray(sample_prior(schema, 8, np.random.default_rng(4)))
    bad = np.asarray(schema.normalize(raw.astype(np.float32)))
    _write_test_shard(tmp_path, bad)
    with pytest.raises(ValueError, match="OUTSIDE the prior support"):
        load_test_shard(tmp_path, schema)
    # Without a schema the loader stays a dumb reader (back-compatible).
    assert load_test_shard(tmp_path) is not None


# ---------------------------------------------------------------------------
# 4: tracker state survives a requeue
# ---------------------------------------------------------------------------

def test_best_tracker_state_round_trips():
    from simreturn.training.during_training import BestTracker

    a = BestTracker(val_expected=True, select_on_ema=True, val_plateau_patience=5)
    for step, v in enumerate([15.0, 14.2, 14.6, 14.1, 14.4], start=1):
        a.update(step * 1000, train_loss=v - 0.1, val_loss=v)
    state = json.loads(json.dumps(a.state_dict()))   # must be JSON-round-trippable

    b = BestTracker(val_expected=True, select_on_ema=True, val_plateau_patience=5)
    assert b.min_val_loss == float("inf")
    b.load_state_dict(state)
    assert b.min_val_loss == a.min_val_loss
    assert b.best_step == a.best_step
    assert b.val_ema == a.val_ema
    assert b.plateau_wait == a.plateau_wait

    # The point of the fix: a WORSE post-resume val must not become "best".
    assert b.update(9_000_000, train_loss=20.0, val_loss=a.min_val_loss + 1.0) is False


def test_calib_tracker_state_round_trips():
    from simreturn.training.during_training import CalibTracker

    a = CalibTracker(metric="tarp", min_step=0)
    a.update(1000, {"tarp_excess_50": 0.05, "tarp_excess_90": 0.02})
    state = json.loads(json.dumps(a.state_dict()))
    b = CalibTracker(metric="tarp", min_step=0)
    b.load_state_dict(state)
    assert b.best_value == a.best_value and b.best_step == a.best_step
    assert b.update(2000, {"tarp_excess_50": 0.5, "tarp_excess_90": 0.5}) is False


# ---------------------------------------------------------------------------
# the shared obs-array selector (the corner-probe crash)
# ---------------------------------------------------------------------------

def test_obs_array_for_network_picks_the_packed_block_on_segmented(tmp_path):
    """The corner probe needs the packed block, not `x_raw`: one definition."""
    from simreturn.core.reference_obs import obs_array_for_network

    p = tmp_path / "obs0.npz"
    np.savez(
        p,
        x=np.zeros((N_SEG, N_CH, N_CG), dtype=np.float32),
        x_raw=np.zeros((N_SEG, N_CG, 3, 3), dtype=np.complex128),
        data_layout=np.array("matrix9_xyz_seg", dtype="U32"),
    )
    with np.load(p, allow_pickle=False) as npz:
        got = obs_array_for_network(npz)
    assert got.dtype == np.float32 and got.shape == (N_SEG, N_CH, N_CG)

    q = tmp_path / "obs_xyz.npz"
    np.savez(
        q,
        x=np.zeros((9, N_CG), dtype=np.float32),
        x_raw=np.zeros((N_CG, 3, 3), dtype=np.complex128),
        data_layout=np.array("matrix9_xyz", dtype="U32"),
    )
    with np.load(q, allow_pickle=False) as npz:
        got = obs_array_for_network(npz)
    assert np.iscomplexobj(got), "pre-run-45 layouts must still get x_raw"
