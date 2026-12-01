"""The validation columns, end to end through the real training loop.

`tests/test_val_monitor.py` pins the estimator maths in isolation. This one
trains a tiny model for a handful of steps and asserts the loop actually emits
`val_loss_strat` and `val_loss_anchor`, and (the property the anchor exists
for) that the anchor is EXACTLY reproducible across two runs that share
everything but the val stream's randomness.

CPU-only; simformer_gw_sgwb env.
"""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


def _fabricate(tmp: str, n_cg: int = 64):
    from simreturn.core import (
        DatasetShard, FreqGrid, GalaxyConfig, GlitchConfig, NoiseConfig,
        SimulationMetadata, default_schema, sample_prior, write_metadata_sidecar,
    )

    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    freq = FreqGrid(1e-4, 2.8e-2, n_fine=1000, n_cg=n_cg)
    md = SimulationMetadata(
        schema=schema, freq=freq, channels="X", tdi_gen="2.0",
        noise=NoiseConfig(n_coeffs=5, fixed_knots=True),
        galaxy=GalaxyConfig(), glitch=GlitchConfig(p_glitch=0.0),
    )
    root = Path(tmp) / "run"
    write_metadata_sidecar(root, md)
    rng = np.random.default_rng(0)
    for split, n_shards in (("train", 3), ("val", 2), ("test", 2)):
        for i in range(n_shards):
            theta = sample_prior(schema, 64, rng).astype(np.float32)
            x = (-30 + rng.standard_normal((64, n_cg))).astype(np.float32)
            DatasetShard(theta=theta, x=x, seed=i, channel="X",
                         p_glitch_applied=0.0, split=split).save(
                root / "shards" / split / f"{i:06d}.npz")
    ref = np.linspace(-41, -40, n_cg).astype(np.float32)
    np.save(root / "ref_log_psd.npy", ref)
    td = schema.theta_dim
    np.savez(
        root / "zscore_stats.npz",
        mean=np.zeros(td + 1, dtype=np.float32),
        std=np.ones(td + 1, dtype=np.float32), min_std=np.float32(1e-2),
        node_id=np.concatenate([np.arange(td, dtype=np.int64),
                                np.full(n_cg, td, dtype=np.int64)]),
    )
    return root, md, ref, schema


def _train(root, md, ref, *, seed: int, tag: str = "a",
           shuffle_train: bool = True, **ov):
    from simreturn.data import OfflineShardReader
    from simreturn.training import train
    from simreturn.training.config import SamplerConfig, TrainConfig
    from simreturn.training.probes import ProbesConfig

    # keyed on `tag` as well as `seed`: training_history.jsonl is APPENDED to,
    # so two runs sharing a save dir produce one interleaved history and every
    # comparison between them silently reads the concatenation.
    save = Path(root) / f"ckpt_{seed}_{tag}"
    cfg = TrainConfig(
        data_root=str(root), save_dir=str(save), split_val="val",
        num_steps=4, batch_size=16, log_every=2, validation_every=2,
        val_n_batches=2, seed=seed,
        embedder_cls_name="GlobalUNet1DEmbedder",
        embedder_kwargs={"channels": (8, 16, 32)},
        token_dim=32, num_heads=2, num_layers=1, attn_size=8,
        sde_name="vesde", sigma_min=1e-4, sigma_max=10.0, scale_min=1e-5,
        n_bootstrap=32, checkpoint_every=4, normalize_params=True,
        val_anchor_n=32, val_anchor_split="test",
        sampler=SamplerConfig(method="ode", num_steps=20, batch_size=16),
    )
    cfg = dataclasses.replace(cfg, **ov)
    cfg.probes = ProbesConfig()
    # `OfflineShardReader.iter_batches` builds an UNSEEDED
    # `np.random.default_rng()` when it shuffles, so `shuffle=True` is not
    # reproducible across processes. `shuffle_train=False` is what lets a test
    # hold the WEIGHTS fixed between two runs; the val reader stays shuffled so
    # the online val really does resample.
    train(cfg, OfflineShardReader(root, split="train", shuffle=shuffle_train,
                                  repeat=True),
          md, ref_log_psd=ref,
          val_reader=OfflineShardReader(root, split="val", shuffle=True,
                                        repeat=True))
    return [json.loads(l) for l in
            (save / "training_history.jsonl").read_text().splitlines() if l.strip()]


def _vals(rows, key):
    return [r[key] for r in rows if r.get(key) is not None]


def test_the_loop_emits_both_new_val_columns():
    with tempfile.TemporaryDirectory() as tmp:
        root, md, ref, _ = _fabricate(tmp)
        rows = _train(root, md, ref, seed=0)
    assert _vals(rows, "val_loss"), "baseline val column must survive"
    assert _vals(rows, "val_loss_strat"), "stratified-t companion column missing"
    assert _vals(rows, "val_loss_anchor"), "deterministic anchor column missing"
    assert _vals(rows, "val_loss_anchor_std"), "anchor per-batch spread missing"
    for a, b in zip(_vals(rows, "val_loss"), _vals(rows, "val_loss_strat")):
        assert np.isfinite(a) and np.isfinite(b)


def test_the_anchor_is_deterministic_in_the_weights_where_the_online_val_is_not():
    """THE property, stated as sharply as an end-to-end test can state it.

    Two runs with an identical TRAIN stream (so identical weights at every step)
    but a shuffled VAL stream: the online `val_loss` differs, because it resamples
    the data, the t values and the noise; `val_loss_anchor` agrees to the last
    digit, because it resamples nothing. That difference IS the change.

    (The stronger claim, zero variance at fixed weights, is the estimator
    property pinned in `test_val_monitor.py`.)
    """
    with tempfile.TemporaryDirectory() as tmp:
        root, md, ref, _ = _fabricate(tmp)
        kw = dict(seed=0, shuffle_train=False)
        a = _train(root, md, ref, tag="a", **kw)
        b = _train(root, md, ref, tag="b", **kw)
    anchors_a, anchors_b = _vals(a, "val_loss_anchor"), _vals(b, "val_loss_anchor")
    assert anchors_a and anchors_a == pytest.approx(anchors_b, rel=1e-9)
    # ... and the online column, on the very same weights, does not agree.
    assert _vals(a, "val_loss") != pytest.approx(_vals(b, "val_loss"), rel=1e-9)


def test_switching_the_online_val_to_a_stratified_grid_changes_the_number():
    """`val_t_grid: stratified` must actually take effect, and must then suppress
    the redundant companion column (it would be the val loss itself)."""
    with tempfile.TemporaryDirectory() as tmp:
        root, md, ref, _ = _fabricate(tmp)
        rnd = _train(root, md, ref, seed=0, tag="rnd")
        strat = _train(root, md, ref, seed=0, tag="strat",
                       val_t_grid="stratified")
    assert _vals(rnd, "val_loss") != pytest.approx(_vals(strat, "val_loss"))
    assert not _vals(strat, "val_loss_strat"), (
        "the companion column is redundant once val_t_grid is stratified")


def test_the_decision_source_can_be_moved_to_the_anchor():
    """`val_decision_source: anchor` reroutes checkpoint/stop selection while
    leaving `row['val_loss']` as the online value, so history columns keep
    meaning the same thing across runs."""
    with tempfile.TemporaryDirectory() as tmp:
        root, md, ref, _ = _fabricate(tmp)
        rows = _train(root, md, ref, seed=0, val_decision_source="anchor")
    assert _vals(rows, "val_loss"), "the online column must still be logged"
    assert _vals(rows, "val_loss_anchor")
    best = _vals(rows, "best_loss")
    anchor = _vals(rows, "val_loss_anchor")
    assert best and min(anchor) == pytest.approx(min(best), rel=1e-6), (
        "best_loss must track the anchor when it is the decision source")


def test_a_missing_anchor_split_disables_the_monitor_instead_of_crashing():
    with tempfile.TemporaryDirectory() as tmp:
        root, md, ref, _ = _fabricate(tmp)
        rows = _train(root, md, ref, seed=0, val_anchor_split="nonexistent")
    assert _vals(rows, "val_loss"), "training must continue"
    assert not _vals(rows, "val_loss_anchor")
