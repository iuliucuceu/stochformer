"""Online drain semantics: a dry VAL stream skips validation, never kills the run.

When the producer stops (drain), the never-repeating val stream runs dry; a
val-reader watchdog TimeoutError escaping `validation_step` would crash the
trainer even though the train stream still has banked shards. The loop catches
the TimeoutError in its validation block (val_loss=None, `val_skipped`
history column, fast-skip on later validations while the stream stays dry) and
leaves the TRAIN-stream watchdog as the only crash trigger.

CPU-safe: imports only x64-clean modules (core, data.shards, training.*).
Runs a REAL (tiny) training loop: 3 steps, 1-layer transformer, n_cg=16.
"""

from __future__ import annotations

import json

import numpy as np

from simreturn.core import FreqGrid, SimulationMetadata, default_schema
from simreturn.core.contracts import DatasetShard
from simreturn.data.shards import TRAINING_DONE_SENTINEL, OnlineTmpfsShardReader


def _tiny_metadata(n_cg: int) -> SimulationMetadata:
    return SimulationMetadata(
        schema=default_schema(n_spline_oms=2, n_spline_tm=2),
        freq=FreqGrid(1e-4, 5e-2, n_fine=200, n_cg=n_cg, t_obs_seconds=1e6),
        channels="X",
        simulator_draw_method="fine_cholesky_coarse_grain",
    )


def test_online_val_dry_skips_validation_and_finishes(tmp_path):
    n_cg = 16
    md = _tiny_metadata(n_cg)
    theta_dim = md.schema.theta_dim

    # Persistent sidecar the loop requires (per-token z-score stats).
    n_tok = theta_dim + n_cg
    np.savez(
        tmp_path / "zscore_stats.npz",
        mean=np.zeros(n_tok, dtype=np.float32),
        std=np.ones(n_tok, dtype=np.float32),
        min_std=np.float32(1e-6),
        node_id=np.arange(n_tok, dtype=np.int64),
    )

    # Banked train stream (producer already gone); EMPTY val stream.
    train_dir = tmp_path / "stream" / "train"
    val_dir = tmp_path / "stream" / "val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for idx in range(6):
        DatasetShard(
            theta=rng.standard_normal((8, theta_dim)).astype(np.float32),
            x=rng.standard_normal((8, n_cg)).astype(np.float32),
            seed=idx, channel="X", p_glitch_applied=0.0,
        ).save(train_dir / f"{idx:06d}.npz")

    # replay_k=2 matters twice here: (1) it parks the shards the BOOTSTRAP
    # sweep consumes into the reservoir instead of deleting them (without
    # replay, bootstrap eats the whole bank and the loop starves), and (2) it
    # routes the main loop through the replay path with a dead producer.
    reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=train_dir, stable_for_seconds=0.0,
        poll_interval=0.05, watchdog_timeout=30.0,
        replay_k=2, replay_reservoir_gb=1.0,
    )
    val_reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=val_dir, stable_for_seconds=0.0,
        poll_interval=0.05, watchdog_timeout=0.3,   # dry -> fast TimeoutError
    )

    from simreturn.training.config import TrainConfig
    from simreturn.training.loop import train

    cfg = TrainConfig(
        data_root=str(tmp_path), save_dir=str(tmp_path / "checkpoints"),
        online_mode=True,
        num_steps=3, batch_size=8, n_bootstrap=8,
        log_every=1, checkpoint_every=10**9,
        validation_every=1, val_n_batches=1, save_best_checkpoint=False,
        posterior_check_every=0,
        embedder_cls_name="GlobalUNet1DEmbedder",
        embedder_kwargs={"channels": (4, 8)},
        token_dim=8, condition_token_dim=4, time_embedding_dim=8,
        num_heads=1, num_layers=1, attn_size=4, widening_factor=1,
    )

    # Must NOT raise: every validation hits the dry val stream (the first pays
    # the 0.3s watchdog, later ones fast-skip via the ready-paths peek).
    ckpt = train(cfg, reader, md, val_reader=val_reader)
    assert ckpt.step == 3

    rows = [json.loads(l) for l in
            (tmp_path / "checkpoints" / "training_history.jsonl").read_text().splitlines()]
    assert any(r.get("val_skipped") == 1 for r in rows)
    assert not any("val_loss" in r for r in rows)

    # The loop-exit handshake fired even though validation never succeeded.
    done = json.loads((tmp_path / TRAINING_DONE_SENTINEL).read_text())
    assert done["step"] == 3 and done["stopped_early"] is False
