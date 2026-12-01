"""CPU-safe online-mode tests: reader, trainer wiring, seed invariants.

These import ONLY x64-clean modules (data.shards, core.*, cli.train), so they
do not flip `jax_enable_x64` and are safe to run in the shared CPU sweep. Tests
that touch the simulator side (offline_writer / online_producer, which enable
x64 at import) live in the backgrounds-marked `test_online_producer.py`.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from simreturn.core.contracts import DatasetShard
from simreturn.core.parameters import default_schema
from simreturn.core.priors import sample_prior
from simreturn.data.shards import OnlineTmpfsShardReader


def _write_shard(d, idx: int, n: int = 4, theta_dim: int = 3, n_cg: int = 5) -> None:
    d.mkdir(parents=True, exist_ok=True)
    DatasetShard(
        theta=np.zeros((n, theta_dim), dtype=np.float32),
        x=np.arange(n * n_cg, dtype=np.float32).reshape(n, n_cg),
        seed=idx, channel="X", p_glitch_applied=0.0,
    ).save(d / f"{idx:06d}.npz")


# --- OnlineTmpfsShardReader -------------------------------------------------

def test_reader_uses_explicit_shard_dir_and_deletes(tmp_path):
    stream = tmp_path / "stream" / "train"
    _write_shard(stream, 0)
    _write_shard(stream, 1)
    reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=stream, stable_for_seconds=0.0, watchdog_timeout=5.0,
    )
    batch = next(reader.iter_batches(batch_size=8))  # 2 shards * 4 rows
    assert batch["theta"].shape[0] == 8
    assert list(stream.glob("*.npz")) == []  # deleted after read
    assert reader.total_shards_consumed == 2
    assert reader.total_samples_consumed == 8


def test_reader_ignores_val_and_test_subdirs(tmp_path):
    stream = tmp_path / "stream" / "train"
    _write_shard(stream, 0)
    _write_shard(stream / "val", 0)     # sibling subdir, must be ignored
    _write_shard(stream / "test", 0)
    reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=stream, stable_for_seconds=0.0, watchdog_timeout=5.0,
    )
    next(reader.iter_batches(batch_size=4))
    assert list(stream.glob("*.npz")) == []
    assert (stream / "val" / "000000.npz").exists()
    assert (stream / "test" / "000000.npz").exists()


def test_atomic_publish_via_tmp_subdir(tmp_path):
    """Producer atomic publish: save to <stream>/.tmp/<idx>.npz then os.replace
    into <stream>/<idx>.npz. np.savez appends `.npz` to a name without it, so a
    `<idx>.npz.partial` temp would become `<idx>.npz.partial.npz` and os.replace
    would fail. The temp name ends in `.npz` (numpy-safe) and lives in
    a `.tmp/` subdir the reader's non-recursive glob ignores."""
    import os
    stream = tmp_path / "stream" / "train"
    tmp_dir = stream / ".tmp"
    tmp_dir.mkdir(parents=True)
    tmp = tmp_dir / "000000.npz"
    DatasetShard(
        theta=np.zeros((2, 3), dtype=np.float32), x=np.zeros((2, 5), dtype=np.float32),
        seed=0, channel="X", p_glitch_applied=0.0,
    ).save(tmp)
    assert tmp.exists()                              # numpy did NOT append .npz
    assert not (tmp_dir / "000000.npz.npz").exists()
    os.replace(tmp, stream / "000000.npz")           # atomic publish
    assert (stream / "000000.npz").exists() and not tmp.exists()
    reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=stream, stable_for_seconds=0.0, watchdog_timeout=5.0)
    batch = next(reader.iter_batches(batch_size=2))  # reader reads it, ignores .tmp/
    assert batch["theta"].shape[0] == 2
    assert list(stream.glob("*.npz")) == []          # consumed (deleted)


def test_reader_watchdog_times_out_on_empty_dir(tmp_path):
    reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=tmp_path / "empty", poll_interval=0.01, watchdog_timeout=0.2,
    )
    with pytest.raises(TimeoutError):
        next(reader.iter_batches(batch_size=4))
    assert reader._interval_starvation_s > 0.0


def test_pop_stats_resets_interval(tmp_path):
    stream = tmp_path / "stream"
    _write_shard(stream, 0)
    reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=stream, stable_for_seconds=0.0, watchdog_timeout=5.0,
    )
    next(reader.iter_batches(batch_size=4))
    s1 = reader.pop_stats()
    assert s1["shards"] == 1 and s1["samples"] == 4
    assert 0.0 <= s1["starvation_frac"] <= 1.0
    s2 = reader.pop_stats()  # nothing consumed since
    assert s2["shards"] == 0 and s2["samples"] == 0


# --- bounded replay ----------------------------------------------------------

def _replay_reader(tmp_path, stream, **kw):
    return OnlineTmpfsShardReader(
        tmp_path, shard_dir=stream, stable_for_seconds=0.0,
        poll_interval=0.01, watchdog_timeout=kw.pop("watchdog_timeout", 0.5), **kw,
    )


def test_replay_fresh_first_k_cap_then_drain_then_die(tmp_path):
    """k=2: fresh read parks the shard in the reservoir (use #1), the replay
    re-serves it once (use #2 = k -> deleted), then exhaustion raises via the
    watchdog (drain-then-die)."""
    stream = tmp_path / "stream" / "train"
    _write_shard(stream, 0)
    reader = _replay_reader(tmp_path, stream, replay_k=2)
    it = reader.iter_batches(batch_size=4, rng=np.random.default_rng(0))

    b1 = next(it)                                    # fresh (use #1)
    assert reader.total_shards_consumed == 1
    reservoir = stream / ".reservoir"
    assert [p.name for p in reservoir.glob("*.npz")] == ["000000.npz"]  # parked
    assert list(stream.glob("*.npz")) == []          # gone from the fresh dir

    b2 = next(it)                                    # replay (use #2 == k)
    assert reader.total_replay_uses == 1
    assert reader.total_replay_samples == 4
    assert list(reservoir.glob("*.npz")) == []       # deleted at k-th use
    # Same underlying samples (possibly permuted within the batch).
    np.testing.assert_array_equal(np.sort(b1["x"], axis=0), np.sort(b2["x"], axis=0))

    stats = reader.pop_stats()
    assert stats["shards"] == 1 and stats["replay_uses"] == 1
    assert stats["replay_frac"] == pytest.approx(0.5)  # 4 fresh + 4 replayed samples
    assert stats["reservoir_shards"] == 0

    with pytest.raises(TimeoutError, match="replay reservoir exhausted"):
        next(it)                                     # fresh empty + reservoir dry


def test_replay_reservoir_byte_eviction_oldest_first(tmp_path):
    stream = tmp_path / "stream" / "train"
    _write_shard(stream, 0)
    _write_shard(stream, 1)
    shard_bytes = (stream / "000000.npz").stat().st_size
    cap_gb = (1.5 * shard_bytes) / 1024**3           # room for ONE shard only
    reader = _replay_reader(tmp_path, stream, replay_k=5, replay_reservoir_gb=cap_gb)
    next(reader.iter_batches(batch_size=8, rng=np.random.default_rng(0)))  # both shards
    reservoir = stream / ".reservoir"
    assert [p.name for p in reservoir.glob("*.npz")] == ["000001.npz"]  # oldest evicted
    assert reader.total_evicted_shards == 1
    assert reader._reservoir_bytes <= int(1.5 * shard_bytes)


def test_replay_adopts_leftover_reservoir(tmp_path):
    """A trainer restart re-adopts reservoir leftovers (conservatively at one
    prior use), so banked shards survive a resume."""
    stream = tmp_path / "stream" / "train"
    _write_shard(stream / ".reservoir", 7)
    reader = _replay_reader(tmp_path, stream, replay_k=2)
    assert len(reader._reservoir) == 1
    b = next(reader.iter_batches(batch_size=4, rng=np.random.default_rng(0)))
    assert b["theta"].shape[0] == 4
    assert reader.total_replay_uses == 1
    assert list((stream / ".reservoir").glob("*.npz")) == []  # use #2 of 2 -> deleted


def test_replay_disabled_creates_no_reservoir(tmp_path):
    stream = tmp_path / "stream" / "train"
    _write_shard(stream, 0)
    reader = _replay_reader(tmp_path, stream, watchdog_timeout=5.0)  # default replay_k=1
    next(reader.iter_batches(batch_size=4))
    assert not (stream / ".reservoir").exists()
    stats = reader.pop_stats()
    assert stats["replay_uses"] == 0 and stats["replay_frac"] == 0.0


def test_replay_k_requires_positive_reservoir(tmp_path):
    with pytest.raises(ValueError, match="replay_reservoir_gb"):
        OnlineTmpfsShardReader(tmp_path, replay_k=2, replay_reservoir_gb=0.0)
    with pytest.raises(ValueError, match="replay_k"):
        OnlineTmpfsShardReader(tmp_path, replay_k=0)


# --- no-reuse seed invariant (the producer's per-shard indexed RNG) ---------

def test_per_shard_indexed_streams_never_overlap():
    """Different stream bases / indices give independent draws; same index is
    deterministic. This is the invariant behind the producer's no-reuse +
    crash-safe-resume guarantee (it uses np.random.SeedSequence([base, tag, i]))."""
    schema = default_schema(n_spline_oms=2, n_spline_tm=2)
    train_base, val_base = 1_000_003, 2_000_029  # disjoint large bases

    def draw(base, idx):
        rng = np.random.default_rng(np.random.SeedSequence([base, 0, idx]))
        return sample_prior(schema, 4, rng)

    assert not np.allclose(draw(train_base, 0), draw(val_base, 0))   # no train/val leak
    assert not np.allclose(draw(train_base, 0), draw(train_base, 1))  # no within-stream reuse
    np.testing.assert_array_equal(draw(train_base, 7), draw(train_base, 7))  # resume-safe


# --- trainer-side dual-reader construction (cli.train is x64-clean) ---------

def _online_tcfg(tmp_path, stream, **kw):
    from simreturn.training.config import TrainConfig
    return TrainConfig(
        data_root=str(tmp_path), online_mode=True,
        online_stream_root=str(stream), online_setup_timeout=kw.pop("timeout", 5.0),
        validation_every=kw.pop("validation_every", 500), **kw,
    )


def test_build_online_readers_enables_val_when_sentinel_says_so(tmp_path):
    from simreturn.cli.train import _build_online_readers
    stream = tmp_path / "stream"
    (stream / "train").mkdir(parents=True)
    (stream / "val").mkdir(parents=True)
    (tmp_path / ".online_setup_done").write_text(json.dumps({"ready": True, "val": True}))
    reader, val_reader = _build_online_readers(_online_tcfg(tmp_path, stream))
    assert reader.shard_dir == stream / "train"
    assert val_reader is not None and val_reader.shard_dir == stream / "val"


def test_build_online_readers_raises_when_val_wanted_but_absent(tmp_path):
    """Missing validation is fatal, not silently disabled.

    Train config wants validation (`online_val_stream` defaults True) but the
    producer declared no val stream, i.e. the sim config left `online.val_fraction`
    at 0. Degrading here with a single printed line means a whole run with no
    validation and a `checkpoint_best` selected on the raw single-batch train loss.
    Failing in the first seconds instead of after a full GPU run is the entire
    point.
    """
    from simreturn.cli.train import _build_online_readers
    stream = tmp_path / "stream"
    (stream / "train").mkdir(parents=True)
    (tmp_path / ".online_setup_done").write_text(json.dumps({"ready": True, "val": False}))
    with pytest.raises(RuntimeError, match="val_fraction"):
        _build_online_readers(_online_tcfg(tmp_path, stream))


def test_build_online_readers_allows_explicit_no_validation(tmp_path):
    """Opting out deliberately is still allowed: `online.val_stream: false`.

    Then `save_best_checkpoint` is understood to mean the train-loss proxy and no
    one is misled about what `checkpoint_best` was selected on.
    """
    from simreturn.cli.train import _build_online_readers
    stream = tmp_path / "stream"
    (stream / "train").mkdir(parents=True)
    (tmp_path / ".online_setup_done").write_text(json.dumps({"ready": True, "val": False}))
    reader, val_reader = _build_online_readers(
        _online_tcfg(tmp_path, stream, online_val_stream=False)
    )
    assert reader.shard_dir == stream / "train"
    assert val_reader is None


def test_build_online_readers_allows_validation_every_zero(tmp_path):
    """`validation_every: 0` is also an explicit opt-out and must not raise."""
    from simreturn.cli.train import _build_online_readers
    stream = tmp_path / "stream"
    (stream / "train").mkdir(parents=True)
    (tmp_path / ".online_setup_done").write_text(json.dumps({"ready": True, "val": False}))
    _, val_reader = _build_online_readers(
        _online_tcfg(tmp_path, stream, validation_every=0)
    )
    assert val_reader is None


def test_build_online_readers_times_out_without_sentinel(tmp_path):
    from simreturn.cli.train import _build_online_readers
    with pytest.raises(TimeoutError):
        _build_online_readers(_online_tcfg(tmp_path, tmp_path / "stream", timeout=0.5))


def test_build_online_readers_replay_is_train_stream_only(tmp_path):
    """replay_k applies to the TRAIN reader; the val stream must stay strictly
    never-repeating regardless of the knob."""
    from simreturn.cli.train import _build_online_readers
    stream = tmp_path / "stream"
    (stream / "train").mkdir(parents=True)
    (stream / "val").mkdir(parents=True)
    (tmp_path / ".online_setup_done").write_text(json.dumps({"ready": True, "val": True}))
    tcfg = _online_tcfg(
        tmp_path, stream, online_replay_k=3, online_replay_reservoir_gb=1.0,
    )
    reader, val_reader = _build_online_readers(tcfg)
    assert reader.replay_enabled and reader.replay_k == 3
    assert reader.reservoir_cap_bytes == int(1.0 * 1024**3)
    assert val_reader is not None and not val_reader.replay_enabled


def test_train_config_parses_replay_knobs():
    from simreturn.cli.train import _build_train_config
    tcfg = _build_train_config({
        "data_root": "runs/x",
        "training": {"online_mode": True,
                     "online": {"replay_k": 3, "replay_reservoir_gb": 1.5}},
    })
    assert tcfg.online_replay_k == 3
    assert tcfg.online_replay_reservoir_gb == 1.5
    # Defaults: replay off.
    tcfg0 = _build_train_config({"data_root": "runs/x", "training": {}})
    assert tcfg0.online_replay_k == 1


def test_training_done_sentinel_constant_is_shared():
    """The trainer-side loop and the producer must agree on the sentinel name
    WITHOUT the trainer importing simulator modules (x64 side effect)."""
    from simreturn.data.shards import TRAINING_DONE_SENTINEL
    assert TRAINING_DONE_SENTINEL == ".training_done"


# --- reader edge cases --------------------------------------------------------

def test_max_acquire_shards_caps_per_pass(tmp_path):
    """B3: the reader must not gulp the whole bank into host RAM; per pass it
    acquires at most max_acquire_shards and leaves the rest in the bank."""
    stream = tmp_path / "stream" / "train"
    for i in range(5):
        _write_shard(stream, i)
    reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=stream, stable_for_seconds=0.0, watchdog_timeout=5.0,
        max_acquire_shards=2,
    )
    batch = next(reader.iter_batches(batch_size=8))  # exactly 2 shards' worth
    assert batch["theta"].shape[0] == 8
    assert reader.total_shards_consumed == 2
    assert len(list(stream.glob("*.npz"))) == 3      # bank NOT drained


def test_val_style_on_demand_acquisition_leaves_stream_intact(tmp_path):
    """B2: with a 1-shard cap (the val-reader setting from cli.train), taking
    one batch consumes exactly one shard; nothing is deleted unread."""
    stream = tmp_path / "stream" / "val"
    for i in range(3):
        _write_shard(stream, i)
    reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=stream, stable_for_seconds=0.0, watchdog_timeout=5.0,
        max_acquire_shards=1,
    )
    batch = next(reader.iter_batches(batch_size=4))
    assert batch["theta"].shape[0] == 4
    assert reader.total_shards_consumed == 1
    assert len(list(stream.glob("*.npz"))) == 2


def test_uncapped_reader_keeps_gulp_behaviour(tmp_path):
    stream = tmp_path / "stream" / "train"
    for i in range(4):
        _write_shard(stream, i)
    reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=stream, stable_for_seconds=0.0, watchdog_timeout=5.0,
        max_acquire_shards=None,
    )
    next(reader.iter_batches(batch_size=4))
    # Uncapped: ALL ready shards are pulled off the bank in one pass (the
    # consumption counters lag until each pooled shard is walked, so assert
    # on the bank state, not the counter).
    assert list(stream.glob("*.npz")) == []


def test_watchdog_not_aged_by_consumer_away_time(tmp_path):
    """B4: time the CONSUMER spends away between batches (probe bursts) must
    not count against producer liveness. After an away-gap longer than the
    watchdog timeout, the reader must still poll for a full timeout before
    raising (pre-fix it raised on the first dry poll)."""
    import time

    stream = tmp_path / "stream" / "train"
    _write_shard(stream, 0)
    timeout = 0.6
    reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=stream, stable_for_seconds=0.0,
        poll_interval=0.01, watchdog_timeout=timeout,
    )
    it = reader.iter_batches(batch_size=4)
    next(it)                       # consume the only shard
    time.sleep(1.2 * timeout)      # consumer away longer than the timeout
    t0 = time.time()
    with pytest.raises(TimeoutError):
        next(it)                   # empty stream: should wait ~timeout, then raise
    waited = time.time() - t0
    assert waited >= 0.5 * timeout, f"watchdog fired after only {waited:.3f}s"
