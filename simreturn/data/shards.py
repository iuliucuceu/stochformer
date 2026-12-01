"""Shard readers, offline and online (tmpfs), with a shared iterator API.

Every shard is a `DatasetShard` npz on disk (see core/contracts.py). A
ShardReader exposes:

  - `iter_batches(batch_size) -> Iterator[dict]`: infinite or finite iterator
    yielding `{"theta": (B, d), "x": (B, ...)}` batches (plus `presence` /
    `z_amp` when the shards carry them), numpy-native.
  - `bootstrap(n) -> dict`: convenience to grab `n` samples up-front for
    z-score stats / reference-psd computation.

The offline reader scans a directory for `*.npz` files and pools samples
from them (with optional shuffling). The online reader watches a tmpfs
directory, consumes shards as they arrive, and deletes them after read (or
moves them to a bounded replay reservoir) so disk usage stays bounded. The
producer is a separate process; see `simulator/online_producer.py`.

`cli/train.py` picks the reader from the config (`online_mode`); the trainer
iterates through the `ShardReader` interface and reads the online reader's
throughput stats (`pop_stats`) when the reader has them.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

import numpy as np

from ..core.contracts import DatasetShard

# Trainer -> producer handshake: the trainer atomically writes
# `<data_root>/.training_done` the moment its training loop exits (BEFORE the
# final checkpoint and the end-of-training diagnostics, which can run for hours);
# the producer polls for it and shuts down cleanly instead of idling at a full
# buffer. Lives here (not in simulator/online_producer.py) because this module is
# x64-clean: the training CLI must never import simulator modules (they flip
# jax_enable_x64, which corrupts haiku's Conv1D init dtype in the trainer process).
TRAINING_DONE_SENTINEL = ".training_done"



# `z_amp` (the amplitude layout's fine-grid block) is an ARRAY THE TRAINER NEEDS,
# not metadata, so the readers must carry it alongside `x`: a reader that
# silently dropped it would train the amplitude layout on the pooled block and
# nothing downstream would notice. `presence` rides along for the same reason,
# even though the training shards carry it all-True (the gap pattern is a
# training-time augmentation): a gapped shard set must not require a reader
# change.
#
# Both are OPTIONAL: the key appears in a batch only when the shards carry it,
# so a pooled-layout consumer sees exactly the {theta, x} dict.
_OPTIONAL_SHARD_ARRAYS: tuple[str, ...] = ("presence", "z_amp")


def _optional_arrays(shard) -> dict:
    """`{name: array}` for whichever optional arrays this shard carries."""
    return {
        name: arr
        for name in _OPTIONAL_SHARD_ARRAYS
        if (arr := getattr(shard, name, None)) is not None
    }


class ShardReader(ABC):
    @abstractmethod
    def iter_batches(self, batch_size: int, rng: np.random.Generator | None = None) -> Iterator[dict]:
        ...

    def bootstrap(self, n: int) -> dict:
        """Collect up to `n` samples into a single {theta, x} dict."""
        theta_chunks: list[np.ndarray] = []
        x_chunks: list[np.ndarray] = []
        extra_chunks: dict[str, list[np.ndarray]] = {}
        gathered = 0
        for batch in self.iter_batches(batch_size=min(n, 1024)):
            theta_chunks.append(batch["theta"])
            x_chunks.append(batch["x"])
            for name in _OPTIONAL_SHARD_ARRAYS:
                if name in batch:
                    extra_chunks.setdefault(name, []).append(batch[name])
            gathered += batch["theta"].shape[0]
            if gathered >= n:
                break
        theta = np.concatenate(theta_chunks, axis=0)[:n]
        x = np.concatenate(x_chunks, axis=0)[:n]
        out = {"theta": theta, "x": x}
        for name, chunks in extra_chunks.items():
            out[name] = np.concatenate(chunks, axis=0)[:n]
        return out


class OfflineShardReader(ShardReader):
    """Reads shards from `<root>/shards/<split>/*.npz`.

    `paths` (optional) overrides the directory glob. Used by
    `train_val_split` to build two readers backed by disjoint subsets of
    the same shard list without re-discovering on disk.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        shuffle: bool = True,
        repeat: bool = True,
        paths: list[Path] | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.shuffle = shuffle
        self.repeat = repeat
        if paths is not None:
            self._shard_paths = [Path(p) for p in paths]
        else:
            self._shard_paths = self._discover()
        if not self._shard_paths:
            raise FileNotFoundError(f"No shards found in {self.root / 'shards' / split}/")

    def _discover(self) -> list[Path]:
        shard_dir = self.root / "shards" / self.split
        return sorted(shard_dir.glob("*.npz"))

    def train_val_split(
        self, fraction: float
    ) -> tuple["OfflineShardReader", "OfflineShardReader"]:
        """Carve off the first `max(1, int(fraction * N))` shards as val.

        Returns `(train_reader, val_reader)` over disjoint shard subsets of
        the same on-disk dataset. Sidecars (`zscore_stats.npz`,
        `ref_log_psd.npy`, `metadata.json`) live at `<root>/` so both
        readers naturally share preprocessing.

        The first `n_val` samples are validation, the rest training
        (`data_val = joint_data[:n_val]` / `data_train = joint_data[n_val:]`).
        Shards are sorted alphabetically by filename → first shards
        correspond to the first samples written by the simulator.
        """
        if not (0.0 < fraction < 1.0):
            raise ValueError(f"fraction must be in (0, 1), got {fraction}")
        n = len(self._shard_paths)
        n_val = max(1, int(fraction * n))
        if n_val >= n:
            raise ValueError(
                f"validation_fraction={fraction} would consume all "
                f"{n} shards; reduce fraction or generate more shards."
            )
        val_paths = self._shard_paths[:n_val]
        train_paths = self._shard_paths[n_val:]
        train_reader = OfflineShardReader(
            self.root, self.split, self.shuffle, self.repeat, paths=train_paths,
        )
        val_reader = OfflineShardReader(
            self.root, self.split, self.shuffle, self.repeat, paths=val_paths,
        )
        return train_reader, val_reader

    def iter_batches(self, batch_size: int, rng: np.random.Generator | None = None) -> Iterator[dict]:
        rng = rng or np.random.default_rng()
        while True:
            order = list(range(len(self._shard_paths)))
            if self.shuffle:
                rng.shuffle(order)

            pool_theta: list[np.ndarray] = []
            pool_x: list[np.ndarray] = []
            pool_extra: dict[str, list[np.ndarray]] = {}
            pool_size = 0
            yielded = False
            for idx in order:
                shard = DatasetShard.load(self._shard_paths[idx])
                pool_theta.append(shard.theta)
                pool_x.append(shard.x)
                for name, arr in _optional_arrays(shard).items():
                    pool_extra.setdefault(name, []).append(arr)
                pool_size += shard.theta.shape[0]
                while pool_size >= batch_size:
                    theta = np.concatenate(pool_theta, axis=0)
                    x = np.concatenate(pool_x, axis=0)
                    extra = {k: np.concatenate(v, axis=0) for k, v in pool_extra.items()}
                    if self.shuffle:
                        perm = rng.permutation(theta.shape[0])
                        theta, x = theta[perm], x[perm]
                        extra = {k: v[perm] for k, v in extra.items()}
                    yield {
                        "theta": theta[:batch_size], "x": x[:batch_size],
                        **{k: v[:batch_size] for k, v in extra.items()},
                    }
                    yielded = True
                    pool_theta = [theta[batch_size:]]
                    pool_x = [x[batch_size:]]
                    pool_extra = {k: [v[batch_size:]] for k, v in extra.items()}
                    pool_size = pool_theta[0].shape[0]
            if not self.repeat:
                # Flush any remainder as a final smaller batch.
                if pool_size > 0:
                    yield {
                        "theta": np.concatenate(pool_theta, axis=0),
                        "x": np.concatenate(pool_x, axis=0),
                        **{
                            k: np.concatenate(v, axis=0)
                            for k, v in pool_extra.items()
                        },
                    }
                return
            # The pool restarts every pass, so a pass that yields no batch means
            # every later pass yields none either: refuse instead of spinning.
            if not yielded:
                raise ValueError(
                    f"{len(self._shard_paths)} shard(s) in {self.root / 'shards' / self.split} "
                    f"hold {pool_size} samples, fewer than one batch of {batch_size}, so a "
                    "repeating reader would never yield one. Simulate more samples, or "
                    "lower the batch: `training.batch_size` for training, "
                    "`training.n_bootstrap` for the start-up bootstrap (its batch is "
                    "min(n_bootstrap, 1024))."
                )


class OnlineTmpfsShardReader(ShardReader):
    """Consumes shards from a tmpfs directory produced by an online producer.

    Shards are read with atomic-rename semantics: the producer writes
    `name.npz.partial` then renames to `name.npz`. We only read files that
    match `*.npz` and are older than `stable_for_seconds` (default 0.5s) to
    avoid racing with a partial file. After successful read the shard file
    is unlinked. The `*.npz` glob is NON-recursive, so sibling subdirectories
    (e.g. a `val/` or `test/` split that a setup phase wrote) are never seen.

    A `watchdog_timeout` triggers an error if no new shard has appeared in
    that many seconds; the trainer uses it to detect a stalled producer.

    `shard_dir` (optional) overrides where shards are read from. When given,
    that directory is used verbatim (this is the node-local tmpfs stream dir,
    decoupled from the persistent `root`); otherwise `root/shards` is used for
    backward compatibility.

    Throughput accounting: the reader tracks consumed shards/samples and the
    wall time spent STARVED (polling with nothing ready) so the trainer can
    emit balance telemetry. `pop_stats()` returns the deltas since the last
    call and resets the interval accumulators.

    Bounded replay (opt-in via `replay_k > 1`): instead of unlinking
    a consumed fresh shard, the reader MOVES it into `<shard_dir>/.reservoir/`
    (same tmpfs, atomic rename, invisible to the non-recursive fresh glob).
    Batches are FRESH-FIRST: the reservoir is drawn from (uniformly at random
    among eligible shards) only when no fresh shard is ready. Each shard is
    used at most `replay_k` times TOTAL (the fresh read counts as use #1) and
    is deleted at its k-th use; independently, whenever the reservoir exceeds
    `replay_reservoir_gb` the OLDEST shards are evicted (deleted) first, so
    storage stays bounded even under sustained producer shortfall. With the
    default `replay_k=1` behaviour is bit-identical to the pure
    consume-and-delete reader (no reservoir dir is ever created); the val
    stream must keep the default so validation stays strictly never-repeating.
    The producer-liveness watchdog counts from the last FRESH shard, so a dead
    producer lets the trainer drain the bank + reservoir and only then raises
    (drain-then-die).
    """

    def __init__(
        self,
        root: str | Path,
        poll_interval: float = 0.1,
        stable_for_seconds: float = 0.5,
        watchdog_timeout: float = 120.0,
        shard_dir: str | Path | None = None,
        replay_k: int = 1,
        replay_reservoir_gb: float = 32.0,
        max_acquire_shards: int | None = 8,
    ) -> None:
        self.root = Path(root)
        self.shard_dir = Path(shard_dir) if shard_dir is not None else self.root / "shards"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.poll_interval = float(poll_interval)
        self.stable_for_seconds = float(stable_for_seconds)
        self.watchdog_timeout = float(watchdog_timeout)
        # Per-pass cap on FRESH shard acquisition inside `iter_batches`. Without
        # it a pass loads EVERY ready shard before yielding a batch, so a large
        # byte-capped tmpfs bank can be materialised as numpy arrays in host RAM
        # all at once. The loop comes back for more once the pool drains, so
        # throughput is unaffected. None disables the cap.
        self.max_acquire_shards = (
            None if max_acquire_shards is None else max(1, int(max_acquire_shards))
        )
        if int(replay_k) < 1:
            raise ValueError(f"replay_k must be >= 1 (1 disables replay), got {replay_k}")
        if float(replay_reservoir_gb) <= 0.0 and int(replay_k) > 1:
            raise ValueError(
                f"replay_k={replay_k} needs a positive replay_reservoir_gb "
                f"(got {replay_reservoir_gb})."
            )
        self.replay_k = int(replay_k)
        self.replay_enabled = self.replay_k > 1
        self.reservoir_cap_bytes = int(float(replay_reservoir_gb) * 1024**3)
        self.reservoir_dir = self.shard_dir / ".reservoir"
        # path -> [uses_so_far, size_bytes]; dict insertion order = arrival
        # order, which is what oldest-first eviction pops.
        self._reservoir: dict[Path, list[int]] = {}
        self._reservoir_bytes = 0
        if self.replay_enabled:
            self.reservoir_dir.mkdir(parents=True, exist_ok=True)
            # Adopt leftovers from an interrupted run (conservative: count the
            # unknown prior uses as 1, i.e. k-1 replays left).
            for p in sorted(self.reservoir_dir.glob("*.npz")):
                try:
                    size = p.stat().st_size
                except OSError:
                    continue
                self._reservoir[p] = [1, int(size)]
                self._reservoir_bytes += int(size)
            self._evict_over_cap()
        # Lifetime + interval throughput counters (see `pop_stats`).
        self.total_shards_consumed = 0
        self.total_samples_consumed = 0
        self.total_replay_uses = 0
        self.total_replay_samples = 0
        self.total_evicted_shards = 0
        self._interval_shards = 0
        self._interval_samples = 0
        self._interval_replay_uses = 0
        self._interval_replay_samples = 0
        self._interval_evicted = 0
        self._interval_starvation_s = 0.0
        self._interval_read_s = 0.0     # time in DatasetShard.load (deserialize) ...
        self._last_pop_time = time.time()
        self.last_wait_seconds = 0.0

    def pop_stats(self) -> dict:
        """Return + reset throughput stats accumulated since the last call.

        Keys: `shards`, `samples` (fresh, consumed this interval),
        `starvation_s` (wall time blocked waiting for shards), `read_s` (time in
        `DatasetShard.load`), `wall_s` (interval length), `consume_rate_shards_s`,
        `starvation_frac` (idle fraction of the interval), `read_frac`, `pending`
        (`*.npz` files waiting in the stream dir), and the replay counters
        `replay_uses`, `replay_samples`, `replay_frac`, `evicted_shards`,
        `reservoir_shards`, `reservoir_mb` (all zero when replay is disabled).
        Safe to call from the trainer's periodic logging block.
        """
        now = time.time()
        wall = max(now - self._last_pop_time, 1e-9)
        n_samples_total = self._interval_samples + self._interval_replay_samples
        stats = {
            "shards": int(self._interval_shards),
            "samples": int(self._interval_samples),
            "starvation_s": float(self._interval_starvation_s),
            "read_s": float(self._interval_read_s),
            "wall_s": float(wall),
            "consume_rate_shards_s": float(self._interval_shards) / wall,
            "starvation_frac": min(1.0, float(self._interval_starvation_s) / wall),
            "read_frac": min(1.0, float(self._interval_read_s) / wall),
            "pending": len(list(self.shard_dir.glob("*.npz"))),
            # Replay accounting (all zero when replay is disabled).
            "replay_uses": int(self._interval_replay_uses),
            "replay_samples": int(self._interval_replay_samples),
            "replay_frac": (
                float(self._interval_replay_samples) / n_samples_total
                if n_samples_total > 0 else 0.0
            ),
            "evicted_shards": int(self._interval_evicted),
            "reservoir_shards": len(self._reservoir),
            "reservoir_mb": self._reservoir_bytes / (1024.0 * 1024.0),
        }
        self._interval_shards = 0
        self._interval_samples = 0
        self._interval_replay_uses = 0
        self._interval_replay_samples = 0
        self._interval_evicted = 0
        self._interval_starvation_s = 0.0
        self._interval_read_s = 0.0
        self._last_pop_time = now
        return stats

    # --- replay reservoir internals (no-ops when replay_k == 1) -----------

    def _evict_over_cap(self) -> None:
        """Delete OLDEST reservoir shards until under the byte cap."""
        while self._reservoir_bytes > self.reservoir_cap_bytes and self._reservoir:
            path, (_uses, size) = next(iter(self._reservoir.items()))
            del self._reservoir[path]
            self._reservoir_bytes -= size
            self._interval_evicted += 1
            self.total_evicted_shards += 1
            try:
                os.unlink(path)
            except OSError:
                pass

    def _retire_fresh(self, path: Path) -> None:
        """Retire a consumed fresh shard: into the reservoir, or delete."""
        if not self.replay_enabled:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            return
        dest = self.reservoir_dir / path.name
        try:
            size = path.stat().st_size
            os.replace(path, dest)
        except OSError:
            return
        self._reservoir[dest] = [1, int(size)]
        self._reservoir_bytes += int(size)
        self._evict_over_cap()

    def _draw_replay(self, rng: np.random.Generator) -> DatasetShard | None:
        """Load one reservoir shard with uses < k (uniform among eligible).

        Increments its use count; deletes it at the k-th use. Returns None
        when the reservoir is exhausted (empty or everything at k uses).
        """
        eligible = [p for p, (uses, _s) in self._reservoir.items() if uses < self.replay_k]
        while eligible:
            path = eligible.pop(int(rng.integers(len(eligible))))
            try:
                shard = DatasetShard.load(path)
            except Exception:
                _uses, size = self._reservoir.pop(path)
                self._reservoir_bytes -= size
                try:
                    os.unlink(path)
                except OSError:
                    pass
                continue
            self._reservoir[path][0] += 1
            if self._reservoir[path][0] >= self.replay_k:
                _uses, size = self._reservoir.pop(path)
                self._reservoir_bytes -= size
                try:
                    os.unlink(path)
                except OSError:
                    pass
            return shard
        return None

    def _ready_paths(self) -> list[Path]:
        now = time.time()
        out: list[Path] = []
        for p in sorted(self.shard_dir.glob("*.npz")):
            try:
                mtime = p.stat().st_mtime
            except FileNotFoundError:
                continue
            if now - mtime >= self.stable_for_seconds:
                out.append(p)
        return out

    def iter_batches(self, batch_size: int, rng: np.random.Generator | None = None) -> Iterator[dict]:
        rng = rng or np.random.default_rng()
        pool_theta: list[np.ndarray] = []
        pool_x: list[np.ndarray] = []
        pool_extra: dict[str, list[np.ndarray]] = {}
        pool_size = 0
        last_seen = time.time()
        wait_start: float | None = None
        while True:
            # Fresh-first: consume every ready fresh shard; fall back to the
            # replay reservoir only when none is ready; sleep only when the
            # reservoir is exhausted too. `last_seen` (the producer-liveness
            # watchdog clock) advances ONLY on fresh shards, so a dead producer
            # lets us drain the bank + reservoir and only then times out.
            acquired: list[tuple[DatasetShard, bool]] = []
            ready = self._ready_paths()
            if self.max_acquire_shards is not None:
                # Bound host RAM: take only what a few batches need; the rest
                # stays in the tmpfs bank (still counted by the producer's
                # byte-cap backpressure) until the next pass.
                ready = ready[: self.max_acquire_shards]
            if ready:
                for path in ready:
                    try:
                        _t_read0 = time.time()
                        shard = DatasetShard.load(path)
                        self._interval_read_s += time.time() - _t_read0
                    except Exception:
                        # A concurrent writer may have half-finished; try again later.
                        continue
                    self._retire_fresh(path)
                    acquired.append((shard, False))
                    last_seen = time.time()
            elif self.replay_enabled:
                _t_read0 = time.time()
                shard = self._draw_replay(rng)
                if shard is not None:
                    self._interval_read_s += time.time() - _t_read0
                    acquired.append((shard, True))

            if not acquired:
                if time.time() - last_seen > self.watchdog_timeout:
                    replay_note = (
                        " (replay reservoir exhausted too)" if self.replay_enabled else ""
                    )
                    raise TimeoutError(
                        f"No shards appeared in {self.shard_dir} within "
                        f"{self.watchdog_timeout}s{replay_note} — is the producer alive?"
                    )
                if wait_start is None:
                    wait_start = time.time()
                self._interval_starvation_s += self.poll_interval
                time.sleep(self.poll_interval)
                continue
            if wait_start is not None:
                self.last_wait_seconds = time.time() - wait_start
                wait_start = None

            for shard, is_replay in acquired:
                pool_theta.append(shard.theta)
                pool_x.append(shard.x)
                for _name, _arr in _optional_arrays(shard).items():
                    pool_extra.setdefault(_name, []).append(_arr)
                n_rows = int(shard.theta.shape[0])
                pool_size += n_rows
                if is_replay:
                    self.total_replay_uses += 1
                    self.total_replay_samples += n_rows
                    self._interval_replay_uses += 1
                    self._interval_replay_samples += n_rows
                else:
                    self.total_shards_consumed += 1
                    self.total_samples_consumed += n_rows
                    self._interval_shards += 1
                    self._interval_samples += n_rows
                while pool_size >= batch_size:
                    theta = np.concatenate(pool_theta, axis=0)
                    x = np.concatenate(pool_x, axis=0)
                    extra = {k: np.concatenate(v, axis=0) for k, v in pool_extra.items()}
                    perm = rng.permutation(theta.shape[0])
                    theta, x = theta[perm], x[perm]
                    extra = {k: v[perm] for k, v in extra.items()}
                    _t_yield = time.time()
                    yield {
                        "theta": theta[:batch_size], "x": x[:batch_size],
                        **{k: v[:batch_size] for k, v in extra.items()},
                    }
                    # Watchdog fairness: time the CONSUMER spent away between
                    # batches (validation, mini-SBC/TARP probes, corner plots:
                    # often over an hour) must not age the producer-liveness clock,
                    # or the first dry poll after a probe raises TimeoutError
                    # instantly even though the producer is healthy. Credit any
                    # away-gap beyond one poll interval back to `last_seen`.
                    _gap = time.time() - _t_yield
                    if _gap > self.poll_interval:
                        last_seen += _gap
                    pool_theta = [theta[batch_size:]]
                    pool_x = [x[batch_size:]]
                    pool_extra = {k: [v[batch_size:]] for k, v in extra.items()}
                    pool_size = pool_theta[0].shape[0]
