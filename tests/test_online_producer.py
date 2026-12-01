"""Online producer tests that touch the simulator side (backgrounds env).

`simreturn.simulator.offline_writer` / `online_producer` call
`jax.config.update("jax_enable_x64", True)` at import, which would break the
inference-side CPU sweep, so:
  - this whole module is `backgrounds`-marked (deselected from the CPU sweep), and
  - all simulator imports are LAZY (inside functions) so even CPU-sweep
    COLLECTION never flips x64.

Covers: the `pack_normalized_shard` bit-identical regression guard, the seed-offset
disjointness + collision guard, and an end-to-end two-phase producer -> consumer
roundtrip + resume.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

# core.* are x64-clean; safe at module top.
from simreturn.core import FreqGrid, SimulationMetadata, default_schema
from simreturn.core.metadata import NoiseConfig, PreprocessingConfig
from simreturn.core.priors import sample_prior

pytestmark = pytest.mark.backgrounds

_ORBITS_ROOT = Path(__file__).resolve().parent / "fixtures" / "orbits_legacy"


def _md(channels: str, n_cg: int, *, draw="fine_cholesky_coarse_grain"):
    return SimulationMetadata(
        schema=default_schema(n_spline_oms=2, n_spline_tm=2),
        freq=FreqGrid(1e-4, 5e-2, n_fine=200, n_cg=n_cg, t_obs_seconds=1e6),
        channels=channels,
        simulator_draw_method=draw,
        preprocessing=PreprocessingConfig(
            normalize_params=True, normalize_by_ref_psd=(channels == "X"),
            z_score_data=True, n_bootstrap=64, zscore_kind="moment",
        ),
    )


def _herm_pd(rng, B, n_cg):
    A = rng.standard_normal((B, n_cg, 3, 3)) + 1j * rng.standard_normal((B, n_cg, 3, 3))
    return (A @ np.conjugate(np.swapaxes(A, -1, -2)) + np.eye(3)[None, None] * 1e-2).astype(np.complex128)


# --- pack_normalized_shard bit-identical regression guard ------------------

def test_pack_single_channel_bit_identical():
    from simreturn.data.stats import ZScore
    from simreturn.simulator.offline_writer import (
        _per_token_node_id, _preprocess_joint, pack_normalized_shard,
    )
    md = _md("X", n_cg=5)
    theta_dim, n_cg = md.schema.theta_dim, md.freq.n_cg
    rng = np.random.default_rng(0)
    theta = sample_prior(md.schema, 6, rng).astype(np.float32)
    x = rng.standard_normal((6, n_cg)).astype(np.float32)
    ref = (rng.standard_normal(n_cg) * 0.1).astype(np.float32)

    joint = _preprocess_joint(theta, x, md, ref)
    node_id = _per_token_node_id(theta_dim, n_cg)
    zs = ZScore.from_data(joint, node_id, kind="moment")
    exp = zs(joint, node_id)

    gmask = np.ones((6, 1), dtype=bool)
    gparams = np.zeros((6, 1, 4), dtype=np.float32)
    shard = pack_normalized_shard(
        theta, x, md, ref_log_psd=ref, zs=zs, seed=3, split="train",
        glitch_mask=gmask, glitch_params=gparams,
    )
    np.testing.assert_array_equal(shard.theta, exp[:, :theta_dim].astype(np.float32))
    np.testing.assert_array_equal(shard.x, exp[:, theta_dim:].astype(np.float32))
    assert shard.data_layout == "periodogram_1ch" and shard.x.shape == (6, n_cg)
    assert shard.seed == 3 and shard.split == "train"
    assert shard.p_glitch_applied == md.glitch.effective_per_sample_probability(
        md.freq.t_obs_seconds
    )
    assert shard.glitch_mask is gmask and shard.glitch_params is gparams


def test_pack_xyz_bit_identical():
    from simreturn.data.stats import ZScore
    from simreturn.data.whitening import MatrixWhitening
    from simreturn.simulator.offline_writer import (
        _per_token_node_id_xyz, _preprocess_joint_xyz, pack_normalized_shard,
    )
    md = _md("XYZ", n_cg=4)
    theta_dim, n_cg = md.schema.theta_dim, md.freq.n_cg
    rng = np.random.default_rng(1)
    theta = sample_prior(md.schema, 6, rng).astype(np.float32)
    S = _herm_pd(rng, 6, n_cg)
    whitening = MatrixWhitening.from_C_noise_ref(
        np.tile(np.eye(3, dtype=np.complex128)[None], (n_cg, 1, 1)),
        np.linspace(1e-4, 5e-2, n_cg), np.zeros(4),
    )
    joint = _preprocess_joint_xyz(theta, S, md, whitening)
    node_id = _per_token_node_id_xyz(theta_dim, n_cg)
    zs = ZScore.from_data(joint, node_id, kind="robust")
    exp = zs(joint, node_id)

    shard = pack_normalized_shard(theta, S, md, whitening=whitening, zs=zs, seed=5, split="val")
    np.testing.assert_array_equal(shard.theta, exp[:, :theta_dim].astype(np.float32))
    np.testing.assert_array_equal(
        shard.x, exp[:, theta_dim:].astype(np.float32).reshape(6, 9, n_cg)
    )
    assert shard.data_layout == "matrix9_xyz" and shard.x.shape == (6, 9, n_cg)
    assert shard.split == "val"


def test_pack_requires_exactly_one_reference():
    from simreturn.data.stats import ZScore
    from simreturn.simulator.offline_writer import pack_normalized_shard
    md = _md("X", n_cg=3)
    theta = np.zeros((2, md.schema.theta_dim), dtype=np.float32)
    x = np.zeros((2, 3), dtype=np.float32)
    zs = ZScore(mean=np.zeros(md.schema.theta_dim + 1, dtype=np.float32),
                std=np.ones(md.schema.theta_dim + 1, dtype=np.float32), min_std=1e-2)
    with pytest.raises(ValueError):
        pack_normalized_shard(theta, x, md, zs=zs, seed=0)  # neither
    with pytest.raises(ValueError):
        pack_normalized_shard(theta, x, md, ref_log_psd=np.zeros(3, dtype=np.float32),
                              whitening=object(), zs=zs, seed=0)  # both


# --- seed offsets -----------------------------------------------------------

def test_default_offsets_disjoint():
    from simreturn.simulator.online_producer import (
        DEFAULT_TRAIN_SEED_OFFSET, DEFAULT_VAL_SEED_OFFSET, _OFFLINE_SEED_OFFSETS,
    )
    assert DEFAULT_TRAIN_SEED_OFFSET not in _OFFLINE_SEED_OFFSETS
    assert DEFAULT_VAL_SEED_OFFSET not in _OFFLINE_SEED_OFFSETS
    assert 0 not in (DEFAULT_TRAIN_SEED_OFFSET, DEFAULT_VAL_SEED_OFFSET)
    assert DEFAULT_TRAIN_SEED_OFFSET != DEFAULT_VAL_SEED_OFFSET


@pytest.mark.parametrize("bad", [0, 17, 31, 257, 1009, 4099, 7919])
def test_run_producer_rejects_colliding_offset(tmp_path, bad):
    from simreturn.simulator.online_producer import run_producer
    with pytest.raises(ValueError):  # guard fires before Phase A
        run_producer(tmp_path, _md("X", 4), train_seed_offset=bad, shard_size=4)


def test_run_producer_rejects_equal_offsets(tmp_path):
    from simreturn.simulator.online_producer import run_producer
    with pytest.raises(ValueError):
        run_producer(tmp_path, _md("X", 4), train_seed_offset=5, val_seed_offset=5, shard_size=4)


# --- end-to-end producer -> consumer roundtrip -----------------------------

def _e2e_md(n_cg=8, cross_channel_repr="linear"):
    """`cross_channel_repr` defaults to the PreprocessingConfig default so the
    pre-existing tests are unchanged; the integrity tests pass "coherence", the
    only layout that gate applies to."""
    return SimulationMetadata(
        schema=default_schema(),
        freq=FreqGrid(f_min=1e-4, f_max=1e-2, t_obs_seconds=1e4, n_fine=None, n_cg=n_cg),
        channels="XYZ",
        noise=NoiseConfig(kind="spline", n_coeffs=5, fixed_knots=True, spline_type="akima"),
        simulator_draw_method="direct_coarse_wishart",
        preprocessing=PreprocessingConfig(
            normalize_params=True, normalize_by_ref_psd=False,
            z_score_data=True, n_bootstrap=128,
            cross_channel_repr=cross_channel_repr,
        ),
    )


def test_online_producer_dual_stream_roundtrip(tmp_path):
    from simreturn.core.contracts import DatasetShard
    from simreturn.data.shards import OnlineTmpfsShardReader
    from simreturn.simulator.offline_writer import SimRunOptions
    from simreturn.simulator.online_producer import run_producer

    md = _e2e_md(n_cg=8)
    stream_root = tmp_path / "stream"
    opts = SimRunOptions(print_jit_compile_time=False, print_chunk_memory=False,
                         free_disk_check=False, pacer_every_seconds=0.0)
    produced = run_producer(
        tmp_path, md, stream_root=stream_root, shard_size=4, sim_chunk_size=4, seed=0,
        opts=opts, val_fraction=0.25, max_pending_train=8, max_pending_val=2,
        ready_shards=1, poll_interval=0.01, max_shards=2, test_shards_cfg=None,
        eryn_cfg=None, checks_cfg=None, orbits_root=_ORBITS_ROOT, log_every_n_shards=1,
    )
    assert produced == 2
    assert (tmp_path / "metadata.json").exists()
    assert (tmp_path / "zscore_stats.npz").exists()
    assert (tmp_path / "matrix_whitening.npz").exists()
    sentinel = json.loads((tmp_path / ".online_setup_done").read_text())
    assert sentinel["ready"] is True and sentinel["val"] is True
    state = json.loads((tmp_path / "online_state.json").read_text())
    assert state["train_next"] == 2 and state["val_next"] == 2
    assert not (tmp_path / "shards" / "train").exists()  # throwaway removed
    assert (tmp_path / "telemetry" / "producer.jsonl").exists()

    train_dir, val_dir = stream_root / "train", stream_root / "val"
    assert len(list(train_dir.glob("*.npz"))) == 2
    assert len(list(val_dir.glob("*.npz"))) == 2

    s = DatasetShard.load(sorted(train_dir.glob("*.npz"))[0])
    assert s.data_layout == "matrix9_xyz" and s.x.shape == (4, 9, md.freq.n_cg)
    assert np.isfinite(s.x).all()

    train_reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=train_dir, stable_for_seconds=0.0, watchdog_timeout=5.0)
    b = next(train_reader.iter_batches(batch_size=8))
    assert b["theta"].shape == (8, md.schema.theta_dim)
    assert b["x"].shape == (8, 9, md.freq.n_cg)
    assert list(train_dir.glob("*.npz")) == []  # deleted after read

    val_reader = OnlineTmpfsShardReader(
        tmp_path, shard_dir=val_dir, stable_for_seconds=0.0, watchdog_timeout=5.0)
    next(val_reader.iter_batches(batch_size=8))
    assert list(val_dir.glob("*.npz")) == []


def test_online_producer_async_writer_roundtrip_bit_identical(tmp_path):
    """Run-44 async writers: with writer_threads>0 the producer must land the
    SAME shards (bit-identical arrays per index; per-shard indexed RNG makes
    content a pure function of idx), honour max_shards exactly on LANDED
    shards, keep dense indices (no holes on a clean run), and report the
    async telemetry fields."""
    from simreturn.core.contracts import DatasetShard
    from simreturn.simulator.offline_writer import SimRunOptions
    from simreturn.simulator.online_producer import run_producer

    md = _e2e_md(n_cg=8)
    opts = SimRunOptions(print_jit_compile_time=False, print_chunk_memory=False,
                         free_disk_check=False, pacer_every_seconds=0.0)
    kw = dict(shard_size=4, sim_chunk_size=4, seed=0, opts=opts,
              val_fraction=0.25, max_pending_train=8, max_pending_val=2,
              ready_shards=1, poll_interval=0.01, max_shards=3,
              test_shards_cfg=None, eryn_cfg=None, checks_cfg=None,
              orbits_root=_ORBITS_ROOT, log_every_n_shards=1)

    sync_root = tmp_path / "sync"
    async_root = tmp_path / "async"
    produced_sync = run_producer(
        sync_root, md, stream_root=sync_root / "stream", **kw)
    produced_async = run_producer(
        async_root, md, stream_root=async_root / "stream", writer_threads=2, **kw)
    assert produced_sync == 3 and produced_async == 3

    a_train = sorted((async_root / "stream" / "train").glob("*.npz"))
    s_train = sorted((sync_root / "stream" / "train").glob("*.npz"))
    assert [p.name for p in a_train] == [p.name for p in s_train] == [
        "000000.npz", "000001.npz", "000002.npz"]  # dense, no holes/dupes

    for pa, ps in zip(a_train, s_train):
        sa, ss = DatasetShard.load(pa), DatasetShard.load(ps)
        np.testing.assert_array_equal(sa.theta, ss.theta)
        np.testing.assert_array_equal(sa.x, ss.x)

    state = json.loads((async_root / "online_state.json").read_text())
    assert state["train_next"] == 3  # reserved == landed on a clean drain
    rows = [json.loads(l) for l in
            (async_root / "telemetry" / "producer.jsonl").read_text().splitlines()]
    assert rows and rows[-1]["writer_threads"] == 2
    assert "writer_inflight" in rows[-1] and "writer_wait_frac" in rows[-1]


def test_online_producer_async_writer_training_done_drain(tmp_path):
    """Async writers + the .training_done handshake: the producer must stop
    reserving, DRAIN its in-flight writes (every reserved index lands: cursor
    == landed file count, no holes), and exit cleanly without SIGTERM."""
    import threading
    import time as _time

    from simreturn.data.shards import TRAINING_DONE_SENTINEL
    from simreturn.simulator.offline_writer import SimRunOptions
    from simreturn.simulator.online_producer import run_producer

    md = _e2e_md(n_cg=8)
    stream_root = tmp_path / "stream"
    opts = SimRunOptions(print_jit_compile_time=False, print_chunk_memory=False,
                         free_disk_check=False, pacer_every_seconds=0.0)
    result: list[int] = []

    def _run() -> None:
        result.append(run_producer(
            tmp_path, md, stream_root=stream_root, shard_size=4, sim_chunk_size=4,
            seed=0, opts=opts, val_fraction=0.0, max_pending_train=100000,
            ready_shards=1, poll_interval=0.01, max_shards=None,
            test_shards_cfg=None, eryn_cfg=None, checks_cfg=None,
            orbits_root=_ORBITS_ROOT, log_every_n_shards=1, writer_threads=2,
        ))

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    try:
        deadline = _time.time() + 300.0
        while not (tmp_path / ".online_setup_done").exists():
            assert _time.time() < deadline, "producer never reached streaming"
            assert t.is_alive(), "producer died during Phase A"
            _time.sleep(0.05)
        (tmp_path / TRAINING_DONE_SENTINEL).write_text("{}")
        t.join(timeout=120.0)
        assert not t.is_alive(), "producer did not stop on .training_done"
        names = sorted(p.name for p in (stream_root / "train").glob("*.npz"))
        state = json.loads((tmp_path / "online_state.json").read_text())
        # Clean drain: every reserved index landed, densely.
        assert state["train_next"] == len(names)
        assert names == [f"{i:06d}.npz" for i in range(len(names))]
        assert result and result[0] == len(names)
    finally:
        (tmp_path / TRAINING_DONE_SENTINEL).write_text("{}")  # unblock on failure
        t.join(timeout=30.0)


def test_online_producer_byte_cap_and_training_done_stop(tmp_path):
    """Run-42 features end-to-end: (1) the byte-capped train bank back-pressures
    on BYTES (pending stalls at a couple of shards despite a huge shard-count
    limit), and (2) the producer exits cleanly when the trainer publishes the
    .training_done sentinel. Producer runs in a thread (signal handlers are
    skipped off the main thread by design)."""
    import threading
    import time as _time

    from simreturn.data.shards import TRAINING_DONE_SENTINEL
    from simreturn.simulator.offline_writer import SimRunOptions
    from simreturn.simulator.online_producer import run_producer

    md = _e2e_md(n_cg=8)
    stream_root = tmp_path / "stream"
    opts = SimRunOptions(print_jit_compile_time=False, print_chunk_memory=False,
                         free_disk_check=False, pacer_every_seconds=0.0)
    result: list[int] = []

    def _run() -> None:
        result.append(run_producer(
            tmp_path, md, stream_root=stream_root, shard_size=4, sim_chunk_size=4,
            seed=0, opts=opts, val_fraction=0.0,
            max_pending_train=100000,          # count limit far away ...
            max_pending_train_gb=10.0 / 1024**3,  # ... 10 KB byte cap binds instead
            ready_shards=1, poll_interval=0.01, max_shards=None,
            test_shards_cfg=None, eryn_cfg=None, checks_cfg=None,
            orbits_root=_ORBITS_ROOT, log_every_n_shards=1,
        ))

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    try:
        deadline = _time.time() + 300.0
        while not (tmp_path / ".online_setup_done").exists():
            assert _time.time() < deadline, "producer never reached streaming"
            assert t.is_alive(), "producer died during Phase A"
            _time.sleep(0.05)

        # Byte-capped bank: pending must stall (back-pressure) well below the
        # shard-count limit, at cap/shard_bytes (+1 for the boundary shard).
        # Poll until the count is unchanged for a full second (sim speed varies).
        stable_since, last_n = _time.time(), -1
        while True:
            assert _time.time() < deadline, "bank never stabilised"
            n = len(list((stream_root / "train").glob("*.npz")))
            if n != last_n:
                last_n, stable_since = n, _time.time()
            elif n > 0 and _time.time() - stable_since >= 1.0:
                break
            _time.sleep(0.1)
        pending = sorted((stream_root / "train").glob("*.npz"))
        shard_bytes = pending[0].stat().st_size
        max_by_bytes = int(10_000 // shard_bytes) + 1
        assert last_n <= max_by_bytes, (
            f"bank grew to {last_n} shards ({shard_bytes}B each) past the 10KB cap"
        )

        # Trainer-done handshake: producer exits without SIGTERM.
        (tmp_path / TRAINING_DONE_SENTINEL).write_text("{}")
        t.join(timeout=120.0)
        assert not t.is_alive(), "producer did not stop on .training_done"
        assert result and result[0] >= last_n
    finally:
        (tmp_path / TRAINING_DONE_SENTINEL).write_text("{}")  # unblock on failure
        t.join(timeout=30.0)


def test_online_producer_resume_advances_cursor(tmp_path):
    from simreturn.simulator.offline_writer import SimRunOptions
    from simreturn.simulator.online_producer import run_producer

    md = _e2e_md(n_cg=8)
    stream_root = tmp_path / "stream"
    opts = SimRunOptions(print_jit_compile_time=False, free_disk_check=False,
                         pacer_every_seconds=0.0)
    kw = dict(stream_root=stream_root, shard_size=4, sim_chunk_size=4, seed=0, opts=opts,
              val_fraction=0.0, max_pending_train=8, ready_shards=1, poll_interval=0.01,
              max_shards=2, test_shards_cfg=None, orbits_root=_ORBITS_ROOT,
              log_every_n_shards=1)
    run_producer(tmp_path, md, **kw)
    assert json.loads((tmp_path / "online_state.json").read_text())["train_next"] == 2
    for p in (stream_root / "train").glob("*.npz"):  # drain so resume is not back-pressured
        p.unlink()
    run_producer(tmp_path, md, **kw)
    assert json.loads((tmp_path / "online_state.json").read_text())["train_next"] == 4
    names = sorted(p.name for p in (stream_root / "train").glob("*.npz"))
    assert names == ["000002.npz", "000003.npz"]


# --- packed-block integrity gate + per-shard SNR seeding ---------------------
def test_producer_passes_the_shard_index_as_the_snr_stream_index(tmp_path, monkeypatch):
    """The per-shard SNR seeding, asserted at the call site.

    `_simulate_chunked` seeds the `snr_target` draw from
    `[mbhb_snr_seed, 3, mbhb_snr_stream_index, chunk]`. Every MBHB run sets
    `shard_size == sim_chunk_size`, so the chunk index is ALWAYS 0 and the
    stream index is the only thing that distinguishes one shard's targets from
    the next one's. Without it, consecutive shards draw identical target SNRs.
    """
    from simreturn.simulator import online_producer as op
    from simreturn.simulator.offline_writer import SimRunOptions

    seen: list[int | None] = []
    real = op._simulate_S_cg_chunked

    def spy(*args, **kwargs):
        seen.append(kwargs.get("mbhb_snr_stream_index"))
        return real(*args, **kwargs)

    monkeypatch.setattr(op, "_simulate_S_cg_chunked", spy)
    op.run_producer(
        tmp_path, _e2e_md(n_cg=8), stream_root=tmp_path / "stream", shard_size=4,
        sim_chunk_size=4, seed=0,
        opts=SimRunOptions(print_jit_compile_time=False, free_disk_check=False,
                           pacer_every_seconds=0.0),
        val_fraction=0.0, max_pending_train=8, ready_shards=1, poll_interval=0.01,
        max_shards=3, test_shards_cfg=None, orbits_root=_ORBITS_ROOT,
        log_every_n_shards=1,
    )
    # One call per shard, and the index is the SHARD index, distinct every time.
    stream_shards = [i for i in seen if i is not None]
    assert len(stream_shards) >= 3
    assert stream_shards[:3] == [0, 1, 2]
    assert len(set(stream_shards)) == len(stream_shards)


def test_integrity_gate_is_on_by_default_and_passes_real_shards(tmp_path):
    """The gate must not fire on data the simulator actually produces."""
    from simreturn.core.contracts import DatasetShard
    from simreturn.simulator.offline_writer import SimRunOptions
    from simreturn.simulator.online_producer import run_producer
    from simreturn.simulator.pack_integrity import check_packed_block

    stream_root = tmp_path / "stream"
    produced = run_producer(
        tmp_path, _e2e_md(n_cg=8, cross_channel_repr="coherence"),
        stream_root=stream_root, shard_size=4, sim_chunk_size=4, seed=0,
        opts=SimRunOptions(print_jit_compile_time=False, free_disk_check=False,
                           pacer_every_seconds=0.0),
        val_fraction=0.0, max_pending_train=8, ready_shards=1, poll_interval=0.01,
        max_shards=2, test_shards_cfg=None, orbits_root=_ORBITS_ROOT,
        log_every_n_shards=1,
    )
    assert produced == 2
    for p in sorted((stream_root / "train").glob("*.npz")):
        s = DatasetShard.load(p)
        assert np.isfinite(s.x).all()
    # And the gate itself, run over the same shards' un-z-scored equivalent, is
    # exercised by test_pack_integrity; here the point is that a real producer
    # run with the gate ON lands every shard it reserved.


@pytest.mark.parametrize("writer_threads", [0, 2])
def test_integrity_failure_skips_the_shard_without_killing_the_run(
    tmp_path, writer_threads
):
    """A reproducibly-bad shard must cost 2560 samples, not a multi-day run.

    Forced by an impossible bound (`max_abs_coherence = -1`) so EVERY block
    fails. With `max_integrity_resim = 0` each reserved index is skipped on its
    first failure. The producer must still terminate cleanly, still advance and
    persist its cursor (the index was reserved and must never be re-emitted to
    a trainer), and simply land nothing.
    """
    from simreturn.simulator.offline_writer import SimRunOptions
    from simreturn.simulator.online_producer import run_producer

    stream_root = tmp_path / "stream"
    produced = run_producer(
        tmp_path, _e2e_md(n_cg=8, cross_channel_repr="coherence"),
        stream_root=stream_root, shard_size=4, sim_chunk_size=4, seed=0,
        opts=SimRunOptions(print_jit_compile_time=False, free_disk_check=False,
                           pacer_every_seconds=0.0),
        val_fraction=0.0, max_pending_train=8, ready_shards=1, poll_interval=0.01,
        max_shards=2, test_shards_cfg=None, orbits_root=_ORBITS_ROOT,
        log_every_n_shards=1, writer_threads=writer_threads,
        pack_integrity={"max_abs_coherence": -1.0}, max_integrity_resim=0,
    )
    assert produced == 0
    assert list((stream_root / "train").glob("*.npz")) == []
    assert json.loads((tmp_path / "online_state.json").read_text())["train_next"] == 2


def test_integrity_gate_can_be_disabled(tmp_path):
    """`{'enabled': false}` restores the behaviour without the gate exactly.

    The same impossible bound that skips every shard above must be inert here,
    so an operator who needs the old path has one.
    """
    from simreturn.simulator.offline_writer import SimRunOptions
    from simreturn.simulator.online_producer import run_producer

    stream_root = tmp_path / "stream"
    produced = run_producer(
        tmp_path, _e2e_md(n_cg=8, cross_channel_repr="coherence"),
        stream_root=stream_root, shard_size=4, sim_chunk_size=4, seed=0,
        opts=SimRunOptions(print_jit_compile_time=False, free_disk_check=False,
                           pacer_every_seconds=0.0),
        val_fraction=0.0, max_pending_train=8, ready_shards=1, poll_interval=0.01,
        max_shards=2, test_shards_cfg=None, orbits_root=_ORBITS_ROOT,
        log_every_n_shards=1,
        pack_integrity={"enabled": False, "max_abs_coherence": -1.0},
    )
    assert produced == 2
