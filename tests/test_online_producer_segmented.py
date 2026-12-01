"""The online producer on the segmented layouts.

`@pytest.mark.backgrounds`. Simulator imports are LAZY throughout for the same
reason as `test_online_producer.py`: `offline_writer` flips `jax_enable_x64` at
import, which would break the inference-side CPU sweep even at collection time.

What is specific to the segmented producer, and therefore what this file exists
to pin:

  - **the packer moved.** On every other layout `_sim_one` returns the RAW sample
    covariance and the writer thread packs it; here `_sim_one` returns the
    already-packed float32 block because the pack runs on device. So the sync
    and async writer paths exercise DIFFERENT code than they do on the other
    layouts, and their equivalence has to be re-established.
  - **`z_amp` travels beside `x`.** A fifth payload slot that is None on every
    other layout. If it were dropped between the sim half and the writer half,
    the amplitude run would silently produce pooled shards, as a dropped
    `store_amplitudes` config key does upstream.
  - **presence is written all-True.** The gap pattern is a training-time
    augmentation; a producer that baked one in would cost 35x the diversity and
    nothing downstream would complain.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

_ORBITS_ROOT = Path("tests/fixtures/orbits")
N_SEG, N_BLOCK, N_CG = 6, 3, 24
T_CHUNK = 3600.0
SHARD_SIZE = 4


def _cfg(store_amplitudes: bool = False):
    import yaml

    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
    cfg["segments"].update(n_seg=N_SEG, n_block=N_BLOCK, t_chunk_seconds=T_CHUNK)
    cfg["freq"].update(
        t_obs_seconds=T_CHUNK, f_min=2.0 / T_CHUNK, f_max=2.0e-2, n_cg=N_CG,
    )
    cfg["glitch"].update(rate_hz=1.0 / T_CHUNK, n_max=2)
    cfg["glitch"]["params"]["prior"]["tau_high"] = T_CHUNK
    cfg["preprocessing"]["n_bootstrap"] = 32
    cfg["preprocessing"]["store_amplitudes"] = bool(store_amplitudes)
    cfg["test_shards"]["enabled"] = False
    cfg["checks"]["enabled"] = False
    return cfg


def _meta(**kw):
    from simreturn.cli.common import materialise_metadata

    return materialise_metadata(_cfg(**kw))


def _run(root, meta, *, writer_threads=0, max_shards=3, val_fraction=0.25):
    from simreturn.simulator.online_producer import run_producer

    return run_producer(
        root, meta, stream_root=root / "stream", shard_size=SHARD_SIZE,
        seed=0, sim_chunk_size=SHARD_SIZE, val_fraction=val_fraction,
        max_shards=max_shards, writer_threads=writer_threads, telemetry=True,
        orbits_root=_ORBITS_ROOT, log_every_n_shards=1,
    )


def _load(root, split="train"):
    from simreturn.core.contracts import DatasetShard

    return [
        DatasetShard.load(p)
        for p in sorted((root / "stream" / split).glob("*.npz"))
    ]


# ---------------------------------------------------------------------------


class TestPooledStream:
    @pytest.fixture(scope="class")
    def streamed(self, tmp_path_factory):
        root = tmp_path_factory.mktemp("prod_pooled")
        meta = _meta()
        n = _run(root, meta)
        return root, meta, n

    def test_it_produces_and_validates(self, streamed):
        root, meta, n = streamed
        assert n == 3
        train = _load(root)
        assert len(train) == 3
        for s in train:
            s.validate(meta)
            assert s.data_layout == "matrix9_xyz_seg"
            assert s.x.shape == (SHARD_SIZE, N_SEG, 22, N_CG)
            assert s.x.dtype == np.float32 and np.isfinite(s.x).all()

    def test_val_stream_is_separate_and_disjoint(self, streamed):
        root, _, _ = streamed
        val = _load(root, "val")
        assert val, "val_fraction > 0 produced no val shards"
        tr = np.concatenate([s.theta for s in _load(root)], axis=0)
        va = np.concatenate([s.theta for s in val], axis=0)
        # disjoint seed bases -> no shared draw
        for row in va:
            assert not np.any(np.all(np.isclose(tr, row, atol=0.0), axis=1)), (
                "a val theta also appears in the train stream"
            )

    def test_presence_is_all_true(self, streamed):
        root, _, _ = streamed
        for s in _load(root):
            assert s.presence.shape == (SHARD_SIZE, N_SEG) and s.presence.all()

    def test_glitch_metadata_has_the_segment_axis(self, streamed):
        root, _, _ = streamed
        s = _load(root)[0]
        assert s.glitch_mask.shape == (SHARD_SIZE, N_SEG, 2)
        assert s.glitch_params.shape == (SHARD_SIZE, N_SEG, 2, 4)
        assert s.glitch_mask.any()

    def test_no_holes_and_no_duplicates(self, streamed):
        root, _, _ = streamed
        names = [p.name for p in sorted((root / "stream" / "train").glob("*.npz"))]
        assert names == ["000000.npz", "000001.npz", "000002.npz"]

    def test_the_pooled_layout_carries_no_z_amp(self, streamed):
        root, _, _ = streamed
        assert all(s.z_amp is None for s in _load(root))


class TestAmplitudeStream:
    @pytest.fixture(scope="class")
    def streamed(self, tmp_path_factory):
        root = tmp_path_factory.mktemp("prod_amp")
        meta = _meta(store_amplitudes=True)
        n = _run(root, meta)
        return root, meta, n

    def test_z_amp_survives_the_payload(self, streamed):
        """The fifth payload slot: dropped, this would be a pooled shard."""
        root, meta, _ = streamed
        n_fine = meta.freq.effective_n_fine()
        for s in _load(root):
            s.validate(meta)
            assert s.data_layout == "amplitude6_xyz_seg"
            assert s.z_amp is not None
            assert s.z_amp.shape == (SHARD_SIZE, N_SEG, 6, n_fine)
            assert s.z_amp.dtype == np.float16
            assert np.isfinite(s.z_amp).all(), "float16 amplitude saturated"

    def test_z_amp_is_not_z_scored(self, streamed):
        """`asinh` already bounds it; a robust scale over the prior would be
        dominated by the M_kk tail and would squash the median."""
        root, _, _ = streamed
        za = np.concatenate([s.z_amp for s in _load(root)], axis=0).astype(np.float64)
        # asinh of a whitened unit-scale amplitude sits around |.| ~ 1, and a
        # z-scored block would instead be centred with unit MAD per channel.
        assert np.abs(za).max() > 1.0
        assert np.abs(za).max() < 30.0, "asinh channels out of the expected range"


class TestSyncAsyncEquivalence:
    """The pack moved into `_sim_one`, so this has to be re-established."""

    def test_writer_threads_do_not_change_the_data(self, tmp_path_factory):
        a = tmp_path_factory.mktemp("prod_sync")
        b = tmp_path_factory.mktemp("prod_async")
        meta = _meta(store_amplitudes=True)
        assert _run(a, meta, writer_threads=0) == 3
        assert _run(b, meta, writer_threads=2) == 3
        sa, sb = _load(a), _load(b)
        assert len(sa) == len(sb) == 3
        for x, y in zip(sa, sb):
            np.testing.assert_array_equal(x.theta, y.theta)
            np.testing.assert_array_equal(x.glitch_mask, y.glitch_mask)
            np.testing.assert_array_equal(x.presence, y.presence)
            # Same compiled program, same inputs, same device: on GPU the
            # `segment_sum` scatter-add still has a ~1 ULP repeat floor, so
            # compare on the float32 ULP scale rather than bit-for-bit.
            assert np.abs(x.x - y.x).max() <= 1e-5 * max(1.0, np.abs(x.x).max())
            assert np.array_equal(x.z_amp, y.z_amp)

    def test_telemetry_records_the_writer_threads(self, tmp_path_factory):
        import json

        root = tmp_path_factory.mktemp("prod_tel")
        _run(root, _meta(), writer_threads=2)
        rows = [
            json.loads(line)
            for line in (root / "telemetry" / "producer.jsonl").read_text().splitlines()
        ]
        assert rows and rows[-1]["writer_threads"] == 2


class TestResume:
    def test_cursor_advances_across_calls(self, tmp_path):
        import json

        meta = _meta()
        assert _run(tmp_path, meta, max_shards=2) == 2
        st = json.loads((tmp_path / "online_state.json").read_text())
        assert st["train_next"] == 2
        # A second call continues from the cursor rather than overwriting.
        _run(tmp_path, meta, max_shards=2)
        st2 = json.loads((tmp_path / "online_state.json").read_text())
        assert st2["train_next"] == 4
        names = [p.name for p in sorted((tmp_path / "stream" / "train").glob("*.npz"))]
        assert names == [f"{i:06d}.npz" for i in range(4)]

    def test_indices_are_never_reused(self, tmp_path):
        """Shard `idx` is fully determined by `idx`, so a restart cannot
        reproduce a consumed shard."""
        meta = _meta()
        _run(tmp_path, meta, max_shards=2)
        first = _load(tmp_path)
        _run(tmp_path, meta, max_shards=2)
        after = _load(tmp_path)
        assert len(after) == 4
        for a, b in zip(first, after[:2]):
            np.testing.assert_array_equal(a.theta, b.theta)
        # and the NEW shards are different draws
        assert not np.allclose(after[0].theta, after[2].theta, atol=0.0)
