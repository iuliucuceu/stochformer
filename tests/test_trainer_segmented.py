"""Trainer-side wiring for the segmented layouts. CPU-fast, no simulator.

Everything here is exercised WITHOUT the `backgrounds` env by building synthetic
shards of the right shape: what is under test is the trainer's bookkeeping, not
the physics. `test_segmented_end_to_end.py` and the writer/producer files cover
the real chain.

The three things the trainer has to get right, and each is silent when wrong:

  - **node ids.** `make_node_id` assigns one node per BAND, and a segmented band
    is a whole chunk, which would give 35 data nodes and divide every per-node
    z-score statistic by 35 relative to what the writer fitted. G7 requires the
    22 channels shared across segments AND bins.
  - **the flat layout.** Chunk-major for the pooled block, and per-chunk
    INTERLEAVED for the amplitude layout. If the trainer flattened the amplitude
    block by appending it wholesale, every chunk's band would straddle two
    chunks' data and the embedder would read garbage that is still finite and
    still the right shape.
  - **`z_amp` reaching the trainer at all.** A reader that drops it trains the
    amplitude experiment on the pooled block.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.data.segment_layout import (
    amplitude_band_ranges,
    flatten_amplitude_layout,
    segment_band_ranges,
    segmented_amplitude_node_id,
    segmented_node_id,
    split_amplitude_layout,
)

THETA_DIM, N_SEG, N_CG, N_FINE = 27, 35, 162, 834


# ---------------------------------------------------------------------------


class TestNodeIds:
    def test_pooled_shares_22_nodes_across_segments_and_bins(self):
        ids = segmented_node_id(THETA_DIM, N_SEG, N_CG)
        assert ids.shape == (THETA_DIM + N_SEG * 22 * N_CG,)
        assert np.array_equal(ids[:THETA_DIM], np.arange(THETA_DIM))
        data = ids[THETA_DIM:]
        assert data.min() == THETA_DIM and data.max() == THETA_DIM + 21
        assert len(np.unique(data)) == 22, (
            "the 22 channels must be SHARED across segments (G7); one node per "
            "segment-channel would be 770 and divide every statistic by 35"
        )

    def test_each_channel_has_the_same_population(self):
        ids = segmented_node_id(THETA_DIM, N_SEG, N_CG)
        counts = np.bincount(ids[THETA_DIM:] - THETA_DIM)
        assert np.all(counts == N_SEG * N_CG)

    def test_ids_follow_the_chunk_major_flat_order(self):
        """Node `theta_dim + c` must land exactly on channel `c`'s positions."""
        ids = segmented_node_id(THETA_DIM, N_SEG, N_CG)[THETA_DIM:]
        marker = (
            np.arange(22)[None, :, None]
            * np.ones((N_SEG, 1, N_CG))
        ).reshape(-1)
        assert np.array_equal(ids - THETA_DIM, marker.astype(np.int64))

    def test_amplitude_adds_six_identity_nodes(self):
        ids = segmented_amplitude_node_id(THETA_DIM, N_SEG, N_CG, N_FINE)
        assert ids.shape == (THETA_DIM + N_SEG * (22 * N_CG + 6 * N_FINE),)
        data = ids[THETA_DIM:]
        assert len(np.unique(data)) == 28
        assert data.max() == THETA_DIM + 27

    def test_amplitude_ids_are_interleaved_not_appended(self):
        """Each chunk's band must stay contiguous."""
        ids = segmented_amplitude_node_id(THETA_DIM, N_SEG, N_CG, N_FINE)[THETA_DIM:]
        w = 22 * N_CG + 6 * N_FINE
        for c in range(N_SEG):
            chunk = ids[c * w:(c + 1) * w] - THETA_DIM
            assert chunk[:22 * N_CG].max() == 21, f"chunk {c} pooled ids wrong"
            assert chunk[22 * N_CG:].min() == 22, f"chunk {c} amplitude ids wrong"

    def test_the_pooled_prefix_of_each_chunk_matches_the_pooled_layout(self):
        a = segmented_node_id(THETA_DIM, N_SEG, N_CG)[THETA_DIM:]
        b = segmented_amplitude_node_id(THETA_DIM, N_SEG, N_CG, N_FINE)[THETA_DIM:]
        w = 22 * N_CG + 6 * N_FINE
        for c in range(N_SEG):
            assert np.array_equal(
                b[c * w: c * w + 22 * N_CG], a[c * 22 * N_CG:(c + 1) * 22 * N_CG]
            )


class TestFlatLayout:
    def test_pooled_flatten_is_chunk_major(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(3, N_SEG, 22, N_CG)).astype(np.float32)
        flat = x.reshape(3, -1)
        for lo, hi in segment_band_ranges(N_SEG, N_CG):
            assert hi - lo == 22 * N_CG
        br = segment_band_ranges(N_SEG, N_CG)
        assert br[-1][1] == flat.shape[1]
        for c, (lo, hi) in enumerate(br):
            assert np.array_equal(flat[0, lo:hi], x[0, c].reshape(-1))

    def test_amplitude_flatten_round_trips(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(2, N_SEG, 22, N_CG)).astype(np.float32)
        za = rng.normal(size=(2, N_SEG, 6, N_FINE)).astype(np.float32)
        flat = flatten_amplitude_layout(x, za)
        assert flat.shape == (2, N_SEG * (22 * N_CG + 6 * N_FINE))
        xr, zr = split_amplitude_layout(flat, N_SEG, N_CG, N_FINE)
        assert np.array_equal(xr, x) and np.array_equal(zr, za)

    def test_amplitude_bands_are_one_contiguous_chunk_each(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(1, N_SEG, 22, N_CG)).astype(np.float32)
        za = rng.normal(size=(1, N_SEG, 6, N_FINE)).astype(np.float32)
        flat = flatten_amplitude_layout(x, za)[0]
        for c, (lo, hi) in enumerate(amplitude_band_ranges(N_SEG, N_CG, N_FINE)):
            band = flat[lo:hi]
            assert np.array_equal(band[:22 * N_CG], x[0, c].reshape(-1))
            assert np.array_equal(band[22 * N_CG:], za[0, c].reshape(-1))

    def test_appending_instead_of_interleaving_would_be_caught(self):
        """The wrong layout is finite and correctly shaped: only order tells."""
        rng = np.random.default_rng(3)
        x = rng.normal(size=(1, 4, 22, 8)).astype(np.float32)
        za = rng.normal(size=(1, 4, 6, 5)).astype(np.float32)
        good = flatten_amplitude_layout(x, za)
        bad = np.concatenate([x.reshape(1, -1), za.reshape(1, -1)], axis=-1)
        assert good.shape == bad.shape
        assert not np.array_equal(good, bad)


class TestReaderCarriesTheOptionalArrays:
    """`z_amp` is an array the trainer NEEDS, not metadata."""

    @pytest.fixture
    def root(self, tmp_path):
        from simreturn.core.contracts import DatasetShard

        rng = np.random.default_rng(0)
        d = tmp_path / "shards" / "train"
        d.mkdir(parents=True)
        for i in range(3):
            DatasetShard(
                theta=rng.normal(size=(4, 5)).astype(np.float32),
                x=rng.normal(size=(4, 6, 22, 8)).astype(np.float32),
                data_layout="amplitude6_xyz_seg",
                seed=0, split="train", channel="XYZ", p_glitch_applied=0.0,
                presence=np.ones((4, 6), dtype=bool),
                z_amp=rng.normal(size=(4, 6, 6, 5)).astype(np.float16),
            ).save(d / f"{i:06d}.npz")
        return tmp_path

    def test_iter_batches_yields_z_amp_and_presence(self, root):
        from simreturn.data.shards import OfflineShardReader

        b = next(OfflineShardReader(root, "train").iter_batches(batch_size=4))
        assert set(b) >= {"theta", "x", "z_amp", "presence"}
        assert b["z_amp"].shape == (4, 6, 6, 5)
        assert b["presence"].shape == (4, 6)

    def test_shuffling_keeps_x_and_z_amp_aligned(self, root):
        """A permutation applied to `x` but not `z_amp` would pair a chunk's
        pooled block with another sample's amplitudes: finite, right-shaped,
        and completely wrong."""
        from simreturn.core.contracts import DatasetShard
        from simreturn.data.shards import OfflineShardReader

        want = {}
        for p in sorted((root / "shards" / "train").glob("*.npz")):
            s = DatasetShard.load(p)
            for j in range(s.theta.shape[0]):
                want[s.theta[j].tobytes()] = s.z_amp[j]
        seen = 0
        for b in OfflineShardReader(root, "train", shuffle=True, repeat=False
                                    ).iter_batches(batch_size=5):
            for j in range(b["theta"].shape[0]):
                key = b["theta"][j].tobytes()
                assert key in want
                assert np.array_equal(b["z_amp"][j], want[key])
                seen += 1
        assert seen == 12

    def test_bootstrap_carries_them_too(self, root):
        from simreturn.data.shards import OfflineShardReader

        boot = OfflineShardReader(root, "train").bootstrap(6)
        assert boot["z_amp"].shape == (6, 6, 6, 5)

    def test_a_pooled_shard_yields_no_z_amp_key(self, tmp_path):
        """Every non-amplitude consumer must see exactly {theta, x}."""
        from simreturn.core.contracts import DatasetShard
        from simreturn.data.shards import OfflineShardReader

        d = tmp_path / "shards" / "train"
        d.mkdir(parents=True)
        DatasetShard(
            theta=np.zeros((4, 5), np.float32), x=np.zeros((4, 9, 8), np.float32),
            data_layout="matrix9_xyz", seed=0, split="train",
            channel="XYZ", p_glitch_applied=0.0,
        ).save(d / "000000.npz")
        b = next(OfflineShardReader(tmp_path, "train").iter_batches(batch_size=4))
        assert set(b) == {"theta", "x"}


class TestBlockLevelScalars:
    """Empty on every schema without block levels."""

    @pytest.fixture(scope="class")
    def schema(self):
        import yaml

        from simreturn.cli.common import materialise_schema

        cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
        return materialise_schema(cfg)

    def test_a_prior_width_posterior_reads_as_uninformative(self, schema):
        from simreturn.core.priors import sample_prior
        from simreturn.training.during_training import block_level_scalars

        pri = np.asarray(sample_prior(schema, 4000, np.random.default_rng(1)))
        s = block_level_scalars(schema, pri)
        assert abs(s["post_std_d_oms_mean"] - 0.2) < 0.02, (
            "a prior-width d_oms must read at the 0.2 prior"
        )
        assert s["post_std_ridge_over_prior"] > 0.9, (
            "the ridge must read as unconstrained under the prior"
        )

    def test_an_informed_posterior_recovers_the_fisher_predictions(self, schema):
        from simreturn.training.during_training import block_level_scalars

        rng = np.random.default_rng(0)
        names = list(schema.names)
        th = rng.normal(size=(4000, len(names))) * 1e-3
        for i, n in enumerate(names):
            if n.startswith("d_oms_blk"):
                th[:, i] = rng.normal(0, 0.0075, 4000)
            elif n.startswith("d_tm_blk"):
                th[:, i] = rng.normal(0, 0.12, 4000)
        s = block_level_scalars(schema, th)
        assert abs(s["post_std_d_oms_mean"] - 0.0075) < 0.001
        assert abs(s["post_std_d_tm_mean"] - 0.12) < 0.01
        assert s["post_std_ridge_over_prior"] < 0.2


    def test_the_CONTRAST_is_reported_next_to_the_marginal(self, schema):
        """The reference contrast is 0.0075 for `d_oms` and the monitor's marginal
        cannot reach it: `mean(d)` is degenerate with the global spline level, so every
        marginal `sigma(d_b)` is floored at the prior's `0.2/sqrt(5) = 0.0894`
        (Fisher marginal 0.0886, contrast 0.0073). Reading the marginal
        against 0.0075 makes a network sitting exactly ON the Fisher bound look
        12x too broad, so both are emitted.

        Constructed here as a pure ridge: a common offset shared by all five
        blocks, plus a small per-block deviation. The marginal must see the
        offset, the contrast must not.
        """
        from simreturn.training.during_training import block_level_scalars

        rng = np.random.default_rng(5)
        names = list(schema.names)
        n = 6000
        th = rng.normal(size=(n, len(names))) * 1e-3
        i_oms = [i for i, nm in enumerate(names) if nm.startswith("d_oms_blk")]
        common = rng.normal(0, 0.089, n)          # the ridge, shared by blocks
        for i in i_oms:
            th[:, i] = common + rng.normal(0, 0.0073, n)
        s = block_level_scalars(schema, th)
        assert abs(s["post_std_d_oms_mean"] - 0.0893) < 0.005, s["post_std_d_oms_mean"]
        # the contrast strips the common mode: sd(d_b - mean d) = 0.0073*sqrt(4/5)
        assert abs(s["post_std_d_oms_contrast"] - 0.0073 * np.sqrt(0.8)) < 0.001, (
            s["post_std_d_oms_contrast"]
        )
        assert "post_std_d_tm_contrast" in s

    def test_the_ridge_direction_is_the_flat_one(self, schema):
        """+eps on every knot, -eps on every block level. Variance ALONG it must
        grow when that combination is left free."""
        from simreturn.training.during_training import block_level_scalars

        names = list(schema.names)
        i_c = [i for i, n in enumerate(names) if n.startswith(("c_oms_", "c_tm_"))]
        i_d = [i for i, n in enumerate(names) if n.startswith(("d_oms_blk", "d_tm_blk"))]
        rng = np.random.default_rng(2)
        n = 4000
        tight = rng.normal(size=(n, len(names))) * 1e-4
        eps = rng.normal(0, 1.0, n)
        ridged = tight.copy()
        ridged[:, i_c] += eps[:, None]
        ridged[:, i_d] -= eps[:, None]
        s_t = block_level_scalars(schema, tight)
        s_r = block_level_scalars(schema, ridged)
        assert s_r["post_std_ridge"] > 50 * s_t["post_std_ridge"], (
            "excitation along the ridge direction did not move post_std_ridge"
        )

    def test_a_non_segmented_schema_adds_no_columns(self):
        from simreturn.core import default_schema
        from simreturn.training.during_training import block_level_scalars

        sc = default_schema(n_spline_oms=2, n_spline_tm=2)
        assert block_level_scalars(sc, np.zeros((5, sc.theta_dim))) == {}


class TestTrainConfigGaps:
    def test_default_is_off(self):
        from simreturn.training.config import TrainConfig

        assert TrainConfig().gaps.enabled is False

    def test_the_yaml_path_carries_it(self):
        from simreturn.cli.train import _build_train_config

        c = _build_train_config(
            {"data_root": "x", "training": {"gaps": {"enabled": True, "max_run": 2}}}
        )
        assert c.gaps.enabled and c.gaps.max_run == 2

    def test_an_unknown_gaps_key_raises(self):
        from simreturn.cli.train import _build_train_config

        with pytest.raises(ValueError, match="unknown gaps config keys"):
            _build_train_config(
                {"data_root": "x", "training": {"gaps": {"p_gaps": 0.3}}}
            )


class TestNullValidityChannelReachesTheEmbedder:
    """The null-VALIDITY companion channel, which fails silently.

    `lam_ratio` is lambda_min/lambda_max of `C_noise_ref` per bin. It cannot be
    derived in the simformer env (it is an eigenvalue of a `backgrounds`
    covariance), so it has to travel: writer -> physics_basis_coarse.npz ->
    trainer -> embedder_kwargs -> checkpoint. If the writer does not save it, the
    channel is zeroed and the only symptom is a UserWarning buried in the
    training log.
    """

    def test_the_embedder_accepts_lam_ratio_and_uses_it(self):
        from simreturn.embedding.segment_token import derive_freq_constants

        n_cg = 24
        lr = np.geomspace(1e-5, 0.3, n_cg)
        with_lr = derive_freq_constants(
            n_cg, f_min=2 / 3600, f_max=2e-2, t_chunk_seconds=3600.0, lam_ratio=lr,
        )
        assert with_lr.shape == (3, n_cg)
        assert np.allclose(with_lr[2], np.log10(lr).astype(np.float32), atol=1e-5)

    def test_a_missing_lam_ratio_warns_rather_than_substituting(self):
        """Silently substituting a constant would be worse than losing it."""
        from simreturn.embedding.segment_token import derive_freq_constants

        with pytest.warns(UserWarning, match="no lam_ratio"):
            fc = derive_freq_constants(
                24, f_min=2 / 3600, f_max=2e-2, t_chunk_seconds=3600.0,
            )
        assert np.all(fc[2] == 0.0)

    def test_a_wrong_length_lam_ratio_raises(self):
        from simreturn.embedding.segment_token import derive_freq_constants

        with pytest.raises(ValueError, match="lam_ratio must be"):
            derive_freq_constants(
                24, f_min=2 / 3600, f_max=2e-2, t_chunk_seconds=3600.0,
                lam_ratio=np.ones(23),
            )

    def test_lam_ratio_survives_as_a_plain_list(self):
        """It rides in the checkpoint's JSON embedder_kwargs, so a list must work."""
        from simreturn.embedding.segment_token import derive_freq_constants

        n_cg = 24
        lr = list(np.geomspace(1e-5, 0.3, n_cg))
        fc = derive_freq_constants(
            n_cg, f_min=2 / 3600, f_max=2e-2, t_chunk_seconds=3600.0, lam_ratio=lr,
        )
        assert np.isfinite(fc).all() and np.any(fc[2] != 0.0)

    def test_get_band_ranges_tolerates_lam_ratio_in_the_kwargs(self):
        """The trainer passes the whole kwargs dict to `get_band_ranges`."""
        from simreturn.embedding.segment_token import SegmentTokenEmbedder

        br = SegmentTokenEmbedder.get_band_ranges(
            n_cg=24, n_seg=6, lam_ratio=[0.1] * 24, f_min=1.0, f_max=2.0,
        )
        assert len(br) == 6 and br[-1][1] == 6 * 22 * 24

    def test_the_amplitude_embedder_forwards_it_to_the_pooled_branch(self):
        from simreturn.embedding.segment_amplitude import AmplitudeSegmentEmbedder

        br = AmplitudeSegmentEmbedder.get_band_ranges(
            n_cg=24, n_fine=71, n_seg=6, lam_ratio=[0.1] * 24,
        )
        assert len(br) == 6
        assert br[-1][1] == 6 * (22 * 24 + 6 * 71)

    def test_the_basis_round_trips_through_disk(self, tmp_path):
        """What the writer saves is what the trainer reads."""
        from simreturn.data.physics_channels import PhysicsChannelBasis

        n = 24
        rng = np.random.default_rng(0)
        b = PhysicsChannelBasis(
            freqs=np.geomspace(1e-4, 2e-2, n),
            B_tilde=rng.normal(size=(3, n, 3, 3)) + 0j,
            B_norm=np.ones((3, n)),
            t_tilde=rng.normal(size=(6, n, 3)) + 0j,
            t_norm2=np.ones((6, n)),
            mosa_ids=np.asarray([12, 23, 31, 13, 21, 32]),
            null_dir_whitened=rng.normal(size=(n, 3)) + 0j,
            null_norm2=np.ones(n),
            lam_ratio=np.geomspace(1e-5, 0.3, n),
            whitener_theta_noise_ref=np.zeros(12),
        )
        p = tmp_path / "physics_basis_coarse.npz"
        b.save(p)
        got = PhysicsChannelBasis.load(p)
        assert np.array_equal(got.lam_ratio, b.lam_ratio)
        assert got.lam_ratio.shape == (n,)


class TestMonitorObsResolution:
    """`_resolve_monitor_obs` must pick the PACKED `x` for segmented layouts.

    The obs file stores the data twice: `x_raw` is the covariance the reference
    likelihood wants, `x` is the packed 22-channel network input. Handing
    `x_raw` to `sample_posterior` would mean re-implementing the device packer
    in the inference env. Runs in the simformer env because
    `training.loop` imports optax.
    """

    def _write_obs(self, tmp_path, layout, n_seg=4, n_cg=9):
        ref = tmp_path / "reference"
        ref.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        np.savez(
            ref / "obs0.npz",
            theta_true=rng.normal(size=27).astype(np.float32),
            x_raw=(rng.normal(size=(n_seg, n_cg, 3, 3))
                   + 1j * rng.normal(size=(n_seg, n_cg, 3, 3))).astype(np.complex128),
            x=rng.normal(size=(n_seg, 22, n_cg)).astype(np.float32),
            presence=np.ones(n_seg, dtype=bool),
            data_layout=np.array(layout, dtype="U32"),
        )
        return tmp_path

    def test_segmented_layout_takes_x(self, tmp_path):
        from simreturn.training.loop import _resolve_monitor_obs

        root = self._write_obs(tmp_path, "matrix9_xyz_seg")
        x, th, src = _resolve_monitor_obs(root, 0)
        assert x is not None and x.shape == (4, 22, 9) and x.dtype == np.float32
        assert th is not None and "[x]" in src

    def test_non_segmented_layout_still_takes_x_raw(self, tmp_path):
        """The XYZ contract must not move."""
        from simreturn.training.loop import _resolve_monitor_obs

        root = self._write_obs(tmp_path, "matrix9_xyz")
        x, _, src = _resolve_monitor_obs(root, 0)
        assert np.iscomplexobj(x) and "[x_raw]" in src

    def test_a_legacy_file_without_data_layout_takes_x_raw(self, tmp_path):
        from simreturn.training.loop import _resolve_monitor_obs

        ref = tmp_path / "reference"
        ref.mkdir(parents=True)
        np.savez(ref / "obs0.npz", x_raw=np.zeros((5, 3, 3), dtype=np.complex128))
        x, th, src = _resolve_monitor_obs(tmp_path, 0)
        assert np.iscomplexobj(x) and th is None


class TestAutoResume:
    """A hard wall clock makes resume the EXPECTED path, not a corner case.

    The launcher invokes `cli.train --config ...` with no `--resume-from`, and
    `resume.from` is null in every shipped config, so without auto-resume a
    requeued job restarts from step 0 SILENTLY: same log banner, same loss curve
    from scratch, and the only tell is the step counter.
    """

    def _cfg(self, tmp_path, **resume):
        return {"data_root": str(tmp_path),
                "save_dir": str(tmp_path / "checkpoints"),
                "training": {"resume": resume}}

    def test_auto_picks_up_checkpoint_latest(self, tmp_path):
        from simreturn.cli.train import _resolve_resume_from

        ck = tmp_path / "checkpoints"
        ck.mkdir()
        (ck / "checkpoint_latest.pkl").write_bytes(b"x")
        cfg = self._cfg(tmp_path, auto=True)
        got = _resolve_resume_from(cfg["training"]["resume"], cfg)
        assert got == str(ck / "checkpoint_latest.pkl")

    def test_auto_is_a_noop_on_a_fresh_run(self, tmp_path):
        from simreturn.cli.train import _resolve_resume_from

        cfg = self._cfg(tmp_path, auto=True)
        assert _resolve_resume_from(cfg["training"]["resume"], cfg) is None

    def test_an_explicit_from_always_wins(self, tmp_path):
        from simreturn.cli.train import _resolve_resume_from

        ck = tmp_path / "checkpoints"
        ck.mkdir()
        (ck / "checkpoint_latest.pkl").write_bytes(b"x")
        cfg = self._cfg(tmp_path, auto=True, **{"from": "/some/other.pkl"})
        assert _resolve_resume_from(cfg["training"]["resume"], cfg) == "/some/other.pkl"

    def test_it_stays_off_unless_asked(self, tmp_path):
        """Existing run configs must not change behaviour."""
        from simreturn.cli.train import _resolve_resume_from

        ck = tmp_path / "checkpoints"
        ck.mkdir()
        (ck / "checkpoint_latest.pkl").write_bytes(b"x")
        cfg = self._cfg(tmp_path)
        assert _resolve_resume_from(cfg["training"]["resume"], cfg) is None
