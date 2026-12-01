"""The segmented offline writer, end to end onto disk.

`@pytest.mark.backgrounds`.

`test_segmented_end_to_end.py` proves the MODULES compose; this file proves the
ORCHESTRATOR does: dispatch, the cold-path gate, the streamed bootstrap, the
shard contract, resume, and determinism. The failures it is built to catch are
the ones that only appear once the pieces are driven by real config:

  - a config key that never reaches `SimulationMetadata`, which produces perfectly
    valid shards of the wrong kind. `TestConfigKnobsReachTheWriter` is the
    regression.
  - the z-score fitted on one quantity and applied to another. The bootstrap
    sees raw theta and the shard loop writes prior-normalized theta, so getting
    this wrong offsets every parameter by its prior centre and is invisible in
    any shape or finiteness check.
  - G10 broken at the WRITER level rather than the packer level: the two layouts
    must differ by exactly one extra array.

Deliberately small (`n_seg = 6`, `n_block = 3`, a 1 h chunk, 16 samples) so the
whole file runs in well under a minute. The physics is covered at full size
elsewhere; what is under test here is the plumbing.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

ORBITS_ROOT = "tests/fixtures/orbits"
N_SEG, N_BLOCK, N_CG = 6, 3, 24
T_CHUNK = 3600.0
N_SAMPLES, SHARD_SIZE = 16, 8


def _cfg(store_amplitudes: bool = False, glitch: bool = True, checks: bool = False):
    import yaml

    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
    cfg["segments"].update(n_seg=N_SEG, n_block=N_BLOCK, t_chunk_seconds=T_CHUNK)
    cfg["freq"].update(
        t_obs_seconds=T_CHUNK, f_min=2.0 / T_CHUNK, f_max=2.0e-2, n_cg=N_CG,
    )
    if glitch:
        cfg["glitch"]["rate_hz"] = 1.0 / T_CHUNK
        cfg["glitch"]["n_max"] = 2
        cfg["glitch"]["params"]["prior"]["tau_high"] = T_CHUNK
    else:
        cfg["glitch"].update(rate_hz=0.0, n_max=0, family=None)
    cfg["preprocessing"]["n_bootstrap"] = 64
    cfg["preprocessing"]["store_amplitudes"] = bool(store_amplitudes)
    cfg["checks"]["enabled"] = bool(checks)
    return cfg


def _write(tmp_path, cfg, *, n_samples=N_SAMPLES, seed=0, checks_cfg=None, split="train"):
    from simreturn.cli.common import materialise_metadata
    from simreturn.simulator.offline_writer import generate_and_save_dataset

    meta = materialise_metadata(cfg)
    n = generate_and_save_dataset(
        root=tmp_path, metadata=meta, n_samples=n_samples, split=split,
        shard_size=SHARD_SIZE, seed=seed, orbits_root=ORBITS_ROOT,
        sim_chunk_size=SHARD_SIZE, checks_cfg=checks_cfg,
    )
    return meta, n


def _shards(root, split="train"):
    from simreturn.core.contracts import DatasetShard

    return [DatasetShard.load(p) for p in sorted((root / "shards" / split).glob("*.npz"))]


@pytest.fixture(scope="module")
def jax_x64():
    import jax

    jax.config.update("jax_enable_x64", True)
    return jax


# ---------------------------------------------------------------------------


class TestDispatch:
    def test_a_segmented_config_routes_to_the_segmented_writer(self, tmp_path, jax_x64):
        """Keyed on `segments.enabled`, not on `draw_method`."""
        meta, n = _write(tmp_path, _cfg())
        assert meta.segments.enabled
        assert n == N_SAMPLES
        s = _shards(tmp_path)
        assert len(s) == N_SAMPLES // SHARD_SIZE
        assert s[0].data_layout == "matrix9_xyz_seg"
        assert s[0].x.shape == (SHARD_SIZE, N_SEG, 22, N_CG)

    def test_a_mismatched_draw_method_is_refused(self, tmp_path, jax_x64):
        """A segmented config with the single-chunk draw method must not run."""
        from simreturn.cli.common import materialise_metadata

        cfg = _cfg()
        cfg["simulator"]["draw_method"] = "fine_cholesky_coarse_grain"
        with pytest.raises(ValueError, match="segmented_fine_cholesky"):
            materialise_metadata(cfg).validate_segments()


class TestConfigKnobsReachTheWriter:
    """Regression for the `cli/common.py` field-enumeration bug (twice now)."""

    def test_store_amplitudes_selects_the_amplitude_layout(self, tmp_path, jax_x64):
        from simreturn.cli.common import materialise_metadata

        meta = materialise_metadata(_cfg(store_amplitudes=True))
        assert meta.preprocessing.store_amplitudes is True, (
            "store_amplitudes was dropped between the YAML and the metadata"
        )
        _write(tmp_path, _cfg(store_amplitudes=True))
        s = _shards(tmp_path)[0]
        assert s.data_layout == "amplitude6_xyz_seg"
        assert s.z_amp is not None and s.z_amp.dtype == np.float16

    def test_zscore_kind_reaches_the_metadata(self):
        from simreturn.cli.common import materialise_metadata

        cfg = _cfg()
        cfg["preprocessing"]["zscore_kind"] = "robust"
        assert materialise_metadata(cfg).preprocessing.zscore_kind == "robust"

    def test_every_preprocessing_field_survives_the_round_trip(self):
        """The general form: whatever the dataclass has, the parser must carry."""
        from dataclasses import fields

        from simreturn.cli.common import materialise_metadata
        from simreturn.core.metadata import PreprocessingConfig

        cfg = _cfg()
        non_default = {
            "normalize_params": False, "normalize_by_ref_psd": True,
            "z_score_data": False, "n_bootstrap": 77,
            "zscore_kind": "robust", "store_amplitudes": True,
            # `whitening_components` must keep "noise" (the dataclass refuses to
            # drop it), so the non-default choice is the noise+galaxy reference.
            "cross_channel_repr": "coherence",
            "coherence_diag_floor": 3.0e-6,
            "whitening_components": ["noise", "galaxy"],
            "whitening_values": {"galaxy": {"log_A": -42.5}},
        }
        assert set(non_default) == {f.name for f in fields(PreprocessingConfig)}, (
            "a PreprocessingConfig field is not covered here; add it and check "
            "cli/common.py carries it"
        )
        cfg["preprocessing"] = dict(non_default)
        got = materialise_metadata(cfg).preprocessing
        for k, v in non_default.items():
            # `whitening_components` is normalised to a tuple by the dataclass.
            expect = tuple(v) if k == "whitening_components" else v
            assert getattr(got, k) == expect, f"preprocessing.{k} was dropped"


class TestShardContract:
    @pytest.fixture(scope="class")
    def written(self, tmp_path_factory, jax_x64):
        root = tmp_path_factory.mktemp("seg_pooled")
        meta, _ = _write(root, _cfg())
        return root, meta

    def test_validates_against_its_own_metadata(self, written):
        root, meta = written
        for s in _shards(root):
            s.validate(meta)

    def test_presence_is_all_true(self, written):
        """The gap pattern is a TRAINING-time augmentation."""
        root, _ = written
        for s in _shards(root):
            assert s.presence.shape == (SHARD_SIZE, N_SEG)
            assert s.presence.all()

    def test_glitch_metadata_carries_the_segment_axis(self, written):
        root, _ = written
        s = _shards(root)[0]
        assert s.glitch_mask.shape == (SHARD_SIZE, N_SEG, 2)
        assert s.glitch_params.shape == (SHARD_SIZE, N_SEG, 2, 4)
        assert s.glitch_mask.any(), "no glitch fired; half this file would be vacuous"

    def test_p_glitch_is_the_per_chunk_probability(self, written):
        """Glitches are drawn per 8 h CHUNK, not per record."""
        root, meta = written
        s = _shards(root)[0]
        want = meta.glitch.effective_per_sample_probability(meta.t_chunk_seconds)
        assert s.p_glitch_applied == pytest.approx(want)
        # and that is NOT the whole-record probability, or the field is meaningless
        whole = meta.glitch.effective_per_sample_probability(meta.t_total_seconds)
        assert not np.isclose(want, whole)

    def test_data_is_finite_and_float32(self, written):
        root, _ = written
        for s in _shards(root):
            assert s.x.dtype == np.float32 and np.isfinite(s.x).all()
            assert s.theta.dtype == np.float32 and np.isfinite(s.theta).all()

    def test_both_whiteners_ship_with_the_run(self, written):
        """`z_amp` is never z-scored, so the FINE whitener is its only
        normalisation: a run artefact without it cannot be inverted."""
        root, _ = written
        assert (root / "matrix_whitening.npz").exists()
        assert (root / "matrix_whitening_fine.npz").exists()
        assert (root / "zscore_stats.npz").exists()
        assert (root / "metadata.json").exists()


class TestZScore:
    def test_stats_are_over_22_shared_channels_not_770(self, tmp_path, jax_x64):
        """G7: the 22 data nodes are shared across segments AND bins."""
        meta, _ = _write(tmp_path, _cfg())
        d = np.load(tmp_path / "zscore_stats.npz")
        assert d["mean"].shape == (meta.schema.theta_dim + 22,)
        assert d["node_id"].shape == (
            meta.schema.theta_dim + N_SEG * 22 * N_CG,
        )

    def test_the_written_data_is_actually_standardised(self, tmp_path, jax_x64):
        """Fitted on the same quantity it is applied to.

        The bootstrap sees the packed block before z-scoring and the shard loop
        writes it after, so if the two disagreed the shard would be centred
        somewhere other than zero. Loose bounds: the estimator is robust
        (median/MAD) and the channels are genuinely heavy-tailed, so the MEAN of
        the z-scored data is not pinned to 0, but the MEDIAN is.
        """
        _write(tmp_path, _cfg())
        x = np.concatenate([s.x for s in _shards(tmp_path)], axis=0)
        per_channel = np.moveaxis(x, -2, 0).reshape(22, -1)
        med = np.median(per_channel, axis=1)
        mad = 1.4826 * np.median(np.abs(per_channel - med[:, None]), axis=1)
        assert np.abs(med).max() < 0.5, f"channel medians off zero: {med}"
        # channels whose MAD is not degenerate must be near unit scale
        alive = mad > 1e-6
        assert alive.sum() >= 15
        assert np.abs(mad[alive] - 1.0).max() < 0.6, f"channel scales: {mad}"

    def test_theta_stats_are_fitted_on_normalized_theta(self, tmp_path, jax_x64):
        """The bug this catches offsets every parameter by its prior centre."""
        meta, _ = _write(tmp_path, _cfg())
        assert meta.preprocessing.normalize_params
        th = np.concatenate([s.theta for s in _shards(tmp_path)], axis=0)
        # prior-normalized theta is in [-1, 1] and roughly uniform, so after
        # z-scoring by median/MAD it stays O(1). Fitting on RAW theta instead
        # would leave |theta| in the hundreds (log10 A ~ -42 over a MAD of ~1).
        assert np.abs(th).max() < 12.0, (
            f"|theta|max = {np.abs(th).max():.3g}: the theta z-score looks like "
            "it was fitted on a different quantity than it was applied to"
        )


class TestG10ThroughTheWriter:
    """The two layouts differ by exactly one extra array."""

    def test_pooled_block_is_the_same_under_both_layouts(self, tmp_path_factory, jax_x64):
        a = tmp_path_factory.mktemp("g10_pooled")
        b = tmp_path_factory.mktemp("g10_amp")
        _write(a, _cfg(store_amplitudes=False), seed=3)
        _write(b, _cfg(store_amplitudes=True), seed=3)
        xa = np.concatenate([s.x for s in _shards(a)], axis=0)
        xb = np.concatenate([s.x for s in _shards(b)], axis=0)
        ta = np.concatenate([s.theta for s in _shards(a)], axis=0)
        tb = np.concatenate([s.theta for s in _shards(b)], axis=0)
        assert np.array_equal(ta, tb), "the two layouts drew different thetas"
        # float32 storage, and the packing is one fused program per layout; on
        # GPU the reduction order may differ between the two programs, so compare
        # on the float32 ULP scale.
        assert np.abs(xa - xb).max() < 1e-4 * max(1.0, np.abs(xa).max()), (
            "the pooled block moved between layouts: the representation "
            "comparison would not be controlled"
        )
        assert _shards(a)[0].z_amp is None
        assert _shards(b)[0].z_amp is not None


class TestResumeAndDeterminism:
    def test_resume_is_a_no_op_when_complete(self, tmp_path, jax_x64):
        _write(tmp_path, _cfg())
        before = [p.name for p in sorted((tmp_path / "shards" / "train").glob("*.npz"))]
        _, n = _write(tmp_path, _cfg())
        after = [p.name for p in sorted((tmp_path / "shards" / "train").glob("*.npz"))]
        assert n == N_SAMPLES and before == after

    def test_resume_continues_rather_than_restarts(self, tmp_path, jax_x64):
        _write(tmp_path, _cfg(), n_samples=SHARD_SIZE)
        assert len(_shards(tmp_path)) == 1
        _, n = _write(tmp_path, _cfg(), n_samples=N_SAMPLES)
        assert n == N_SAMPLES and len(_shards(tmp_path)) == N_SAMPLES // SHARD_SIZE

    def test_resume_without_zscore_stats_is_refused(self, tmp_path, jax_x64):
        _write(tmp_path, _cfg(), n_samples=SHARD_SIZE)
        (tmp_path / "zscore_stats.npz").unlink()
        with pytest.raises(RuntimeError, match="refusing to resume"):
            _write(tmp_path, _cfg(), n_samples=N_SAMPLES)

    def test_same_seed_same_data(self, tmp_path_factory, jax_x64):
        a = tmp_path_factory.mktemp("det_a")
        b = tmp_path_factory.mktemp("det_b")
        _write(a, _cfg(), seed=11)
        _write(b, _cfg(), seed=11)
        for sa, sb in zip(_shards(a), _shards(b)):
            assert np.array_equal(sa.theta, sb.theta)
            assert np.array_equal(sa.glitch_mask, sb.glitch_mask)
            # float32 shard bytes: equal on CPU, and on GPU within one ULP of
            # the segment_sum's atomic scatter-add.
            assert np.abs(sa.x - sb.x).max() <= 1e-5 * max(1.0, np.abs(sa.x).max())

    def test_different_seed_different_data(self, tmp_path_factory, jax_x64):
        a = tmp_path_factory.mktemp("det_c")
        b = tmp_path_factory.mktemp("det_d")
        _write(a, _cfg(), seed=11)
        _write(b, _cfg(), seed=12)
        xa = _shards(a)[0].x
        xb = _shards(b)[0].x
        assert np.abs(xa - xb).max() > 1e-2


class TestColdPathGate:
    def test_the_gate_runs_and_writes_its_summary(self, tmp_path, jax_x64):
        from simreturn.simulator.checks import parse_checks_config

        cfg = _cfg(checks=True)
        with pytest.warns(UserWarning, match="STATISTICAL"):
            _write(tmp_path, cfg, checks_cfg=parse_checks_config(cfg["checks"]))
        summary = tmp_path / "checks" / "segment_checks.json"
        assert summary.exists()
        import json

        d = json.loads(summary.read_text())
        assert d, "the gate wrote an empty summary"

    def test_yaml_thresholds_reach_the_gate(self):
        """They are budgets someone accepted; dropping them is a silent hole."""
        from simreturn.simulator.checks import parse_checks_config
        from simreturn.simulator.segment_checks import SegmentCheckThresholds

        cfg = _cfg(checks=True)
        cfg["checks"]["thresholds"]["a5_bias_sigma_max"] = 0.123
        cc = parse_checks_config(cfg["checks"])
        assert SegmentCheckThresholds.from_dict(cc.thresholds).a5_bias_sigma_max == 0.123

    def test_an_unknown_threshold_key_raises(self):
        from simreturn.simulator.segment_checks import SegmentCheckThresholds

        with pytest.raises(ValueError, match="unknown checks.thresholds"):
            SegmentCheckThresholds.from_dict({"not_a_real_budget": 1.0})

    def test_an_unimplemented_on_failure_policy_raises(self):
        from simreturn.simulator.checks import parse_checks_config

        cfg = _cfg(checks=True)
        cfg["checks"]["on_failure"] = "warn_everything"
        with pytest.raises(ValueError, match="on_failure"):
            parse_checks_config(cfg["checks"])


class TestPhysicsBasisIsARunArtefact:
    """The basis carries `lam_ratio`, which the embedder cannot derive.

    A writer that saved both whiteners but not the basis would silently zero the
    null-validity channel in training, with only a UserWarning in the log.
    """

    def test_the_coarse_basis_is_written(self, tmp_path, jax_x64):
        meta, _ = _write(tmp_path, _cfg())
        p = tmp_path / "physics_basis_coarse.npz"
        assert p.exists(), "the trainer cannot build lam_ratio without this"
        from simreturn.data.physics_channels import PhysicsChannelBasis

        b = PhysicsChannelBasis.load(p)
        assert b.lam_ratio.shape == (N_CG,)
        assert np.isfinite(b.lam_ratio).all()
        assert np.all(b.lam_ratio > 0) and np.all(b.lam_ratio <= 1.0 + 1e-12), (
            "lam_ratio is lambda_min/lambda_max, so it lives in (0, 1]"
        )

    def test_a_null_exists_only_in_the_low_bins(self, tmp_path, jax_x64):
        """A null exists only below ~3.75 mHz, so the validity channel
        must actually discriminate rather than being constant."""
        from simreturn.data.physics_channels import NULL_EXISTS_CUT, PhysicsChannelBasis

        _write(tmp_path, _cfg())
        b = PhysicsChannelBasis.load(tmp_path / "physics_basis_coarse.npz")
        has_null = b.lam_ratio < NULL_EXISTS_CUT
        assert has_null.any() and not has_null.all(), (
            f"the null-validity channel is degenerate: {int(has_null.sum())}/"
            f"{has_null.size} bins flagged"
        )
        # and it must be the LOW bins
        assert b.freqs[has_null].max() < b.freqs[~has_null].max()

    def test_the_fine_basis_is_written_only_for_the_amplitude_layout(
        self, tmp_path_factory, jax_x64
    ):
        a = tmp_path_factory.mktemp("basis_pooled")
        b = tmp_path_factory.mktemp("basis_amp")
        _write(a, _cfg(store_amplitudes=False))
        _write(b, _cfg(store_amplitudes=True))
        assert (a / "physics_basis_coarse.npz").exists()
        assert not (a / "physics_basis_fine.npz").exists()
        assert (b / "physics_basis_coarse.npz").exists()
        assert (b / "physics_basis_fine.npz").exists()


@pytest.mark.backgrounds
class TestSegmentedTestShardsAndObsBundle:
    """The test-shard and obs-bundle writer.

    Without it the segmented orchestrator would accept `test_shards_cfg` and
    ignore it: no `shards/test/test_000.npz` and no `reference/obs*.npz`, so the
    trainer's posterior monitor disables itself and the in-training and reference
    comparisons have nothing to run on.
    """

    @pytest.fixture(scope="class")
    def written(self, tmp_path_factory):
        import jax
        import yaml

        jax.config.update("jax_enable_x64", True)
        from simreturn.cli.common import materialise_metadata
        from simreturn.simulator.offline_writer import (
            SimRunOptions,
            TestShardsConfig,
            generate_and_save_dataset,
        )

        cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
        cfg["freq"]["n_cg"] = 18          # keep the fixture cheap; 18 | 18
        cfg["segments"]["n_seg"] = 6
        cfg["segments"]["n_block"] = 3
        cfg["preprocessing"]["n_bootstrap"] = 8
        meta = materialise_metadata(cfg)
        root = tmp_path_factory.mktemp("segobs")
        for f in ("orbits.h5", "orbits_equal_arm.h5"):
            src = Path("tests/fixtures/orbits") / f
            if src.exists():
                shutil.copy(src, root / f)
        generate_and_save_dataset(
            root=root, metadata=meta, n_samples=4, shard_size=4, seed=0,
            orbits_root=root, sim_chunk_size=2, opts=SimRunOptions(),
            test_shards_cfg=TestShardsConfig(
                enabled=True, n_samples=3, n_hardcoded=2, n_prior_draws=1,
                gap_n_chunks=2,
            ),
        )
        return root, meta

    def test_the_test_shard_exists_and_matches_the_train_layout(self, written):
        root, meta = written
        p = root / "shards" / "test" / "test_000.npz"
        assert p.exists(), "no test shard written"
        with np.load(p, allow_pickle=False) as z:
            assert str(z["data_layout"]) == "matrix9_xyz_seg"
            assert z["x"].shape == (3, 6, 22, 18)
            assert z["presence"].shape == (3, 6) and z["presence"].all()

    def test_every_obs_file_carries_BOTH_representations(self, written):
        """`x_raw` for the reference likelihood, `x` for the network. They are
        not redundant: one is a covariance, the other is 22 packed channels."""
        root, meta = written
        for i in range(3):                      # 2 hardcoded + 1 prior draw
            p = root / "reference" / f"obs{i}.npz"
            assert p.exists(), f"missing {p}"
            with np.load(p, allow_pickle=False) as z:
                assert z["x_raw"].shape == (6, 18, 3, 3)
                assert z["x_raw"].dtype == np.complex128, "c64 breaks the Wishart"
                assert z["x"].shape == (6, 22, 18) and z["x"].dtype == np.float32
                assert z["theta_true"].shape == (meta.schema.theta_dim,)
                assert z["presence"].shape == (6,)
                assert str(z["data_layout"]) == "matrix9_xyz_seg"

    def test_the_gapped_obs_is_a_CONTROLLED_copy_of_obs0(self, written):
        """It differs from obs 0 in the presence pattern and NOTHING else, so a
        gap effect cannot be confounded with a different theta. The gap starts
        exactly on a noise-block boundary."""
        root, meta = written
        with np.load(root / "reference" / "obs0.npz", allow_pickle=False) as a, \
             np.load(root / "reference" / "obs3.npz", allow_pickle=False) as b:
            assert np.array_equal(a["theta_true"], b["theta_true"])
            assert a["presence"].all()
            pres = b["presence"]
            assert pres.sum() == 4 and not pres.all()
            missing = np.flatnonzero(~pres)
            seg_per_block = 6 // 3
            assert missing[0] % seg_per_block == 0, "gap does not start on a boundary"
            assert np.array_equal(missing, np.arange(missing[0], missing[0] + 2))
            # an absent chunk must read as exactly zero in the network's space
            assert np.abs(b["x"][missing]).max() == 0.0


@pytest.mark.backgrounds
class TestWhatIsStillNotImplementedStaysLOUD:
    """Wiring that must not go silent: the orchestrator reaches the writer, and
    eryn refuses a glitched run loudly.
    """

    def test_the_orchestrator_calls_the_writer(self):
        """Wiring, not algebra: the writer existing is not the same as it being
        reached, which is exactly how the gap arose."""
        import inspect

        from simreturn.simulator import offline_writer as ow

        src = inspect.getsource(ow._generate_and_save_dataset_segmented)
        assert "_write_segmented_test_shards_and_obs_bundle(" in src
        assert "test_shards_cfg.enabled" in src

    def test_eryn_runs_and_refuses_a_glitched_run_loudly(self):
        """What must stay loud is the GLITCH guard: the reference is the central
        Wishart, which does not marginalise glitches, so running it on a glitched
        observation returns a posterior biased by the glitch power."""
        import inspect

        from simreturn.simulator import offline_writer as ow

        src = inspect.getsource(ow._generate_and_save_dataset_segmented)
        assert "_run_eryn_reference(" in src
        assert "does not marginalise them" in src
        assert "warnings.warn" in src

    def test_the_writer_is_resume_aware(self):
        """A requeued run must not rewrite the bundle: every draw is keyed on a
        fixed seed so it would be idempotent, but it would still cost the time
        and would rewrite files a concurrent eryn or diagnostics pass is
        reading."""
        import inspect

        from simreturn.simulator import offline_writer as ow

        src = inspect.getsource(ow._write_segmented_test_shards_and_obs_bundle)
        assert 'if (test_dir / "test_000.npz").exists():' in src
        assert 'if (ref_dir / f"obs{i}.npz").exists():' in src
