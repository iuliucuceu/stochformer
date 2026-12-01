"""Gap-pattern augmentation. CPU-fast, numpy-only.

The gap model: contiguous runs, biased to noise-block
boundaries, `p_gap` of samples affected, never the whole record. This file pins
each of those choices, plus the two properties that make the two sampling modes
usable at all:

  - **off is truly off.** `enabled=False` must return all-True AND must not draw
    from either randomness source, so turning gaps on cannot shift a run's RNG
    stream and invalidate the comparison with a gap-free run.
  - **deterministic mode is a function of theta alone.** Validation keys on the
    sample's own theta because the readers shuffle and pool across shards, so
    there is no stable sample index. If this leaked any other state, the val
    curve would carry augmentation noise into the early-stopping logic.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.data.gaps import (
    GapAugmentConfig,
    apply_presence,
    presence_summary,
    sample_gap_presence,
)

N_SEG, SEG_PER_BLOCK = 35, 7
N = 4000


def _on(**kw):
    return GapAugmentConfig(enabled=True, **kw)


# ---------------------------------------------------------------------------


class TestOffIsOff:
    def test_disabled_returns_all_present(self):
        p = sample_gap_presence(
            10, N_SEG, SEG_PER_BLOCK, GapAugmentConfig(),
            rng=np.random.default_rng(0),
        )
        assert p.shape == (10, N_SEG) and p.all()

    def test_disabled_consumes_no_randomness(self):
        """Enabling gaps must not shift the run's RNG stream."""
        a = np.random.default_rng(7)
        sample_gap_presence(100, N_SEG, SEG_PER_BLOCK, GapAugmentConfig(), rng=a)
        b = np.random.default_rng(7)
        assert a.random() == b.random()

    def test_disabled_needs_neither_rng_nor_theta(self):
        p = sample_gap_presence(5, N_SEG, SEG_PER_BLOCK, GapAugmentConfig())
        assert p.all()

    def test_enabled_requires_exactly_one_source(self):
        with pytest.raises(ValueError, match="exactly one"):
            sample_gap_presence(5, N_SEG, SEG_PER_BLOCK, _on())
        with pytest.raises(ValueError, match="exactly one"):
            sample_gap_presence(
                5, N_SEG, SEG_PER_BLOCK, _on(),
                rng=np.random.default_rng(0), theta=np.zeros((5, 3), np.float32),
            )


class TestGapModel:
    @pytest.fixture(scope="class")
    def drawn(self):
        return sample_gap_presence(
            N, N_SEG, SEG_PER_BLOCK, _on(p_gap=0.3, max_run=3),
            rng=np.random.default_rng(0),
        )

    def test_the_gap_fraction_matches_p_gap(self, drawn):
        frac = float((~drawn).any(axis=1).mean())
        assert abs(frac - 0.3) < 0.02, f"gap fraction {frac:.3f}"

    def test_gaps_are_contiguous(self, drawn):
        """The decided model. Scattered singletons would be a different model."""
        for row in drawn:
            absent = np.flatnonzero(~row)
            if absent.size:
                assert np.array_equal(absent, np.arange(absent[0], absent[-1] + 1)), (
                    f"non-contiguous gap at {absent}"
                )

    def test_run_length_respects_max_run(self, drawn):
        lengths = np.array([int((~row).sum()) for row in drawn if (~row).any()])
        assert lengths.min() >= 1 and lengths.max() <= 3
        assert set(np.unique(lengths)) == {1, 2, 3}, "not all run lengths appear"

    def test_never_drops_the_whole_record(self, drawn):
        assert drawn.any(axis=1).all(), "a sample with no data at all"

    def test_block_boundaries_are_over_represented(self):
        """The boundary configuration must be IN the training distribution, not a
        rare accident."""
        p = sample_gap_presence(
            N, N_SEG, SEG_PER_BLOCK, _on(p_gap=1.0, block_boundary_fraction=0.5),
            rng=np.random.default_rng(1),
        )
        starts = np.array([int(np.flatnonzero(~row)[0]) for row in p])
        on_bnd = float(np.mean(starts % SEG_PER_BLOCK == 0))
        # 50% snapped, plus the uniform half's own chance of landing on one
        assert on_bnd > 0.45, f"only {on_bnd:.3f} of gaps start on a block boundary"
        assert on_bnd < 0.85, "gaps are ONLY on boundaries; the uniform half is dead"

    def test_boundary_fraction_zero_gives_no_snapping(self):
        p = sample_gap_presence(
            N, N_SEG, SEG_PER_BLOCK, _on(p_gap=1.0, block_boundary_fraction=0.0),
            rng=np.random.default_rng(2),
        )
        starts = np.array([int(np.flatnonzero(~row)[0]) for row in p])
        on_bnd = float(np.mean(starts % SEG_PER_BLOCK == 0))
        assert on_bnd < 0.25, f"{on_bnd:.3f} on boundaries with snapping disabled"

    def test_gaps_reach_both_ends_of_the_record(self):
        """Blocks 0 and 4 sit at the ends; asking whether they are as well
        calibrated requires them to be gapped in training too."""
        p = sample_gap_presence(
            N, N_SEG, SEG_PER_BLOCK, _on(p_gap=1.0), rng=np.random.default_rng(3),
        )
        assert not p[:, 0].all(), "chunk 0 is never dropped"
        assert not p[:, -1].all(), "the last chunk is never dropped"


class TestDeterministicMode:
    def test_same_theta_same_pattern(self):
        th = np.random.default_rng(0).normal(size=(64, 27)).astype(np.float32)
        cfg = _on()
        a = sample_gap_presence(64, N_SEG, SEG_PER_BLOCK, cfg, theta=th)
        b = sample_gap_presence(64, N_SEG, SEG_PER_BLOCK, cfg, theta=th)
        assert np.array_equal(a, b)

    def test_it_follows_the_sample_not_the_position(self):
        """A shuffled val set must give each sample the SAME gap it had before."""
        th = np.random.default_rng(1).normal(size=(64, 27)).astype(np.float32)
        cfg = _on()
        base = sample_gap_presence(64, N_SEG, SEG_PER_BLOCK, cfg, theta=th)
        perm = np.random.default_rng(2).permutation(64)
        shuf = sample_gap_presence(64, N_SEG, SEG_PER_BLOCK, cfg, theta=th[perm])
        assert np.array_equal(shuf, base[perm])

    def test_different_theta_different_pattern(self):
        cfg = _on(p_gap=1.0)
        th = np.random.default_rng(3).normal(size=(500, 27)).astype(np.float32)
        p = sample_gap_presence(500, N_SEG, SEG_PER_BLOCK, cfg, theta=th)
        starts = [int(np.flatnonzero(~r)[0]) for r in p]
        assert len(set(starts)) > 5, "every sample got the same gap"

    def test_the_seed_salt_rerandomises(self):
        th = np.random.default_rng(4).normal(size=(200, 27)).astype(np.float32)
        a = sample_gap_presence(200, N_SEG, SEG_PER_BLOCK, _on(seed=0), theta=th)
        b = sample_gap_presence(200, N_SEG, SEG_PER_BLOCK, _on(seed=99), theta=th)
        assert not np.array_equal(a, b)

    def test_the_marginal_distribution_matches_the_random_mode(self):
        th = np.random.default_rng(5).normal(size=(N, 27)).astype(np.float32)
        cfg = _on(p_gap=0.3)
        det = sample_gap_presence(N, N_SEG, SEG_PER_BLOCK, cfg, theta=th)
        rnd = sample_gap_presence(N, N_SEG, SEG_PER_BLOCK, cfg,
                                  rng=np.random.default_rng(6))
        assert abs(det.mean() - rnd.mean()) < 0.01, (
            "the val gap distribution differs from the train one, so val loss "
            "would not estimate the trained objective"
        )


class TestApplyPresence:
    def test_absent_segments_are_exactly_zero(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(4, 6, 22, 24)).astype(np.float32)
        za = rng.normal(size=(4, 6, 6, 71)).astype(np.float16)
        pres = np.ones((4, 6), dtype=bool)
        pres[1, 2:4] = False
        xo, zo = apply_presence(x, pres, za)
        assert np.all(xo[1, 2:4] == 0.0) and np.all(zo[1, 2:4] == 0.0)
        # exactly zero, not "the z-score of a missing value"
        assert xo.dtype == x.dtype and zo.dtype == za.dtype

    def test_present_segments_are_untouched(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(3, 6, 22, 24)).astype(np.float32)
        pres = np.ones((3, 6), dtype=bool)
        pres[0, 1] = False
        xo, zo = apply_presence(x, pres)
        assert zo is None
        keep = np.ones(6, dtype=bool)
        keep[1] = False
        assert np.array_equal(xo[0][keep], x[0][keep])
        assert np.array_equal(xo[1:], x[1:])

    def test_it_matches_the_device_packers_convention(self):
        """`pack_segmented_jax` zeroes AFTER the z-score; so must this."""
        x = np.full((2, 4, 22, 8), 3.0, dtype=np.float32)
        pres = np.array([[True, False, True, True], [True, True, True, True]])
        xo, _ = apply_presence(x, pres)
        assert xo[0, 1].max() == 0.0 and xo[0, 0].min() == 3.0


class TestSummary:
    def test_it_separates_scattered_from_contiguous(self):
        contiguous = np.ones((1, 10), dtype=bool)
        contiguous[0, 3:6] = False
        scattered = np.ones((1, 10), dtype=bool)
        scattered[0, [1, 5, 9]] = False
        a = presence_summary(contiguous)
        b = presence_summary(scattered)
        assert a["mean_absent_per_sample"] == b["mean_absent_per_sample"] == 3.0
        assert a["max_longest_run"] == 3 and b["max_longest_run"] == 1

    def test_duty_cycle_on_a_real_draw(self):
        p = sample_gap_presence(
            N, N_SEG, SEG_PER_BLOCK, _on(p_gap=0.3, max_run=3),
            rng=np.random.default_rng(0),
        )
        s = presence_summary(p)
        assert 0.94 < s["duty_cycle"] < 1.0
        assert 0.28 < s["frac_samples_with_gap"] < 0.32
        assert s["max_longest_run"] == 3


class TestConfigValidation:
    def test_bad_values_raise(self):
        with pytest.raises(ValueError, match="p_gap"):
            GapAugmentConfig(p_gap=1.5)
        with pytest.raises(ValueError, match="max_run"):
            GapAugmentConfig(max_run=0)
        with pytest.raises(ValueError, match="block_boundary_fraction"):
            GapAugmentConfig(block_boundary_fraction=-0.1)

    def test_unknown_key_raises(self):
        with pytest.raises(ValueError, match="unknown gaps config keys"):
            GapAugmentConfig.from_dict({"p_gaps": 0.3})

    def test_round_trip(self):
        cfg = GapAugmentConfig(enabled=True, p_gap=0.25, max_run=2, seed=5)
        assert GapAugmentConfig.from_dict(cfg.to_dict()) == cfg

    def test_default_is_off(self):
        """The gap-free pilot is the control run; gaps are opt-in."""
        assert GapAugmentConfig().enabled is False

    def test_a_single_segment_record_is_refused(self):
        with pytest.raises(ValueError, match="n_seg >= 2"):
            sample_gap_presence(4, 1, 1, _on(), rng=np.random.default_rng(0))

    def test_max_run_is_capped_at_n_seg_minus_one(self):
        """A short record must still never lose all its data."""
        p = sample_gap_presence(
            500, 3, 1, _on(p_gap=1.0, max_run=10), rng=np.random.default_rng(0),
        )
        assert p.any(axis=1).all()
        assert np.array([int((~r).sum()) for r in p]).max() == 2
