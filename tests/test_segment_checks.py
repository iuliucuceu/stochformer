"""The cold-path gate: thresholds, the block/warn policy, summary.json.

CPU-fast: the check FUNCTIONS are exercised against synthetic inputs, so the
policy and the arithmetic are covered without `backgrounds`. The end-to-end
`run_segment_checks` against live models is a backgrounds test elsewhere.

The property that matters most is the policy itself: **structural failures must
block and statistical ones must only warn**. Getting that backwards either lets a
broken grid through or halts a production run over a new-but-fine regime.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from simreturn.core.segment_grid import build_hybrid_fourier_partition
from simreturn.data.whitening import SEGMENTED_DIAG_FLOOR, MatrixWhitening
from simreturn.simulator.segment_checks import (
    STATISTICAL,
    STRUCTURAL,
    CheckResult,
    SegmentCheckThresholds,
    StructuralCheckFailure,
    check_channels,
    check_min_std,
    check_partition,
    check_regulariser,
    enforce,
    write_summary,
)

T_CHUNK, F_MIN, F_MAX = 28800.0, 2.0 / 28800.0, 2.9e-2


@pytest.fixture(scope="module")
def partition():
    return build_hybrid_fourier_partition(F_MIN, F_MAX, T_CHUNK, 162)


# ---------------------------------------------------------------------------


class TestThresholds:
    def test_defaults_match_the_plan(self):
        t = SegmentCheckThresholds()
        assert t.partition_exact is True
        assert t.cbar_bitequal is True
        assert t.dtype_saturation_max == 0
        assert t.nan_inf_max == 0
        assert t.a5_bias_sigma_max == pytest.approx(0.05)
        assert t.reg_floor_over_nulleig == pytest.approx(100.0)
        assert t.diag_clip_rate_max == pytest.approx(1e-4)
        assert t.diag_clip_rate_min == pytest.approx(1e-9)
        assert t.z_abs_max == pytest.approx(24.0)

    def test_parsed_from_a_yaml_style_dict(self):
        t = SegmentCheckThresholds.from_dict({"z_abs_max": 12.0, "nan_inf_max": 0})
        assert t.z_abs_max == 12.0
        assert t.reg_floor_over_nulleig == 100.0     # untouched default

    def test_unknown_key_is_refused(self):
        """A typo in the run YAML must not silently disable a gate."""
        with pytest.raises(ValueError, match="unknown checks.thresholds keys"):
            SegmentCheckThresholds.from_dict({"z_abs_maxx": 12.0})

    def test_effective_dof_thresholds_exist(self):
        """The effective-DOF budget is part of the gate."""
        t = SegmentCheckThresholds()
        assert t.effective_dof_ratio_max > 1.081     # the locked n_cg=162 value
        assert t.effective_dof_band_excess_max >= 0.005


class TestPolicy:
    def test_structural_failure_blocks(self):
        rs = [CheckResult("boom", STRUCTURAL, False, value=3, threshold=0)]
        with pytest.raises(StructuralCheckFailure, match="must not"):
            enforce(rs)

    def test_statistical_failure_only_warns(self):
        rs = [CheckResult("soft", STATISTICAL, False, value=2.0, threshold=1.0)]
        with pytest.warns(UserWarning, match="STATISTICAL"):
            enforce(rs)

    def test_all_passing_is_silent(self, recwarn):
        enforce([
            CheckResult("a", STRUCTURAL, True),
            CheckResult("b", STATISTICAL, True),
        ])
        assert not [w for w in recwarn if "STATISTICAL" in str(w.message)]

    def test_structural_wins_over_statistical(self):
        """A run with both must BLOCK, not merely warn."""
        rs = [
            CheckResult("hard", STRUCTURAL, False),
            CheckResult("soft", STATISTICAL, False),
        ]
        with pytest.raises(StructuralCheckFailure):
            enforce(rs)

    def test_failure_message_names_every_failing_check(self):
        rs = [
            CheckResult("alpha", STRUCTURAL, False, value=1, threshold=0),
            CheckResult("beta", STRUCTURAL, False, value=2, threshold=0),
        ]
        with pytest.raises(StructuralCheckFailure) as e:
            enforce(rs)
        assert "alpha" in str(e.value) and "beta" in str(e.value)


class TestPartitionChecks:
    def test_a_good_partition_passes_everything(self, partition):
        rs = check_partition(partition, 35, SegmentCheckThresholds())
        assert all(r.passed for r in rs), [r.name for r in rs if not r.passed]
        assert all(r.kind == STRUCTURAL for r in rs)

    def test_information_budget_is_reported_as_a_number(self, partition):
        rs = {r.name: r for r in check_partition(partition, 35, SegmentCheckThresholds())}
        r = rs["g1_information_budget"]
        assert r.passed
        assert abs(r.value) <= 35           # one fencepost bin per chunk
        assert "T_total" in r.detail

    def test_a_broken_f_rep_is_caught(self, partition):
        """The `sqrt(lo*hi)` regression, as a gate rather than a unit test."""
        import dataclasses

        f_geo = np.sqrt(partition.edges[:-1] * partition.edges[1:])
        bad = dataclasses.replace(partition, f_rep=f_geo)
        rs = {r.name: r for r in check_partition(bad, 35, SegmentCheckThresholds())}
        assert not rs["g1_f_rep_is_arithmetic_mean"].passed
        assert rs["g1_f_rep_is_arithmetic_mean"].kind == STRUCTURAL

    def test_an_empty_bin_is_caught(self, partition):
        import dataclasses

        counts = partition.n_per_bin.copy()
        assign = partition.assignment.copy()
        # move every member of bin 100 into bin 99
        assign[assign == 100] = 99
        counts[99] += counts[100]
        counts[100] = 0
        bad = dataclasses.replace(partition, assignment=assign, n_per_bin=counts)
        rs = {r.name: r for r in check_partition(bad, 35, SegmentCheckThresholds())}
        assert not rs["g1_no_empty_bins"].passed
        assert not rs["g1_partition_exact"].passed


class TestRegulariserCheck:
    def test_flags_a_rank_deficient_band(self):
        n = 6
        C = np.zeros((n, 3, 3), dtype=np.complex128)
        for j, null in enumerate(np.logspace(-2, -14, n)):
            C[j] = np.diag([1.0, 1.0, null]).astype(np.complex128)
        w = MatrixWhitening.from_C_noise_ref(
            C, np.linspace(1e-4, 1e-2, n), np.zeros(10), regularization_eps=1e-6,
        )
        r = check_regulariser(w, C, SegmentCheckThresholds())
        assert r.kind == STATISTICAL, "this is a WARN, not a block"
        assert not r.passed
        assert r.value > 100.0
        assert "above 1" in r.detail

    def test_a_well_conditioned_band_passes(self):
        n = 6
        C = np.tile(np.eye(3, dtype=np.complex128), (n, 1, 1))
        w = MatrixWhitening.from_C_noise_ref(
            C, np.linspace(1e-4, 1e-2, n), np.zeros(10), regularization_eps=1e-6,
        )
        assert check_regulariser(w, C, SegmentCheckThresholds()).passed


class TestChannelChecks:
    def _x(self, seed=0, n=8, n_ch=22, n_cg=32, n_seg=4):
        rng = np.random.default_rng(seed)
        return rng.normal(size=(n, n_seg, n_ch, n_cg)).astype(np.float32)

    def test_clean_data_passes(self):
        rs = {r.name: r for r in check_channels(self._x(), SegmentCheckThresholds())}
        assert rs["g5_nan_inf"].passed and rs["g5_nan_inf"].kind == STRUCTURAL
        assert rs["g5_dtype_saturation"].passed
        assert rs["g5_z_abs_max"].passed and rs["g5_z_abs_max"].kind == STATISTICAL

    def test_a_single_nan_blocks(self):
        x = self._x()
        x[0, 0, 0, 0] = np.nan
        rs = {r.name: r for r in check_channels(x, SegmentCheckThresholds())}
        assert not rs["g5_nan_inf"].passed
        assert rs["g5_nan_inf"].value == 1

    def test_saturation_blocks(self):
        x = self._x().astype(np.float16)
        x[0, 0, 0, 0] = np.finfo(np.float16).max
        rs = {r.name: r for r in check_channels(x, SegmentCheckThresholds(), dtype=np.float16)}
        assert not rs["g5_dtype_saturation"].passed


    def test_the_float16_AMPLITUDE_block_is_checked_at_its_own_ceiling(self):
        """The amplitude block is float16, so the cold-path gate must pack it and
        check it too.

        float32's ceiling is 3.4e38 and float16's is 65504, so the two blocks
        cannot share one saturation check: a value of 1e5 is a silent `inf` on
        the amplitude branch and thirty-three decades of headroom on the pooled
        one. The gate therefore runs a SECOND copy of the G5 checks, named
        `g5_amp_*`, at the block's own dtype.
        """
        x = self._x()
        za = (self._x(seed=1, n_ch=6, n_cg=64) * 3.0).astype(np.float16)
        za[0, 0, 0, 0] = np.float16(np.finfo(np.float16).max)
        rs = {r.name: r for r in
              check_channels(za.astype(np.float64), SegmentCheckThresholds(),
                             dtype=np.float16)}
        assert not rs["g5_dtype_saturation"].passed
        # ... and the SAME array is clean at float32, which is the whole point
        rs32 = {r.name: r for r in check_channels(
            za.astype(np.float32), SegmentCheckThresholds(), dtype=np.float32)}
        assert rs32["g5_dtype_saturation"].passed
        del x

    def test_a_heavy_tail_warns_but_does_not_block(self):
        x = self._x()
        x[0, 0, 5, :] = 1e5                       # one channel blown up
        rs = {r.name: r for r in check_channels(x, SegmentCheckThresholds())}
        assert not rs["g5_z_abs_max"].passed
        assert rs["g5_z_abs_max"].kind == STATISTICAL
        with pytest.warns(UserWarning, match="STATISTICAL"):
            enforce(list(rs.values()))


class TestMinStd:
    def test_binding_min_std_is_flagged(self):
        from simreturn.data.stats import ZScore

        zs = ZScore(
            mean=np.zeros(5, dtype=np.float32),
            std=np.array([1.0, 1.0, 1e-2, 0.5, 1.0], dtype=np.float32),
            min_std=1e-2,
        )
        r = check_min_std(zs, SegmentCheckThresholds())
        assert not r.passed
        assert r.value == [2]
        assert r.kind == STATISTICAL

    def test_non_binding_passes(self):
        from simreturn.data.stats import ZScore

        zs = ZScore(
            mean=np.zeros(3, dtype=np.float32),
            std=np.array([1.0, 0.5, 0.2], dtype=np.float32), min_std=1e-2,
        )
        assert check_min_std(zs, SegmentCheckThresholds()).passed

    def test_absent_zscore_is_not_a_failure(self):
        assert check_min_std(None, SegmentCheckThresholds()).passed


class TestSummary:
    def test_written_summary_is_valid_json_and_round_trips(self, tmp_path, partition):
        rs = check_partition(partition, 35, SegmentCheckThresholds())
        summary = {
            "thresholds": SegmentCheckThresholds().__dict__,
            "results": [r.to_dict() for r in rs],
        }
        p = write_summary(tmp_path / "checks" / "summary.json", summary)
        loaded = json.loads(p.read_text())
        assert loaded["results"][0]["name"] == rs[0].name
        assert isinstance(loaded["thresholds"]["z_abs_max"], float)

    def test_numpy_scalars_are_json_safe(self):
        r = CheckResult("x", STATISTICAL, True, value=np.float64(1.5),
                        threshold=np.int64(3))
        d = r.to_dict()
        json.dumps(d)                              # must not raise
        assert isinstance(d["value"], float) and isinstance(d["threshold"], int)
