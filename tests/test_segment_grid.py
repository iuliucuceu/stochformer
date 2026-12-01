"""G1: the segmented grid is an exact partition.

Every test here is CPU-fast and numpy-only (no jax, no backgrounds), so the
whole file runs in the default sweep. What each group can falsify:

  - `TestChunkFourierGrid`      : the fine grid really is the chunk's own
                                  LINEAR Fourier grid at df = 1/T_chunk.
  - `TestExactPartition`        : no empty bin, no duplicated bin, no clamp,
                                  `sum N_j == n_fine`, and the builder RAISES
                                  rather than repairing when no split exists.
  - `TestRepresentativeFrequency`: the `sqrt(lo*hi)` regression guard (that
                                  convention alone biases `c_oms_0`).
  - `TestInformationBudget`     : the information budget, as a gate.
  - `TestFreqGridIntegration`   : the `hybrid_fourier` scheme wires into
                                  `FreqGrid` and round-trips through JSON.
  - `TestLockedConfiguration`   : the locked grid numbers, pinned.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from simreturn.core.metadata import FreqGrid, SegmentConfig
from simreturn.core.segment_grid import (
    build_hybrid_fourier_partition,
    chunk_fourier_grid,
)


# The locked configuration.
T_CHUNK = 28800.0            # 8 h
N_SEG = 35                   # 35 x 8 h = 11.667 d
N_BLOCK = 5                  # 5 x 2d8h, and 35 = 5 x 7 exactly
F_MIN = 2.0 / T_CHUNK        # 6.944e-5 Hz
F_MAX = 2.9e-2
N_CG = 128


@pytest.fixture(scope="module")
def locked_partition():
    return build_hybrid_fourier_partition(F_MIN, F_MAX, T_CHUNK, N_CG)


# ---------------------------------------------------------------------------


class TestChunkFourierGrid:
    def test_is_linear_at_one_over_t_chunk(self):
        freqs, k_min, k_max, df = chunk_fourier_grid(F_MIN, F_MAX, T_CHUNK)
        assert df == pytest.approx(1.0 / T_CHUNK, rel=0, abs=0)
        spacing = np.diff(freqs)
        assert np.allclose(spacing, df, rtol=1e-12, atol=0.0)
        assert freqs[0] == pytest.approx(k_min * df, rel=1e-15)
        assert freqs[-1] == pytest.approx(k_max * df, rel=1e-15)

    def test_band_edges_snap_to_fourier_indices(self):
        freqs, k_min, k_max, _ = chunk_fourier_grid(F_MIN, F_MAX, T_CHUNK)
        assert k_min == 2                       # f_min is 2/T_chunk
        assert k_max == int(np.floor(F_MAX * T_CHUNK))
        assert freqs[-1] <= F_MAX               # never exceeds the requested top
        assert freqs.shape[0] == k_max - k_min + 1

    def test_rejects_sub_fourier_f_min(self):
        with pytest.raises(ValueError, match="below the first non-DC Fourier bin"):
            chunk_fourier_grid(1e-9, F_MAX, T_CHUNK)

    def test_rejects_empty_band(self):
        """A band narrower than one Fourier bin, straddling a bin edge.

        T = 100 s -> df = 1e-2. f_min = 2.6e-2 rounds to k = 3, f_max = 2.9e-2
        floors to k = 2, so no Fourier bin lies inside: raise rather than
        return an empty grid.
        """
        with pytest.raises(ValueError, match="empty band"):
            chunk_fourier_grid(2.6e-2, 2.9e-2, 100.0)


class TestExactPartition:
    @pytest.mark.parametrize("n_cg", [64, 96, 128, 162, 200, 256])
    @pytest.mark.parametrize("t_chunk", [28800.0, 201600.0])
    def test_every_fourier_bin_used_exactly_once(self, n_cg, t_chunk):
        part = build_hybrid_fourier_partition(2.0 / t_chunk, F_MAX, t_chunk, n_cg)
        counts = np.bincount(part.assignment, minlength=n_cg)
        assert counts.min() >= 1, "empty coarse bin"
        assert counts.sum() == part.n_fine
        assert np.array_equal(counts, part.n_per_bin)
        assert part.assignment.min() >= 0 and part.assignment.max() == n_cg - 1

    def test_no_clamp_was_needed(self, locked_partition):
        """The raw searchsorted result must already be in range.

        `simulate._assign_fine_to_cg` clamps unmatched fine bins to the nearest
        edge and `_coarse_grain_segment_jax` divides by `max(count, 1)`; either
        would silently duplicate data and lie about the DOF. The hybrid builder
        must need neither.
        """
        part = locked_partition
        raw = np.searchsorted(part.edges, part.fine_freqs, side="right") - 1
        assert raw.min() >= 0 and raw.max() < part.n_cg
        assert np.array_equal(raw, part.assignment)

    def test_edges_strictly_increasing_and_bracket_the_grid(self, locked_partition):
        part = locked_partition
        assert np.all(np.diff(part.edges) > 0.0)
        assert part.edges[0] < part.fine_freqs[0]
        assert part.edges[-1] > part.fine_freqs[-1]

    def test_dof_from_width_agrees_within_one_bin(self, locked_partition):
        """`N_j == round(delta_f_j · T_chunk)` to within one bin (fencepost)."""
        part = locked_partition
        delta = np.abs(part.n_per_bin_from_width() - part.n_per_bin)
        assert delta.max() <= 1, f"width-derived DOF off by {delta.max()} bins"

    def test_singleton_head_bins_have_exactly_one_fourier_bin(self, locked_partition):
        part = locked_partition
        assert np.all(part.n_per_bin[: part.n_linear_head] == 1)

    def test_builder_raises_when_no_split_exists(self):
        """n_cg above the Fourier bin count cannot be a partition. Fail loudly."""
        with pytest.raises(ValueError, match="exceeds the chunk's Fourier bin count"):
            build_hybrid_fourier_partition(F_MIN, F_MAX, T_CHUNK, 5000)

    def test_pure_log_grid_would_have_left_bins_empty(self):
        """The hazard G1 exists for: 34 of 128 log bins are empty."""
        fine, _, _, df = chunk_fourier_grid(F_MIN, F_MAX, T_CHUNK)
        edges = np.geomspace(fine[0] - 0.5 * df, fine[-1] + 0.5 * df, N_CG + 1)
        assign = np.searchsorted(edges, fine, side="right") - 1
        counts = np.bincount(np.clip(assign, 0, N_CG - 1), minlength=N_CG)
        assert int((counts == 0).sum()) == 34


class TestRepresentativeFrequency:
    def test_f_rep_is_the_arithmetic_mean(self, locked_partition):
        part = locked_partition
        for j in range(part.n_cg):
            want = part.fine_freqs[part.assignment == j].mean()
            assert part.f_rep[j] == pytest.approx(want, rel=1e-15)

    def test_f_rep_is_exact_on_singleton_bins(self, locked_partition):
        """N_j = 1 -> the correct representative is that Fourier frequency itself."""
        part = locked_partition
        single = np.flatnonzero(part.n_per_bin == 1)
        assert single.size > 0
        for j in single:
            k = int(np.flatnonzero(part.assignment == j)[0])
            assert part.f_rep[j] == pytest.approx(part.fine_freqs[k], rel=1e-15)

    def test_geometric_midpoint_is_the_bug_being_guarded(self, locked_partition):
        """Regression guard on the representative frequency.

        `sqrt(lo*hi)` on a singleton bin is `f(1 - df^2/8f^2)`, i.e. 3.2% low at
        the first bin, enough on its own to bias `c_oms_0`. Assert the two
        conventions really do differ by that much, so a future refactor cannot
        quietly swap them back.
        """
        part = locked_partition
        f_geo = np.sqrt(part.edges[:-1] * part.edges[1:])
        rel = (part.f_rep[0] - f_geo[0]) / part.f_rep[0]
        assert rel == pytest.approx(0.032, abs=0.004)
        # ... and be identical to well under a per-mille where N_j is large.
        wide = np.flatnonzero(part.n_per_bin >= 8)
        assert np.all(np.abs(part.f_rep[wide] / f_geo[wide] - 1.0) < 5e-3)


class TestInformationBudget:
    def test_matches_a_real_record_to_within_one_bin_per_chunk(self, locked_partition):
        """`n_seg · sum_j N_j == (f_max - f_min) · T_total`, +- a fencepost."""
        from simreturn.simulator.segment_grid import information_budget_bins

        got, want = information_budget_bins(locked_partition, N_SEG)
        assert abs(got - want) <= N_SEG
        assert got == N_SEG * locked_partition.n_fine

    def test_dof_profile_is_physical_not_flat(self, locked_partition):
        """A geomspace grid gives a FLAT DOF per bin; this one must not."""
        n = locked_partition.n_per_bin
        assert n.min() == 1
        assert n.max() > 10 * n.min()
        assert np.median(n) < n.max()


class TestFreqGridIntegration:
    @pytest.fixture
    def grid(self):
        return FreqGrid(
            f_min=F_MIN, f_max=F_MAX, t_obs_seconds=T_CHUNK,
            n_fine=None, n_cg=N_CG, cg_scheme="hybrid_fourier",
        )

    def test_fine_and_coarse_come_from_the_partition(self, grid, locked_partition):
        assert np.array_equal(grid.fine_freqs(), locked_partition.fine_freqs)
        assert np.array_equal(grid.coarse_freqs(), locked_partition.f_rep)
        assert grid.effective_n_fine() == locked_partition.n_fine

    def test_n_fine_override_is_refused(self):
        grid = FreqGrid(
            f_min=F_MIN, f_max=F_MAX, t_obs_seconds=T_CHUNK,
            n_fine=1000, n_cg=N_CG, cg_scheme="hybrid_fourier",
        )
        with pytest.raises(ValueError, match="n_fine cannot be set"):
            grid.effective_n_fine()

    def test_json_roundtrip_is_bit_exact(self, grid):
        """A run must not be able to resume onto a different grid (G1)."""
        rt = FreqGrid.from_dict(json.loads(json.dumps(grid.to_dict())))
        assert rt == grid
        assert np.array_equal(rt.fine_freqs(), grid.fine_freqs())
        assert np.array_equal(rt.coarse_freqs(), grid.coarse_freqs())

    def test_legacy_schemes_are_untouched(self):
        """`log` / `linear` must behave exactly as before this change."""
        g = FreqGrid(f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, n_cg=500, cg_scheme="log")
        assert not g.is_segmented_grid
        assert np.allclose(
            g.coarse_freqs(), np.logspace(np.log10(3e-5), np.log10(2.9e-2), 500)
        )
        assert g.effective_n_fine() == int(round((2.9e-2 - 3e-5) * 1e6))
        with pytest.raises(ValueError, match="requires cg_scheme"):
            g.hybrid_partition()


class TestSegmentConfig:
    def test_default_is_the_legacy_single_chunk_case(self):
        s = SegmentConfig()
        assert (s.n_seg, s.n_block) == (1, 1)
        assert not s.enabled

    def test_locked_nesting(self):
        s = SegmentConfig(n_seg=N_SEG, n_block=N_BLOCK)
        assert s.seg_per_block == 7
        assert np.array_equal(s.block_of_segment()[:7], np.zeros(7, dtype=np.int64))
        assert np.array_equal(s.segments_of_block(4), np.arange(28, 35))
        # Every block owns a contiguous, disjoint, complete set of chunks.
        allocated = np.concatenate([s.segments_of_block(b) for b in range(N_BLOCK)])
        assert np.array_equal(np.sort(allocated), np.arange(N_SEG))

    def test_misaligned_nesting_is_refused(self):
        """35 = 5 x 7 is a HARD constraint, not a preference."""
        with pytest.raises(ValueError, match="exact multiple"):
            SegmentConfig(n_seg=35, n_block=4)

    def test_json_roundtrip(self):
        s = SegmentConfig(n_seg=N_SEG, n_block=N_BLOCK, t_chunk_seconds=T_CHUNK)
        assert SegmentConfig.from_dict(json.loads(json.dumps(s.to_dict()))) == s


class TestLockedConfiguration:
    """Grid numbers pinned so a change to the builder or the band is loud.

    Two reference points on purpose:

      - `n_cg = 128` is the AUDIT point, where the grid's reference numbers
        were taken.
      - `n_cg = 162` is the PRODUCTION grid, chosen to dilute the top-band
        effective-DOF excess. See `simulate_segmented.effective_dof_ratio_jax`.
    """

    def test_audit_point_n_cg_128(self, locked_partition):
        p = locked_partition
        assert p.n_fine == 834
        assert p.df == pytest.approx(3.472222e-5, rel=1e-5)
        assert p.f_rep[0] == pytest.approx(6.944e-5, rel=1e-3)
        assert p.n_linear_head == 24
        assert int((p.n_per_bin == 1).sum()) == 41
        assert int((p.n_per_bin == 2).sum()) == 14
        assert int((p.n_per_bin < 3).sum()) == 55
        assert p.n_per_bin.mean() == pytest.approx(6.5, abs=0.05)

    def test_production_grid_n_cg_162(self):
        p = build_hybrid_fourier_partition(F_MIN, F_MAX, T_CHUNK, 162)
        assert p.n_fine == 834
        assert p.n_linear_head == 33
        assert int((p.n_per_bin == 1).sum()) == 56
        assert int((p.n_per_bin == 2).sum()) == 20
        assert int((p.n_per_bin < 3).sum()) == 76
        assert int(p.n_per_bin.max()) == 20
        assert p.n_per_bin.mean() == pytest.approx(5.148, abs=0.005)

    def test_production_n_cg_admits_a_usable_embedder_pooling(self):
        """`XYZGlobalUNet1DEmbedder` requires `n_cg % n_freq_subbands == 0`.

        162 = 2·3^4, so K in {2, 3, 6, 9, 18, 27, 54, 81}. K = 18 (9 coarse bins
        per sub-band) is the natural analogue of K = 20 at n_cg = 500
        (25 per sub-band). Pinned because a production n_cg with no usable K
        would only surface when the embedder is constructed.
        """
        divisors = [k for k in range(2, 163) if 162 % k == 0]
        assert 18 in divisors and 27 in divisors
        assert 162 % 18 == 0 and 162 // 18 == 9
