"""Scale-free channel reparametrisation, the diagonal floor, and the G5 audits.

CPU-fast and numpy-only: the whitened matrices here are synthesised directly
rather than drawn from `backgrounds`, which is enough to falsify everything this
layer claims (invertibility, the |g| <= 1 bound, the rank flags, the floor
behaviour, and the two regulariser audits' plumbing).

What this can falsify (G5 included):

  * the reparametrisation is EXACTLY invertible, so the 22-channel layout loses
    nothing relative to the 9-channel one;
  * `|coherence| <= 1` always and `== 1` exactly at `N_j = 1`, i.e. the rank
    flags get sharper rather than weaker;
  * the linear-scale cross terms really do span ~5 decades, and the scale-free
    ones really do not;
  * the diagonal floor fires where it is supposed to and nowhere else, and the
    legacy layout is byte-identical.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.data.whitening import (
    SEGMENTED_DIAG_FLOOR,
    MatrixWhitening,
    to_band_order,
)


def _hpd(rng, n_cg, dof=8, scale=None):
    """A batch of complex-Wishart-like HPD matrices with a prescribed DOF.

    `dof < 3` gives genuinely rank-deficient matrices, which is where every
    approximation in this layer is naked.
    """
    S = np.zeros((n_cg, 3, 3), dtype=np.complex128)
    for j in range(n_cg):
        s = 1.0 if scale is None else float(scale[j])
        z = (rng.normal(size=(dof, 3)) + 1j * rng.normal(size=(dof, 3))) / np.sqrt(2.0)
        S[j] = (z.conj().T @ z) / dof * s
    return S


def _identity_whitener(n_cg=40, diag_floor=SEGMENTED_DIAG_FLOOR):
    """A trivial whitener (L_ref = I): the channel algebra is L_ref-independent."""
    return MatrixWhitening(
        L_ref=np.tile(np.eye(3, dtype=np.complex128), (n_cg, 1, 1)),
        cg_freqs=np.geomspace(1e-4, 1e-2, n_cg),
        theta_noise_ref=np.zeros(10),
        diag_floor=diag_floor,
    )


@pytest.fixture
def whitener():
    """The segmented whitener: floor at 1e-6 in whitened units."""
    return _identity_whitener()


@pytest.fixture
def whitener_nofloor():
    """Floor disabled, so the channel ALGEBRA can be tested apart from the clip.

    The floor is the only source of round-trip loss, by design, so an
    invertibility test that lets it fire is testing the wrong thing.
    """
    return _identity_whitener(diag_floor=1e-300)


# ---------------------------------------------------------------------------


class TestScaleFreeRoundTrip:
    def test_exactly_invertible(self, whitener):
        rng = np.random.default_rng(0)
        S = _hpd(rng, whitener.L_ref.shape[0], dof=8)
        u = whitener.to_scale_free_9channel(S)
        back = whitener.from_scale_free_9channel(u)
        assert u.shape == (9, whitener.L_ref.shape[0])
        rel = np.abs(back - S) / np.maximum(np.abs(S), 1e-300)
        assert rel.max() < 1e-12

    def test_invertible_across_15_decades_of_scale(self, whitener_nofloor):
        """The whole point: the transform must not care about the overall scale.

        `M_kk` spans 8.3 decades over the prior, and `tr ~ M`,
        `I2 ~ M^2`, `det ~ M^3` so the invariants inherit 2x and 3x that.

        Run with the floor disabled: the clip is the ONLY source of round-trip
        loss and is intentional, so letting it fire here would test the clip
        rather than the algebra. `TestDiagonalFloor` covers the clip.
        """
        n_cg = whitener_nofloor.L_ref.shape[0]
        rng = np.random.default_rng(1)
        scale = np.logspace(-7, 8, n_cg)
        S = _hpd(rng, n_cg, dof=8, scale=scale)
        u = whitener_nofloor.to_scale_free_9channel(S)
        back = whitener_nofloor.from_scale_free_9channel(u)
        rel = np.abs(back - S) / np.maximum(np.abs(S), 1e-300)
        assert rel.max() < 1e-12
        # the coherence channels stay O(1) regardless of scale
        assert np.abs(u[3:]).max() <= 1.0 + 1e-12
        # ... while the log-diagonal channels span the full 15 decades of input
        assert np.ptp(u[0:3]) > 14.0

    def test_the_floor_is_the_only_lossy_step(self, whitener):
        """The round trip is exact where the clip did not fire, and pinned at the
        RELATIVE floor where it did.

        `SEGMENTED_DIAG_FLOOR` is a coefficient on `tr(S~)/3`, not an absolute
        value, so the pinned value is per-bin. A single absolute constant is
        exactly what lets an absolute floor sit inside a 12-decade legitimate
        range.
        """
        n_cg = whitener.L_ref.shape[0]
        rng = np.random.default_rng(15)
        # Both regimes need a spread of CONDITIONING, not of scale: a
        # relative floor is blind to the overall scale by construction. Half the
        # bins get a third diagonal 1e-12 of the trace (the floor fires), half
        # are ordinary well-conditioned draws (it does not).
        S = _hpd(rng, n_cg, dof=8, scale=np.logspace(-9, 4, n_cg))
        v = rng.normal(size=(n_cg, 3)) + 1j * rng.normal(size=(n_cg, 3))
        v[:, 2] *= 1e-6
        S_rank1 = np.einsum("ni,nj->nij", v, np.conjugate(v))
        half = n_cg // 2
        S[:half] = 0.5 * (S_rank1[:half] + np.conjugate(np.swapaxes(S_rank1[:half], -1, -2)))
        diag = np.real(np.diagonal(S, axis1=-2, axis2=-1))
        floor = SEGMENTED_DIAG_FLOOR * np.maximum(diag.sum(-1) / 3.0, 1e-100)
        clipped = diag < floor[..., None]
        assert clipped.any() and not clipped.all(), "test needs both regimes"
        back = whitener.from_scale_free_9channel(whitener.to_scale_free_9channel(S))
        back_diag = np.real(np.diagonal(back, axis1=-2, axis2=-1))
        assert np.allclose(back_diag[~clipped], diag[~clipped], rtol=1e-12, atol=0.0)
        pinned = np.broadcast_to(floor[..., None], diag.shape)[clipped]
        assert np.allclose(back_diag[clipped], pinned, rtol=1e-12, atol=0.0)

    def test_the_floor_is_relative_so_a_global_rescale_is_a_no_op(self, whitener):
        """Scale `S` by 1e12 and NOTHING about the clip or the coherence moves.

        This is the property an absolute floor does not have and the reason the
        floor is relative: the whitened sample diagonal can span ~12 decades over
        a prior, so an absolute 1e-6 sits inside the legitimate range and lets
        `max(tr S~)` into the round-off bound on `|g| - 1`, which drives `|g|`
        well above 1 and gets shards discarded.
        """
        n_cg = whitener.L_ref.shape[0]
        rng = np.random.default_rng(16)
        S = _hpd(rng, n_cg, dof=3, scale=np.logspace(-4, 4, n_cg))
        u_ref = np.asarray(whitener.to_scale_free_9channel(S))
        g_ref = u_ref[3:9]
        for s in (1e-12, 1e-6, 1e6, 1e12):
            u = np.asarray(whitener.to_scale_free_9channel(S * s))
            # the six coherence channels are invariant ...
            assert np.allclose(u[3:9], g_ref, rtol=1e-12, atol=1e-15)
            # ... and the log-diagonals shift by exactly log10(s)
            assert np.allclose(u[0:3] - u_ref[0:3], np.log10(s), rtol=0.0, atol=1e-9)

    def test_batched(self, whitener):
        rng = np.random.default_rng(2)
        n_cg = whitener.L_ref.shape[0]
        S = np.stack([_hpd(rng, n_cg, dof=6) for _ in range(4)])
        u = whitener.to_scale_free_9channel(S)
        assert u.shape == (4, 9, n_cg)
        back = whitener.from_scale_free_9channel(u)
        assert (np.abs(back - S) / np.maximum(np.abs(S), 1e-300)).max() < 1e-12


class TestCoherenceBoundsAndRankFlags:
    def test_modulus_never_exceeds_one(self, whitener):
        rng = np.random.default_rng(3)
        n_cg = whitener.L_ref.shape[0]
        for dof in (1, 2, 3, 8, 40):
            u = whitener.to_scale_free_9channel(_hpd(rng, n_cg, dof=dof))
            for k in range(3):
                mod = np.hypot(u[3 + 2 * k], u[4 + 2 * k])
                assert mod.max() <= 1.0 + 1e-12, f"|g| > 1 at dof={dof}"

    def test_modulus_is_exactly_one_at_dof_one(self, whitener):
        """`N_j = 1` -> `S = z z^H` is rank 1 -> every coherence has modulus 1.

        The SHARP flag: at full rank the median is
        ~0.35 for dof 8, so the two regimes are unmistakable.
        """
        rng = np.random.default_rng(4)
        n_cg = whitener.L_ref.shape[0]
        u1 = whitener.to_scale_free_9channel(_hpd(rng, n_cg, dof=1))
        mod1 = np.hypot(u1[3], u1[4])
        assert np.allclose(mod1, 1.0, rtol=0.0, atol=1e-12)
        u8 = whitener.to_scale_free_9channel(_hpd(rng, n_cg, dof=8))
        assert np.median(np.hypot(u8[3], u8[4])) < 0.8

    def test_normalised_invariants_vanish_at_low_dof(self, whitener):
        """`det/tr^3` is 0 at `N_j < 3`, `I2/tr^2` is 0 at `N_j = 1`."""
        rng = np.random.default_rng(5)
        n_cg = whitener.L_ref.shape[0]
        for dof, want_i2_zero in ((1, True), (2, False)):
            S = _hpd(rng, n_cg, dof=dof)
            tr = np.real(np.einsum("nii->n", S))
            det = np.real(np.linalg.det(S))
            i2 = 0.5 * (tr**2 - np.real(np.einsum("nij,nji->n", S, S)))
            assert np.abs(det / tr**3).max() < 1e-10
            if want_i2_zero:
                assert np.abs(i2 / tr**2).max() < 1e-10
            else:
                assert np.median(i2 / tr**2) > 1e-3
        S = _hpd(rng, n_cg, dof=8)
        tr = np.real(np.einsum("nii->n", S))
        det = np.real(np.linalg.det(S))
        assert np.median(det / tr**3) > 1e-4
        # the theoretical caps
        i2 = 0.5 * (tr**2 - np.real(np.einsum("nij,nji->n", S, S)))
        assert np.all(i2 / tr**2 <= 1.0 / 3.0 + 1e-12)
        assert np.all(det / tr**3 <= 1.0 / 27.0 + 1e-12)


class TestDynamicRangeMotivation:
    def test_linear_cross_terms_span_decades_and_scale_free_ones_do_not(self, whitener):
        """Why the channels are scale-free, as a test rather than prose."""
        rng = np.random.default_rng(6)
        n_cg = whitener.L_ref.shape[0]
        scale = np.logspace(-3, 5, n_cg)               # ~8 decades, as over the prior
        S = np.stack([_hpd(rng, n_cg, dof=4, scale=scale) for _ in range(20)])

        linear = to_band_order(MatrixWhitening.to_9channel(S))
        free = whitener.to_scale_free_9channel(S)

        def dex(a):
            return np.log10(np.ptp(a) + 1e-300)

        # cross channels: band-order positions 3..8 in both layouts
        lin_dex = max(dex(linear[:, c]) for c in range(3, 9))
        free_dex = max(dex(free[:, c]) for c in range(3, 9))
        assert lin_dex > 4.0, f"linear cross range only {lin_dex:.1f} dex"
        assert free_dex < 1.0, f"scale-free cross range {free_dex:.1f} dex"

    def test_derived_invariants_inherit_two_and_three_times_the_dex(self, whitener):
        """`tr ~ M`, `I2 ~ M^2`, `det ~ M^3`: why float16 overflows on 6 of 9.

        Measured as DECADES SPANNED (`log10(max/min)`), not `log10(ptp)`: ptp is
        dominated by the maximum alone and so does not measure a range.
        """
        rng = np.random.default_rng(7)
        n_cg = whitener.L_ref.shape[0]
        scale = np.logspace(-3, 3, n_cg)               # 6 decades of input
        S = _hpd(rng, n_cg, dof=8, scale=scale)
        tr = np.real(np.einsum("nii->n", S))
        det = np.real(np.linalg.det(S))
        i2 = 0.5 * (tr**2 - np.real(np.einsum("nij,nji->n", S, S)))

        def decades(a):
            a = np.abs(np.asarray(a))
            return float(np.log10(a.max() / max(a.min(), 1e-300)))

        d_tr = decades(tr)
        assert d_tr > 5.5                              # tracks the input range
        assert decades(i2) > 1.8 * d_tr
        assert decades(det) > 2.6 * d_tr
        # the scale-free replacements collapse it to well under a decade
        assert decades(i2 / tr**2) < 1.0
        assert decades(det / tr**3) < 2.0

    def test_no_float16_overflow_in_the_scale_free_layout(self, whitener):
        """G5: `abs(z) < dtype_max/8` for every channel, no value saturating."""
        rng = np.random.default_rng(8)
        n_cg = whitener.L_ref.shape[0]
        scale = np.logspace(-4, 6, n_cg)
        S = np.stack([_hpd(rng, n_cg, dof=4, scale=scale) for _ in range(40)])
        free = whitener.to_scale_free_9channel(S)
        f16_max = 65504.0
        for c in range(9):
            v = free[:, c]
            med = np.median(v)
            sd = max(np.median(np.abs(v - med)) * 1.4826, 1e-2)
            z = (v - med) / sd
            assert np.abs(z).max() < f16_max / 8.0
            assert np.isfinite(z).all()


class TestDiagonalFloor:
    def test_legacy_default_never_fires(self):
        """A legacy whitener must stay byte-identical."""
        rng = np.random.default_rng(9)
        S = _hpd(rng, 20, dof=8, scale=np.full(20, 1e-40))
        legacy = MatrixWhitening.to_9channel(S)              # default 1e-100
        diag = np.real(np.diagonal(S, axis1=-2, axis2=-1))
        assert diag.min() > 1e-100
        assert np.allclose(legacy[0:3], np.log10(diag).T.astype(np.float32))

    def test_a_small_overall_SCALE_does_not_trip_a_relative_floor(self, whitener):
        """Scale is not smallness.

        An absolute floor fires here, at `scale = 1e-9`, and pins all three
        log-diagonal channels at exactly -6. A relative floor must NOT:
        the block is perfectly well conditioned, every diagonal is within a
        factor of a few of `tr/3`, and there is nothing to regularise. What an
        absolute floor "fixes" here is the unit of measurement, not a numerical
        problem.
        """
        rng = np.random.default_rng(10)
        n_cg = whitener.L_ref.shape[0]
        S = _hpd(rng, n_cg, dof=8, scale=np.full(n_cg, 1e-9))
        u = np.asarray(whitener.to_scale_free_9channel(S))
        assert whitener.last_guard.n_floored == 0, whitener.last_guard.summary()
        diag = np.real(np.diagonal(S, axis1=-2, axis2=-1))
        assert np.allclose(u[0:3], np.log10(diag).T, rtol=0.0, atol=1e-9)

    def test_the_relative_floor_bounds_the_SCALE_FREE_channel(self, whitener):
        """What the floor now guarantees: `log10(diag) - log10(tr/3) >= -6`.

        Built from a genuinely near-rank-deficient block (one diagonal 1e-9 of
        the trace), which is the case a floor exists for, rather than from a
        well-conditioned block that merely has a small overall scale.
        """
        n_cg = whitener.L_ref.shape[0]
        rng = np.random.default_rng(31)
        v = rng.normal(size=(n_cg, 3)) + 1j * rng.normal(size=(n_cg, 3))
        v[:, 2] *= 1e-6                        # |v_2|^2 ~ 1e-12 of the trace
        S = np.einsum("ni,nj->nij", v, np.conjugate(v))
        S = 0.5 * (S + np.conjugate(np.swapaxes(S, -1, -2)))
        u = np.asarray(whitener.to_scale_free_9channel(S))
        g = whitener.last_guard
        assert g.n_floored > 0, g.summary()
        tr3 = np.maximum(np.real(np.einsum("nii->n", S)) / 3.0, 1e-100)
        rel = u[0:3] - np.log10(tr3)[None, :]
        assert rel.min() >= np.log10(SEGMENTED_DIAG_FLOOR) - 1e-9, rel.min()
        # ... and the clamp still holds on a block that is EXACTLY rank 1
        for k in range(3):
            assert np.hypot(u[3 + 2 * k], u[4 + 2 * k]).max() <= 1.0 + 1e-12

    def test_floor_is_inert_on_typical_values(self, whitener):
        rng = np.random.default_rng(11)
        n_cg = whitener.L_ref.shape[0]
        S = _hpd(rng, n_cg, dof=8)                           # M ~ 1
        u = whitener.to_scale_free_9channel(S)
        assert u[0:3].min() > np.log10(SEGMENTED_DIAG_FLOOR) + 1.0

    def test_floor_ratio_to_the_prior_minimum_is_lossless(self):
        """The clip costs nothing while `floor << M`.

        `floor / min(M_kk over prior) < 1e-2` is the declared G5 gate; with the
        prior's `min(M_kk) = 1.7e-3` the 1e-6 floor gives 6e-4, whereas 1e-4
        would give 0.06, 6% of the mass in the worst bins.
        """
        m_kk_min_measured = 1.7e-3
        assert SEGMENTED_DIAG_FLOOR / m_kk_min_measured < 1e-2
        assert 1e-4 / m_kk_min_measured > 1e-2

    def test_floor_round_trips_through_save_load(self, whitener, tmp_path):
        p = tmp_path / "w.npz"
        whitener.save(p)
        rt = MatrixWhitening.load(p)
        assert rt.diag_floor == pytest.approx(SEGMENTED_DIAG_FLOOR)
        assert np.array_equal(rt.L_ref, whitener.L_ref)

    def test_legacy_npz_without_the_key_loads_as_legacy(self, tmp_path):
        n_cg = 5
        p = tmp_path / "old.npz"
        np.savez(
            p,
            L_ref=np.tile(np.eye(3, dtype=np.complex128), (n_cg, 1, 1)),
            cg_freqs=np.linspace(1e-4, 1e-2, n_cg),
            theta_noise_ref=np.zeros(10),
            regularization_eps=np.array(1e-6),
        )
        assert MatrixWhitening.load(p).diag_floor == 1e-100


class TestLRefInverseAndAudits:
    def test_inverse_matches_the_triangular_solve_path(self):
        """The device packer's einsum must agree with `whiten`'s two solves."""
        rng = np.random.default_rng(12)
        n_cg = 16
        A = rng.normal(size=(n_cg, 3, 3)) + 1j * rng.normal(size=(n_cg, 3, 3))
        C = np.einsum("nij,nkj->nik", A, np.conjugate(A)) + 3.0 * np.eye(3)
        w = MatrixWhitening.from_C_noise_ref(C, np.linspace(1e-4, 1e-2, n_cg), np.zeros(10))
        S = _hpd(rng, n_cg, dof=8)
        by_solve = w.whiten(S)
        Li = w.L_ref_inv
        by_einsum = np.einsum("nij,njk,nlk->nil", Li, S, np.conjugate(Li))
        rel = np.abs(by_solve - by_einsum) / np.maximum(np.abs(by_solve), 1e-300)
        assert rel.max() < 1e-9
        # and the cache is a cache
        assert w.L_ref_inv is Li

    def test_reg_floor_over_null_eig_flags_rank_deficiency(self):
        """G5: the audit must return > 1 exactly where the regulariser wins."""
        n_cg = 4
        C = np.zeros((n_cg, 3, 3), dtype=np.complex128)
        for j, null in enumerate([1e-2, 1e-6, 1e-10, 1e-14]):
            C[j] = np.diag([1.0, 1.0, null]).astype(np.complex128)
        w = MatrixWhitening.from_C_noise_ref(
            C, np.linspace(1e-4, 1e-2, n_cg), np.zeros(10), regularization_eps=1e-6,
        )
        ratio = w.reg_floor_over_null_eig(C)
        # floor_j = 1e-6 * trace/3 ~ 1e-6 * 0.667
        assert ratio[0] < 1.0            # null 1e-2 >> floor
        assert ratio[-1] > 1e6           # null 1e-14 << floor: regulariser-filled
        assert np.all(np.diff(ratio) > 0)

    def test_whitened_model_diagonal_is_identity_at_the_fiducial(self):
        """`M_kk == 1` when `C(theta) == C_noise_ref`: the sanity anchor for the
        envelope check that catches a dead floor and a float16 overflow."""
        rng = np.random.default_rng(13)
        n_cg = 12
        A = rng.normal(size=(n_cg, 3, 3)) + 1j * rng.normal(size=(n_cg, 3, 3))
        C = np.einsum("nij,nkj->nik", A, np.conjugate(A)) + 3.0 * np.eye(3)
        w = MatrixWhitening.from_C_noise_ref(
            C, np.linspace(1e-4, 1e-2, n_cg), np.zeros(10), regularization_eps=0.0,
        )
        M = w.whitened_model_diagonal(C)
        assert M.shape == (n_cg, 3)
        assert np.allclose(M, 1.0, rtol=1e-9, atol=0.0)

    def test_whitened_model_diagonal_tracks_a_level_shift(self):
        rng = np.random.default_rng(14)
        n_cg = 8
        A = rng.normal(size=(n_cg, 3, 3)) + 1j * rng.normal(size=(n_cg, 3, 3))
        C = np.einsum("nij,nkj->nik", A, np.conjugate(A)) + 3.0 * np.eye(3)
        w = MatrixWhitening.from_C_noise_ref(
            C, np.linspace(1e-4, 1e-2, n_cg), np.zeros(10), regularization_eps=0.0,
        )
        assert np.allclose(w.whitened_model_diagonal(7.5 * C), 7.5, rtol=1e-9)
