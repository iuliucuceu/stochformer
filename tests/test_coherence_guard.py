"""The coherence guard: the relative floor, the |g| clamp, and the escalation.

What each test is for:

* the CLAMP is an invariant of the stored block, so `pack_integrity` can test it
  as one rather than as a tolerance;
* the FLOOR is relative, so it is blind to the overall scale of `S~` and fires
  only on genuine near-rank-deficiency;
* the ESCALATION is graded, and the thresholds are PREDICTED from
  `cond(L_ref^-1)` and the relative floor rather than chosen;
* and the last test pins the REASON: on identical data an absolute floor admits
  a far larger Cauchy-Schwarz violation than the relative one; without it a
  future reader has only an assertion.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from simreturn.data.whitening import (
    SEGMENTED_DIAG_FLOOR,
    CoherenceGuard,
    CoherenceGuardError,
    CoherenceGuardPolicy,
    MatrixWhitening,
    apply_coherence_guard,
    coherence_channels,
    reduce_coherence_guard,
)

N_CG = 48


def _whitener(cond: float = 1e6, n_cg: int = N_CG, seed: int = 0) -> MatrixWhitening:
    """A whitener whose reference is as badly conditioned as LISA's TDI null."""
    rng = np.random.default_rng(seed)
    C = np.zeros((n_cg, 3, 3), dtype=np.complex128)
    lam = np.array([1.0, 1.0 / np.sqrt(cond), 1.0 / cond])
    for k in range(n_cg):
        A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        Q, _ = np.linalg.qr(A)
        C[k] = Q @ np.diag(lam) @ Q.conj().T
        C[k] = 0.5 * (C[k] + C[k].conj().T)
    return MatrixWhitening(
        L_ref=np.linalg.cholesky(C),
        cg_freqs=np.linspace(1e-4, 3e-2, n_cg),
        theta_noise_ref=np.zeros(12),
        diag_floor=SEGMENTED_DIAG_FLOOR,
    )


def _wishart(rng, n_cg: int, dof: int, batch: int = 4, scale=None) -> np.ndarray:
    Z = (rng.normal(size=(batch, n_cg, 3, dof))
         + 1j * rng.normal(size=(batch, n_cg, 3, dof))) / np.sqrt(2.0 * dof)
    S = np.einsum("bnid,bnjd->bnij", Z, np.conjugate(Z))
    if scale is not None:
        S = S * np.asarray(scale)[None, :, None, None]
    return S


class TestTheClamp:
    def test_never_exceeds_one_at_any_dof(self):
        w = _whitener()
        rng = np.random.default_rng(1)
        for dof in (1, 2, 3, 8, 32):
            u = np.asarray(w.to_scale_free_9channel(_wishart(rng, N_CG, dof)))
            for k in range(3):
                g = np.hypot(u[:, 3 + 2 * k, :], u[:, 4 + 2 * k, :])
                assert g.max() <= 1.0 + 1e-12, (dof, k, g.max())

    def test_rank_one_bins_land_at_exactly_one(self):
        """`N_j = 1` is 178 of 512 coarse bins at T_obs = 1 day. The layout was
        chosen so those park at exactly 1; round-off must not put them above it.
        """
        w = _whitener()
        rng = np.random.default_rng(2)
        u = np.asarray(w.to_scale_free_9channel(_wishart(rng, N_CG, dof=1)))
        for k in range(3):
            g = np.hypot(u[:, 3 + 2 * k, :], u[:, 4 + 2 * k, :])
            assert np.allclose(g, 1.0, rtol=0.0, atol=1e-12), (k, g.min(), g.max())

    def test_the_clamp_preserves_phase(self):
        w = _whitener()
        n = 8
        v = np.array([1.0, 1.0, 1.0], dtype=np.complex128)
        S = np.tile(np.outer(v, np.conjugate(v)), (n, 1, 1))
        S[:, 0, 1] *= np.exp(1j * 0.7) * 3.0        # force |g| = 3 with a phase
        S[:, 1, 0] = np.conjugate(S[:, 0, 1])
        log_diag, g, _, abs_g, _ = coherence_channels(S, SEGMENTED_DIAG_FLOOR, xp=np)
        assert abs_g[..., 0].max() == pytest.approx(3.0, rel=1e-9)
        assert np.allclose(np.abs(g[..., 0]), 1.0, atol=1e-12)
        assert np.allclose(np.angle(g[..., 0]), 0.7, atol=1e-12)


class TestTheFloorIsRelative:
    def test_blind_to_the_overall_scale(self):
        w = _whitener()
        rng = np.random.default_rng(3)
        S = _wishart(rng, N_CG, dof=4)
        ref = np.asarray(w.to_scale_free_9channel(S))
        for s in (1e-20, 1e-9, 1e9, 1e20):
            u = np.asarray(w.to_scale_free_9channel(S * s))
            assert np.allclose(u[:, 3:9], ref[:, 3:9], rtol=1e-12, atol=1e-15)
            assert w.last_guard.n_floored == 0

    def test_fires_on_genuine_near_rank_deficiency(self):
        w = _whitener()
        rng = np.random.default_rng(4)
        v = rng.normal(size=(N_CG, 3)) + 1j * rng.normal(size=(N_CG, 3))
        v[:, 2] *= 1e-6
        S = np.einsum("ni,nj->nij", v, np.conjugate(v))
        S = 0.5 * (S + np.conjugate(np.swapaxes(S, -1, -2)))
        w.to_scale_free_9channel(S)
        assert w.last_guard.n_floored > 0
        assert w.last_guard.worst_floor_ratio > 1.0


class TestTheEscalationIsGraded:
    def _block_with_excess(self, excess: float, n: int = 16):
        v = np.ones(3, dtype=np.complex128)
        S = np.tile(np.outer(v, np.conjugate(v)), (n, 1, 1))
        S[:, 0, 1] = 1.0 + float(excess)
        S[:, 1, 0] = np.conjugate(S[:, 0, 1])
        return S

    def test_roundoff_is_silent(self):
        pol = CoherenceGuardPolicy(warn_excess=1e-3, fail_excess=5e-2)
        S = self._block_with_excess(1e-9)
        _, _, d, a, f = coherence_channels(S, SEGMENTED_DIAG_FLOOR, xp=np)
        guard = reduce_coherence_guard(d, a, f, pol)
        assert guard.severity(pol) == "ok"
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            assert apply_coherence_guard(guard, pol, "t") == "ok"
            assert ws == []

    def test_a_small_violation_on_a_few_entries_warns(self):
        """Small AND rare. `_block_with_excess` puts it on every bin, which is
        `fail` by the rate rule (see the next test), so this one perturbs a
        single entry of a healthy block."""
        pol = CoherenceGuardPolicy(warn_excess=1e-3, fail_excess=5e-2,
                                   fail_rate=1e-3)
        rng = np.random.default_rng(21)
        S = _wishart(rng, 2048, dof=8, batch=1)
        d0 = np.real(S[0, 0, 0, 0]) * np.real(S[0, 0, 1, 1])
        S[0, 0, 0, 1] = np.sqrt(d0) * (1.0 + 5e-3)
        S[0, 0, 1, 0] = np.conjugate(S[0, 0, 0, 1])
        _, _, d, a, f = coherence_channels(S, SEGMENTED_DIAG_FLOOR, xp=np)
        guard = reduce_coherence_guard(d, a, f, pol)
        assert guard.n_cs_over_warn == 1, guard.summary()
        assert guard.severity(pol) == "warn", guard.summary()
        with pytest.warns(RuntimeWarning, match=r"max\|g\|-1"):
            apply_coherence_guard(guard, pol, "t")

    def test_a_large_violation_raises(self):
        pol = CoherenceGuardPolicy(warn_excess=1e-3, fail_excess=5e-2)
        S = self._block_with_excess(0.9)
        _, _, d, a, f = coherence_channels(S, SEGMENTED_DIAG_FLOOR, xp=np)
        guard = reduce_coherence_guard(d, a, f, pol)
        assert guard.severity(pol) == "fail"
        with pytest.raises(CoherenceGuardError, match=r"max\|g\|-1"):
            apply_coherence_guard(guard, pol, "t")

    def test_a_LARGE_negative_diagonal_fails_however_rare(self):
        """A block that is genuinely not PSD, at a rate of one in a million.

        This is what the negative-diagonal branch is FOR, and it must fire on
        magnitude alone, with the rate rule nowhere near tripping.
        """
        pol = CoherenceGuardPolicy(warn_excess=1.0, fail_excess=1e6,
                                   fail_rate=1e-3, fail_neg_diag=5e-8)
        guard = CoherenceGuard(
            n_entries=1_000_000, n_nonpos_diag=1, n_floored=0,
            worst_floor_ratio=0.0, max_cs_excess=0.0, n_cs_over_warn=0,
            n_cs_over_fail=0, worst_neg_diag_rel=-0.1,
        )
        assert 1 / 1_000_000 < pol.fail_rate, "the rate rule must not be what fires"
        assert guard.severity(pol) == "fail"

    def test_a_ROUNDOFF_negative_diagonal_only_warns(self):
        """A real production case, its numbers kept as test data.

        ONE strictly-negative whitened diagonal out of 25 165 824, at -6.3e-11 of
        `tr(S~)/3`, sixteen times below that whitener's own predicted round-off, in a
        coarse bin with `N_j = 1` where the covariance is a rank-1 outer product and two
        eigenvalues are EXACTLY zero, so the sign is round-off by construction. Every
        calibrated check passes (`max|g|-1 = 1.7e-4` against a warn at
        3.0e-3, zero entries over it), and the value is clamped to the floor
        before storage anyway. A binary test would kill the job; this must only
        warn.
        """
        pol = CoherenceGuardPolicy(warn_excess=2.998e-3, fail_excess=4.996e-2,
                                   fail_rate=1e-3, fail_neg_diag=4.996e-8)
        guard = CoherenceGuard(
            n_entries=25_165_824, n_nonpos_diag=1, n_floored=2804,
            worst_floor_ratio=3.215e3, max_cs_excess=2.148e-4,
            n_cs_over_warn=0, n_cs_over_fail=0, worst_neg_diag_rel=-6.328e-11,
        )
        assert guard.severity(pol) == "warn"
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            assert apply_coherence_guard(guard, pol, "t") == "warn"
            assert len(ws) == 1
        assert "-6.328e-11" in guard.summary(), (
            "the summary must carry the MAGNITUDE: the count alone is what made "
            "this indistinguishable from a broken block")

    def test_many_small_negative_diagonals_fail_on_rate(self):
        """Individually round-off, collectively a systematic problem."""
        pol = CoherenceGuardPolicy(warn_excess=1.0, fail_excess=1e6,
                                   fail_rate=1e-3, fail_neg_diag=5e-8)
        guard = CoherenceGuard(
            n_entries=1000, n_nonpos_diag=500, n_floored=0,
            worst_floor_ratio=0.0, max_cs_excess=0.0, n_cs_over_warn=0,
            n_cs_over_fail=0, worst_neg_diag_rel=-1e-13,
        )
        assert guard.severity(pol) == "fail"

    def test_an_older_guard_without_the_field_reads_as_no_negative(self):
        """`worst_neg_diag_rel` defaults to 0.0, i.e. "there was none"."""
        guard = CoherenceGuard(
            n_entries=100, n_nonpos_diag=0, n_floored=0, worst_floor_ratio=0.0,
            max_cs_excess=0.0, n_cs_over_warn=0, n_cs_over_fail=0,
        )
        assert guard.worst_neg_diag_rel == 0.0
        assert guard.severity(CoherenceGuardPolicy()) == "ok"

    def test_a_small_excess_on_many_entries_fails(self):
        """A peak below the fail threshold but on a large FRACTION of entries is
        a systematic problem, not round-off."""
        pol = CoherenceGuardPolicy(warn_excess=1e-3, fail_excess=5e-2,
                                   fail_rate=1e-3)
        guard = CoherenceGuard(
            n_entries=1000, n_nonpos_diag=0, n_floored=0, worst_floor_ratio=0.0,
            max_cs_excess=2e-3, n_cs_over_warn=500, n_cs_over_fail=0,
        )
        assert guard.severity(pol) == "fail"


class TestThePolicyIsPredicted:
    def test_the_bound_is_an_upper_bound_on_the_realised_excess(self):
        """`3 eps cond^2 / rel_floor` must bound what the numerics actually do.

        This is the prediction the whole design rests on: the relative floor
        makes `tr(S~)` cancel out of the round-off bound on `|g| - 1`. If this
        test fails, `from_whitener` is optimistic and the warn threshold will
        fire on healthy data.
        """
        rng = np.random.default_rng(5)
        for cond in (1e2, 1e6, 1e10):
            w = _whitener(cond=cond, seed=int(np.log10(cond)))
            # cond^2 = 1e20 puts the predicted ceiling at 6.7, i.e. above the
            # channel's own range, and the policy has to say so about itself
            # rather than hand back a threshold nothing can violate.
            if cond >= 1e10:
                with pytest.warns(RuntimeWarning, match="toothless"):
                    pol = w.guard_policy
                assert pol.warn_excess == 0.5 and pol.fail_excess == 1.0
                continue
            pol = w.guard_policy
            worst = -np.inf
            for dof in (1, 2, 4):
                S = _wishart(rng, N_CG, dof=dof, batch=8,
                             scale=np.logspace(-6, 6, N_CG))
                St = w.whiten(S)
                _, _, d, a, f = coherence_channels(St, SEGMENTED_DIAG_FLOOR, xp=np)
                worst = max(worst, float(reduce_coherence_guard(d, a, f, pol)
                                         .max_cs_excess))
            assert worst <= pol.warn_excess, (
                f"cond={cond:g}: realised excess {worst:.3e} exceeds the "
                f"predicted warn threshold {pol.warn_excess:.3e}"
            )

    def test_the_negative_diagonal_bound_is_predicted_and_floor_INdependent(self):
        """`fail_neg_diag = fail_margin * 3 eps cond^2`, with no `rel_floor`.

        The `|g|` bound divides by `rel_floor` only because the coherence
        divides by `sqrt(d_i d_j)`, which the floor bounds below. The diagonal
        is not divided by anything, so its bound must NOT move with the floor.
        With no bound of its own there would be nothing to grade against.
        """
        Li = np.linalg.inv(np.linalg.cholesky(
            np.tile(np.eye(3, dtype=np.complex128), (8, 1, 1))))
        p1 = CoherenceGuardPolicy.from_whitener(Li, 1e-6)
        p2 = CoherenceGuardPolicy.from_whitener(Li, 1e-3)
        assert p1.fail_neg_diag == pytest.approx(p2.fail_neg_diag, rel=1e-12), (
            "the negative-diagonal bound must not depend on the floor")
        assert p1.warn_excess / p2.warn_excess == pytest.approx(1e3, rel=1e-9), (
            "...while the |g| bound must")

    def test_the_negative_bound_is_an_upper_bound_on_realised_roundoff(self):
        """The prediction the grading rests on, on rank-DEFICIENT blocks.

        `dof < 3` makes the 3x3 exactly singular, so two eigenvalues are
        analytically zero and their whitened diagonals are pure cancellation,
        the regime of the real case above. Whatever negatives that produces must sit
        inside the predicted threshold, or `from_whitener` is optimistic and
        the fail will fire on healthy data again.
        """
        rng = np.random.default_rng(7)
        for cond in (1e2, 1e6):
            w = _whitener(cond=cond, seed=int(np.log10(cond)))
            pol = w.guard_policy
            worst = 0.0
            for dof in (1, 2):
                S = _wishart(rng, N_CG, dof=dof, batch=32,
                             scale=np.logspace(-6, 6, N_CG))
                St = w.whiten(S)
                _, _, d, a, f = coherence_channels(St, SEGMENTED_DIAG_FLOOR, xp=np)
                worst = min(worst, float(reduce_coherence_guard(d, a, f, pol)
                                         .worst_neg_diag_rel))
            assert worst >= -pol.fail_neg_diag, (
                f"cond={cond:g}: realised negative diagonal {worst:.3e} breaches "
                f"the predicted threshold {-pol.fail_neg_diag:.3e} on data that "
                f"is only rank-deficient, not corrupt")

    def test_the_bound_scales_the_way_the_derivation_says(self):
        rng = np.random.default_rng(6)
        p1 = CoherenceGuardPolicy.from_whitener(
            np.linalg.inv(np.linalg.cholesky(
                np.tile(np.eye(3, dtype=np.complex128), (8, 1, 1)))), 1e-6)
        p2 = CoherenceGuardPolicy.from_whitener(
            np.linalg.inv(np.linalg.cholesky(
                np.tile(np.eye(3, dtype=np.complex128), (8, 1, 1)))), 1e-3)
        # tighter floor coefficient -> looser bound, exactly in proportion
        assert p1.warn_excess / p2.warn_excess == pytest.approx(1e3, rel=1e-9)
        assert rng is not None


def test_the_relative_floor_admits_less_violation_than_the_absolute_one():
    """WHY the floor is relative, on identical data.

    With an ABSOLUTE floor `f` the round-off bound on `|g| - 1` carries a factor
    `max(tr S~) / f`; with a relative floor the trace cancels. On a production
    whitener the predicted ceilings differ by about five decades, enough to push
    stored coherences well above 1.

    Reproduced here in miniature: a block whose trace is large in some bins and
    whose third diagonal is tiny, which is the LISA TDI null-mode geometry.
    """
    n = 64
    rng = np.random.default_rng(7)
    v = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
    v[:, 2] *= 1e-7
    v *= np.logspace(0, 4, n)[:, None]                  # tr spans 8 decades
    S = np.einsum("ni,nj->nij", v, np.conjugate(v))
    S = 0.5 * (S + np.conjugate(np.swapaxes(S, -1, -2)))
    # perturb by a fixed relative amount, standing in for congruence round-off
    S = S + (rng.normal(size=S.shape) * 1e-12 * np.abs(S).max(axis=(-1, -2))
             [:, None, None])
    S = 0.5 * (S + np.conjugate(np.swapaxes(S, -1, -2)))

    diag = np.real(np.einsum("nii->ni", S))
    tr3 = np.maximum(diag.sum(-1) / 3.0, 1e-100)

    def peak_excess(floor_per_entry):
        d = np.maximum(diag, floor_per_entry)
        worst = 0.0
        for i, j in ((0, 1), (0, 2), (1, 2)):
            worst = max(worst, float(
                (np.abs(S[:, i, j]) / np.sqrt(d[:, i] * d[:, j])).max() - 1.0))
        return worst

    abs_peak = peak_excess(np.full_like(diag, SEGMENTED_DIAG_FLOOR))
    rel_peak = peak_excess(
        np.broadcast_to((SEGMENTED_DIAG_FLOOR * tr3)[:, None], diag.shape))
    assert rel_peak < abs_peak, (rel_peak, abs_peak)
    assert abs_peak / max(rel_peak, 1e-300) > 10.0, (abs_peak, rel_peak)
