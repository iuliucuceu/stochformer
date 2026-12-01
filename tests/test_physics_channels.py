"""The 13 derived physics channels and the null-mode direction.

CPU-fast, numpy-only: the bases here are synthesised rather than built from
`backgrounds`, which is enough to falsify the algebra, the scale-freeness, the
theoretical bounds, and the null-direction convention. The backgrounds-marked
builder test is `test_physics_channels_build.py`.

The load-bearing group is `TestNullDirection`. Plausible but wrong definitions of
that channel pass every check written at the FIDUCIAL, where the whitened model
diagonal is the identity by construction. The tests here are written against
`C(theta)` and against the power LEAKAGE ratio, not against a cosine.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.data.physics_channels import (
    CH_DET_NORM,
    CH_I2_NORM,
    CH_LOG_TR,
    CH_MOSA,
    CH_NULL,
    N_DERIVED_CHANNELS,
    NULL_EXISTS_CUT,
    PhysicsChannelBasis,
    null_direction_from_C_noise,
    to_22channel,
)
from simreturn.data.whitening import SEGMENTED_DIAG_FLOOR, MatrixWhitening


N = 24
MOSAS = (12, 23, 31, 13, 21, 32)


def _rank_deficient_C(rng, n, lam2_over_lam0):
    """`(n, 3, 3)` HPD with a PRESCRIBED smallest-eigenvalue ratio per bin.

    Built as `U diag(1, 1, r) U^H` with a random unitary `U` per bin, so the null
    direction is known exactly and is NOT `(1,1,1)/sqrt(3)`, which is the whole
    point: a test that used the symmetric configuration could not detect a wrong
    null direction.
    """
    A = rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3))
    U, _ = np.linalg.qr(A)
    lam = np.stack([
        np.ones(n), np.full(n, 0.7), np.asarray(lam2_over_lam0, dtype=np.float64) * np.ones(n)
    ], axis=1)
    C = np.einsum("nij,nj,nkj->nik", U, lam, np.conjugate(U))
    return 0.5 * (C + np.conjugate(np.swapaxes(C, -1, -2))), U[:, :, 2], lam


def _basis_for(C_noise, whitening, rng):
    n = C_noise.shape[0]
    Li = whitening.L_ref_inv
    B_raw = np.stack([
        np.einsum("nij,nkj->nik", a, np.conjugate(a)) + 0.5 * np.eye(3)
        for a in (
            rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3)),
            rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3)),
            rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3)),
        )
    ]).astype(np.complex128)
    B_tilde = np.einsum("nij,knjl,nml->knim", Li, B_raw, np.conjugate(Li))
    t_raw = (rng.normal(size=(6, n, 3)) + 1j * rng.normal(size=(6, n, 3))).astype(np.complex128)
    t_tilde = np.einsum("nij,mnj->mni", Li, t_raw)
    w, w_norm2, lam_ratio = null_direction_from_C_noise(C_noise, whitening.L_ref)
    return PhysicsChannelBasis(
        freqs=np.geomspace(7e-5, 2.9e-2, n),
        B_tilde=B_tilde,
        B_norm=np.linalg.norm(B_tilde.reshape(3, n, 9), axis=-1),
        t_tilde=t_tilde,
        t_norm2=np.real(np.einsum("mni,mni->mn", np.conjugate(t_tilde), t_tilde)),
        mosa_ids=np.asarray(MOSAS, dtype=np.int64),
        null_dir_whitened=w,
        null_norm2=w_norm2,
        lam_ratio=lam_ratio,
        whitener_theta_noise_ref=np.zeros(12),
    ), B_raw, t_raw


@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    C_noise, v_true, _ = _rank_deficient_C(rng, N, 1e-8)
    w = MatrixWhitening.from_C_noise_ref(
        C_noise, np.geomspace(7e-5, 2.9e-2, N), np.zeros(12),
        regularization_eps=1e-6, diag_floor=SEGMENTED_DIAG_FLOOR,
    )
    basis, B_raw, t_raw = _basis_for(C_noise, w, rng)
    return dict(C_noise=C_noise, v_true=v_true, whitening=w, basis=basis,
                B_raw=B_raw, t_raw=t_raw, rng=rng)


def _hpd_sample(rng, n, dof=8, scale=None):
    S = np.zeros((n, 3, 3), dtype=np.complex128)
    for j in range(n):
        s = 1.0 if scale is None else float(scale[j])
        z = (rng.normal(size=(dof, 3)) + 1j * rng.normal(size=(dof, 3))) / np.sqrt(2.0)
        S[j] = (z.conj().T @ z) / dof * s
    return S


# ---------------------------------------------------------------------------


class TestShapesAndBounds:
    def test_channel_count_and_shape(self, setup):
        S = _hpd_sample(setup["rng"], N)
        d = setup["basis"].derived_channels(S)
        assert d.shape == (N_DERIVED_CHANNELS, N) == (13, N)
        full = to_22channel(S, setup["whitening"], setup["basis"])
        assert full.shape == (22, N)

    def test_batched(self, setup):
        S = np.stack([_hpd_sample(setup["rng"], N) for _ in range(5)])
        assert setup["basis"].derived_channels(S).shape == (5, 13, N)
        assert to_22channel(S, setup["whitening"], setup["basis"]).shape == (5, 22, N)

    def test_invariant_bounds(self, setup):
        """`I2/tr^2 in [0, 1/3]`, `det/tr^3 in [0, 1/27]`."""
        S = _hpd_sample(setup["rng"], N, dof=12)
        d = setup["basis"].derived_channels(S)
        assert np.all(d[CH_I2_NORM] >= -1e-12)
        assert np.all(d[CH_I2_NORM] <= 1.0 / 3.0 + 1e-12)
        assert np.all(d[CH_DET_NORM] >= -1e-12)
        assert np.all(d[CH_DET_NORM] <= 1.0 / 27.0 + 1e-12)

    def test_rayleigh_quotients_are_non_negative_and_bounded(self, setup):
        """A quotient / tr cannot exceed 1 for an HPD `S~`."""
        S = _hpd_sample(setup["rng"], N, dof=12)
        d = setup["basis"].derived_channels(S)
        for ch in list(range(CH_MOSA.start, CH_MOSA.stop)) + [CH_NULL]:
            assert np.all(d[ch] >= -1e-12), f"channel {ch} negative"
            assert np.all(d[ch] <= 1.0 + 1e-9), f"channel {ch} above 1"

    def test_wrong_bin_count_is_refused(self, setup):
        with pytest.raises(ValueError, match="bins, basis has"):
            setup["basis"].derived_channels(_hpd_sample(setup["rng"], N + 1))


class TestScaleFreeness:
    def test_every_channel_but_log_tr_is_scale_invariant(self, setup):
        """`S~ -> c S~` must leave 12 of the 13 unchanged and shift `log10 tr` by log c."""
        S = _hpd_sample(setup["rng"], N, dof=8)
        d1 = setup["basis"].derived_channels(S)
        c = 1.0e7
        d2 = setup["basis"].derived_channels(c * S)
        assert np.allclose(d2[CH_LOG_TR], d1[CH_LOG_TR] + np.log10(c), rtol=0, atol=1e-9)
        others = [i for i in range(13) if i != CH_LOG_TR]
        assert np.allclose(d2[others], d1[others], rtol=1e-9, atol=0.0)

    def test_per_bin_scale_spread_does_not_leak(self, setup):
        """A 10-decade per-bin scale spread must not move the ratio channels."""
        rng = setup["rng"]
        S = _hpd_sample(rng, N, dof=8)
        scale = np.logspace(-5, 5, N)
        d1 = setup["basis"].derived_channels(S)
        d2 = setup["basis"].derived_channels(S * scale[:, None, None])
        others = [i for i in range(13) if i != CH_LOG_TR]
        assert np.allclose(d2[others], d1[others], rtol=1e-9, atol=0.0)

    def test_derived_channels_are_a_function_of_the_core_nine(self, setup):
        """G5: `physics_channels: stored | embedder` must be ONE code path.

        The 13 derived channels are functions of the 9 core ones, so recomputing
        them from the round-tripped core must reproduce them.
        """
        w, basis = setup["whitening"], setup["basis"]
        S = _hpd_sample(setup["rng"], N, dof=8)
        direct = basis.derived_channels(S)
        core = w.to_scale_free_9channel(S)
        S_again = w.from_scale_free_9channel(core)
        via_core = basis.derived_channels(S_again)
        assert np.allclose(direct, via_core, rtol=1e-9, atol=1e-12)


class TestContractionCorrectness:
    def test_component_projection_matches_the_raw_definition(self, setup):
        """ch 3..5 must equal `tr(B~_k^H S~) / (||B~_k||_F tr(S~))`.

        The reference is built with an EXPLICIT per-bin matrix product,
        `np.trace(B.conj().T @ S)`, deliberately: an
        `einsum("nji,nij->n", conj(B), S)` reference is `tr(B^H conj(S))`, an
        index-order error an implementation can share. An explicit product has no
        index convention to get wrong.
        """
        w, basis = setup["whitening"], setup["basis"]
        S_raw = _hpd_sample(setup["rng"], N, dof=8)
        S_t = w.whiten(S_raw)
        d = basis.derived_channels(S_t)
        tr_t = np.real(np.einsum("nii->n", S_t))
        for k in range(3):
            B = np.asarray(basis.B_tilde[k])
            want = np.array([
                np.real(np.trace(B[n].conj().T @ S_t[n])) for n in range(N)
            ]) / (basis.B_norm[k] * tr_t)
            assert np.allclose(d[3 + k], want, rtol=1e-9, atol=0.0)

    def test_component_projection_is_the_hilbert_schmidt_inner_product(self, setup):
        """And it must NOT be `tr(B^H conj(S))`. Pinned separately so that
        convention cannot silently return."""
        w, basis = setup["whitening"], setup["basis"]
        S_t = w.whiten(_hpd_sample(setup["rng"], N, dof=8))
        d = basis.derived_channels(S_t)
        tr_t = np.real(np.einsum("nii->n", S_t))
        worst = 0.0
        for k in range(3):
            B = np.asarray(basis.B_tilde[k])
            wrong = np.real(
                np.einsum("nji,nij->n", np.conjugate(B), S_t)
            ) / (basis.B_norm[k] * tr_t)
            worst = max(worst, float(np.max(np.abs(d[3 + k] - wrong))))
        assert worst > 0.0, (
            "the component channel now agrees with tr(B^H conj(S)) on this "
            "sample, so this test proves nothing; pick a sample with more "
            "imaginary off-diagonal content"
        )

    def test_mosa_channel_responds_to_its_own_glitch_direction(self, setup):
        """A rank-1 `S~` along `t~_m` must light up channel `m` and no other."""
        basis = setup["basis"]
        for m in range(6):
            t = basis.t_tilde[m]
            S = np.einsum("ni,nj->nij", t, np.conjugate(t))
            d = basis.derived_channels(S)
            mine = d[CH_MOSA.start + m]
            # Rayleigh quotient of t t^H along t is ||t||^2, and tr = ||t||^2
            assert np.allclose(mine, 1.0, rtol=1e-9)
            others = [CH_MOSA.start + j for j in range(6) if j != m]
            assert np.all(d[others] < 1.0 - 1e-9)

    def test_null_channel_reproduces_the_physical_null_power(self, setup):
        """`w = L_ref^H v_min` must give `w^H S~ w == v_min^H S v_min` exactly.

        This is the `L_ref^H` vs `L_ref^{-1}` correction: a linear FUNCTIONAL
        transforms with `L_ref^H`. Getting it wrong yields a different (still
        fixed, still scale-free, but physically meaningless) quantity.
        """
        w_obj, basis = setup["whitening"], setup["basis"]
        S_raw = _hpd_sample(setup["rng"], N, dof=8)
        S_t = w_obj.whiten(S_raw)
        v = np.linalg.eigh(setup["C_noise"])[1][:, :, 0]
        # match the module's phase convention
        lead = np.argmax(np.abs(v), axis=1)
        ph = np.take_along_axis(v, lead[:, None], axis=1)[:, 0]
        v = v * np.conjugate(ph / np.abs(ph))[:, None]
        physical = np.real(np.einsum("ni,nij,nj->n", np.conjugate(v), S_raw, v))
        whitened = np.real(
            np.einsum("ni,nij,nj->n", np.conjugate(basis.null_dir_whitened), S_t,
                      basis.null_dir_whitened)
        )
        rel = np.abs(whitened - physical) / np.abs(physical)
        assert rel.max() < 1e-8

    def test_using_L_inv_instead_of_L_H_would_be_wrong(self, setup):
        """The `L_ref^{-1}` convention does NOT reproduce the physical null power.

        Asserted on the quantity that matters rather than on an angle between the
        two directions: the whole point of `L_ref^H` is that
        `(L^H v)^H S~ (L^H v) == v^H S v` identically, and `L^{-1} v` gives some
        other (well-defined but physically meaningless) number.
        """
        w_obj = setup["whitening"]
        S_raw = _hpd_sample(setup["rng"], N, dof=8)
        S_t = w_obj.whiten(S_raw)
        v = np.linalg.eigh(setup["C_noise"])[1][:, :, 0]
        physical = np.real(np.einsum("ni,nij,nj->n", np.conjugate(v), S_raw, v))

        good = np.einsum("nij,nj->ni", np.conjugate(np.swapaxes(w_obj.L_ref, -1, -2)), v)
        bad = np.einsum("nij,nj->ni", w_obj.L_ref_inv, v)
        q_good = np.real(np.einsum("ni,nij,nj->n", np.conjugate(good), S_t, good))
        q_bad = np.real(np.einsum("ni,nij,nj->n", np.conjugate(bad), S_t, bad))
        assert np.allclose(q_good, physical, rtol=1e-8, atol=0.0)
        # the wrong convention is off by many orders of magnitude
        assert np.median(q_bad / physical) > 1e3 or np.median(q_bad / physical) < 1e-3


class TestNullDirection:
    """Written against C(theta) and the power LEAKAGE ratio.

    Wrong definitions of this channel pass fiducial-only checks, so every test
    here perturbs the covariance away from the whitener's fiducial.
    """

    def test_leakage_is_unity_at_the_fiducial(self, setup):
        C = setup["C_noise"]
        v = np.linalg.eigh(C)[1][:, :, 0]
        lam = np.linalg.eigvalsh(C)
        leak = np.real(np.einsum("ni,nij,nj->n", np.conjugate(v), C, v)) / lam[:, 0]
        # float64 roundoff, amplified by the 1e-8 eigenvalue ratio of the fixture
        assert np.allclose(leak, 1.0, rtol=1e-6)

    def test_leakage_survives_a_theta_like_remixing(self, setup):
        """The physical reason the direction is theta-robust.

        OMS, TM and the isotropic signal share the same null in the
        long-wavelength limit, so any POSITIVE combination keeps it. Modelled here
        by remixing three matrices that share a null direction with random
        positive weights spanning 3 decades, and checking the fiducial null
        direction still monitors the mixture.
        """
        rng = np.random.default_rng(3)
        n = N
        A = rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3))
        U, _ = np.linalg.qr(A)
        v_shared = U[:, :, 2]
        comps = []
        for _ in range(3):
            lam = np.stack([np.ones(n), rng.uniform(0.3, 1.0, n), np.full(n, 1e-8)], axis=1)
            comps.append(np.einsum("nij,nj,nkj->nik", U, lam, np.conjugate(U)))
        C_ref = sum(comps)
        L = np.linalg.cholesky(C_ref + 1e-6 * (np.real(np.einsum("nii->n", C_ref))[:, None, None] / 3) * np.eye(3))
        w, w_norm2, _ = null_direction_from_C_noise(C_ref, L)
        worst = 0.0
        for _ in range(40):
            weights = 10.0 ** rng.uniform(-1.5, 1.5, 3)
            C_theta = sum(wt * c for wt, c in zip(weights, comps))
            lam_min = np.linalg.eigvalsh(C_theta)[:, 0]
            Li = np.linalg.inv(L)
            S_t = np.einsum("nij,njk,nlk->nil", Li, C_theta, np.conjugate(Li))
            got = np.real(np.einsum("ni,nij,nj->n", np.conjugate(w), S_t, w))
            worst = max(worst, float((got / lam_min).max()))
        assert worst < 1.1, f"leakage {worst:.3f} — the direction is not theta-robust"
        del v_shared, w_norm2

    def test_a_fixed_symmetric_direction_would_fail_the_same_test(self):
        """`(1,1,1)/sqrt(3)` is only the null under the symmetric configuration.

        The negative control for the test above: with the null direction rotated
        away from the symmetric one, the symmetric projection leaks catastrophically.
        Written so a future refactor cannot quietly reintroduce it.
        """
        rng = np.random.default_rng(4)
        n = 32
        C, v_true, lam = _rank_deficient_C(rng, n, 1e-8)
        a = np.full((n, 3), 1.0 / np.sqrt(3.0)) + 0j
        lam_min = np.linalg.eigvalsh(C)[:, 0]
        leak_a = np.real(np.einsum("ni,nij,nj->n", np.conjugate(a), C, a)) / lam_min
        leak_v = np.real(np.einsum("ni,nij,nj->n", np.conjugate(v_true), C, v_true)) / lam_min
        assert np.median(leak_a) > 1e4, "fixture is not rotated away from symmetric"
        assert np.allclose(leak_v, 1.0, rtol=1e-6)

    def test_lam_ratio_is_recorded_and_flags_where_a_null_exists(self, setup):
        basis = setup["basis"]
        assert np.all(basis.lam_ratio > 0)
        assert np.all(basis.lam_ratio < 1.0 + 1e-12)
        # this fixture is rank-deficient everywhere by construction
        assert basis.null_is_meaningful.all()

    def test_full_rank_bins_are_flagged_as_not_meaningful(self):
        """Above ~3.75 mHz there is no null; the flag must say so."""
        rng = np.random.default_rng(5)
        n = 16
        C, _, _ = _rank_deficient_C(rng, n, 0.5)     # nearly isotropic
        L = np.linalg.cholesky(C + 1e-6 * np.eye(3))
        _, _, lam_ratio = null_direction_from_C_noise(C, L)
        assert np.all(lam_ratio > NULL_EXISTS_CUT)
        basis_like = lam_ratio < NULL_EXISTS_CUT
        assert not basis_like.any()

    def test_phase_convention_is_deterministic(self, setup):
        """The eigenvector's phase is arbitrary; the saved array must not be."""
        C = setup["C_noise"]
        L = setup["whitening"].L_ref
        w1, n1, r1 = null_direction_from_C_noise(C, L)
        w2, n2, r2 = null_direction_from_C_noise(C.copy(), L.copy())
        assert np.array_equal(w1, w2) and np.array_equal(n1, n2) and np.array_equal(r1, r2)

    def test_channel_is_invariant_to_the_eigenvector_phase(self, setup):
        """It is a quadratic form, so a global phase must not matter."""
        basis = setup["basis"]
        S = _hpd_sample(setup["rng"], N, dof=8)
        d1 = basis.derived_channels(S)
        import dataclasses

        flipped = dataclasses.replace(
            basis, null_dir_whitened=basis.null_dir_whitened * np.exp(1j * 0.7)
        )
        assert np.allclose(d1[CH_NULL], flipped.derived_channels(S)[CH_NULL], rtol=1e-12)


class TestEmbedderConstantsAndIO:
    def test_embedder_constants_are_the_two_theta_independent_channels(self, setup):
        c = setup["basis"].embedder_constants()
        assert c.shape == (2, N)
        assert np.allclose(c[0], np.log10(setup["basis"].freqs))
        assert np.allclose(c[1], np.log10(setup["basis"].lam_ratio))

    def test_roundtrip(self, setup, tmp_path):
        p = tmp_path / "basis.npz"
        setup["basis"].save(p)
        rt = PhysicsChannelBasis.load(p)
        for f in ("freqs", "B_tilde", "B_norm", "t_tilde", "t_norm2", "mosa_ids",
                  "null_dir_whitened", "null_norm2", "lam_ratio"):
            assert np.array_equal(getattr(rt, f), getattr(setup["basis"], f)), f
        S = _hpd_sample(setup["rng"], N)
        assert np.array_equal(
            rt.derived_channels(S), setup["basis"].derived_channels(S)
        )

    def test_shape_validation_on_construction(self, setup):
        import dataclasses

        with pytest.raises(ValueError, match="null_dir_whitened must be"):
            dataclasses.replace(
                setup["basis"], null_dir_whitened=np.zeros((N + 1, 3), dtype=np.complex128)
            )
        with pytest.raises(ValueError, match="B_tilde must be"):
            dataclasses.replace(setup["basis"], B_tilde=np.zeros((3, N, 2, 2), dtype=np.complex128))


class TestFiniteness:
    def test_zero_data_does_not_produce_nan(self, setup):
        """A dropped segment zeroes the data, so `tr = 0` exactly.

        The pooled block must survive it: `log10 tr` saturates at the floor rather
        than going to -inf, and every ratio channel is 0, not 0/0.
        """
        S = np.zeros((N, 3, 3), dtype=np.complex128)
        d = setup["basis"].derived_channels(S)
        assert np.isfinite(d).all(), "NaN/inf on an all-zero (dropped) segment"
        # The data channels are zeroed where absent, so EVERY channel is exactly 0,
        # including log10 tr, which must not reach the z-score as a large negative
        # outlier.
        assert np.all(d == 0.0)

    def test_partially_dropped_batch_leaves_present_segments_untouched(self, setup):
        """Masking must be per bin, not a whole-array branch."""
        rng = setup["rng"]
        S = _hpd_sample(rng, N, dof=8)
        S_mixed = S.copy()
        S_mixed[::3] = 0.0
        d_full = setup["basis"].derived_channels(S)
        d_mixed = setup["basis"].derived_channels(S_mixed)
        keep = np.ones(N, dtype=bool)
        keep[::3] = False
        assert np.isfinite(d_mixed).all()
        assert np.allclose(d_mixed[:, keep], d_full[:, keep], rtol=1e-12, atol=0.0)
        assert np.all(d_mixed[:, ~keep] == 0.0)

    def test_cubed_denominator_does_not_underflow(self, setup):
        """The bug this floor exists for: a 1e-300 floor cubes to exactly 0.

        Deliberately feeds a trace far below any physical value but still nonzero,
        so the masked path is NOT taken and the floor itself has to hold.
        """
        S = _hpd_sample(setup["rng"], N, dof=8) * 1e-250
        d = setup["basis"].derived_channels(S)
        assert np.isfinite(d).all(), "underflow in the tr^3 denominator"

    def test_rank_one_data_is_finite(self, setup):
        """`N_j = 1` gives an exactly rank-1 `S~`; `det` and `I2` vanish."""
        rng = setup["rng"]
        z = rng.normal(size=(N, 3)) + 1j * rng.normal(size=(N, 3))
        S = np.einsum("ni,nj->nij", z, np.conjugate(z))
        d = setup["basis"].derived_channels(S)
        assert np.isfinite(d).all()
        assert np.abs(d[CH_DET_NORM]).max() < 1e-9
        assert np.abs(d[CH_I2_NORM]).max() < 1e-9
