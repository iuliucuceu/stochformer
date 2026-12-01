"""The 46-channel fixed front end: bounds, the two NaN sites (G15), and G14.

CPU-fast, numpy-only. The synthetic glitch used for G14 is the exact analytic form
the mechanism relies on (`z~_k = noise + a m_k exp(-2 pi i f_k tau)`), so this
file tests the STATISTIC. `test_amplitude_frontend_build.py` would test it against
the real shapelet through the simulator.

G15 (finiteness) is the group that matters most here: a dropped segment creates two
NaN sites. "The gap pattern needs no signature change anywhere" is true for the
pooled block and false for this front end.
Nine channels divide by `tr`, three take `arg(z~)`, and twelve reference
`z~_{k+1}`.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.data.amplitude_frontend import (
    CH_ASINH,
    CH_LOG_F,
    CH_LOG_TR,
    CH_MOSA_CROSSBIN,
    CH_MOSA_POWER,
    CH_NULL_POWER,
    CH_NULL_VALIDITY,
    CH_POWER_SIMPLEX,
    CH_RAW_CROSSBIN,
    CH_REL_PHASE,
    N_FRONTEND_CHANNELS,
    TDI2_GROUP_DELAY_SECONDS,
    crossbin_tau_estimate,
    frontend_channel_labels,
    frontend_channels,
)
from simreturn.data.physics_channels import PhysicsChannelBasis, null_direction_from_C_noise


N = 96
T_CHUNK = 28800.0
DF = 1.0 / T_CHUNK


@pytest.fixture
def basis():
    """A synthetic basis on a linear Fourier-like grid."""
    rng = np.random.default_rng(0)
    freqs = np.arange(2, 2 + N) * DF
    A = rng.normal(size=(N, 3, 3)) + 1j * rng.normal(size=(N, 3, 3))
    C = np.einsum("nij,nkj->nik", A, np.conjugate(A)) + 2.0 * np.eye(3)
    C = 0.5 * (C + np.conjugate(np.swapaxes(C, -1, -2)))
    L = np.linalg.cholesky(C)
    Li = np.linalg.inv(L)
    B_raw = np.stack([
        np.einsum("nij,nkj->nik", a, np.conjugate(a)) + 0.5 * np.eye(3)
        for a in (rng.normal(size=(N, 3, 3)) + 1j * rng.normal(size=(N, 3, 3))
                  for _ in range(3))
    ]).astype(np.complex128)
    B_t = np.einsum("nij,knjl,nml->knim", Li, B_raw, np.conjugate(Li))
    t_raw = (rng.normal(size=(6, N, 3)) + 1j * rng.normal(size=(6, N, 3))).astype(np.complex128)
    t_t = np.einsum("nij,mnj->mni", Li, t_raw)
    w, w2, lr = null_direction_from_C_noise(C, L)
    return PhysicsChannelBasis(
        freqs=freqs, B_tilde=B_t,
        B_norm=np.linalg.norm(B_t.reshape(3, N, 9), axis=-1),
        t_tilde=t_t,
        t_norm2=np.real(np.einsum("mni,mni->mn", np.conjugate(t_t), t_t)),
        mosa_ids=np.asarray([12, 23, 31, 13, 21, 32]),
        null_dir_whitened=w, null_norm2=w2, lam_ratio=lr,
        whitener_theta_noise_ref=np.zeros(12),
    )


def _noise(rng, leading=()):
    shape = leading + (N, 3)
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0)


# ---------------------------------------------------------------------------


class TestShapeAndBounds:
    def test_shape_and_labels(self, basis):
        z = _noise(np.random.default_rng(1))
        f = frontend_channels(z, basis)
        assert f.shape == (N_FRONTEND_CHANNELS, N) == (46, N)
        assert len(frontend_channel_labels()) == 46

    def test_batched_over_chunks(self, basis):
        z = _noise(np.random.default_rng(2), leading=(4, 35))
        f = frontend_channels(z, basis)
        assert f.shape == (4, 35, 46, N)

    def test_power_channels_lie_on_the_simplex(self, basis):
        z = _noise(np.random.default_rng(3))
        f = frontend_channels(z, basis)
        p = f[CH_POWER_SIMPLEX]
        assert np.all(p >= -1e-12) and np.all(p <= 1.0 + 1e-12)
        assert np.allclose(p.sum(axis=0), 1.0, atol=1e-12)

    def test_phase_channels_are_unit_modulus(self, basis):
        z = _noise(np.random.default_rng(4))
        f = frontend_channels(z, basis)
        for blk in (CH_REL_PHASE, CH_MOSA_CROSSBIN, CH_RAW_CROSSBIN):
            ch = f[blk]
            mod = np.hypot(ch[0::2], ch[1::2])
            # the last bin of the cross-bin blocks is zero by construction
            interior = mod[..., :-1] if blk is not CH_REL_PHASE else mod
            assert np.allclose(interior, 1.0, atol=1e-9), f"{blk} not unit modulus"

    def test_ratio_channels_are_bounded(self, basis):
        z = _noise(np.random.default_rng(5))
        f = frontend_channels(z, basis)
        for blk in (CH_MOSA_POWER, slice(CH_NULL_POWER, CH_NULL_POWER + 1)):
            assert np.all(f[blk] >= -1e-12)
            assert np.all(f[blk] <= 1.0 + 1e-9)

    def test_scale_invariance_of_everything_but_log_tr(self, basis):
        """`z~ -> c z~` shifts only `log10 tr`, by `2 log10 c`."""
        z = _noise(np.random.default_rng(6))
        f1 = frontend_channels(z, basis)
        c = 500.0
        f2 = frontend_channels(c * z, basis)
        assert np.allclose(
            f2[CH_LOG_TR], f1[CH_LOG_TR] + 2 * np.log10(c), atol=1e-9
        )
        # the asinh channels are not scale-free (they ARE the amplitude), and the
        # rest must be untouched
        keep = [i for i in range(46) if i not in range(0, 7)]
        assert np.allclose(f2[keep], f1[keep], atol=1e-9)

    def test_constants_are_the_two_theta_independent_channels(self, basis):
        z = _noise(np.random.default_rng(7))
        f = frontend_channels(z, basis)
        assert np.allclose(f[CH_LOG_F], np.log10(basis.freqs))
        assert np.allclose(f[CH_NULL_VALIDITY], np.log10(basis.lam_ratio))


class TestG15Finiteness:
    """Gate G15."""

    def test_dropped_segment_is_exactly_zero_not_nan(self, basis):
        """`presence = 0` zeroes the data, so `tr = 0` exactly."""
        z = np.zeros((N, 3), dtype=np.complex128)
        f = frontend_channels(z, basis)
        assert np.isfinite(f).all(), "NaN/inf on a dropped segment"
        assert np.all(f == 0.0), "a dropped segment must read as no data"

    def test_dropped_segment_inside_a_batch(self, basis):
        rng = np.random.default_rng(8)
        z = _noise(rng, leading=(5,))
        z[2] = 0.0
        f = frontend_channels(z, basis)
        assert np.isfinite(f).all()
        assert np.all(f[2] == 0.0)
        assert np.abs(f[0]).max() > 0
        # the present segments must be untouched by the absent one
        f_alone = frontend_channels(z[0], basis)
        assert np.allclose(f[0], f_alone, atol=0.0, rtol=0.0)

    def test_present_flag_zeroes_a_segment(self, basis):
        rng = np.random.default_rng(9)
        z = _noise(rng, leading=(3,))
        f = frontend_channels(z, basis, present=np.array([True, False, True]))
        assert np.all(f[1] == 0.0)
        assert np.abs(f[0]).max() > 0

    def test_a_single_underflowed_bin_does_not_poison_its_neighbours(self, basis):
        """A bin where all three amplitudes underflow float16 to zero (G15 b)."""
        rng = np.random.default_rng(10)
        z = _noise(rng)
        z[N // 2] = 0.0
        f = frontend_channels(z, basis)
        assert np.isfinite(f).all()
        assert np.all(f[:, N // 2] == 0.0)
        assert np.abs(f[CH_POWER_SIMPLEX, N // 2 - 1]).max() > 0

    def test_last_bin_crossbin_channels_are_zero_and_do_not_wrap(self, basis):
        """G15 (c): the last bin of a chunk has no `k+1` partner."""
        rng = np.random.default_rng(11)
        z = _noise(rng)
        f = frontend_channels(z, basis)
        assert np.all(f[CH_MOSA_CROSSBIN, -1] == 0.0)
        assert np.all(f[CH_RAW_CROSSBIN, -1] == 0.0)
        # and changing the FIRST bin must not move the LAST bin's cross-bin
        # channels, which it would if the statistic wrapped
        z2 = z.copy()
        z2[0] *= 3.0
        f2 = frontend_channels(z2, basis)
        assert np.array_equal(f[CH_MOSA_CROSSBIN, -1], f2[CH_MOSA_CROSSBIN, -1])

    def test_chunks_are_processed_independently(self, basis):
        """Two chunks stacked must not see each other across the boundary.

        Compared to a tight TOLERANCE rather than bit-equality: the batched and
        unbatched paths take different `np.einsum` contraction orders, so they
        agree to float64 roundoff and not to the last bit. Asserting equality
        here would be testing BLAS's summation order, and it is platform- and
        thread-count-dependent (it passed on the login node and failed on the
        8-core compute node).
        """
        rng = np.random.default_rng(12)
        z = _noise(rng, leading=(2,))
        f = frontend_channels(z, basis)
        f0 = frontend_channels(z[0], basis)
        f1 = frontend_channels(z[1], basis)
        assert np.abs(f[0] - f0).max() < 1e-12
        assert np.abs(f[1] - f1).max() < 1e-12
        # the real claim: chunk 1's data must not influence chunk 0's channels
        z2 = z.copy()
        z2[1] *= 7.0
        assert np.abs(frontend_channels(z2, basis)[0] - f[0]).max() < 1e-12

    def test_zero_component_does_not_break_the_relative_phase(self, basis):
        """`arg(z_i z_j*)` with one component exactly zero."""
        rng = np.random.default_rng(13)
        z = _noise(rng)
        z[:, 1] = 0.0
        f = frontend_channels(z, basis)
        assert np.isfinite(f).all()
        # the pairs involving component 1 have zero modulus -> zero, not NaN
        assert np.all(f[10] == 0.0) and np.all(f[11] == 0.0)     # (0,1)
        assert np.all(f[14] == 0.0) and np.all(f[15] == 0.0)     # (1,2)
        mod02 = np.hypot(f[12], f[13])
        assert np.allclose(mod02, 1.0, atol=1e-9)                # (0,2) still fine


class TestG14CrossBinTau:
    """G14: the cross-bin statistic recovers tau, and is uniform without a glitch."""

    def _glitched(self, basis, tau, amp, mosa=0, beta=None, seed=0, noise_scale=1.0):
        """`z~ = noise + a m_k e^{-2 pi i f_k tau}` along MOSA `mosa`'s direction.

        With `beta` set, also applies the shapelet's own residual phase
        `2 arctan(1/(beta omega))`, which is the contamination to guard against.
        """
        rng = np.random.default_rng(seed)
        z = _noise(rng) * noise_scale
        f = basis.freqs
        phase = np.exp(-2j * np.pi * f * tau)
        if beta is not None:
            phase = phase * np.exp(2j * np.arctan(1.0 / (beta * 2 * np.pi * f)))
        direction = basis.t_tilde[mosa]                      # (N, 3)
        direction = direction / np.linalg.norm(direction, axis=1, keepdims=True)
        return z + amp * phase[:, None] * direction

    @pytest.mark.parametrize("tau", [1000.0, 7000.0, 14000.0, 20000.0, 27000.0])
    def test_recovers_tau_at_high_snr(self, basis, tau):
        """Modulo `T_chunk`, which is all the statistic can identify."""
        z = self._glitched(basis, tau, amp=300.0)
        f = frontend_channels(z, basis)
        got = crossbin_tau_estimate(f, 0, T_CHUNK)
        want = (tau - TDI2_GROUP_DELAY_SECONDS) % T_CHUNK
        err = abs((got - want + T_CHUNK / 2) % T_CHUNK - T_CHUNK / 2)
        assert err < 0.02 * T_CHUNK, f"recovered {got:.1f}, wanted {want:.1f}"

    def test_tau_is_only_identified_modulo_the_chunk(self, basis):
        """A limitation: tau is NOT unambiguous.

        The prior is `tau ~ U[-3 beta, T_chunk]` with `beta` up to 1e4 s, so a
        negative-tau glitch (a few percent of them) is ALIASED onto
        `tau + T_chunk` and this statistic cannot tell them apart.
        """
        f_neg = frontend_channels(self._glitched(basis, -4000.0, 400.0, seed=3), basis)
        f_pos = frontend_channels(
            self._glitched(basis, -4000.0 + T_CHUNK, 400.0, seed=3), basis
        )
        t_neg = crossbin_tau_estimate(f_neg, 0, T_CHUNK)
        t_pos = crossbin_tau_estimate(f_pos, 0, T_CHUNK)
        assert abs(t_neg - t_pos) < 0.01 * T_CHUNK, "the alias should be exact"
        # unwrapped, the principal branch is what comes back
        raw = crossbin_tau_estimate(f_neg, 0, T_CHUNK, wrap_to_chunk=False)
        assert -T_CHUNK / 2 - 1 <= raw <= T_CHUNK / 2 + 1

    def test_group_delay_is_subtracted_explicitly(self, basis):
        """A CONSTANT 66.7 s, not a tolerance."""
        assert TDI2_GROUP_DELAY_SECONDS == pytest.approx(66.7, abs=0.2)
        z = self._glitched(basis, 5000.0, amp=1000.0)
        f = frontend_channels(z, basis)
        w = f[CH_MOSA_POWER][0][:-1]
        raw_phase = np.arctan2((w * f[27][:-1]).sum(), (w * f[26][:-1]).sum())
        raw_tau = -raw_phase * T_CHUNK / (2 * np.pi)
        got = crossbin_tau_estimate(f, 0, T_CHUNK, wrap_to_chunk=False)
        assert got == pytest.approx(raw_tau - TDI2_GROUP_DELAY_SECONDS, abs=1e-6)

    @pytest.mark.parametrize("beta", [1.0, 100.0, 3000.0])
    def test_survives_the_shapelet_residual_phase(self, basis, beta):
        """Parametrised over beta INCLUDING the adversarial `beta ~ 1/(2 pi f)`.

        A single mid-beta case would pass and prove nothing.
        The drift is `df/f` rad per bin at worst, maximised at `beta omega = 1`.
        """
        tau = 9000.0
        z = self._glitched(basis, tau, amp=400.0, beta=beta)
        f = frontend_channels(z, basis)
        got = crossbin_tau_estimate(f, 0, T_CHUNK)
        # the residual phase biases tau; assert it stays within a chunk-fraction
        # rather than pretending it is absent
        assert abs(got - (tau - TDI2_GROUP_DELAY_SECONDS)) < 0.25 * T_CHUNK

    def test_glitch_free_phase_is_uniform(self, basis):
        """The other half of G14: no glitch -> the adjacent-bin phase is uniform."""
        rng = np.random.default_rng(21)
        phases = []
        for _ in range(60):
            z = _noise(rng)
            f = frontend_channels(z, basis)
            phases.append(np.arctan2(f[27, :-1], f[26, :-1]))
        ph = np.concatenate(phases)
        # circular mean length ~ 1/sqrt(n) for a uniform distribution
        n = ph.size
        R = np.hypot(np.cos(ph).mean(), np.sin(ph).mean())
        assert R < 6.0 / np.sqrt(n), f"phase is not uniform, R = {R:.4f}"
        # and roughly flat across the circle
        hist, _ = np.histogram(ph, bins=12, range=(-np.pi, np.pi))
        assert hist.min() > 0.6 * hist.mean()

    def test_periodogram_cannot_see_tau(self, basis):
        """The phase statistic's premise: the common phase cancels in `mu mu^H`."""
        amp = 500.0
        f_grid = basis.freqs
        direction = basis.t_tilde[0] / np.linalg.norm(
            basis.t_tilde[0], axis=1, keepdims=True
        )
        S = []
        for tau in (0.0, 5000.0, 21000.0):
            mu = amp * np.exp(-2j * np.pi * f_grid * tau)[:, None] * direction
            S.append(np.einsum("ni,nj->nij", mu, np.conjugate(mu)))
        assert np.allclose(S[0], S[1], atol=0.0, rtol=1e-12)
        assert np.allclose(S[0], S[2], atol=0.0, rtol=1e-12)

    def test_amplitude_channels_DO_see_tau(self, basis):
        """The complement: the cross-bin channels separate what the periodogram cannot."""
        f1 = frontend_channels(self._glitched(basis, 2000.0, 400.0, seed=5), basis)
        f2 = frontend_channels(self._glitched(basis, 18000.0, 400.0, seed=5), basis)
        t1 = crossbin_tau_estimate(f1, 0, T_CHUNK)
        t2 = crossbin_tau_estimate(f2, 0, T_CHUNK)
        assert abs(t1 - t2) > 0.2 * T_CHUNK
