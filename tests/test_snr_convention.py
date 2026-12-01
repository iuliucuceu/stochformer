"""The SNR convention, pinned. See `simulator/snr.py`'s convention block.

These tests exist because two convention slips compound silently: a prefactor
that is sqrt(2) low, and evaluating at a fiducial theta instead of the
observation's own, which together under-report the SNR several-fold.

The operational test (`test_deflection_is_sqrt_two_a`) is the one that cannot be
argued with: it measures the actual number of sigma by simulating noise.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.simulator.snr import (
    mbhb_matched_filter_snr_fine,
    mbhb_quadratic_form,
    mbhb_snr_per_coarse_bin,
)


def _random_hpd(rng: np.random.Generator, n: int, p: int = 3) -> np.ndarray:
    """`(n, p, p)` Hermitian positive-definite, well conditioned."""
    out = np.empty((n, p, p), dtype=np.complex128)
    for f in range(n):
        A = rng.normal(size=(p, p)) + 1j * rng.normal(size=(p, p))
        out[f] = A @ A.conj().T + 3.0 * np.eye(p)
    return out


def test_snr_is_sqrt_two_times_quadratic_form():
    rng = np.random.default_rng(0)
    nf = 128
    C = _random_hpd(rng, nf)
    dz = (rng.normal(size=(4, 3, nf)) + 1j * rng.normal(size=(4, 3, nf))) * 0.1

    A = mbhb_quadratic_form(dz, C)
    snr = mbhb_matched_filter_snr_fine(dz, C)
    assert np.allclose(snr, np.sqrt(2.0 * A), rtol=1e-12)
    # And the quadratic form is what it says it is.
    Cinv = np.linalg.inv(C)
    expect = np.einsum("nif,fij,njf->n", np.conj(dz), Cinv, dz).real
    assert np.allclose(A, expect, rtol=1e-12)


def test_per_coarse_bin_sums_to_the_snr():
    """The plotting helper must carry the same factor 2, or the SNR plot lies."""
    rng = np.random.default_rng(1)
    nf, n_cg = 120, 12
    C = _random_hpd(rng, nf)
    dz = (rng.normal(size=(3, nf)) + 1j * rng.normal(size=(3, nf))) * 0.05
    assignment = np.repeat(np.arange(n_cg), nf // n_cg)

    per_bin = mbhb_snr_per_coarse_bin(dz, C, assignment, n_cg)
    snr = float(mbhb_matched_filter_snr_fine(dz, C)[0])
    assert per_bin.shape == (n_cg,)
    assert np.isclose(np.sqrt(per_bin.sum()), snr, rtol=1e-12)


def test_snr_scales_linearly_in_amplitude():
    """SNR ~ 1/D_L is what makes the SNR-target rescaling exact; pin the linearity."""
    rng = np.random.default_rng(2)
    nf = 64
    C = _random_hpd(rng, nf)
    dz = (rng.normal(size=(1, 3, nf)) + 1j * rng.normal(size=(1, 3, nf))) * 0.2
    s1 = float(mbhb_matched_filter_snr_fine(dz, C)[0])
    s2 = float(mbhb_matched_filter_snr_fine(3.7 * dz, C)[0])
    assert np.isclose(s2, 3.7 * s1, rtol=1e-12)


def test_deflection_is_sqrt_two_a():
    """The physical meaning: SNR IS the deflection of the matched filter.

    Simulate a real time series whose one-sided PSD is `S`, put a known signal in
    it, and measure `E[X]/sqrt(Var X)` for the optimal statistic. That deflection
    must equal `sqrt(2A)` (what `mbhb_matched_filter_snr_fine` returns), NOT
    `sqrt(A)`. Uses the same `sqrt(2/T) dt rfft` footing as
    `mbhb_response.delta_z_from_links`.
    """
    rng = np.random.default_rng(3)
    N, dt, S = 4096, 1.0, 3.0
    T = N * dt
    sigma_t = np.sqrt(S / (2.0 * dt))       # time-domain sigma for one-sided S

    t = np.arange(N)
    h = 0.1 * np.exp(-(((t - N / 2) / 40.0) ** 2)) * np.sin(2 * np.pi * 0.05 * t)

    def z_of(x: np.ndarray) -> np.ndarray:
        return np.sqrt(2.0 / T) * dt * np.fft.rfft(x)[1:-1]   # drop DC + Nyquist

    # The footing itself: E|z_noise|^2 == S.
    power = np.mean([
        np.mean(np.abs(z_of(rng.normal(0.0, sigma_t, N))) ** 2) for _ in range(200)
    ])
    assert power == pytest.approx(S, rel=0.05)

    zh = z_of(h)
    A = float(np.sum(np.abs(zh) ** 2) / S)

    # Optimal statistic over many noise realisations.
    X = np.array([
        float(np.real(np.sum(np.conj(zh) * (zh + z_of(rng.normal(0.0, sigma_t, N))))) / S)
        for _ in range(4000)
    ])
    deflection = X.mean() / X.std()

    assert deflection == pytest.approx(np.sqrt(2.0 * A), rel=0.05)
    # And it is emphatically NOT the quadratic form's square root.
    assert not np.isclose(deflection, np.sqrt(A), rtol=0.2)

    # Same statement through the public helper, with a scalar "covariance".
    C = np.full((zh.shape[0], 1, 1), S, dtype=np.complex128)
    snr = float(mbhb_matched_filter_snr_fine(zh[None, None, :], C)[0])
    assert snr == pytest.approx(np.sqrt(2.0 * A), rel=1e-12)


def test_c_fine_bin_count_mismatch_raises():
    rng = np.random.default_rng(4)
    C = _random_hpd(rng, 10)
    dz = np.zeros((1, 3, 11), dtype=np.complex128)
    with pytest.raises(ValueError, match="bins"):
        mbhb_quadratic_form(dz, C)
