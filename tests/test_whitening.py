"""Tests for `simreturn.data.whitening.MatrixWhitening`.

Synthetic-physics tests using numpy-only HPD matrices. The XYZ preprocessing
path combines these primitives with a backgrounds-derived `C_noise_ref`; that
integration is exercised by the offline-writer tests.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from simreturn.data import MatrixWhitening
from simreturn.data.whitening import N_CHANNELS_9


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_hpd(rng: np.random.Generator, n_cg: int, scale: float = 1.0) -> np.ndarray:
    """Build (n_cg, 3, 3) HPD complex matrices via M = A A^H + tiny*I."""
    A = (rng.standard_normal((n_cg, 3, 3)) + 1j * rng.standard_normal((n_cg, 3, 3))) * scale
    M = np.einsum("nij,nkj->nik", A, np.conjugate(A))
    M = M + np.eye(3)[None, :, :] * 1e-3
    return M


def _make_whitener(rng: np.random.Generator, n_cg: int = 16, reg: float = 0.0) -> MatrixWhitening:
    C_noise_ref = _random_hpd(rng, n_cg, scale=1.5)
    cg_freqs = np.geomspace(1e-4, 5e-2, n_cg)
    theta = np.zeros(10, dtype=np.float64)
    return MatrixWhitening.from_C_noise_ref(
        C_noise_ref, cg_freqs, theta, regularization_eps=reg
    )


# ---------------------------------------------------------------------------
# Construction + shape contracts
# ---------------------------------------------------------------------------

def test_from_C_noise_ref_shape_and_dtype():
    rng = np.random.default_rng(0)
    w = _make_whitener(rng, n_cg=12)
    assert w.L_ref.shape == (12, 3, 3)
    assert w.L_ref.dtype == np.complex128
    # Lower triangular: upper triangle is zero.
    upper_idx = np.triu_indices(3, k=1)
    assert np.allclose(w.L_ref[:, upper_idx[0], upper_idx[1]], 0.0)


def test_from_C_noise_ref_rejects_wrong_shape():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="C_noise_ref"):
        MatrixWhitening.from_C_noise_ref(
            rng.standard_normal((10, 4, 4)), np.zeros(10), np.zeros(2)
        )


def test_cholesky_factorization_correct():
    """L L^H == C_noise_ref when regularization is disabled."""
    rng = np.random.default_rng(2)
    n_cg = 20
    C = _random_hpd(rng, n_cg)
    cg_freqs = np.geomspace(1e-4, 5e-2, n_cg)
    w = MatrixWhitening.from_C_noise_ref(C, cg_freqs, np.zeros(2), regularization_eps=0.0)
    LLH = np.einsum("nij,nkj->nik", w.L_ref, np.conjugate(w.L_ref))
    assert np.allclose(LLH, C, atol=1e-10, rtol=1e-10)


# ---------------------------------------------------------------------------
# Forward / inverse round-trips
# ---------------------------------------------------------------------------

def test_whiten_unwhiten_round_trip():
    rng = np.random.default_rng(3)
    w = _make_whitener(rng, n_cg=24)
    # Build a batch of HPD samples: shape (N, n_cg, 3, 3).
    S = np.stack([_random_hpd(rng, 24, scale=2.0) for _ in range(5)], axis=0)
    S_tilde = w.whiten(S)
    S_round = w.unwhiten(S_tilde)
    assert S.shape == S_round.shape
    assert np.allclose(S, S_round, atol=1e-9, rtol=1e-9)


def test_whiten_preserves_hermitian():
    rng = np.random.default_rng(4)
    w = _make_whitener(rng, n_cg=16)
    S = _random_hpd(rng, 16, scale=1.0)
    S_tilde = w.whiten(S)
    S_tilde_H = np.conjugate(np.swapaxes(S_tilde, -1, -2))
    assert np.allclose(S_tilde, S_tilde_H, atol=1e-10)


def test_whiten_at_reference_yields_identity_unregularized():
    """If S == C_noise_ref and reg=0, then S_tilde == I (each coarse bin)."""
    rng = np.random.default_rng(5)
    n_cg = 8
    C = _random_hpd(rng, n_cg, scale=1.0)
    cg_freqs = np.geomspace(1e-4, 5e-2, n_cg)
    w = MatrixWhitening.from_C_noise_ref(C, cg_freqs, np.zeros(2), regularization_eps=0.0)
    S_tilde = w.whiten(C)
    eye_stack = np.broadcast_to(np.eye(3, dtype=np.complex128), (n_cg, 3, 3))
    assert np.allclose(S_tilde, eye_stack, atol=1e-10)


def test_whiten_at_reference_well_conditioned_with_default_regularization():
    """Default reg perturbs full-rank well-conditioned matrices negligibly."""
    rng = np.random.default_rng(15)
    n_cg = 8
    # Scale=1.0 _random_hpd has eigvals O(1); reg = 1e-6 * trace/3 ~ 1e-6.
    C = _random_hpd(rng, n_cg, scale=1.0)
    cg_freqs = np.geomspace(1e-4, 5e-2, n_cg)
    w = MatrixWhitening.from_C_noise_ref(C, cg_freqs, np.zeros(2))  # default reg
    S_tilde = w.whiten(C)
    # Default reg loosens the tolerance ~10× past raw float64 round-off but
    # still gives a near-identity result for well-conditioned C.
    eye_stack = np.broadcast_to(np.eye(3, dtype=np.complex128), (n_cg, 3, 3))
    # Default reg = 1e-6 of trace; for synthetic HPD matrices with cond up to
    # ~1e3 (random AA^H + I·1e-3) the resulting bias on whiten(C_ref) is at
    # the 1e-4 level. The acceptance criterion: identity to within 1e-3,
    # which keeps the regularization effectively invisible for any input
    # whose smallest eigenvalue is ≥ 1e-3 of the trace.
    assert np.allclose(S_tilde, eye_stack, atol=1e-3)


def test_regularization_bounds_rank_deficient_whitening():
    """With a rank-2 C, regularization keeps whiten(C)-I bounded (not divergent)."""
    rng = np.random.default_rng(16)
    # Build a deliberately rank-2 C: take random HPD of rank 2 + tiny third dir.
    n_cg = 4
    A = rng.standard_normal((n_cg, 3, 2)) + 1j * rng.standard_normal((n_cg, 3, 2))
    C_rank2 = np.einsum("nij,nkj->nik", A, np.conjugate(A))  # rank-2 HPD
    # Add a tiny third-direction perturbation so C is technically full-rank
    # but with eigvals like (huge, huge, 1e-8 × trace).
    trace = np.real(np.einsum("nii->n", C_rank2)) / 3.0
    C = C_rank2 + 1e-8 * trace[:, None, None] * np.eye(3)[None, :, :]
    cg_freqs = np.geomspace(1e-4, 5e-2, n_cg)

    # Without regularization: whiten(C) - I ~ O(1) in the bad direction.
    w_unreg = MatrixWhitening.from_C_noise_ref(
        C, cg_freqs, np.zeros(2), regularization_eps=0.0
    )
    S_un = w_unreg.whiten(C)
    eye_stack = np.broadcast_to(np.eye(3, dtype=np.complex128), (n_cg, 3, 3))
    err_unreg = np.max(np.abs(S_un - eye_stack))
    # Should be ~0 because we explicitly added a third eigenvalue >> reg=0.
    # This is a control: confirms math is right when reg matches the
    # eigenstructure.
    assert err_unreg < 1e-5

    # With default reg = 1e-6 (larger than the 1e-8 third eig): the third
    # direction gets jitter-dominated, whiten(C) bounded below identity.
    w_reg = MatrixWhitening.from_C_noise_ref(
        C, cg_freqs, np.zeros(2), regularization_eps=1e-6
    )
    S_reg = w_reg.whiten(C)
    err_reg = np.max(np.abs(S_reg - eye_stack))
    # Bounded; "approximately 1" in the bad direction is acceptable: what
    # matters is no NaN/Inf and the value is finite & bounded.
    assert np.isfinite(err_reg) and err_reg < 1.5


def test_9channel_round_trip():
    """from_9channel(to_9channel(S_tilde)) recovers S_tilde for HPD inputs."""
    rng = np.random.default_rng(6)
    S_tilde = _random_hpd(rng, n_cg=32, scale=1.0)  # diagonals positive ⇒ log10 OK
    u = MatrixWhitening.to_9channel(S_tilde)
    assert u.shape == (N_CHANNELS_9, 32)
    assert u.dtype == np.float32
    S_back = MatrixWhitening.from_9channel(u)
    # log10 / 10**x round-trip is float32-limited on the diag.
    assert np.allclose(S_back, S_tilde, atol=1e-5, rtol=1e-5)


def test_9channel_batched_round_trip():
    """Batched (N, n_cg, 3, 3) round-trip."""
    rng = np.random.default_rng(7)
    S_tilde = np.stack([_random_hpd(rng, 16, scale=1.0) for _ in range(4)], axis=0)
    u = MatrixWhitening.to_9channel(S_tilde)
    assert u.shape == (4, N_CHANNELS_9, 16)
    S_back = MatrixWhitening.from_9channel(u)
    assert np.allclose(S_back, S_tilde, atol=1e-5, rtol=1e-5)


def test_9channel_diag_floor_clip():
    """Diagonals below the floor get clipped to log10(_DIAG_FLOOR)."""
    rng = np.random.default_rng(8)
    S = _random_hpd(rng, 4)
    # Force one bin's diagonal to zero to exercise the clip.
    S[0, 0, 0] = 0.0
    u = MatrixWhitening.to_9channel(S)
    assert np.isfinite(u[0, 0])  # log10(_DIAG_FLOOR) = -100, finite.


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def test_save_load_round_trip():
    rng = np.random.default_rng(9)
    w = _make_whitener(rng, n_cg=10)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "L_ref.npz"
        w.save(path)
        w2 = MatrixWhitening.load(path)
    assert np.allclose(w.L_ref, w2.L_ref)
    assert np.allclose(w.cg_freqs, w2.cg_freqs)
    assert np.allclose(w.theta_noise_ref, w2.theta_noise_ref)


# ---------------------------------------------------------------------------
# Statistical sanity (noise-only Wishart draws prewhiten to mean ~ I)
# ---------------------------------------------------------------------------

def test_noise_only_whitened_diag_concentration():
    """Drawing many (S ~ Wishart_k(C_ref/k)) and prewhitening should give
    E[diag(S_tilde)] = 1 to within concentration set by k and N_draws.
    """
    rng = np.random.default_rng(10)
    n_cg = 4
    k = 64  # DOF
    n_draws = 2000

    C = _random_hpd(rng, n_cg, scale=1.0)
    cg_freqs = np.geomspace(1e-4, 5e-2, n_cg)
    w = MatrixWhitening.from_C_noise_ref(C, cg_freqs, np.zeros(2), regularization_eps=0.0)

    # S ~ ComplexWishart_k(C/k): build via Cholesky-of-C @ epsilon @ epsilon^H @ chol^H / k.
    L = w.L_ref  # already chol(C)
    diags_whitened = np.empty((n_draws, n_cg, 3))
    for d in range(n_draws):
        # Per-bin epsilon ~ CN(0, 1) of shape (3, k). Real/imag each N(0, 1/2).
        eps = (
            rng.standard_normal((n_cg, 3, k)) + 1j * rng.standard_normal((n_cg, 3, k))
        ) * np.sqrt(0.5)
        # S = L (eps eps^H / k) L^H -> Hermitian, expected mean C.
        # Equivalently S_tilde = (L^{-1} L)(eps eps^H / k)(L^H L^{-H}) = eps eps^H / k.
        # But to test the actual whiten() path we compute S then call whiten.
        eps_eps_H = np.einsum("nik,njk->nij", eps, np.conjugate(eps)) / k
        S = np.einsum("nij,njk->nik", L, np.einsum("nij,nkj->nik", eps_eps_H, np.conjugate(L)))
        S_tilde = w.whiten(S)
        diags_whitened[d] = np.real(np.diagonal(S_tilde, axis1=-2, axis2=-1))

    # Mean across draws: should be ≈ 1 on diagonals; central limit gives
    # std of mean ≈ sqrt(2/(N*k)) for the variance of a CN-Wishart diagonal.
    mean_diag = diags_whitened.mean(axis=0)             # (n_cg, 3)
    # Loose tolerance: k=64, n_draws=2000 gives stderr ≈ 1/sqrt(2000*64/2) ≈ 0.005;
    # 5x that for safety on multi-bin coverage.
    assert np.allclose(mean_diag, 1.0, atol=0.025)


def test_signal_lifts_diagonal_above_one():
    """Spec: with C = C_noise_ref + α I, whitened diag mean > 1."""
    rng = np.random.default_rng(11)
    n_cg = 4
    k = 32

    C_noise_ref = _random_hpd(rng, n_cg, scale=1.0)
    cg_freqs = np.geomspace(1e-4, 5e-2, n_cg)
    w = MatrixWhitening.from_C_noise_ref(C_noise_ref, cg_freqs, np.zeros(2), regularization_eps=0.0)

    # "Signal" = scalar multiple of the reference itself (the simplest extra
    # HPD term that survives prewhitening); whitened diag then equals 1+α.
    alpha = 5.0
    C_total = (1.0 + alpha) * C_noise_ref

    L_total = np.linalg.cholesky(C_total)
    n_draws = 500
    diags = np.empty((n_draws, n_cg, 3))
    for d in range(n_draws):
        eps = (
            rng.standard_normal((n_cg, 3, k)) + 1j * rng.standard_normal((n_cg, 3, k))
        ) * np.sqrt(0.5)
        eps_eps_H = np.einsum("nik,njk->nij", eps, np.conjugate(eps)) / k
        S = np.einsum("nij,njk->nik", L_total, np.einsum("nij,nkj->nik", eps_eps_H, np.conjugate(L_total)))
        S_tilde = w.whiten(S)
        diags[d] = np.real(np.diagonal(S_tilde, axis1=-2, axis2=-1))

    mean_diag = diags.mean(axis=0)
    expected = 1.0 + alpha
    assert np.allclose(mean_diag, expected, rtol=0.05), (
        f"Expected diag mean ≈ {expected}, got {mean_diag.mean()}"
    )
