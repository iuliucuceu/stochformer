"""`MatrixWhitening.factorisation`: why single-channel rungs never needed it and
the AET-diagonal rung does.

The claim that whitening a diagonal rung with the full Cholesky "smuggles the
cross-spectra back in" is TRUE in general and FALSE for channel 0, and the difference is
pure triangularity. `np.linalg.cholesky` returns a LOWER-triangular factor, so `L^-1` is
lower-triangular and its row 0 is `(1/L_00, 0, 0)`; the whitened (0,0) element is then
`S_00 / C_00` no matter what the other channels do. That is why single-channel runs are
already scalar-whitened and stay on "cholesky".

Rows 1 and 2 have no such protection, and on a real LISA AET fiducial the T
channel is the one that breaks: decomposed at `S = C_ref` its own-power term is
+3.01 against -2.01 of A/E cross-terms, i.e. a cancellation residue rather than
T's spectrum.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.core.metadata import PreprocessingConfig
from simreturn.data.whitening import MatrixWhitening


def _hermitian_pd(n_cg: int = 32, seed: int = 0, corr: float = 0.7) -> np.ndarray:
    """(n_cg, 3, 3) Hermitian positive-definite with STRONG off-diagonals.

    Channel scales are spread over decades, as LISA's are, so a test that passes
    here is not passing because everything was order unity.
    """
    rng = np.random.default_rng(seed)
    scales = np.array([1e-40, 3e-41, 5e-43])
    out = np.zeros((n_cg, 3, 3), dtype=np.complex128)
    for n in range(n_cg):
        r = np.eye(3, dtype=np.complex128)
        for i in range(3):
            for j in range(i + 1, 3):
                z = corr * (rng.normal() + 1j * rng.normal()) / np.sqrt(2)
                r[i, j], r[j, i] = z, np.conj(z)
        d = np.diag(scales * np.exp(rng.normal(0, 0.2, 3)))
        m = d @ r @ d
        # project to PD
        w, v = np.linalg.eigh(m)
        m = v @ np.diag(np.maximum(w, w.max() * 1e-6)) @ np.conj(v.T)
        out[n] = m
    return out


def _whiten(w: MatrixWhitening, S: np.ndarray) -> np.ndarray:
    Li = w.L_ref_inv
    return np.einsum("nij,njk,nlk->nil", Li, S, np.conj(Li))


def _own_and_foreign(w: MatrixWhitening, C: np.ndarray, i: int):
    """Split whitened diag[i] into its own `S_ii` term and everything else."""
    Li = w.L_ref_inv
    terms = {(j, k): Li[:, i, j] * C[:, j, k] * np.conj(Li[:, i, k])
             for j in range(3) for k in range(3)}
    own = np.real(terms[(i, i)])
    foreign = np.real(sum(terms.values())) - own
    return own, foreign


# --- the fact that makes runs 54-58 correct --------------------------------

def test_the_cholesky_factor_is_lower_triangular_and_its_inverse_is_too():
    """`L_ref` is EXACTLY lower-triangular (it comes straight from
    `np.linalg.cholesky`). `L_ref_inv` is lower-triangular up to float dust,
    because it is formed with a general `np.linalg.inv` rather than a triangular
    solve: on a general matrix it is ~1e-13 RELATIVE to the row scale. Assert
    the honest thing: everything downstream only needs it small relative to `Li_00`, and
    at 1e-13 the leakage into channel 0 is ~1e-23 of its own term."""
    C = _hermitian_pd()
    w = MatrixWhitening.from_C_noise_ref(C, np.linspace(1e-4, 3e-2, C.shape[0]),
                                         np.zeros(2))
    iu = np.triu_indices(3, k=1)
    assert np.abs(w.L_ref[:, iu[0], iu[1]]).max() == 0.0
    scale = np.abs(np.diagonal(w.L_ref_inv, axis1=1, axis2=2)).max(axis=1)
    assert (np.abs(w.L_ref_inv[:, iu[0], iu[1]]).max(axis=1) / scale).max() < 1e-10


def test_channel_zero_is_a_pure_scalar_divide_under_the_full_cholesky():
    """`S_t[0,0] = S_00 / C_00` for ARBITRARY S, not just at S = C_ref. This is
    why every single-channel run is already scalar-whitened and needs no
    `factorisation` change."""
    C = _hermitian_pd(seed=1)
    n = C.shape[0]
    w = MatrixWhitening.from_C_noise_ref(C, np.linspace(1e-4, 3e-2, n), np.zeros(2))
    S = _hermitian_pd(n_cg=n, seed=2, corr=0.9) * 3.7      # some other spectrum
    # `from_C_noise_ref` regularises before factoring, so the reference to
    # compare against is the regularised C the factor actually came from.
    C_reg = w.L_ref @ np.conj(np.swapaxes(w.L_ref, 1, 2))
    got = np.real(_whiten(w, S)[:, 0, 0])
    want = np.real(S[:, 0, 0]) / np.real(C_reg[:, 0, 0])
    assert np.allclose(got, want, rtol=1e-9, atol=0.0)


def test_the_other_channels_are_not_protected():
    """The counterpart: rows 1 and 2 DO mix. If this ever stops being true the
    diagonal option is pointless and should be removed."""
    C = _hermitian_pd(seed=3, corr=0.8)
    w = MatrixWhitening.from_C_noise_ref(C, np.linspace(1e-4, 3e-2, C.shape[0]),
                                         np.zeros(2))
    C_reg = w.L_ref @ np.conj(np.swapaxes(w.L_ref, 1, 2))
    o0, f0 = _own_and_foreign(w, C_reg, 0)
    _, f2 = _own_and_foreign(w, C_reg, 2)
    assert (np.abs(f0) / np.abs(o0)).max() < 1e-12, "channel 0 must never mix"
    assert np.abs(f2).max() > 0.1, "channel 2 is expected to be contaminated"


# --- the diagonal factorisation --------------------------------------------

def test_diagonal_factorisation_removes_all_channel_mixing():
    C = _hermitian_pd(seed=4, corr=0.8)
    f = np.linspace(1e-4, 3e-2, C.shape[0])
    w = MatrixWhitening.from_C_noise_ref(C, f, np.zeros(2), factorisation="diagonal")
    C_reg = w.L_ref @ np.conj(np.swapaxes(w.L_ref, 1, 2))
    for i in range(3):
        own, foreign = _own_and_foreign(w, C_reg, i)
        # EXACTLY zero here, not dust: a diagonal `L_ref` inverts to a diagonal
        # `L_ref_inv` with true zeros off the diagonal, so no cross term is even
        # formed. That is stronger than what the Cholesky path gives.
        assert np.abs(foreign).max() == 0.0, f"channel {i} still mixes"
        assert np.allclose(own, 1.0, rtol=1e-12)
    io = np.where(~np.eye(3, dtype=bool))
    assert np.abs(w.L_ref[:, io[0], io[1]]).max() == 0.0


def test_channel_zero_is_bit_identical_between_the_two_factorisations():
    """The property that makes this safe to add: the A rung's data does not move,
    so single-channel runs stay comparable to anything cut from a diagonal-whitened
    run."""
    C = _hermitian_pd(seed=5, corr=0.8)
    f = np.linspace(1e-4, 3e-2, C.shape[0])
    a = MatrixWhitening.from_C_noise_ref(C, f, np.zeros(2))
    b = MatrixWhitening.from_C_noise_ref(C, f, np.zeros(2), factorisation="diagonal")
    assert np.array_equal(np.abs(a.L_ref_inv[:, 0, 0]), np.abs(b.L_ref_inv[:, 0, 0]))
    S = _hermitian_pd(n_cg=C.shape[0], seed=6) * 2.5
    assert np.array_equal(np.real(_whiten(a, S)[:, 0, 0]),
                          np.real(_whiten(b, S)[:, 0, 0]))


def test_cholesky_stays_the_default_and_is_unchanged():
    C = _hermitian_pd(seed=7)
    f = np.linspace(1e-4, 3e-2, C.shape[0])
    default = MatrixWhitening.from_C_noise_ref(C, f, np.zeros(2))
    explicit = MatrixWhitening.from_C_noise_ref(C, f, np.zeros(2),
                                                factorisation="cholesky")
    assert np.array_equal(default.L_ref, explicit.L_ref)
    # and it really is the Cholesky of the regularised input
    C_reg = default.L_ref @ np.conj(np.swapaxes(default.L_ref, 1, 2))
    assert np.allclose(C_reg, C + np.einsum(
        "n,ij->nij", np.real(np.einsum("nii->n", C)) / 3.0
        * default.regularization_eps, np.eye(3)), rtol=1e-10)


def test_an_unknown_factorisation_is_refused():
    C = _hermitian_pd(seed=8)
    with pytest.raises(ValueError, match="factorisation"):
        MatrixWhitening.from_C_noise_ref(C, np.linspace(1e-4, 3e-2, C.shape[0]),
                                         np.zeros(2), factorisation="svd")


# --- config plumbing --------------------------------------------------------

def test_the_preprocessing_field_round_trips_and_defaults_to_cholesky():
    assert PreprocessingConfig().whitening_factorisation == "cholesky"
    pp = PreprocessingConfig.from_dict({"whitening_factorisation": "diagonal"})
    assert pp.whitening_factorisation == "diagonal"
    assert PreprocessingConfig.from_dict(pp.to_dict()).whitening_factorisation == "diagonal"
    # absent key -> the default ("cholesky"), so every existing sidecar reads back
    assert PreprocessingConfig.from_dict({}).whitening_factorisation == "cholesky"


def test_a_bad_preprocessing_value_is_refused():
    with pytest.raises(ValueError, match="whitening_factorisation"):
        PreprocessingConfig.from_dict({"whitening_factorisation": "eigen"})
