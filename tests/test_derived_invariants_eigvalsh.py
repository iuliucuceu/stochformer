"""I2/tr^2 and det/tr^3 from CLAMPED EIGENVALUES.

As `0.5 (tr^2 - tr S^2)` and `det S`, the pooled segmented block's channels 10 and
11 are, on a near-rank-deficient whitened matrix, cancellation residue with an
arbitrary sign: NEGATIVE values, impossible for a PSD matrix, that change under
jit. Low-DOF coarse bins are exactly that regime (rank min(N_j, 3); 76 of 162 bins
have N_j < 3 on the 8 h chunk grid), and a parity test on well-conditioned
matrices at dof 8 never enters it.

So the matrices here are the REAL structure: whitened sample covariances at
N_j = 1, 2, 3, 8 of a strongly anisotropic covariance (condition number ~1e7,
the whitened range the prior actually spans), plus the exactly-empty bin of a
dropped segment.

The device path uses an explicit Jacobi (`pack_device._eigvalsh_herm3_jax`):
`jnp.linalg.eigvalsh` lowers to a solver library call that cuSolver's batched
Jacobi refuses at production batch sizes, which no CPU test can see because the
CPU runs LAPACK. The tests below
pin its accuracy against LAPACK and, structurally, that the derived channels
lower to plain HLO with no library custom_call on any backend.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from simreturn.data.physics_channels import (  # noqa: E402
    CH_DET_NORM,
    CH_I2_NORM,
    CH_LOG_TR,
    PhysicsChannelBasis,
)
from simreturn.simulator.pack_device import (  # noqa: E402
    _derived_13_jax,
    _eigvalsh_herm3_jax,
    build_device_pack_context,
)
from simreturn.data.whitening import SEGMENTED_DIAG_FLOOR, MatrixWhitening  # noqa: E402

N = 64


@pytest.fixture(scope="module")
def x64():
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)


def _sample_cov(rng, n, dof, cond):
    """`(n, 3, 3)` sample covariances of `dof` draws from an anisotropic C."""
    out = np.zeros((n, 3, 3), dtype=np.complex128)
    for j in range(n):
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        lam = np.array([1.0, cond ** -0.5, 1.0 / cond]) * 10.0 ** rng.uniform(-3, 5)
        L = Q @ np.diag(np.sqrt(lam))
        z = (rng.normal(size=(dof, 3)) + 1j * rng.normal(size=(dof, 3))) / np.sqrt(2.0)
        y = z @ L.T
        out[j] = (y.conj().T @ y) / dof
    return out


def _basis(n):
    """Zero templates: only the invariant channels are under test here."""
    return PhysicsChannelBasis(
        freqs=np.geomspace(7e-5, 2.9e-2, n),
        B_tilde=np.zeros((3, n, 3, 3), dtype=np.complex128),
        B_norm=np.ones((3, n)),
        t_tilde=np.zeros((6, n, 3), dtype=np.complex128),
        t_norm2=np.ones((6, n)),
        mosa_ids=np.asarray([12, 23, 31, 13, 21, 32]),
        null_dir_whitened=np.zeros((n, 3), dtype=np.complex128),
        null_norm2=np.ones(n),
        lam_ratio=np.ones(n),
        whitener_theta_noise_ref=np.zeros(12),
    )


@pytest.mark.parametrize("dof", [1, 2, 3, 8])
def test_invariants_are_nonnegative_and_bounded(dof):
    rng = np.random.default_rng(100 + dof)
    S = _sample_cov(rng, N, dof, cond=1e7)
    out = _basis(N).derived_channels(S)
    i2, dn = out[CH_I2_NORM], out[CH_DET_NORM]
    assert np.all(i2 >= 0.0) and np.all(dn >= 0.0)
    assert np.all(i2 <= 1.0 / 3.0 + 1e-12)
    assert np.all(dn <= 1.0 / 27.0 + 1e-12)


def test_rank_deficient_bins_read_as_zero():
    """Rank 1 has I2 = det = 0 and rank 2 has det = 0, up to round-off only."""
    rng = np.random.default_rng(7)
    out1 = _basis(N).derived_channels(_sample_cov(rng, N, 1, cond=1e7))
    out2 = _basis(N).derived_channels(_sample_cov(rng, N, 2, cond=1e7))
    assert out1[CH_I2_NORM].max() < 1e-9
    assert out1[CH_DET_NORM].max() < 1e-18
    assert out2[CH_DET_NORM].max() < 1e-9


def test_full_rank_agrees_with_the_closed_form():
    """Where the closed form is meaningful, the clamped form returns the same number."""
    rng = np.random.default_rng(11)
    S = _sample_cov(rng, N, 64, cond=10.0)          # well conditioned, full rank
    out = _basis(N).derived_channels(S)
    tr = np.real(np.einsum("nii->n", S))
    s2 = np.real(np.einsum("nij,nji->n", S, S))
    i2_old = 0.5 * (tr ** 2 - s2) / tr ** 2
    det_old = np.real(np.linalg.det(S)) / tr ** 3
    np.testing.assert_allclose(out[CH_I2_NORM], i2_old, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(out[CH_DET_NORM], det_old, rtol=1e-8, atol=0.0)
    np.testing.assert_allclose(out[CH_LOG_TR], np.log10(tr), rtol=0.0, atol=1e-13)


def test_an_empty_bin_is_exactly_zero():
    S = np.zeros((4, 3, 3), dtype=np.complex128)
    out = _basis(4).derived_channels(S)
    assert np.all(out == 0.0)


def test_device_matches_numpy_on_rank_deficient_draws(x64):
    rng = np.random.default_rng(3)
    S = np.concatenate([_sample_cov(rng, N // 4, d, cond=1e7) for d in (1, 2, 3, 8)])
    S[0] = 0.0                                       # a dropped segment
    basis = _basis(S.shape[0])
    C = np.broadcast_to(np.eye(3, dtype=np.complex128), (S.shape[0], 3, 3)).copy()
    w = MatrixWhitening.from_C_noise_ref(
        C, basis.freqs, np.zeros(12), diag_floor=SEGMENTED_DIAG_FLOOR,
    )
    ctx = build_device_pack_context(w, basis)
    got = np.asarray(_derived_13_jax(jnp.asarray(S), ctx))
    want = basis.derived_channels(S)
    assert np.abs(got - want).max() < 1e-12
    assert np.all(got[CH_I2_NORM] >= 0.0) and np.all(got[CH_DET_NORM] >= 0.0)


def test_jit_does_not_flip_signs(x64):
    """The closed form's values change under jit; the clamped form's must not move."""
    rng = np.random.default_rng(5)
    S = jnp.asarray(_sample_cov(rng, N, 1, cond=1e7))
    basis = _basis(N)
    C = np.broadcast_to(np.eye(3, dtype=np.complex128), (N, 3, 3)).copy()
    ctx = build_device_pack_context(
        MatrixWhitening.from_C_noise_ref(C, basis.freqs, np.zeros(12),
                                         diag_floor=SEGMENTED_DIAG_FLOOR),
        basis,
    )
    eager = np.asarray(_derived_13_jax(S, ctx))
    jitted = np.asarray(jax.jit(lambda s: _derived_13_jax(s, ctx))(S))
    assert np.abs(eager - jitted).max() < 1e-14
    assert np.all(jitted[CH_I2_NORM] >= 0.0) and np.all(jitted[CH_DET_NORM] >= 0.0)


def _identity_ctx(basis):
    C = np.broadcast_to(np.eye(3, dtype=np.complex128), (basis.freqs.size, 3, 3)).copy()
    return build_device_pack_context(
        MatrixWhitening.from_C_noise_ref(C, basis.freqs, np.zeros(12),
                                         diag_floor=SEGMENTED_DIAG_FLOOR),
        basis,
    )


def test_derived_channels_lower_without_a_library_custom_call(x64):
    """The GPU failure mode, as a property a CPU test CAN see.

    `jnp.linalg.eigvalsh` lowers to a solver custom_call: LAPACK on CPU, and on
    GPU cuSolver's batched Jacobi, whose workspace query refuses a production
    batch (512 x 35 x 162). The derived channels must lower to plain HLO, so no
    backend's library limits apply to them.
    """
    rng = np.random.default_rng(13)
    S = jnp.asarray(_sample_cov(rng, 8, 2, cond=1e7))
    ctx = _identity_ctx(_basis(8))
    txt = jax.jit(lambda s: _derived_13_jax(s, ctx)).lower(S).as_text()
    assert "custom_call" not in txt


@pytest.mark.parametrize("dof", [1, 2, 3, 8])
def test_jacobi_eigenvalues_match_lapack(x64, dof):
    """Rank 1 is the double-root case a characteristic-polynomial formula loses."""
    rng = np.random.default_rng(200 + dof)
    S = _sample_cov(rng, N, dof, cond=1e7)
    want = np.linalg.eigvalsh(0.5 * (S + np.conj(np.swapaxes(S, -1, -2))))
    got = np.asarray(_eigvalsh_herm3_jax(jnp.asarray(S)))
    tr = np.real(np.einsum("nii->n", S))
    assert (np.abs(got - want).max(axis=-1) / tr).max() < 1e-14


def test_jacobi_on_structured_degenerate_and_indefinite_matrices(x64):
    """Already diagonal, a multiple of I, a complex-phase pivot, a zero matrix,
    and dense indefinite Hermitian matrices (negative eigenvalues included)."""
    rng = np.random.default_rng(17)
    ph = np.exp(0.7j)
    cases = [
        np.diag([3.0, 1.0, 2.0]).astype(np.complex128),
        2.5 * np.eye(3, dtype=np.complex128),
        np.array([[2.0, 1.5 * ph, 0.0], [1.5 * np.conj(ph), 1.0, 0.0], [0.0, 0.0, 4.0]]),
    ]
    A = rng.normal(size=(64, 3, 3)) + 1j * rng.normal(size=(64, 3, 3))
    H = A + np.conj(np.swapaxes(A, -1, -2))
    S = np.concatenate([np.stack(cases), H])
    want = np.linalg.eigvalsh(S)
    got = np.asarray(_eigvalsh_herm3_jax(jnp.asarray(S)))
    scale = np.abs(want).max(axis=-1)
    assert (np.abs(got - want).max(axis=-1) / scale).max() < 1e-14
    assert np.all(np.asarray(_eigvalsh_herm3_jax(jnp.zeros((2, 3, 3), jnp.complex128))) == 0.0)
