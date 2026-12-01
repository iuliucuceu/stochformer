"""`reference.blocks`: channel-subset reference likelihoods.

The A rung's reference is a p=1 complex Wishart on channel 0 of the stored 3x3.
These tests pin the four properties that make that trustworthy:

  1. `blocks=None` and `blocks=[[0,1,2]]` are BIT-IDENTICAL to the full-matrix
     likelihood, so no existing chain is affected.
  2. `blocks=[[0]]` equals the closed-form Whittle/gamma likelihood on S_00,
     evaluated independently here, i.e. the A reference really is the p=1
     Whittle likelihood and not an approximation of one.
  3. `blocks=[[0]]` is INVARIANT to the off-diagonal content of the observation,
     which is the operational statement of "no cross-spectrum can leak in".
  4. `blocks=[[0],[1],[2]]` equals the SUM of three independent p=1 likelihoods
     and is NOT equal to the full 3x3 one (it is the deliberately misspecified
     diagonal analysis).
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("backgrounds")

from simreturn.cli.common import load_yaml, materialise_metadata  # noqa: E402
from simreturn.core.metadata import ReferenceConfig  # noqa: E402
from simreturn.reference.wishart import build_reference_loglikelihood  # noqa: E402

SIM_CFG = "tests/fixtures/configs/sim/run54_baseline_A.yaml"
ORBITS = "tests/fixtures/orbits"


def _md(blocks):
    import dataclasses

    md = materialise_metadata(load_yaml(SIM_CFG))
    ref = ReferenceConfig(likelihood="background", glitch_mode="exact", blocks=blocks)
    return dataclasses.replace(md, reference=ref)


def _obs(md, seed=0):
    """A realistic HPD (n_cg, 3, 3) sample covariance."""
    rng = np.random.default_rng(seed)
    n = md.freq.n_cg
    A = rng.normal(size=(n, 3, 4)) + 1j * rng.normal(size=(n, 3, 4))
    S = A @ np.conjugate(np.swapaxes(A, -1, -2)) / 4.0
    return (S * 1e-40).astype(np.complex128)


@pytest.fixture(scope="module")
def theta():
    md = _md(None)
    from simreturn.core.priors import sample_prior

    return np.asarray(sample_prior(md.schema, 1, np.random.default_rng(3))[0],
                      dtype=np.float64)


@pytest.mark.backgrounds
def test_none_and_explicit_full_are_bit_identical(theta):
    md_none, md_full = _md(None), _md(((0, 1, 2),))
    x = _obs(md_none)
    f_none, _ = build_reference_loglikelihood(md_none, ORBITS)
    f_full, _ = build_reference_loglikelihood(md_full, ORBITS)
    a, b = float(f_none(theta, x)), float(f_full(theta, x))
    assert a == b, f"blocks=[[0,1,2]] must be bit-identical to blocks=None: {a} vs {b}"


@pytest.mark.backgrounds
def test_single_block_equals_closed_form_whittle_gamma(theta):
    md = _md(((0,),))
    x = _obs(md)
    f, bundle = build_reference_loglikelihood(md, ORBITS)
    got = float(f(theta, x))

    # Independent closed form: sum_j k_j (-log C_00 - S_00 / C_00), on the bin mean
    # the likelihood's covariance is (checked against the fine grid at build).
    C = np.asarray(bundle.cov(jnp.asarray(theta)))
    c00 = np.maximum(np.real(C[:, 0, 0]), 1e-100)
    s00 = np.real(x[:, 0, 0])
    want = float(np.sum(bundle.k_seg * (-np.log(c00) - s00 / c00)))
    assert np.isclose(got, want, rtol=1e-10), f"{got} vs closed form {want}"
    assert bundle.reference_blocks == ((0,),)


@pytest.mark.backgrounds
def test_single_block_ignores_the_off_diagonals(theta):
    """No cross-spectrum can leak into the A reference."""
    md = _md(((0,),))
    f, _ = build_reference_loglikelihood(md, ORBITS)
    x = _obs(md)
    x2 = x.copy()
    # Scramble every off-diagonal, keep the diagonal (and hermitian symmetry).
    rng = np.random.default_rng(11)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        v = (rng.normal(size=len(x)) + 1j * rng.normal(size=len(x))) * 1e-40
        x2[:, i, j] = v
        x2[:, j, i] = np.conjugate(v)
    assert float(f(theta, x)) == float(f(theta, x2))


@pytest.mark.backgrounds
def test_diagonal_blocks_sum_three_gammas_and_differ_from_full(theta):
    md_diag, md_full = _md(((0,), (1,), (2,))), _md(None)
    x = _obs(md_diag)
    f_diag, _ = build_reference_loglikelihood(md_diag, ORBITS)
    f_full, _ = build_reference_loglikelihood(md_full, ORBITS)
    parts = 0.0
    for c in range(3):
        f_c, _ = build_reference_loglikelihood(_md(((c,),)), ORBITS)
        parts += float(f_c(theta, x))
    assert np.isclose(float(f_diag(theta, x)), parts, rtol=1e-10)
    # The diagonal analysis is a DIFFERENT (misspecified) likelihood.
    assert not np.isclose(float(f_diag(theta, x)), float(f_full(theta, x)), rtol=1e-6)
