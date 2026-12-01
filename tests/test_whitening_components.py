"""Whitening-reference components + the bounded cross-channel representation.

Both are config surfaces. The two
things that must never break:

  * `whitening_components: [noise]` stays BIT-IDENTICAL to the legacy builder, so
    every existing shard remains reproducible;
  * `cross_channel_repr: coherence` is exactly invertible and bounded by 1, and the
    writer and the sampler agree about which one is in force.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from simreturn.core.metadata import PreprocessingConfig
from simreturn.data.whitening import MatrixWhitening


# --------------------------------------------------------------------------- config

def test_defaults_are_the_legacy_behaviour():
    pp = PreprocessingConfig.from_dict({})
    assert pp.cross_channel_repr == "linear"
    assert tuple(pp.whitening_components) == ("noise",)
    assert pp.whitening_values == {}


def test_component_and_repr_validation():
    with pytest.raises(ValueError, match="must contain 'noise'"):
        PreprocessingConfig.from_dict({"whitening_components": ["galaxy"]})
    with pytest.raises(ValueError, match="unknown entries"):
        PreprocessingConfig.from_dict({"whitening_components": ["noise", "bogus"]})
    with pytest.raises(ValueError, match="duplicates"):
        PreprocessingConfig.from_dict({"whitening_components": ["noise", "noise"]})
    with pytest.raises(ValueError, match="linear' or 'coherence"):
        PreprocessingConfig.from_dict({"cross_channel_repr": "asinh"})
    with pytest.raises(ValueError, match="unknown keys"):
        PreprocessingConfig.from_dict({"whitening_values": {"nope": {}}})
    with pytest.raises(ValueError, match="coherence_diag_floor"):
        PreprocessingConfig.from_dict({"coherence_diag_floor": 0.0})


def test_config_round_trip():
    d = {
        "cross_channel_repr": "coherence",
        "whitening_components": ["noise", "galaxy"],
        "whitening_values": {"galaxy": {"log_A": -42.5, "log_fr1": -2.75}},
        "coherence_diag_floor": 1e-6,
        "zscore_kind": "robust",
    }
    pp = PreprocessingConfig.from_dict(d)
    pp2 = PreprocessingConfig.from_dict(pp.to_dict())
    assert pp2 == pp


# ------------------------------------------------------------------- whitener object

def _toy_whitener(n_cg: int = 24, seed: int = 0, floor: float = 1e-6):
    rng = np.random.default_rng(seed)
    C = np.empty((n_cg, 3, 3), dtype=np.complex128)
    for k in range(n_cg):
        A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        # A wide per-bin scale, like the real 6-decade LISA band.
        C[k] = (A @ A.conj().T + 3.0 * np.eye(3)) * 10.0 ** rng.uniform(-3, 3)
    return MatrixWhitening.from_C_noise_ref(
        C, np.linspace(3e-5, 2.9e-2, n_cg), np.zeros(10), diag_floor=floor,
    ), C, rng


def test_coherence_is_bounded_and_invertible():
    W, C, rng = _toy_whitener()
    n_cg = C.shape[0]
    S = np.empty((3, n_cg, 3, 3), dtype=np.complex128)
    for b in range(3):
        for k in range(n_cg):
            A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
            S[b, k] = (A @ A.conj().T) * np.real(C[k, 0, 0])
    S_tilde = W.whiten(S)
    u = np.asarray(W.to_scale_free_9channel(S_tilde))

    assert u.shape == (3, 9, n_cg)
    # THE property that motivates the change: |g| <= 1 by Cauchy-Schwarz, so each
    # of Re g / Im g is bounded by 1 too.
    assert np.all(np.abs(u[:, 3:, :]) <= 1.0 + 1e-12)
    # Exactly invertible.
    S_back = np.asarray(W.from_scale_free_9channel(u))
    assert np.allclose(S_back, S_tilde, rtol=1e-10, atol=0.0)


def test_rank_one_bin_saturates_the_coherence():
    """An `N_j = 1` bin has a rank-1 sample covariance, so |g| == 1 exactly.

    This is the property that turns the hybrid grid's 77 singleton bins from a
    scale problem into a flag the network can read.
    """
    W, C, rng = _toy_whitener(n_cg=8, seed=1)
    n_cg = C.shape[0]
    z = rng.normal(size=(n_cg, 3)) + 1j * rng.normal(size=(n_cg, 3))
    S = np.einsum("ki,kj->kij", z, np.conj(z))          # rank 1 per bin
    u = np.asarray(W.to_scale_free_9channel(W.whiten(S[None])))[0]
    mag = np.sqrt(u[3::2] ** 2 + u[4::2] ** 2)          # |g| per pair
    assert np.allclose(mag, 1.0, atol=1e-8)


def test_provenance_survives_save_load(tmp_path):
    W, _, _ = _toy_whitener()
    prov = {"components": ["noise", "galaxy"], "galaxy": {"log_A": -42.5}}
    W = replace(W, reference_provenance=json.dumps(prov, sort_keys=True))
    p = tmp_path / "w.npz"
    W.save(p)
    W2 = MatrixWhitening.load(p)
    assert json.loads(W2.reference_provenance) == prov
    assert W2.diag_floor == W.diag_floor
    assert np.array_equal(W2.L_ref, W.L_ref)


def test_legacy_file_without_provenance_loads(tmp_path):
    """Older whitening files have no provenance field; they must still load."""
    W, _, _ = _toy_whitener()
    p = tmp_path / "legacy.npz"
    np.savez(
        p,
        L_ref=W.L_ref, cg_freqs=W.cg_freqs, theta_noise_ref=W.theta_noise_ref,
        regularization_eps=np.array(W.regularization_eps),
    )
    W2 = MatrixWhitening.load(p)
    assert W2.reference_provenance == ""


# --------------------------------------------------------- writer / sampler parity

def test_writer_dispatches_on_repr():
    from simreturn.simulator.offline_writer import _decompose_S_cg_to_9channel_banded

    W, C, rng = _toy_whitener()
    n_cg = C.shape[0]
    S = np.empty((2, n_cg, 3, 3), dtype=np.complex128)
    for b in range(2):
        for k in range(n_cg):
            A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
            S[b, k] = (A @ A.conj().T) * np.real(C[k, 0, 0])

    lin = _decompose_S_cg_to_9channel_banded(S, W, "linear")
    coh = _decompose_S_cg_to_9channel_banded(S, W, "coherence")
    assert lin.shape == coh.shape == (2, 9, n_cg)
    # Diagonals are the same quantity in both (log10 of the whitened diagonal).
    assert np.allclose(lin[:, :3, :], coh[:, :3, :], rtol=1e-6)
    # Cross channels are not, and only the coherence is bounded.
    assert not np.allclose(lin[:, 3:, :], coh[:, 3:, :])
    assert np.all(np.abs(coh[:, 3:, :]) <= 1.0 + 1e-6)
    assert np.abs(lin[:, 3:, :]).max() > 1.0 + 1e-6
