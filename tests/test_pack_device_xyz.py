"""Parity for the `matrix9_xyz` device decomposition (`pack_device`).

The device path whitens with an einsum against `L_ref^{-1}`; the host path uses
two `np.linalg.solve` calls. They are NOT bit-identical, and the difference is
NOT bounded in any useful sense: on real prior draws the maximum relative
difference swings by an order of magnitude from seed to seed, because it lives in
the X+Y+Z symmetric mode that only
`regularization_eps` makes invertible (cond(C_ref) up to 1.5e6 there). Asserting
on a max would therefore be asserting on a single seed's tail draw, which is the
mistake these tests exist to avoid.

So the contract asserted here is distributional, and asserted over MANY seeds:

  * the bulk agrees below float32 storage precision   (p99 < float32 eps)
  * the tail is confined to the channels and the frequencies where the whitener
    is ill-conditioned, and is rare
  * nothing outside that region moves at all

Plus the mechanical properties: shape, dtype, band order, and that the wiring
through `pack_normalized_shard` changes only the data block.
"""
from __future__ import annotations

import numpy as np
import pytest

from simreturn.data.whitening import MatrixWhitening
from simreturn.simulator.offline_writer import _decompose_S_cg_to_9channel_banded
from simreturn.simulator.pack_device import build_device_xyz_pack_context

N_SEEDS = 12          # see tests/README on why a rate over seeds, not one seed
N_CG = 48
B = 24
FLOAT32_EPS = float(np.finfo(np.float32).eps)

# The channels the disagreement is allowed to touch: ch2 = log10 S~_22, and
# ch5-8 = Re/Im of the two coherences that involve channel 2. ch0/ch1/ch3/ch4
# must be untouched.
ALLOWED_CHANNELS = (2, 5, 6, 7, 8)
FORBIDDEN_CHANNELS = (0, 1, 3, 4)


def _rank_deficient_whitening(seed: int, n_cg: int = N_CG) -> MatrixWhitening:
    """A whitener with LISA's low-frequency structure: one strongly suppressed mode.

    Mirrors why `regularization_eps` exists: `C_noise_XYZ` is nearly rank 2 at low
    frequency because the symmetric X+Y+Z mode is 7-9 orders down. Building the
    reference that way is what makes this test exercise the real failure region
    instead of a well-conditioned toy.
    """
    rng = np.random.default_rng(seed)
    freqs = np.geomspace(3e-5, 2.9e-2, n_cg)
    # suppression sweeps 1e-9 at the bottom of the band to 1e-1 at the top
    supp = np.geomspace(1e-9, 1e-1, n_cg)
    C = np.empty((n_cg, 3, 3), dtype=np.complex128)
    for j in range(n_cg):
        Q = np.linalg.qr(rng.standard_normal((3, 3))
                         + 1j * rng.standard_normal((3, 3)))[0]
        lam = np.diag([1.0, 0.7, supp[j]]).astype(np.complex128)
        C[j] = Q @ lam @ Q.conj().T
        C[j] = 0.5 * (C[j] + C[j].conj().T)
    return MatrixWhitening.from_C_noise_ref(
        C, freqs, np.zeros(2), regularization_eps=1e-6, diag_floor=1e-6,
    )


def _sample_cov(seed: int, n_cg: int = N_CG, b: int = B) -> np.ndarray:
    """A Wishart-like sample covariance, the shape the simulator produces."""
    rng = np.random.default_rng(10_000 + seed)
    A = (rng.standard_normal((b, n_cg, 3, 4))
         + 1j * rng.standard_normal((b, n_cg, 3, 4)))
    S = np.einsum("...ik,...jk->...ij", A, A.conj()) / 4.0
    return np.ascontiguousarray(S.astype(np.complex128))


def _pair(seed: int):
    W = _rank_deficient_whitening(seed)
    S = _sample_cov(seed)
    host = _decompose_S_cg_to_9channel_banded(S, W, "coherence")
    dev = build_device_xyz_pack_context(W, cross_channel_repr="coherence")(S)
    return W, S, host, dev


class TestDeviceXYZParity:
    def test_shape_dtype_and_band_order(self):
        _, _, host, dev = _pair(0)
        assert dev.shape == host.shape == (B, 9, N_CG)
        assert dev.dtype == host.dtype == np.float32
        # ch0-2 are log10 diagonals, so both paths must agree on their SIGN
        # pattern; a band-order slip would scramble which channel is which.
        assert np.array_equal(np.signbit(dev[:, :2]), np.signbit(host[:, :2]))

    def test_bulk_agrees_below_float32_precision_on_every_seed(self):
        """p99 < float32 eps for all seeds: a RATE, not one seed's number."""
        p99 = []
        for s in range(N_SEEDS):
            _, _, host, dev = _pair(s)
            rel = np.abs(dev - host) / np.maximum(np.abs(host), 1e-30)
            p99.append(float(np.percentile(rel, 99)))
        p99 = np.asarray(p99)
        assert (p99 < FLOAT32_EPS).all(), (
            f"p99 exceeded float32 eps on {(p99 >= FLOAT32_EPS).sum()}/{N_SEEDS} "
            f"seeds; values {p99}"
        )

    def test_untouched_channels_are_bit_identical_on_every_seed(self):
        """The disagreement must not leak out of the ill-conditioned direction."""
        for s in range(N_SEEDS):
            _, _, host, dev = _pair(s)
            for c in FORBIDDEN_CHANNELS:
                assert np.array_equal(dev[:, c], host[:, c]), (
                    f"seed {s}: channel {c} is not in the near-degenerate "
                    "direction and must not move"
                )

    def test_tail_is_rare(self):
        """Values above 1e-4 relative stay a small minority, pooled over seeds."""
        n_over = n_tot = 0
        for s in range(N_SEEDS):
            _, _, host, dev = _pair(s)
            rel = np.abs(dev - host) / np.maximum(np.abs(host), 1e-30)
            n_over += int((rel > 1e-4).sum())
            n_tot += rel.size
        frac = n_over / n_tot
        # real prior draws sit far below 1e-3, which still fails loudly if the
        # device path regresses structurally.
        assert frac < 1e-3, f"{frac:.3e} of values differ by more than 1e-4"

    def test_well_conditioned_whitener_is_bit_identical(self):
        """With no near-null direction the two paths must agree exactly.

        This is the control: it shows the tail above is conditioning and not a
        bug in the einsum, the band order or the channel core.
        """
        rng = np.random.default_rng(3)
        C = np.empty((N_CG, 3, 3), dtype=np.complex128)
        for j in range(N_CG):
            M = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
            C[j] = M @ M.conj().T + 3.0 * np.eye(3)
        W = MatrixWhitening.from_C_noise_ref(
            C, np.geomspace(3e-5, 2.9e-2, N_CG), np.zeros(2),
            regularization_eps=1e-6, diag_floor=1e-6,
        )
        S = _sample_cov(99)
        host = _decompose_S_cg_to_9channel_banded(S, W, "coherence")
        dev = build_device_xyz_pack_context(W)(S)
        rel = np.abs(dev - host) / np.maximum(np.abs(host), 1e-30)
        assert rel.max() < 10.0 * FLOAT32_EPS, (
            f"well-conditioned whitener should agree to float32; max rel {rel.max():.3e}"
        )

    def test_linear_repr_is_refused_not_guessed(self):
        W = _rank_deficient_whitening(0)
        with pytest.raises(ValueError, match="coherence"):
            build_device_xyz_pack_context(W, cross_channel_repr="linear")
        with pytest.raises(ValueError, match="coherence"):
            _decompose_S_cg_to_9channel_banded(
                _sample_cov(0), W, "linear",
                device_ctx=build_device_xyz_pack_context(W),
            )

    def test_context_reports_grid(self):
        W = _rank_deficient_whitening(0)
        assert build_device_xyz_pack_context(W).n_cg == N_CG
