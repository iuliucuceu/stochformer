"""The 13 derived physics channels, and the fixed contractions they need.

Env-neutral (numpy + stdlib): the writer packs these and the posterior monitor /
reader unpacks them, so like `MatrixWhitening` this must import in both conda
envs. The BUILDER, which needs the `backgrounds` TDI transfers, lives in
`simulator/physics_channels.py`.

Channel list (positions 9 to 21 of the 22-channel pooled block):

```
 0  log10 tr(S~)                                        the ONE scale channel
 1  I2 / tr^2      in [0, 1/3]                          rotation invariants,
 2  det / tr^3     in [0, 1/27]                         scale-free
 3- 5  tr(B~_k^H S~) / (||B~_k||_F tr),  k = oms, tm, signal
 6-11  t~_m^H S~ t~_m / (||t~_m||^2 tr),  6 MOSAs        glitch matched filters
   12  w^H S~ w / (||w||^2 tr),  w = L_ref^H v_min       NULL-MODE projection
```

Channels 3-12 are **fixed linear or bilinear contractions** of `S~`, i.e. a
precomputed 1x1 convolution rather than something the network has to discover;
1-2 are the rotation invariants. All but channel 0 are ratios to powers of
`tr(S~)`, so they are scale-free (the raw forms inherit 1x, 2x and 3x the
diagonal's dex range, because `tr ~ M`, `I2 ~ M^2`, `det ~ M^3`).

**Why the null direction is `v_min(C_noise_ref)` and not `(1,1,1)/sqrt(3)` or
Cholesky channel 2** (the load-bearing part of this module):

* `(1,1,1)/sqrt(3)` is the EQUAL-ARM null. Under unequal (Keplerian) arms its
  leakage `a^H C a / lambda_min` is orders of magnitude above 1 at low frequency.
* Cholesky channel 2 is the near-null direction only at the FIDUCIAL, where
  `diag(L_ref^-1 C_ref L_ref^-H) = I` by construction. Over the prior its
  leakage is often well above 1, because the triangular structure is frozen at
  one theta while the sample's null direction is set by its own mixing of OMS,
  TM and signal.
* `v_min(C_noise_ref)` per bin keeps the leakage at about 1 across the prior
  under both orbit models, is frequency-continuous where a null exists and is
  stable to small perturbations. It survives theta because OMS, TM and the
  isotropic signal response share the same null in the long-wavelength limit, so
  any positive combination of them keeps it.

**A null only exists below ~3.75 mHz**; above about 5 mHz the matrix is full
rank. `lam_ratio` carries that per bin so the embedder can tell the network where
channel 12 means anything; it is theta-independent, so like `log10 f` it is added
in the embedder and costs no storage. Above the cut the channel is still a
well-defined fixed projection. It is simply not a null monitor and must not be
described as one.

The transformation convention: a linear FUNCTIONAL transforms with `L_ref^H`, not
`L_ref^{-1}`. For a physical direction `u`, `u^H S u = (L_ref^H u)^H S~ (L_ref^H u)`,
so the whitened direction is `w = L_ref^H u`. The MOSA directions are the opposite
case: a glitch on link `m` contributes `delta_z~ = L_ref^{-1} t_m g`, so
`L_ref^{-1} t_m` genuinely is its whitened direction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


N_DERIVED_CHANNELS: int = 13
COMPONENT_ORDER: tuple[str, ...] = ("oms", "tm", "signal")

# Channel offsets inside the derived block, for readers that want to slice.
CH_LOG_TR: int = 0
CH_I2_NORM: int = 1
CH_DET_NORM: int = 2
CH_COMPONENT: slice = slice(3, 6)
CH_MOSA: slice = slice(6, 12)
CH_NULL: int = 12

# A coarse/fine bin "has a near-null" below this lambda_min/lambda_max. Chosen
# from the ratio's distribution over the prior: the bins that clear it lie at
# f <= 3.75 mHz, and the matrix is full rank above 5 mHz. Used only to REPORT
# validity, never to mask.
NULL_EXISTS_CUT: float = 1e-3

# Guard for the `1/tr` factors. It must survive being CUBED: `det/tr^3` with a
# 1e-300 floor gives `1e-900`, which underflows float64 to exactly 0 and turns
# the channel into 0/0 = NaN (the same NaN site the amplitude front end guards).
# 1e-100 cubes to 1e-300, which is representable.
#
# The floor alone is not the fix, though: a dropped segment (gap augmentation
# zeroes the data where `presence = 0`, `data/gaps.py`) has `tr` EXACTLY zero,
# and the honest answer there is not "a huge number" but "no data". So
# `derived_channels` masks on `tr > 0` and returns exactly zero for every channel
# in an absent bin, like the 22 data channels zeroed where absent, including
# `log10 tr`, which must not be handed to the z-score as a -300 outlier.
_TR_FLOOR: float = 1e-100


@dataclass
class PhysicsChannelBasis:
    """Precomputed fixed contractions for the 13 derived channels, on ONE grid.

    Built once cold-path per grid: the COARSE grid for the pooled 22-channel
    block, and the FINE grid for the amplitude front end, which
    applies the same contractions to `z~` instead of `S~`.

    All whitened quantities are expressed in the whitener's basis, so this object
    is only valid alongside the `MatrixWhitening` it was built from. `save`
    records `whitener_theta_noise_ref` so a mismatch is detectable.
    """

    freqs: np.ndarray                # (n,) float64
    B_tilde: np.ndarray              # (3, n, 3, 3) complex: oms, tm, signal
    B_norm: np.ndarray               # (3, n) float64: ||B~_k||_F
    t_tilde: np.ndarray              # (n_mosa, n, 3) complex: L_ref^-1 t_m
    t_norm2: np.ndarray              # (n_mosa, n) float64: ||t~_m||^2
    mosa_ids: np.ndarray             # (n_mosa,) int64
    null_dir_whitened: np.ndarray    # (n, 3) complex: w = L_ref^H v_min
    null_norm2: np.ndarray           # (n,) float64: ||w||^2
    lam_ratio: np.ndarray            # (n,) float64: lambda_min/lambda_max(C_ref)
    whitener_theta_noise_ref: np.ndarray  # provenance

    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        n = int(self.freqs.shape[0])
        if self.B_tilde.shape != (3, n, 3, 3):
            raise ValueError(f"B_tilde must be (3, {n}, 3, 3); got {self.B_tilde.shape}")
        if self.t_tilde.shape[1:] != (n, 3):
            raise ValueError(f"t_tilde must be (n_mosa, {n}, 3); got {self.t_tilde.shape}")
        if self.null_dir_whitened.shape != (n, 3):
            raise ValueError(
                f"null_dir_whitened must be ({n}, 3); got {self.null_dir_whitened.shape}"
            )
        for name in ("B_norm", "t_norm2", "null_norm2", "lam_ratio"):
            arr = getattr(self, name)
            if arr.shape[-1] != n:
                raise ValueError(f"{name} last axis {arr.shape[-1]} != n_bins {n}")

    @property
    def n_bins(self) -> int:
        return int(self.freqs.shape[0])

    @property
    def n_mosa(self) -> int:
        return int(self.mosa_ids.shape[0])

    @property
    def null_is_meaningful(self) -> np.ndarray:
        """`(n,)` bool: bins where a near-null actually exists.

        Diagnostic and documentation only. Channel 12 is computed in every bin;
        this says where calling it a null monitor is honest.
        """
        return self.lam_ratio < NULL_EXISTS_CUT

    # ------------------------------------------------------------------
    # The derived channels
    # ------------------------------------------------------------------

    def derived_channels(self, S_tilde: np.ndarray) -> np.ndarray:
        """`(..., n, 3, 3)` whitened Hermitian -> `(..., 13, n)` float64."""
        S = np.asarray(S_tilde)
        if S.shape[-2:] != (3, 3):
            raise ValueError(f"S_tilde must be (..., n, 3, 3); got {S.shape}")
        n = S.shape[-3]
        if n != self.n_bins:
            raise ValueError(f"S_tilde has {n} bins, basis has {self.n_bins}")
        leading = S.shape[:-3]

        tr = np.real(np.einsum("...nii->...n", S))
        # `inv_tr` is EXACTLY zero where there is no data, so every ratio channel
        # comes out exactly zero instead of 0/0. See `_TR_FLOOR`.
        present = tr > 0.0
        inv_tr = np.where(present, 1.0 / np.maximum(tr, _TR_FLOOR), 0.0)
        out = np.zeros(leading + (N_DERIVED_CHANNELS, n), dtype=np.float64)

        out[..., CH_LOG_TR, :] = np.where(
            present, np.log10(np.maximum(tr, _TR_FLOOR)), 0.0
        )
        # I2 and det as PRODUCTS OF CLAMPED EIGENVALUES. The direct forms
        # `0.5 * (tr^2 - tr(S^2))` and `det(S)` are differences of nearly equal
        # quantities whenever S~ is near rank-deficient, which a low-DOF coarse
        # bin always is (rank min(N_j, 3)). Round-off then makes S~ numerically
        # indefinite and the direct forms go negative, impossible for a PSD
        # matrix, with a sign that can change under jit. Clamped eigenvalue
        # products are non-negative and bounded by construction
        # (I2/tr^2 <= 1/3, det/tr^3 <= 1/27 by AM-GM, normalising by the SAME
        # clamped sum). `log10 tr` keeps the exact trace.
        # The JAX mirror `simulator/pack_device.py::_derived_13_jax` computes the
        # same quantities (`tests/test_derived_invariants_eigvalsh.py`). It finds
        # the eigenvalues by an explicit Jacobi, because `jnp.linalg.eigvalsh` is
        # a cuSolver call on GPU with a batch limit the producer exceeds; LAPACK
        # here has no such limit and stays the independent reference.
        lam = np.maximum(np.linalg.eigvalsh(S), 0.0)                 # (..., n, 3)
        l1, l2, l3 = lam[..., 0], lam[..., 1], lam[..., 2]
        tr_e = l1 + l2 + l3
        inv_e = np.where(present & (tr_e > 0.0), 1.0 / np.maximum(tr_e, _TR_FLOOR), 0.0)
        out[..., CH_I2_NORM, :] = (l1 * l2 + l1 * l3 + l2 * l3) * inv_e * inv_e
        out[..., CH_DET_NORM, :] = (l1 * l2 * l3) * inv_e * inv_e * inv_e

        # Component projections: tr(B~_k^H S~) / (||B~_k||_F tr)
        for k in range(3):
            # `"nij,...nij->...n"`, NOT `"nji,..."`. The Hilbert-Schmidt inner
            # product is
            #     tr(B^H S) = sum_ij conj(B)_ij S_ij ,
            # which is what this channel's own formula (above) specifies and what
            # the physics wants: `M(theta, f)` is a positive combination of the
            # three component shapes, so the informative functionals are the
            # projections onto their duals in the HS geometry.
            # `"nji,...nij->...n"` would sum `conj(B)_ji S_ij`, i.e.
            # `tr(B^H conj(S))`, which differs whenever the off-diagonals carry
            # an imaginary part and is not a natural object at all.
            # The JAX mirror `simulator/pack_device.py::_derived_13_jax` uses the
            # same contraction (`tests/test_pack_device.py` compares the two).
            proj = np.real(
                np.einsum("nij,...nij->...n", np.conjugate(self.B_tilde[k]), S)
            )
            out[..., 3 + k, :] = proj * inv_tr / np.maximum(self.B_norm[k], _TR_FLOOR)

        # MOSA glitch matched filters: t~^H S~ t~ / (||t~||^2 tr)
        for m in range(self.n_mosa):
            t = self.t_tilde[m]
            q = np.real(np.einsum("ni,...nij,nj->...n", np.conjugate(t), S, t))
            out[..., 6 + m, :] = q * inv_tr / np.maximum(self.t_norm2[m], _TR_FLOOR)

        # Null-mode projection: w^H S~ w / (||w||^2 tr), w = L_ref^H v_min.
        # NOT `L_ref^{-1} v_min`: a linear functional transforms with `L_ref^H`,
        # and NOT Cholesky channel 2 or `(1,1,1)/sqrt(3)` (module docstring).
        w = self.null_dir_whitened
        qn = np.real(np.einsum("ni,...nij,nj->...n", np.conjugate(w), S, w))
        out[..., CH_NULL, :] = qn * inv_tr / np.maximum(self.null_norm2, _TR_FLOOR)
        return out

    def embedder_constants(self) -> np.ndarray:
        """`(2, n)` float64: the theta-INDEPENDENT channels added in the embedder.

        Row 0: `log10 f`. Row 1: `log10(lambda_min/lambda_max)`, the
        null-validity companion of channel 12. Both are constants per bin, so
        storing them per sample would repeat them in every segment of every
        sample; they belong in the embedder, as `log10 f` and `1/sqrt(N_j)` do
        (`embedding/segment_token.py`).
        """
        return np.stack([
            np.log10(self.freqs),
            np.log10(np.maximum(self.lam_ratio, 1e-300)),
        ])

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            freqs=self.freqs.astype(np.float64),
            B_tilde=self.B_tilde.astype(np.complex128),
            B_norm=self.B_norm.astype(np.float64),
            t_tilde=self.t_tilde.astype(np.complex128),
            t_norm2=self.t_norm2.astype(np.float64),
            mosa_ids=self.mosa_ids.astype(np.int64),
            null_dir_whitened=self.null_dir_whitened.astype(np.complex128),
            null_norm2=self.null_norm2.astype(np.float64),
            lam_ratio=self.lam_ratio.astype(np.float64),
            whitener_theta_noise_ref=self.whitener_theta_noise_ref.astype(np.float64),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PhysicsChannelBasis":
        with np.load(Path(path)) as d:
            return cls(
                freqs=np.asarray(d["freqs"], dtype=np.float64),
                B_tilde=np.asarray(d["B_tilde"], dtype=np.complex128),
                B_norm=np.asarray(d["B_norm"], dtype=np.float64),
                t_tilde=np.asarray(d["t_tilde"], dtype=np.complex128),
                t_norm2=np.asarray(d["t_norm2"], dtype=np.float64),
                mosa_ids=np.asarray(d["mosa_ids"], dtype=np.int64),
                null_dir_whitened=np.asarray(d["null_dir_whitened"], dtype=np.complex128),
                null_norm2=np.asarray(d["null_norm2"], dtype=np.float64),
                lam_ratio=np.asarray(d["lam_ratio"], dtype=np.float64),
                whitener_theta_noise_ref=np.asarray(
                    d["whitener_theta_noise_ref"], dtype=np.float64
                ),
            )


N_CHANNELS_22: int = 22


def to_22channel(
    S_tilde: np.ndarray,
    whitening: "object",
    basis: PhysicsChannelBasis,
) -> np.ndarray:
    """`(..., n, 3, 3)` whitened -> `(..., 22, n)` float64, the pooled block.

    Channels 0 to 8 are the exactly-invertible scale-free core
    (`MatrixWhitening.to_scale_free_9channel`: log diagonals + complex coherences,
    in BAND order); channels 9 to 21 are `derived_channels`. The 13 derived ones
    are strictly functions of the 9 (`tests/test_physics_channels.py::
    TestScaleFreeness::test_derived_channels_are_a_function_of_the_core_nine`),
    so an embedder that recomputes them from the 9 sees the same quantities as
    one that reads them stored.
    """
    core = whitening.to_scale_free_9channel(S_tilde)          # (..., 9, n)
    derived = basis.derived_channels(S_tilde)                 # (..., 13, n)
    return np.concatenate([core, derived], axis=-2)


def null_direction_from_C_noise(
    C_noise_ref: np.ndarray, L_ref: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(w, ||w||^2, lambda_min/lambda_max)` for the null-mode channel.

    `w = L_ref^H v_min(C_noise_ref)` is the WHITENED direction whose Rayleigh
    quotient against `S~` reproduces the physical null power `v_min^H S v_min`
    (see the module docstring on why it is `L_ref^H` and not `L_ref^{-1}`).

    The eigenvector's sign / phase is arbitrary; the channel is a quadratic form
    in `w`, so it is invariant to that. Fixed anyway (largest-magnitude component
    made real-positive) so the saved array is reproducible.
    """
    C = np.asarray(C_noise_ref, dtype=np.complex128)
    C = 0.5 * (C + np.conjugate(np.swapaxes(C, -1, -2)))
    ev, V = np.linalg.eigh(C)                     # ascending
    v_min = V[:, :, 0]                            # (n, 3)
    # Deterministic phase convention.
    lead = np.argmax(np.abs(v_min), axis=1)
    phase = np.take_along_axis(v_min, lead[:, None], axis=1)[:, 0]
    v_min = v_min * np.conjugate(phase / np.abs(phase))[:, None]

    L_H = np.conjugate(np.swapaxes(np.asarray(L_ref, dtype=np.complex128), -1, -2))
    w = np.einsum("nij,nj->ni", L_H, v_min)
    norm2 = np.real(np.einsum("ni,ni->n", np.conjugate(w), w))
    lam_ratio = ev[:, 0] / np.maximum(ev[:, 2], 1e-300)
    return w, norm2, lam_ratio
