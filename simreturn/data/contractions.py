"""`ContractionBlock`: the physics contraction block, env-neutral half.

Env-neutral (numpy + stdlib) on purpose, exactly like `data/physics_channels.py`
against `simulator/physics_channels.py`: the TRAINER has to load this, and
importing anything under `simreturn.simulator` runs that package's `__init__`,
which flips `jax_enable_x64` on and breaks every Haiku conv in the trainer. The
BUILDER, which needs the `backgrounds` TDI transfers, lives in
`simulator/contractions.py`.

WHAT THE BLOCK IS (full rationale in `simulator/contractions.py`)
-----------------
`FreqSeriesEmbedder.extra_contractions` takes `(E, n_cg, 3, 3)` Hermitian
matrices and forms, per coarse bin,

    channel_e(f) = w_e(f) * Re tr(B_e^H S~) / (||B_e||_F  tr S~)

on the WHITENED, per-bin-scale-normalised matrix the front end rebuilds from the
stored nine channels. Two properties of that form drive every choice below:

1. **without a weight, any frequency envelope in `B_e` cancels exactly**, so an
   unweighted entry carries only `B_e`'s DIRECTION in the 9-real-dimensional
   space of Hermitian 3x3 matrices. With a weight it becomes the per-bin
   integrand of an INCOHERENT matched filter, so a sub-band mean is a partial
   `rho^2` and the token head's Linear over all K sub-bands can complete the band
   integral. The coherent matched filter is not available at all: it needs phase,
   and coarse-graining destroys phase by construction (the same reason `tau`
   cancels identically for a glitch).
2. **`use_invariants` still has to be on.** `tr`, `I2/tr^2` and `det/tr^3` are
   NONLINEAR in `S~` and cannot ride this slot, so only 10 of
   `data/physics_channels.py`'s 13 derived channels fit here.

COMPOSITION, E = 20 with the default (MOSA x beta) grid
------------------------------------------------------
    0-2    the three component SHAPES, `B_oms`, `B_tm`, `B_sig`, whitened.
           Reproduces `PhysicsChannelBasis`'s channels 3-5 exactly.
    3-8    the six MOSA glitch matched filters, `B = t~_m t~_m^H`. Exactly
           channels 6-11: `tr(B^H S~) = t~^H S~ t~` and `||B||_F = ||t~||^2`.
    9      the null-mode projection, `B = w w^H` with `w = L_ref^H v_min`.
           Exactly channel 12. `lam_ratio` rides along as a coordinate row,
           because a null exists only below ~3.75 mHz and without it the network
           is left to infer from frequency where this channel means anything.
    10-13  the MBHB sky bank, E_mbhb = 4. `{v v^H : sky}` spans EXACTLY 4 of
           the 9 real dimensions below 5 mHz, because 4 = 2^2 and the
           long-wavelength TDI null removes one complex dimension from `v`.
           An exact basis, not a covering.
    14-19  the glitch matched-filter bank, `DEFAULT_BETA_MOSAS` x E_beta =
           1 x 6: one MOSA direction with six weights
           `w_e(f) = |dnu~(f; beta_e)|^2 ||t~(f)||^2`, i.e. the incoherent
           matched filter for a shapelet of decay time `beta_e`.
           The shapelet's only shape parameter is `beta` and it enters as a
           WEIGHT, not a direction, which is exactly what the weighted slot is
           for. Six LOG-SPACED templates rather than four PCA components: PCA
           components are signed, and a signed weight is not a matched filter
           (it is a basis element of a family), while six log-spaced betas span
           the family more closely than four.

           THE (MOSA x beta) GRID IS CONFIGURABLE, and E is therefore not fixed
           at 20: `beta_mosa` takes an int, a list, or `"all"`, and the betas
           take either `(n_beta, beta_range)` or an explicit grid. `(12,) x 6`
           is the DEFAULT (a single glitch on MOSA 12); a glitch model that
           draws from `mosa_set` = all six with multiplicity up to `n_max` is
           what the extra axis is for. Read `E` and `labels` off the block
           rather than assuming 20.

Weights are MAX-normalised by the embedder, so a row of ones reproduces the
unweighted channel bit-for-bit and one array carries both kinds.

The block does not depend on which sources a run injects: it is a no-physics /
with-physics switch on the embedder's information, not a component-level
ablation, which is why the MBHB bank is built even on a run with no MBHB
injector. Everything it needs comes from `models`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np


#: Default MBHB sky-bank size. Exact, not a tolerance, below 5 mHz: `v` lives in a
#: 2-complex-dimensional subspace of C^3 once the long-wavelength TDI null is
#: removed, so `{v v^H}` spans 2^2 = 4 real dimensions (the sky-PCA spectrum of
#: the vectorised `v v^H` reaches 1 at m = 4); above 5 mHz four components are
#: nearly, not exactly, complete.
N_MBHB_BANK: int = 4

#: Default glitch beta-bank size and range. The range matches a glitch prior with
#: `beta` log-uniform over [1, 1e3] s (`log_beta` in [0, 3], the per-link
#: configs' setting; `core.parameters.glitch_group` defaults to [0, 5]).
N_BETA_BANK: int = 6
BETA_BANK_RANGE: tuple[float, float] = (1.0, 1.0e3)

#: Which MOSA directions carry a beta-weighted matched-filter bank, by DEFAULT.
#: The single-glitch model injects on MOSA 12 (`simulator/glitch.py`'s default
#: `mosa_set`), so one direction covers it; a glitch model that draws from all
#: six MOSAs with multiplicity up to `n_max` needs more, since a single-direction
#: bank is the filter for the wrong link 5 times out of 6. The default keeps
#: E = 20; pass a list (or the string "all") to widen it. See
#: `simulator/contractions.glitch_matched_filter_bank` for the cost.
DEFAULT_BETA_MOSAS: tuple[int, ...] = (12,)


@dataclass(frozen=True)
class ContractionBlock:
    """`(E, n_cg, 3, 3)` matrices, `(E, n_cg)` weights, labels, extra coords."""

    B: np.ndarray            # (E, n_cg, 3, 3) complex128, WHITENED basis
    W: np.ndarray            # (E, n_cg) float64, non-negative; ones = unweighted
    labels: tuple[str, ...]  # (E,) what each entry is
    grid_extra: np.ndarray   # (m, n_cg) float64 extra coordinate rows
    grid_extra_labels: tuple[str, ...]
    freqs: np.ndarray        # (n_cg,) the grid it was built on

    def check(self) -> "ContractionBlock":
        e, n = self.B.shape[0], self.B.shape[1]
        if self.B.shape != (e, n, 3, 3):
            raise ValueError(f"B must be (E, n_cg, 3, 3); got {self.B.shape}")
        if self.W.shape != (e, n):
            raise ValueError(f"W must be ({e}, {n}); got {self.W.shape}")
        if len(self.labels) != e:
            raise ValueError(f"{len(self.labels)} labels for {e} entries")
        if self.grid_extra.ndim != 2 or self.grid_extra.shape[1] != n:
            raise ValueError(
                f"grid_extra must be (m, {n}); got {self.grid_extra.shape}"
            )
        if len(self.grid_extra_labels) != self.grid_extra.shape[0]:
            raise ValueError("grid_extra_labels length must match grid_extra rows")
        if not np.all(np.isfinite(self.B.view(np.float64))):
            raise ValueError("B carries non-finite entries")
        if not np.all(np.isfinite(self.W)) or np.any(self.W < 0.0):
            raise ValueError("W must be finite and non-negative")
        if np.any(self.W.max(axis=1) <= 0.0):
            bad = list(np.flatnonzero(self.W.max(axis=1) <= 0.0))
            raise ValueError(f"W rows {bad} have a non-positive maximum")
        ################################################################
        ###  HERMITICITY: A DEFECT GATE, NOT A ROUND-OFF GATE.       ###
        ###                                                          ###
        ###  The channel is `Re tr(B^H S~)` with `S~` Hermitian, so  ###
        ###  an anti-Hermitian component of B is discarded IDENT-    ###
        ###  ICALLY rather than flagged. This gate exists to catch a ###
        ###  structural defect (a transposed index, a `conj` on the  ###
        ###  wrong factor, an outer product built the wrong way      ###
        ###  round), and every such defect makes B asymmetric at     ###
        ###  O(1), not at O(eps).                                    ###
        ###                                                          ###
        ###  The tolerance must clear ROUND-OFF with room:           ###
        ###    * the UNWHITENED component covariances are Hermitian  ###
        ###      to an ulp;                                          ###
        ###    * `B_tilde = L^-1 C L^-H` is a CONGRUENCE, and its    ###
        ###      anti-Hermitian round-off grows like cond(L^-1)^2.   ###
        ###      It reaches ~1e-10 on the producer's GPU, which      ###
        ###      contracts in a different order than the CPU, and    ###
        ###      is smaller on `tests/test_contractions.py`'s small  ###
        ###      CPU grid, so a test passing on CPU says little.     ###
        ###                                                          ###
        ###  1e-6 keeps about four decades of headroom over that     ###
        ###  round-off and six decades below any real defect. The    ###
        ###  stored block is then made EXACTLY Hermitian by          ###
        ###  `hermitised()`, which the builder applies after this    ###
        ###  gate, so the tolerance does not put an asymmetric       ###
        ###  artefact on disk.                                       ###
        ################################################################
        herm = np.max(np.abs(self.B - np.conjugate(np.swapaxes(self.B, -1, -2))))
        scale = max(float(np.max(np.abs(self.B))), 1e-300)
        if herm / scale > 1e-6:
            raise ValueError(
                f"B is not Hermitian: max |B - B^H| / max|B| = {herm / scale:.3e}. "
                "This tolerance is set to catch a STRUCTURAL defect (a transposed "
                "index or a misplaced conjugate, which asymmetrise at O(1)); "
                "round-off through the whitening congruence reaches ~1e-10 and is "
                "expected."
            )
        return self

    def hermitised(self) -> "ContractionBlock":
        """A copy whose entries are EXACTLY Hermitian.

        `(B + B^H)/2` is the identity in exact arithmetic for every entry of this
        block: the six MOSA filters, the null mode and the glitch bank are
        explicit outer products `t t^H`, the sky bank comes out of `vec_to_herm`,
        and the three component shapes are congruences of Hermitian matrices. It
        is applied because the congruence loses several digits of symmetry at the
        ill-conditioned band edges (see `check`), and because the anti-Hermitian part it
        removes is exactly the part the channel discards anyway. Doing it here
        means the artefact on disk is symmetric on every device, rather than
        symmetric to whatever tolerance the producer's GPU happened to deliver.
        """
        B = 0.5 * (self.B + np.conjugate(np.swapaxes(self.B, -1, -2)))
        return replace(self, B=np.ascontiguousarray(B))

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            str(path), B=self.B, W=self.W, labels=np.asarray(self.labels),
            grid_extra=self.grid_extra,
            grid_extra_labels=np.asarray(self.grid_extra_labels),
            freqs=self.freqs,
        )

    @classmethod
    def load(cls, path: str | Path) -> "ContractionBlock":
        d = np.load(str(path), allow_pickle=False)
        return cls(
            B=np.asarray(d["B"], dtype=np.complex128),
            W=np.asarray(d["W"], dtype=np.float64),
            labels=tuple(str(x) for x in d["labels"]),
            grid_extra=np.asarray(d["grid_extra"], dtype=np.float64),
            grid_extra_labels=tuple(str(x) for x in d["grid_extra_labels"]),
            freqs=np.asarray(d["freqs"], dtype=np.float64),
        ).check()




def herm_to_vec(B: np.ndarray) -> np.ndarray:
    """`(..., 3, 3)` Hermitian -> `(..., 9)` real, an ISOMETRY in Frobenius norm.

    The sqrt(2) on the off-diagonals is what makes it an isometry, so a PCA in
    this coordinate is a PCA in the Frobenius geometry the channel's `||B||_F`
    normalisation already uses. Getting that factor wrong would silently
    re-weight the off-diagonals against the diagonals in every bank.
    """
    d = np.real(np.stack([B[..., 0, 0], B[..., 1, 1], B[..., 2, 2]], axis=-1))
    o = np.stack([B[..., 0, 1], B[..., 0, 2], B[..., 1, 2]], axis=-1)
    return np.concatenate(
        [d, np.real(o) * np.sqrt(2.0), np.imag(o) * np.sqrt(2.0)], axis=-1
    )


def vec_to_herm(v: np.ndarray) -> np.ndarray:
    """Inverse of `herm_to_vec` for a single 9-vector."""
    B = np.zeros((3, 3), dtype=np.complex128)
    B[0, 0], B[1, 1], B[2, 2] = v[0], v[1], v[2]
    for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        val = (v[3 + k] + 1j * v[6 + k]) / np.sqrt(2.0)
        B[i, j] = val
        B[j, i] = np.conjugate(val)
    return B


CONTRACTIONS_FILENAME: str = "contractions.npz"


def resolve_beta_mosas(
    spec: Any, available: Sequence[int] | np.ndarray
) -> tuple[int, ...]:
    """Normalise a `beta_mosa` spec to an ordered, duplicate-free tuple of MOSAs.

    Accepts what a YAML config can naturally carry, so `beta_mosa` stays ONE key:

      * `12`                -> `(12,)`          the default
      * `[12, 23]`          -> `(12, 23)`       an explicit subset
      * `"all"` / `None`    -> every entry of `available`, in ITS order
      * `()` / `[]`         -> `()`             no bank at all

    `available` is the block's own `mosa_ids`, i.e. the directions that were
    actually built. Ordering follows `spec` (not `available`) for an explicit
    list, because the entry order is what the labels and the channel indices
    inherit and a caller that writes `[23, 12]` means that.

    Called by the builder (`simulator/contractions.py`) once the basis exists;
    `cli/simulate.py` normalises the spec at config-parse time without it.
    Numpy only, so it imports without `simreturn.simulator`.
    """
    avail = [int(x) for x in np.asarray(available).reshape(-1)]
    if len(set(avail)) != len(avail):
        raise ValueError(f"available MOSA ids contain duplicates: {avail}")
    if spec is None or (isinstance(spec, str) and str(spec).lower() == "all"):
        return tuple(avail)
    if isinstance(spec, str):
        raise ValueError(
            f"beta_mosa as a string must be 'all'; got {spec!r}. Use an int or a "
            "list of ints for an explicit selection."
        )
    if isinstance(spec, (int, np.integer)):
        want = [int(spec)]
    else:
        want = [int(x) for x in spec]
    seen: list[int] = []
    for m in want:
        if m in seen:
            raise ValueError(
                f"beta_mosa lists MOSA {m} twice ({want}): duplicate entries would "
                "be bit-identical channels, which wastes an embedder input and "
                "makes the labels ambiguous."
            )
        if m not in avail:
            raise ValueError(
                f"beta_mosa={m} is not in mosa_ids={avail}, so its whitened "
                "direction was never built. Add it to `mosa_ids` first."
            )
        seen.append(m)
    return tuple(seen)


def normalise_entries(B: np.ndarray, *, rel_floor: float = 1e-12) -> np.ndarray:
    """Scale every `(e, bin)` entry of `B` to UNIT Frobenius norm.

    MATHEMATICALLY A NO-OP on the channel, and NUMERICALLY essential.

    No-op because the embedder forms `Re tr(B^H S~) / (||B||_F tr S~)`, so any
    per-entry positive rescaling of `B` cancels exactly. What it buys is dynamic
    range: as built, the six MOSA entries have
    `||t~||^2 ~ 1e36` while the null-mode entry has `||w||^2 ~ 1e-51`, i.e. the
    block spans ~87 DECADES, and `FreqSeriesEmbedder` stores
    `extra_contractions` as **complex64** (range ~1e-38 to 1e38). Unnormalised,
    the null entry UNDERFLOWS TO EXACTLY ZERO and the MOSA entries sit within two
    decades of overflow: the channel would be silently dead on one and
    silently saturating on the other.

    After this, `||B||_F = 1` everywhere, so the channel is exactly
    `Re tr(B^H S~) / tr S~`, which Cauchy-Schwarz bounds by 1 for a PSD `S~`
    (`||S~||_F <= tr S~`). That is a well-conditioned input by construction.

    An entry whose norm is below `rel_floor` times the largest norm in its OWN
    row is set to exactly zero rather than blown up to unit norm: a direction
    that does not exist in a bin (the null mode above ~3.75 mHz, say) must give
    a zero channel, not an amplified numerical artefact. The embedder's own
    `max(||B||_F, 1e-30)` then yields exactly 0.
    """
    B = np.asarray(B, dtype=np.complex128).copy()
    if B.ndim != 4 or B.shape[-2:] != (3, 3):
        raise ValueError(f"B must be (E, n_cg, 3, 3); got {B.shape}")
    nrm = np.linalg.norm(B.reshape(B.shape[0], B.shape[1], 9), axis=-1)  # (E, n_cg)
    ref = nrm.max(axis=1, keepdims=True)
    live = nrm > float(rel_floor) * np.maximum(ref, 1e-300)
    scale = np.where(live, 1.0 / np.maximum(nrm, 1e-300), 0.0)
    return B * scale[:, :, None, None]
