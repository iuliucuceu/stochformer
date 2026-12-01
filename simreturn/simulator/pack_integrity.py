"""Physics invariants on a packed `matrix9_xyz` block, checked before publish.

WHY THIS EXISTS. A packed block can be corrupted between packing and `save` in a
way nothing else in the pipeline sees: the npz CRC32 (which numpy verifies on
read) is computed on the bytes as saved, and the shard regenerates perfectly
from its own seeds. It shows up as rows that are exactly `S~ = 0` and as
unstructured values with NEGATIVE whitened diagonals, which no congruence of a
PSD matrix can produce. The mechanism is unknown, so the gate checks invariants
of the block rather than a cause. Not noticing costs a run that dies on a
non-finite loss or, worse, trains on the block silently; noticing costs a few
reductions over an array already in host memory.

WHAT IS CHECKED, and why each bound is a fact rather than a taste:

  * `|g_ij| <= MAX_ABS_COHERENCE`. The complex coherence
    `g_ij = S~_ij / sqrt(S~_ii S~_jj)` obeys `|g| <= 1` by Cauchy-Schwarz for any
    PSD `S~`, and `data/whitening.coherence_channels` clamps `|g|` to 1, so this
    tests a stored INVARIANT, not a tolerance: the bound is `1 + 1e-5` (float32
    round-off on a clamped value).

    The PRE-clamp excess is the quantity that carries information about the
    numerics, and it does not survive into the stored block. It is reported
    instead by `data/whitening.CoherenceGuard`, which the packer applies at
    write time with a severity policy PREDICTED from `cond(L_ref^-1)` and the
    relative floor. This gate is the backstop for the block after that.

  * `log10 diag <= MAX_LOG10_DIAG`. The whitened diagonal is O(1) plus the
    transient's power, at most `log10(SNR^2)` at the top of the `snr_target` box
    plus Wishart scatter; 12 is about six decades above anything the physics
    can produce.

  * finiteness: no non-finite entry anywhere in the block.

  * no constant row: a row whose every channel is flat in frequency carries no
    data (see `check_packed_block`).

DELIBERATELY NOT CHECKED: a lower bound on `log10 diag`. The floor is a legitimate
and common value, and an all-zero `S~` row is caught by the constant-row test
instead: `g = 0` is not itself illegal, but a row whose every channel is one
constant is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Cauchy-Schwarz ceiling for `|g|`: the invariant plus float32 round-off.
#: `data/whitening.coherence_channels` clamps `|g|` to 1, so a stored value above
#: 1 means the block was mutated after packing, which is the corruption this gate
#: exists for. The pre-clamp excess (round-off of the congruence
#: `S~ = L^-1 S L^-H`, amplified by `cond(L^-1)^2`) is numerics, not corruption,
#: and is `CoherenceGuard`'s to report.
MAX_ABS_COHERENCE: float = 1.0 + 1.0e-5

#: Ceiling on `log10 diag(S~)`, about six decades above what the physics
#: produces (see the module docstring).
MAX_LOG10_DIAG: float = 12.0

#: Channel layout of a `matrix9_xyz` block, in band order.
_N_CHANNELS = 9
_DIAG_CHANNELS = (0, 1, 2)
_CROSS_PAIRS = ((3, 4), (5, 6), (7, 8))


class ShardIntegrityError(RuntimeError):
    """A packed block violated an invariant the physics cannot violate."""


@dataclass(frozen=True)
class PackIntegrityLimits:
    """Bounds for `check_packed_block`; the defaults are the module constants."""

    max_abs_coherence: float = MAX_ABS_COHERENCE
    max_log10_diag: float = MAX_LOG10_DIAG

    @classmethod
    def from_config(cls, block: dict | None) -> "PackIntegrityLimits | None":
        """`None` (or `{'enabled': False}`) disables the gate entirely."""
        if block is None:
            return None
        block = dict(block)
        if not bool(block.pop("enabled", True)):
            return None
        return cls(
            max_abs_coherence=float(
                block.pop("max_abs_coherence", MAX_ABS_COHERENCE)
            ),
            max_log10_diag=float(block.pop("max_log10_diag", MAX_LOG10_DIAG)),
        )


@dataclass(frozen=True)
class PackIntegrityReport:
    """What `check_packed_block` found. `ok` is the only thing callers must read."""

    ok: bool
    n_rows: int
    bad_rows: np.ndarray            # (k,) row indices that violated something
    max_abs_coherence: float
    max_log10_diag: float
    n_non_finite: int
    n_constant_rows: int

    def summary(self) -> str:
        return (
            f"{self.bad_rows.size}/{self.n_rows} rows bad; "
            f"max|g|={self.max_abs_coherence:.4g} "
            f"(limit {MAX_ABS_COHERENCE}), "
            f"max log10 diag={self.max_log10_diag:.4g} "
            f"(limit {MAX_LOG10_DIAG}), "
            f"non-finite={self.n_non_finite}, constant rows={self.n_constant_rows}"
        )


def check_packed_block(
    u9: np.ndarray,
    limits: PackIntegrityLimits | None = None,
) -> PackIntegrityReport:
    """Validate a `(B, 9, n_cg)` PRE-Z-SCORE scale-free block.

    Pre-z-score is the point: the bounds above are statements about the physical
    quantities (`log10 diag`, the complex coherence), and the z-score would turn
    them into statements about whatever the bootstrap happened to measure.

    Cost: a few reductions over an array already in host memory, small next to
    the pack and the simulation.
    """
    limits = limits or PackIntegrityLimits()
    u = np.asarray(u9)
    if u.ndim != 3 or u.shape[1] != _N_CHANNELS:
        raise ValueError(f"expected a (B, 9, n_cg) block; got {u.shape}")
    n_rows = int(u.shape[0])

    finite = np.isfinite(u)
    n_non_finite = int((~finite).sum())
    bad = ~finite.all(axis=(1, 2))

    # Work on a finite-substituted copy so the reductions below cannot be
    # poisoned into meaninglessness by a single nan.
    safe = np.where(finite, u, 0.0)

    ld = safe[:, _DIAG_CHANNELS, :]
    max_ld_row = ld.max(axis=(1, 2))
    bad |= max_ld_row > limits.max_log10_diag

    gmax_row = np.zeros(n_rows, dtype=np.float64)
    for re_c, im_c in _CROSS_PAIRS:
        g = np.hypot(safe[:, re_c, :], safe[:, im_c, :])
        gmax_row = np.maximum(gmax_row, g.max(axis=1))
    bad |= gmax_row > limits.max_abs_coherence

    # A row whose every CHANNEL is flat in frequency carries no data. Note the
    # axis: PER CHANNEL, not over the whole block. An all-zero `S~` comes out of
    # the floor and the coherence ratio as a DIFFERENT constant per channel
    # (`log10(floor)` on 0-2, `0` on 3-8), so a whole-block `max == min` test
    # would miss it. A correct row does not trip this: its whitened spectrum
    # varies across the coarse bins.
    per_channel_flat = safe.max(axis=2) == safe.min(axis=2)
    constant = per_channel_flat.all(axis=1)
    bad |= constant

    return PackIntegrityReport(
        ok=not bool(bad.any()),
        n_rows=n_rows,
        bad_rows=np.flatnonzero(bad),
        max_abs_coherence=float(gmax_row.max()) if n_rows else 0.0,
        max_log10_diag=float(max_ld_row.max()) if n_rows else 0.0,
        n_non_finite=n_non_finite,
        n_constant_rows=int(constant.sum()),
    )
