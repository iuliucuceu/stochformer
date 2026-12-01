"""Exact-partition frequency grids for the segmented (chunked) simulator.

Env-neutral (numpy + stdlib) so both conda envs can import it; the simulator
side re-exports it from `simreturn.simulator.segment_grid` together with the
JAX-facing helpers.

Two grids live here, and the distinction is the whole point of the segmented
design:

1. **The chunk's own Fourier grid**: LINEAR at ``df = 1/T_chunk``. This is the
   grid the complex-normal draw happens on, so ``N_j`` (the count of Fourier
   bins in a coarse bin) is the *physical* Welch DOF by construction rather
   than an artefact of a geomspace fine grid. Contrast
   `FreqGrid.fine_freqs()` in the legacy ``"log"`` scheme, which is geomspace
   and gives roughly ``n_fine / n_cg`` fine bins per coarse bin regardless of
   frequency.

2. **The hybrid coarse grid**: one coarse bin per Fourier bin at the bottom of
   the band (where a log bin would be empty), log-spaced above a transition
   frequency chosen so that *every* coarse bin gets at least one Fourier bin.
   The builder searches for the transition and **raises** when no valid split
   exists; it never silently repairs.

Two conventions are load-bearing and are regression-guarded by
`tests/test_segment_grid.py`:

* **The bin representative frequency is the ARITHMETIC MEAN of the contained
  Fourier frequencies**, never ``sqrt(lo*hi)``. On a singleton bin the
  geometric midpoint of the bin *edges* is ``f(1 - df²/8f²)``, i.e. 3.2% low at
  the first bin (``f = 2 df``), enough to bias the lowest noise knot. The
  arithmetic mean is exact for singletons and first-order exact everywhere.
* **The assignment is an exact partition**: every Fourier bin lands in exactly
  one coarse bin, no coarse bin is empty, and ``sum_j N_j == n_fine``. A pure
  log coarse grid at ``n_cg = 128`` on the 8 h Fourier grid leaves 34 of 128
  bins empty (pinned in the test), so this hazard is not hypothetical.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

import numpy as np


__all__ = [
    "SegmentedFreqPartition",
    "chunk_fourier_grid",
    "build_hybrid_fourier_partition",
]


@dataclass(frozen=True)
class SegmentedFreqPartition:
    """An exact partition of a chunk's Fourier grid into coarse bins.

    Attributes
    ----------
    fine_freqs
        ``(n_fine,)`` float64: the chunk's own Fourier grid, ``k·df`` for
        ``k in [k_min, k_max]``.
    edges
        ``(n_cg + 1,)`` float64: strictly increasing coarse-bin edges. Every
        `fine_freqs` value lies strictly inside ``[edges[0], edges[-1]]``.
    assignment
        ``(n_fine,)`` int64 in ``[0, n_cg)``: which coarse bin each Fourier
        bin belongs to. A partition: every index appears exactly once.
    n_per_bin
        ``(n_cg,)`` int64: ``bincount(assignment)``. All entries ``>= 1``.
        This IS the complex-Wishart DOF ``N_j``.
    f_rep
        ``(n_cg,)`` float64: the ARITHMETIC MEAN of the Fourier frequencies in
        each bin (see the module docstring; never the geometric midpoint).
    k_min, k_max
        The inclusive Fourier index range, ``fine_freqs = arange(k_min, k_max+1)·df``.
    df
        ``1 / T_chunk`` [Hz].
    n_linear_head
        Number of leading coarse bins that hold exactly one Fourier bin by
        construction (the "linear head" of the hybrid scheme). Diagnostic only.
    """

    fine_freqs: np.ndarray
    edges: np.ndarray
    assignment: np.ndarray
    n_per_bin: np.ndarray
    f_rep: np.ndarray
    k_min: int
    k_max: int
    df: float
    n_linear_head: int

    # --- derived views ---------------------------------------------------

    @property
    def n_fine(self) -> int:
        return int(self.fine_freqs.shape[0])

    @property
    def n_cg(self) -> int:
        return int(self.n_per_bin.shape[0])

    @property
    def bin_widths(self) -> np.ndarray:
        """``(n_cg,)`` coarse-bin widths [Hz]."""
        return np.diff(self.edges)

    def n_per_bin_from_width(self) -> np.ndarray:
        """``round(delta_f_j · T_chunk)``: the Welch DOF read off the widths.

        Equal to `n_per_bin` to within one per bin (a bin edge that falls
        between two Fourier frequencies rounds either way). Exposed so
        `tests/test_segment_grid.py` can assert the agreement explicitly rather
        than assume it.
        """
        return np.round(self.bin_widths / self.df).astype(np.int64)

    def check(self) -> None:
        """Raise if any partition invariant is violated. Cheap; called on build."""
        n_cg = self.n_cg
        if self.edges.shape[0] != n_cg + 1:
            raise ValueError(
                f"edges has {self.edges.shape[0]} entries, expected n_cg+1={n_cg + 1}"
            )
        if not np.all(np.diff(self.edges) > 0.0):
            raise ValueError("coarse-bin edges are not strictly increasing")
        if self.assignment.shape[0] != self.n_fine:
            raise ValueError("assignment length != n_fine")
        if int(self.assignment.min()) < 0 or int(self.assignment.max()) >= n_cg:
            raise ValueError(
                "assignment out of range — a Fourier bin fell outside the coarse "
                "grid. The builder must never clamp; this is a real bug."
            )
        counts = np.bincount(self.assignment, minlength=n_cg).astype(np.int64)
        if not np.array_equal(counts, self.n_per_bin):
            raise ValueError("n_per_bin disagrees with bincount(assignment)")
        if int(counts.min()) < 1:
            empty = int((counts == 0).sum())
            raise ValueError(
                f"{empty} of {n_cg} coarse bins are EMPTY — the grid is not a "
                "partition. This is the duplicate/empty-bin hazard of plan §9.3 "
                "gate 3; pick a different n_cg rather than repairing."
            )
        if int(counts.sum()) != self.n_fine:
            raise ValueError("sum(N_j) != n_fine — assignment is not a partition")
        # f_rep must be the arithmetic mean of the contained Fourier freqs.
        want = (
            np.bincount(self.assignment, weights=self.fine_freqs, minlength=n_cg)
            / counts
        )
        if not np.allclose(self.f_rep, want, rtol=0.0, atol=1e-18):
            raise ValueError("f_rep is not the arithmetic mean of its Fourier bins")


# ---------------------------------------------------------------------------
# The chunk's own Fourier grid
# ---------------------------------------------------------------------------

def chunk_fourier_grid(
    f_min: float,
    f_max: float,
    t_chunk_seconds: float,
) -> Tuple[np.ndarray, int, int, float]:
    """Return ``(freqs, k_min, k_max, df)`` for one chunk's Fourier grid.

    ``df = 1/T_chunk``; ``k_min = round(f_min·T_chunk)`` (so a band edge quoted
    as ``2/T_chunk`` lands exactly on ``k = 2``) and ``k_max = floor(f_max·T_chunk)``
    (never above the requested ``f_max``). The returned grid is
    ``arange(k_min, k_max + 1) · df``, LINEAR by construction.

    Raises when ``k_min < 1`` (DC is not a usable bin) or ``k_max < k_min``.
    """
    t_chunk = float(t_chunk_seconds)
    if t_chunk <= 0.0:
        raise ValueError(f"t_chunk_seconds must be > 0; got {t_chunk}")
    df = 1.0 / t_chunk
    k_min = int(round(float(f_min) * t_chunk))
    k_max = int(np.floor(float(f_max) * t_chunk))
    if k_min < 1:
        raise ValueError(
            f"f_min={f_min:g} Hz is below the first non-DC Fourier bin "
            f"{df:g} Hz of a T_chunk={t_chunk:g} s chunk."
        )
    if k_max < k_min:
        raise ValueError(
            f"empty band: f_min={f_min:g} -> k_min={k_min}, f_max={f_max:g} -> "
            f"k_max={k_max} at T_chunk={t_chunk:g} s."
        )
    freqs = np.arange(k_min, k_max + 1, dtype=np.int64) * df
    return freqs.astype(np.float64), k_min, k_max, df


# ---------------------------------------------------------------------------
# The hybrid coarse grid
# ---------------------------------------------------------------------------

def build_hybrid_fourier_partition(
    f_min: float,
    f_max: float,
    t_chunk_seconds: float,
    n_cg: int,
) -> SegmentedFreqPartition:
    """Build the hybrid (1-per-Fourier-bin below f_trans, log above) partition.

    For a candidate head length ``m`` the first ``m`` coarse bins are single
    Fourier bins (edges at ``f_k ± df/2``) and the remaining ``n_cg - m`` are
    geomspace between ``f_m - df/2`` and ``f_last + df/2``. The smallest ``m``
    whose partition leaves no empty bin wins; the search only considers
    ``m >= 2 n_cg - n_fine`` (at least two Fourier bins per log bin on
    average). ``n_cg == n_fine`` returns the degenerate grid of one coarse bin
    per Fourier bin.

    At ``T_chunk = 28800 s``, band ``[2/T_chunk, 2.9e-2] Hz``, ``n_cg = 128``
    this gives 834 Fourier bins, head length 24, 41 bins at ``N_j = 1``, 14 at
    ``N_j = 2``, 55 at ``N_j < 3``, mean 6.5 DOF/bin
    (`tests/test_segment_grid.py::TestLockedConfiguration`).

    Raises `RuntimeError` when no head length yields a valid partition,
    deliberately, so a bad ``n_cg`` fails loudly instead of producing empty or
    duplicated bins.
    """
    n_cg = int(n_cg)
    if n_cg < 2:
        raise ValueError(f"n_cg must be >= 2; got {n_cg}")
    fine, k_min, k_max, df = chunk_fourier_grid(f_min, f_max, t_chunk_seconds)
    n_fine = int(fine.shape[0])
    if n_cg > n_fine:
        raise ValueError(
            f"n_cg={n_cg} exceeds the chunk's Fourier bin count n_fine={n_fine} "
            f"(T_chunk={float(t_chunk_seconds):g} s, band "
            f"[{fine[0]:.6g}, {fine[-1]:.6g}] Hz). A partition cannot exist."
        )

    if n_cg == n_fine:
        # The DEGENERATE grid: one coarse bin per Fourier bin, every `N_j = 1`.
        # The search below cannot reach it (it requires >= 2 Fourier bins per log
        # bin on average), but it is a legitimate and useful configuration: it is
        # the grid on which the pooled Wishart and the full-grid Whittle reference
        # coincide EXACTLY, which `tests/test_whittle_segmented.py`
        # (`TestG13WhittleEqualsWishart`) uses to cross-check the two
        # implementations against each other.
        edges = np.concatenate([fine - 0.5 * df, [fine[-1] + 0.5 * df]])
        part = SegmentedFreqPartition(
            fine_freqs=fine,
            edges=edges.astype(np.float64),
            assignment=np.arange(n_fine, dtype=np.int64),
            n_per_bin=np.ones(n_fine, dtype=np.int64),
            f_rep=fine.copy(),
            k_min=int(k_min),
            k_max=int(k_max),
            df=float(df),
            n_linear_head=int(n_fine),
        )
        part.check()
        return part

    for m in range(1, n_cg):
        n_log = n_cg - m
        # Pruning rule (not a necessary condition): require >= 2 Fourier bins per
        # log bin on average, since the geomspace bins are narrowest at the bottom
        # of the log part and a thinner log part starves its first bins.
        if n_fine - m < 2 * n_log:
            continue
        f_trans = fine[m] - 0.5 * df
        edges = np.concatenate(
            [
                fine[:m] - 0.5 * df,
                np.geomspace(f_trans, fine[-1] + 0.5 * df, n_log + 1),
            ]
        )
        if not np.all(np.diff(edges) > 0.0):
            continue
        raw = np.searchsorted(edges, fine, side="right") - 1
        if int(raw.min()) < 0 or int(raw.max()) >= n_cg:
            # Would need a clamp -> not a partition. Never repair; try the
            # next head length.
            continue
        assignment = raw.astype(np.int64)
        counts = np.bincount(assignment, minlength=n_cg).astype(np.int64)
        if int(counts.min()) < 1:
            continue

        f_rep = (
            np.bincount(assignment, weights=fine, minlength=n_cg) / counts
        ).astype(np.float64)
        part = SegmentedFreqPartition(
            fine_freqs=fine,
            edges=edges.astype(np.float64),
            assignment=assignment,
            n_per_bin=counts,
            f_rep=f_rep,
            k_min=int(k_min),
            k_max=int(k_max),
            df=float(df),
            n_linear_head=int(m),
        )
        part.check()
        return part

    raise RuntimeError(
        f"No valid hybrid partition of the {n_fine}-bin Fourier grid into "
        f"n_cg={n_cg} coarse bins (band [{fine[0]:.6g}, {fine[-1]:.6g}] Hz, "
        f"T_chunk={float(t_chunk_seconds):g} s). Every head length leaves at "
        "least one empty coarse bin. Lower n_cg, widen the band, or lengthen "
        "the chunk."
    )


# Cold-path builds are hit repeatedly (metadata accessors, checks, the
# reference likelihood), and the search plus geomspace is milliseconds; cache
# on the identifying scalars so `FreqGrid.coarse_freqs()` stays cheap to call.
@lru_cache(maxsize=32)
def _cached_hybrid_partition(
    f_min: float, f_max: float, t_chunk_seconds: float, n_cg: int
) -> SegmentedFreqPartition:
    return build_hybrid_fourier_partition(f_min, f_max, t_chunk_seconds, n_cg)
