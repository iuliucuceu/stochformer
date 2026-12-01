"""Simulator-side view of the segmented frequency grid.

The partition maths is env-neutral and lives in `simreturn.core.segment_grid`
(`simreturn.core` must import in the simformer env, which has no `backgrounds`,
and importing `simreturn.simulator` pulls `backgrounds` in via `templates.py`).
This module re-exports it and adds four helpers: `partition_from_metadata`,
`coarse_grain_exact_jax`, and the two summaries `segment_checks` quotes
(`information_budget_bins`, `dof_profile_table`). The hot path's exact bin mean
is `simulate_segmented.coarse_grain_C_jax`.

The important difference from `simulate._coarse_grain_segment_jax`: that helper
divides by `maximum(count, 1)`, which silently turns an empty coarse bin into a
zero row and lies about the DOF. Here the partition is validated to have no
empty bin at build time, so `coarse_grain_exact_jax` divides by the true count
and there is no rescue to hide a broken grid.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.metadata import SimulationMetadata
from ..core.segment_grid import (  # noqa: F401  (re-export)
    SegmentedFreqPartition,
    build_hybrid_fourier_partition,
    chunk_fourier_grid,
)


__all__ = [
    "SegmentedFreqPartition",
    "build_hybrid_fourier_partition",
    "chunk_fourier_grid",
    "partition_from_metadata",
    "coarse_grain_exact_jax",
    "information_budget_bins",
]


def partition_from_metadata(metadata: SimulationMetadata) -> SegmentedFreqPartition:
    """The `SegmentedFreqPartition` implied by a run's `FreqGrid`.

    Raises unless `metadata.freq.cg_scheme == "hybrid_fourier"`.
    """
    return metadata.freq.hybrid_partition()


def coarse_grain_exact_jax(S_fine: Any, partition: SegmentedFreqPartition) -> Any:
    """Average `S_fine (n_fine, 3, 3)` into `(n_cg, 3, 3)` on an exact partition.

    `segment_sum` over `partition.assignment`, divided by the TRUE per-bin
    count. No `maximum(count, 1)` guard: an empty bin is impossible here by
    construction (`SegmentedFreqPartition.check`), and the guard would hide a
    broken grid as a zero row.
    """
    import jax
    import jax.numpy as jnp

    n_cg = partition.n_cg
    counts = jnp.asarray(partition.n_per_bin, dtype=S_fine.real.dtype)
    S_sum = jax.ops.segment_sum(
        S_fine, jnp.asarray(partition.assignment), num_segments=n_cg
    )
    return S_sum / counts[:, None, None]


def information_budget_bins(
    partition: SegmentedFreqPartition, n_seg: int
) -> tuple[float, float]:
    """`(n_seg · sum_j N_j, (f_max - f_min) · T_total)`: the fine bins of all
    chunks together against the full record's Fourier bins in the band, so
    nothing is lost to the segmentation.

    The two agree to within `n_seg` bins: `sum_j N_j` counts Fourier *points*
    while `(f_max - f_min)·T_total` counts *intervals*, so each chunk
    contributes a one-bin fencepost. Returned rather than asserted so both the
    cold-path check (`segment_checks`) and
    `tests/test_segment_grid.py::TestInformationBudget` can quote the numbers.
    """
    fine = partition.fine_freqs
    t_total = float(n_seg) / partition.df
    got = float(n_seg) * float(partition.n_per_bin.sum())
    want = float(fine[-1] - fine[0]) * t_total
    return got, want


def dof_profile_table(partition: SegmentedFreqPartition) -> dict[str, Any]:
    """Small JSON-able summary of the DOF profile (for `checks/segment_checks.json`)."""
    n = partition.n_per_bin
    return {
        "n_cg": partition.n_cg,
        "n_fine": partition.n_fine,
        "k_min": partition.k_min,
        "k_max": partition.k_max,
        "df_hz": partition.df,
        "n_linear_head": partition.n_linear_head,
        "N_j_min": int(n.min()),
        "N_j_median": float(np.median(n)),
        "N_j_max": int(n.max()),
        "N_j_mean": float(n.mean()),
        "n_bins_Nj_eq_1": int((n == 1).sum()),
        "n_bins_Nj_lt_3": int((n < 3).sum()),
        "n_bins_empty": int((n == 0).sum()),
        "f_rep_first_hz": float(partition.f_rep[0]),
        "f_rep_last_hz": float(partition.f_rep[-1]),
    }
