"""TDI-physics-aware band helpers: null frequencies + default band starts.

(n_cg, f_min, f_max, L_arm, c_light) are explicit arguments, so the helpers hold
for any frequency grid.

- `compute_tdi_null_bins(n_cg, f_min, f_max, L_arm, c_light)`: locates
  Michelson TDI transfer-function nulls at f_n = n·c/(2L), n ≥ 1, and
  returns their nearest coarse-bin indices within [1, n_cg-1].

- `default_band_bin_starts(n_cg, f_min, f_max)`: up to five physics-aligned
  band starts (TM-dominated / transition / galactic-peak / galactic-tail /
  OMS-dominated). The default split frequencies are 0.4, 2, 5 and 20 mHz
  (`split_freqs_hz` overrides them); bin indices are computed from the
  log-spaced coarse grid so the starts map correctly for any
  (n_cg, f_min, f_max) combination.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


C_LIGHT_DEFAULT: float = 299_792_458.0  # [m/s]
L_ARM_DEFAULT: float = 2.5e9            # [m], LISA arm length


def compute_tdi_null_bins(
    n_cg: int,
    f_min: float,
    f_max: float,
    L_arm: float = L_ARM_DEFAULT,
    c_light: float = C_LIGHT_DEFAULT,
) -> np.ndarray:
    """Return coarse-bin indices nearest to the TDI Michelson null frequencies.

    TDI nulls: f_n = n · c / (2L) for integer n ≥ 1. Fundamental at ~60 mHz
    for LISA's 2.5 Gm arm. Only nulls within the (f_min, f_max) band are
    reported. Bin index is computed from the **log-spaced** coarse grid:

        i = round( (n_cg - 1) · log(f / f_min) / log(f_max / f_min) )

    Returns a sorted int array of indices in [1, n_cg-1]; empty if no nulls
    fall in range (none fall in [1e-4, 5e-2] Hz).
    """
    f_null_fund = c_light / (2.0 * L_arm)
    max_n = int(f_max / f_null_fund)
    null_freqs = np.array(
        [n * f_null_fund for n in range(1, max_n + 1) if f_min < n * f_null_fund < f_max],
        dtype=np.float64,
    )
    if len(null_freqs) == 0:
        return np.array([], dtype=int)
    idx = np.round(
        (n_cg - 1) * np.log(null_freqs / f_min) / np.log(f_max / f_min)
    ).astype(int)
    return idx[(idx > 0) & (idx < n_cg)]


# Physics-aligned split frequencies (Hz) used by `default_band_bin_starts`.
# Rationale:
#   Band 0 (0   → 0.4 mHz): TM acceleration noise dominated.
#   Band 1 (0.4 → 2 mHz):   acc→OMS transition + galactic onset.
#   Band 2 (2   → 5 mHz):   galactic foreground peak (most information).
#   Band 3 (5   → 20 mHz):  galactic tail + OMS becoming dominant.
#   Band 4 (20  → f_max):   OMS-noise-dominated tail.
_BAND_SPLIT_HZ: tuple[float, ...] = (4e-4, 2e-3, 5e-3, 2e-2)


def default_band_bin_starts(
    n_cg: int,
    f_min: float,
    f_max: float,
    split_freqs_hz: Sequence[float] | None = None,
) -> tuple[int, ...]:
    """Up to five physics-aligned band starts for the current coarse grid.

    Indices are computed relative to a **log-spaced** coarse grid spanning
    [f_min, f_max], the same layout as `FreqGrid.coarse_freqs()` with
    `cg_scheme="log"`. Returns a strictly-increasing int tuple starting at 0;
    drops any split that falls outside the grid.
    """
    split_freqs = tuple(split_freqs_hz) if split_freqs_hz is not None else _BAND_SPLIT_HZ
    starts: list[int] = [0]
    for f in split_freqs:
        if f <= f_min or f >= f_max:
            continue
        i = int(round((n_cg - 1) * np.log(f / f_min) / np.log(f_max / f_min)))
        if 0 < i < n_cg and (not starts or i > starts[-1]):
            starts.append(i)
    return tuple(starts)
