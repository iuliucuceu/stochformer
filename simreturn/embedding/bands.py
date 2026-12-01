"""Coarse-bin band boundaries: equal-width bands or explicit band starts.

Used by `MultiBandCNNEmbedder` (its constructor and `get_band_ranges`); the
other embedders declare their own `get_band_ranges`.

Rule: equal-width bands if `band_bin_starts` is None, else physics-aligned
via the explicit start indices. Bands always cover [0, n_cg) with no gaps.
"""

from __future__ import annotations


def compute_band_ranges(
    n_cg: int,
    n_bands: int = 1,
    band_bin_starts: tuple[int, ...] | None = None,
) -> list[tuple[int, int]]:
    """Return list of (start, end) pairs.

    band_bin_starts takes priority over n_bands. n_bands <= 1 → single legacy
    band `(0, n_cg)`.
    """
    if band_bin_starts is not None:
        starts = sorted(int(s) for s in band_bin_starts)
        if starts[0] != 0:
            starts = [0, *starts]
    elif n_bands <= 1:
        return [(0, n_cg)]
    else:
        bpb = n_cg // n_bands
        starts = [b * bpb for b in range(n_bands)]
    return [
        (starts[b], starts[b + 1] if b + 1 < len(starts) else n_cg)
        for b in range(len(starts))
    ]
