"""Coarse-graining: fine-grid periodogram → coarse-grid Welch-like average.

Utilities:

- `coarse_grain_linear(fine_x, vals_fine, cg_x)`: mean of a 1D (or
  (..., n_fine)) array over the fine bins inside each coarse bin. Edges are
  the geometric midpoints between coarse centres; each coarse bin is the
  half-open interval [lo, hi) on the fine grid, the last one closed.

- `fine_bins_per_coarse_bin(fine_x, cg_x)`: integer COUNT of our
  simulator's fine bins per coarse bin. This is an implementation detail
  of the simulator's Gaussian draw, NOT the physical DOF.

- `physical_fine_bins_per_coarse_bin(cg_x, t_obs)`: **physical** N_j per
  coarse bin, the Gamma/Wishart DOF:
      N_j = max(1, round(Δf_cg,j / Δf_obs))
  where Δf_obs = 1/T_obs (the convention backgrounds' `TDICovarianceLikelihood`
  expects as `k_seg` when the simulator uses a boxcar averaging kernel,
  NENBW=1).

- `derive_n_fine(cg_freqs, t_obs)`: the full physical Fourier bin count
  `(f_max - f_min) · T_obs`, the simulator's fine-grid size when
  `FreqGrid.n_fine` is unset.
"""

from __future__ import annotations

import numpy as np


def _cg_edges(cg_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Geometric-midpoint lower/upper edges for each coarse bin."""
    cg_x = np.asarray(cg_x, dtype=np.float64)
    lo = np.concatenate([[cg_x[0]], np.sqrt(cg_x[:-1] * cg_x[1:])])
    hi = np.concatenate([np.sqrt(cg_x[:-1] * cg_x[1:]), [cg_x[-1]]])
    return lo, hi


def physical_fine_bins_per_coarse_bin(
    cg_x: np.ndarray,
    t_obs_seconds: float,
) -> np.ndarray:
    """Physical Gamma / Wishart DOF per coarse bin.

    N_j = max(1, round(Δf_cg,j / Δf_obs)) with Δf_obs = 1/T_obs and
    geometric-midpoint coarse-bin edges. This is the DOF that
    `backgrounds.analysis.wishart_loglikelihood` (`dof`) and
    `TDICovarianceLikelihood` (`k_seg`) expect when the averaging window is a
    boxcar (NENBW = 1). The simulator's coarse statistics use the fine-bin
    count instead (see `derive_n_fine`).
    """
    cg_x = np.asarray(cg_x, dtype=np.float64)
    delta_f_obs = 1.0 / float(t_obs_seconds)
    lo, hi = _cg_edges(cg_x)
    cg_widths = hi - lo
    return np.maximum(1, np.round(cg_widths / delta_f_obs)).astype(np.int64)


def derive_n_fine(
    cg_freqs: np.ndarray,
    t_obs_seconds: float,
) -> int:
    """Full physical Fourier bin count for the simulator's fine grid.

    For a time series of duration T_obs analysed on `[f_min, f_max]`, the
    physical Fourier grid has spacing `Δf_obs = 1/T_obs` → total bins
    `(f_max - f_min) · T_obs`. That is the count this helper returns.

    Layout follows `cg_scheme` (`FreqGrid.fine_freqs()`): geomspace for the
    default "log", matching the stochastic simulator's convention. With
    geomspace the per-fine-bin Δf is not constant, so the coarse-grain sample
    covariance's effective DOF is the **count** of fine bins per coarse bin
    (`ctx.n_fine_per_cg`), NOT the Welch-theoretic physical DOF
    `round(Δf_cg / Δf_obs)` (`ctx.n_fine_per_cg_physical`). The two agree
    only when the fine grid is linear at Δf_obs.

    Downstream likelihoods / SNR / whitening tests must use
    `ctx.n_fine_per_cg` as the DOF (e.g. `reference/wishart.py`,
    `simulator/snr.py`).

    No floor / oversampling multiplier. If the caller needs to reduce
    this for a CPU smoke test they set `FreqGrid.n_fine` explicitly; a
    loud warning fires at context-build time.
    """
    cg_freqs = np.asarray(cg_freqs, dtype=np.float64)
    f_min = float(cg_freqs.min())
    f_max = float(cg_freqs.max())
    return int(round((f_max - f_min) * float(t_obs_seconds)))


def fine_bins_per_coarse_bin(fine_x: np.ndarray, cg_x: np.ndarray) -> np.ndarray:
    """How many fine bins fall into each coarse bin. Returns (n_cg,) int64, >=1.

    This is an IMPLEMENTATION count (how many of the simulator's internal
    fine bins fall into each coarse bin), NOT the physical Gamma / Wishart
    DOF. For the latter, use `physical_fine_bins_per_coarse_bin(cg_x, T_obs)`.
    """
    fine_x = np.asarray(fine_x, dtype=np.float64)
    lo, hi = _cg_edges(cg_x)
    counts = np.empty(cg_x.shape[0], dtype=np.int64)
    for j in range(cg_x.shape[0]):
        mask = (fine_x >= lo[j]) & (fine_x < hi[j])
        counts[j] = int(max(1, mask.sum()))
    # make last bin inclusive of its upper edge
    tail_mask = (fine_x >= lo[-1]) & (fine_x <= hi[-1])
    counts[-1] = int(max(1, tail_mask.sum()))
    return counts


def coarse_grain_linear(
    fine_x: np.ndarray,
    vals_fine: np.ndarray,
    cg_x: np.ndarray,
) -> np.ndarray:
    """Mean of vals_fine over the fine bins inside each coarse bin.

    Unweighted, with the edges of `_cg_edges` (half-open bins, the last one
    closed). A coarse bin with no fine bin falls back to linear interpolation
    at its centre (of the axis-0 mean, for N-D input).

    vals_fine: (..., n_fine). Returns (..., n_cg).
    """
    fine_x = np.asarray(fine_x, dtype=np.float64)
    vals_fine = np.asarray(vals_fine)
    lo, hi = _cg_edges(cg_x)
    # Preserve the input dtype so complex inputs (e.g. off-diagonal entries
    # of an XYZ covariance matrix) round-trip without silently dropping
    # their imaginary parts. Real float64 inputs land here unchanged.
    out = np.zeros(
        vals_fine.shape[:-1] + (cg_x.shape[0],), dtype=vals_fine.dtype,
    )
    for j in range(cg_x.shape[0]):
        if j == cg_x.shape[0] - 1:
            mask = (fine_x >= lo[j]) & (fine_x <= hi[j])
        else:
            mask = (fine_x >= lo[j]) & (fine_x < hi[j])
        if not mask.any():
            # Fallback (empty coarse bin): linear interpolation at the centre.
            out[..., j] = np.interp(cg_x[j], fine_x, vals_fine if vals_fine.ndim == 1 else vals_fine.mean(axis=0))
            continue
        out[..., j] = vals_fine[..., mask].mean(axis=-1)
    return out
