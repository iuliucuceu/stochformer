"""Multi-channel TDI plotting helpers (XYZ).

Three top-level helpers:

- `plot_xyz_periodogram_panel(S_cg, freqs, ...)`: 3x3 grid of the raw
  coarse sample covariance: 3 real diagonals, 3 real off-diagonals, 3
  imaginary off-diagonals. Logarithmic x-axis (frequency), per-cell
  scaling.

- `plot_whitened_9channel(u_banded, freqs, ...)`: 9-panel grid of the
  band-aligned 9-channel preprocessing output: top row 3 log10 auto
  channels, middle row 3 real cross channels (XY/XZ/YZ), bottom row 3
  imag cross channels. Useful for visualising shard content directly (a
  train shard stores it z-scored).

- `plot_C_noise_ref_diagonal(C_noise_ref, freqs, ...)`: the matrix
  prewhitener's reference covariance, its diagonals and off-diagonal
  magnitudes.

Env-neutral: matplotlib + numpy only.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


_AUTO_LABELS: tuple[str, ...] = ("XX", "YY", "ZZ")
_CROSS_LABELS: tuple[str, ...] = ("XY", "XZ", "YZ")


def plot_xyz_periodogram_panel(
    S_cg: np.ndarray,
    freqs: np.ndarray,
    *,
    expected: np.ndarray | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (12.0, 9.0),
):
    """Plot the raw 3x3 coarse sample covariance as a 3-row × 3-column grid.

    Layout:
        row 0 (XX, YY, ZZ): real diagonals (positive; log10-axis on y)
        row 1 (XY, XZ, YZ): real off-diagonals (linear y; signed)
        row 2 (XY, XZ, YZ): imag off-diagonals (linear y; signed)

    `S_cg` may be `(n_cg, 3, 3)` (single sample) or `(N, n_cg, 3, 3)`
    (multiple realisations, each plotted as a thin line, with the mean
    overlaid heavy).

    `expected` (optional) is the model covariance `C_total(theta)` to
    overlay as a red dashed reference (same shape as one realisation).

    Returns the matplotlib `Figure`.
    """
    import matplotlib.pyplot as plt

    S = np.asarray(S_cg)
    if S.ndim == 3:
        S = S[None, :, :, :]                  # → (1, n_cg, 3, 3)
    if S.ndim != 4 or S.shape[-2:] != (3, 3):
        raise ValueError(f"S_cg must be (n_cg, 3, 3) or (N, n_cg, 3, 3); got {S.shape}")
    N, n_cg, _, _ = S.shape
    f = np.asarray(freqs)
    if f.shape[0] != n_cg:
        raise ValueError(f"freqs length {f.shape[0]} != n_cg {n_cg}")

    fig, axes = plt.subplots(3, 3, figsize=figsize, sharex=True)

    diag_color = (0.10, 0.30, 0.80)
    off_color = (0.10, 0.50, 0.10)
    imag_color = (0.65, 0.20, 0.65)

    # Row 0: log10 Re S_ii
    for k, lab in enumerate(_AUTO_LABELS):
        ax = axes[0, k]
        diag = np.real(S[:, :, k, k])
        floor = 1e-100
        for r in diag:
            ax.plot(f, np.log10(np.maximum(r, floor)), color=diag_color, alpha=0.15)
        ax.plot(f, np.log10(np.maximum(diag.mean(0), floor)),
                color=diag_color, lw=2.0, label="mean")
        if expected is not None:
            ax.plot(f, np.log10(np.maximum(np.real(expected[:, k, k]), floor)),
                    "r--", lw=1.3, label="model")
            ax.legend(loc="best", fontsize=8)
        ax.set_xscale("log")
        ax.set_title(f"log10 Re S[{lab},{lab}]")

    # Row 1: Re S_ij (i<j)
    pairs = ((0, 1), (0, 2), (1, 2))
    for k, ((i, j), lab) in enumerate(zip(pairs, _CROSS_LABELS)):
        ax = axes[1, k]
        re_off = np.real(S[:, :, i, j])
        for r in re_off:
            ax.plot(f, r, color=off_color, alpha=0.15)
        ax.plot(f, re_off.mean(0), color=off_color, lw=2.0, label="mean")
        if expected is not None:
            ax.plot(f, np.real(expected[:, i, j]), "r--", lw=1.3, label="model")
            ax.legend(loc="best", fontsize=8)
        ax.set_xscale("log")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_title(f"Re S[{lab}]")

    # Row 2: Im S_ij (i<j)
    for k, ((i, j), lab) in enumerate(zip(pairs, _CROSS_LABELS)):
        ax = axes[2, k]
        im_off = np.imag(S[:, :, i, j])
        for r in im_off:
            ax.plot(f, r, color=imag_color, alpha=0.15)
        ax.plot(f, im_off.mean(0), color=imag_color, lw=2.0, label="mean")
        if expected is not None:
            ax.plot(f, np.imag(expected[:, i, j]), "r--", lw=1.3, label="model")
            ax.legend(loc="best", fontsize=8)
        ax.set_xscale("log")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_title(f"Im S[{lab}]")
        ax.set_xlabel("f [Hz]")

    if title is not None:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_whitened_9channel(
    u_banded: np.ndarray,
    freqs: np.ndarray,
    *,
    title: str | None = None,
    figsize: tuple[float, float] = (12.0, 9.0),
):
    """Plot the 9-channel band-aligned preprocessing output.

    `u_banded` is `MatrixWhitening.to_9channel` + `to_band_order` output, or a
    TEST shard's `x` (a train shard's `x` is z-scored per band node, so its
    panels read in z units, not in the titles' units). The titles assume the
    linear layout; under the coherence layout (`to_scale_free_9channel`) rows
    1-2 are Re / Im of the coherence `g_ij`, not of `S`. Shape:
        - `(9, n_cg)` (single sample), or
        - `(N, 9, n_cg)` (batch of N realisations).

    Channel order (from `simreturn.data.whitening.BAND_PERMUTATION`):
        0: log10 Re S_XX     1: log10 Re S_YY     2: log10 Re S_ZZ
        3: Re S_XY            4: Im S_XY           5: Re S_XZ
        6: Im S_XZ            7: Re S_YZ           8: Im S_YZ

    Layout: 3 rows × 3 cols, mirroring `plot_xyz_periodogram_panel` so a
    side-by-side comparison is visually consistent.
    """
    import matplotlib.pyplot as plt

    u = np.asarray(u_banded)
    if u.ndim == 2:
        u = u[None, :, :]
    if u.ndim != 3 or u.shape[-2] != 9:
        raise ValueError(f"u_banded must be (9, n_cg) or (N, 9, n_cg); got {u.shape}")
    f = np.asarray(freqs)
    if f.shape[0] != u.shape[-1]:
        raise ValueError(f"freqs length {f.shape[0]} != n_cg {u.shape[-1]}")

    # Map (row, col) → banded channel index. Row 0: log auto. Row 1: Re cross.
    # Row 2: Im cross. Within each cross row, the BAND_PERMUTATION puts re/im
    # adjacent so the indices are non-contiguous in u_banded.
    panel_index = (
        (0, 1, 2),    # row 0: log10 auto XX, YY, ZZ
        (3, 5, 7),    # row 1: Re cross XY, XZ, YZ
        (4, 6, 8),    # row 2: Im cross XY, XZ, YZ
    )
    panel_titles = (
        ("log10 Re S[XX]", "log10 Re S[YY]", "log10 Re S[ZZ]"),
        ("Re S[XY]", "Re S[XZ]", "Re S[YZ]"),
        ("Im S[XY]", "Im S[XZ]", "Im S[YZ]"),
    )
    panel_color = ((0.10, 0.30, 0.80), (0.10, 0.50, 0.10), (0.65, 0.20, 0.65))

    fig, axes = plt.subplots(3, 3, figsize=figsize, sharex=True)
    for r in range(3):
        for c in range(3):
            ax = axes[r, c]
            ch = panel_index[r][c]
            data = u[:, ch, :]                           # (N, n_cg)
            for trace in data:
                ax.plot(f, trace, color=panel_color[r], alpha=0.15)
            ax.plot(f, data.mean(0), color=panel_color[r], lw=2.0)
            ax.set_xscale("log")
            ax.set_title(panel_titles[r][c])
            if r > 0:
                ax.axhline(0, color="0.5", lw=0.6)
            if r == 2:
                ax.set_xlabel("f [Hz]")

    if title is not None:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_C_noise_ref_diagonal(
    C_noise_ref: np.ndarray,
    freqs: np.ndarray,
    *,
    title: str | None = None,
    figsize: tuple[float, float] = (10.0, 5.0),
):
    """Quick 1-panel visualisation of the matrix-prewhitener fiducial.

    Plots the 3 real diagonals of `C_noise_ref` (the auto noise PSDs of X,
    Y, Z at θ_noise = 0) and an inset of the off-diagonal magnitudes. Useful
    as a sanity check before the user runs the full direct-Wishart sim.
    """
    import matplotlib.pyplot as plt

    C = np.asarray(C_noise_ref)
    if C.ndim != 3 or C.shape[1:] != (3, 3):
        raise ValueError(f"C_noise_ref must be (n_cg, 3, 3); got {C.shape}")
    f = np.asarray(freqs)

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    for k, lab in enumerate(_AUTO_LABELS):
        ax.plot(f, np.real(C[:, k, k]), label=f"Re C[{lab},{lab}]")
    pairs = ((0, 1), (0, 2), (1, 2))
    for (i, j), lab in zip(pairs, _CROSS_LABELS):
        ax.plot(f, np.abs(C[:, i, j]), "--", label=f"|C[{lab}]|", lw=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("f [Hz]")
    ax.set_ylabel("PSD-equivalent (m²/Hz at TDI level)")
    ax.set_title(title or "Matrix-prewhitener reference: C_noise(θ_noise=0) on coarse grid")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    return fig
