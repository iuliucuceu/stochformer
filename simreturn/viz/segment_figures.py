"""Cold-path figures for the segmented pipeline, and the numbers behind them.

Seven figures:

```
fig01_dof_vs_f.png          N_j vs f, the physical DOF profile
fig02_mosaic_raw.png        23 panels, (n_seg x n_cg), one prior draw
fig02b_mosaic_resid.png     the same, minus the per-block MODEL mean
fig03_envelope.png          22 panels, p1 / p50 / p99 over the prior
fig03b_blockladder.png      per-block empirical level vs injected d_b
fig04_whitening_audit.png   reg floor, null eigenvalue, condition number, M_kk
fig05_glitch_overlay.png    clean vs glitched, per channel
```

**`fig02b`, the block-stripe residual mosaic, is the one that earns its place.**
Because the whitener is a FIXED fiducial, `E[log-diagonal]` in chunk `c` is
constant within a noise block. So the residual image is structureless noise if
and only if the pipeline is right, and every wiring bug has its own visual
signature:

```
correct               -> white noise, no horizontal structure
block<->chunk map bug -> stripe boundaries in the wrong places
reused RNG key        -> identical rows
theta-to-model bug    -> coherent gradient across segments
segment mis-ordering  -> stripes present but permuted
```

Those are precisely the failures that a marginal statistical check would need
thousands of samples to detect, and that a RAW mosaic would not show at all.

**But a picture cannot gate a run**, so `mosaic_residual_statistics` turns each
signature into a number a caller can record (nothing in the pipeline calls this
module; `tests/test_segment_figures.py` does):

* `max_row_correlation` (and its Fisher-z form): a reused RNG key makes two
  chunk rows identical, so their correlation goes to 1 while independent draws
  sit near zero.
* `segment_mean_excess`: the general stripe detector. A wrong block map, a
  mis-ordering and a single wrong block all leave per-segment means that are
  not consistent with noise.
* `between_block_F`: a block/chunk map bug or a mis-ordering leaves residual
  power at the stripe boundaries; the between-block over within-block variance
  ratio, over the TRUE blocks, detects that the residual still carries block
  structure.
* `segment_trend_r2`: a theta-to-model bug leaves a coherent ramp across the
  segment index, which a linear fit picks up.

The residual subtracts the per-block MODEL mean (from `C_bar`), not the
empirical one. Subtracting the empirical mean would hide exactly the
theta-to-model bug the figure exists to catch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


# 22 stored channels + the presence mask = 23 mosaic panels.
_N_PANELS: int = 23

# Alert thresholds for `mosaic_residual_statistics`, set from the null
# distribution on correct realisations at the production shape (n_seg = 35,
# n_cg = 162) with a margin over its maximum, and checked against injected
# wiring bugs (`TestThresholdsAgainstTheMeasuredNull` in
# `tests/test_segment_figures.py`). `between_block_F` is the most sensitive of
# the four: it is the only one that separates a small single-block level error
# from the null. And a reused RNG key is invisible to all three variance
# statistics and shows up ONLY in the row correlation, which is exactly why
# that statistic is here.
MOSAIC_ALERT_THRESHOLDS: dict[str, float] = {
    "max_row_correlation_z": 8.0,
    "segment_mean_excess": 3.0,
    "between_block_F": 5.0,
    "segment_trend_r2": 0.50,
}


def mosaic_alerts(stats: dict[str, float]) -> list[str]:
    """Names of the statistics that exceed `MOSAIC_ALERT_THRESHOLDS`."""
    return [
        k for k, lim in MOSAIC_ALERT_THRESHOLDS.items()
        if k in stats and float(stats[k]) > lim
    ]


def _lazy_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# ---------------------------------------------------------------------------
# the numbers
# ---------------------------------------------------------------------------

def block_model_mean(x: np.ndarray, block_of_segment: np.ndarray) -> np.ndarray:
    """`(n_seg, n_ch, n_cg)` -> the per-BLOCK mean, broadcast back to `n_seg`.

    Used as the reference surface for `fig02` when no model mean is supplied.
    Prefer the model `C_bar`-derived mean where it is available: this empirical
    version cannot reveal a theta-to-model bug, because it is computed FROM the
    possibly-wrong data.
    """
    x = np.asarray(x)
    b = np.asarray(block_of_segment)
    out = np.empty_like(x)
    for blk in np.unique(b):
        sel = b == blk
        out[sel] = x[sel].mean(axis=0, keepdims=True)
    return out


def mosaic_residual_statistics(
    resid: np.ndarray, block_of_segment: np.ndarray, channel: int = 0
) -> dict[str, float]:
    """Turn the block-stripe mosaic's visual signatures into numbers.

    `resid` is `(n_seg, n_ch, n_cg)`; `channel` selects the panel to score
    (channel 0, a log-diagonal, is the one the module docstring's argument is
    made for).
    """
    r = np.asarray(resid)[:, int(channel), :]                 # (n_seg, n_cg)
    n_seg, n_cg = r.shape
    b = np.asarray(block_of_segment)

    # 1. reused RNG key -> two rows identical.
    #
    # Reported BOTH raw and as a z-score, because the raw value is not
    # scale-free: the null distribution of a correlation between two length-n_cg
    # noise rows has sd ~ 1/sqrt(n_cg), so the max over n_seg(n_seg-1)/2 pairs
    # drifts with the grid size (0.5 at n_cg = 40, 0.26 at n_cg = 162).
    # A fixed raw threshold would therefore mean different things on different
    # grids. The Fisher-z version is comparable across grids and is the one to
    # gate on.
    rc = np.corrcoef(r)
    off = rc[~np.eye(n_seg, dtype=bool)]
    max_row_corr = float(np.nanmax(np.abs(off))) if off.size else 0.0
    clipped = min(max_row_corr, 1.0 - 1e-12)
    max_row_corr_z = float(
        np.arctanh(clipped) * np.sqrt(max(n_cg - 3, 1))
    )

    # 2a. ANY residual stripe structure -> excess variance of the per-segment
    # means. This is the GENERAL detector: a wrong block map, a segment
    # mis-ordering and a single wrong block all leave per-segment means that are
    # not consistent with noise, whether or not the leftover structure happens to
    # line up with the TRUE block boundaries. Expectation 1 under the null.
    seg_mean = r.mean(axis=1)
    within_var = float(r.var(axis=1, ddof=1).mean())
    seg_mean_excess = (
        float(seg_mean.var(ddof=1) / (within_var / n_cg)) if within_var > 0 else float("inf")
    )

    # 2b. residual power specifically at the TRUE block boundaries.
    grand = r.mean()
    between = 0.0
    within = 0.0
    for blk in np.unique(b):
        sel = b == blk
        m = r[sel].mean()
        between += sel.sum() * n_cg * (m - grand) ** 2
        within += float(((r[sel] - m) ** 2).sum())
    k = len(np.unique(b))
    f_stat = (
        float((between / max(k - 1, 1)) / (within / max(r.size - k, 1)))
        if within > 0 else float("inf")
    )

    # 3. theta-to-model bug -> coherent ramp across the segment index
    t = np.arange(n_seg, dtype=np.float64)
    t = (t - t.mean()) / max(t.std(), 1e-12)
    denom = float(((seg_mean - seg_mean.mean()) ** 2).sum())
    slope = float((t * (seg_mean - seg_mean.mean())).sum() / (t * t).sum())
    r2 = float((slope**2 * (t * t).sum()) / denom) if denom > 0 else 0.0

    return {
        "max_row_correlation": max_row_corr,
        "max_row_correlation_z": max_row_corr_z,
        "segment_mean_excess": seg_mean_excess,
        "between_block_F": f_stat,
        "segment_trend_r2": r2,
        "residual_mean": float(r.mean()),
        "residual_std": float(r.std()),
    }


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def fig01_dof_vs_f(partition, path: str | Path) -> Path:
    """`N_j` versus `f`.

    The segmented grid's DOF profile is PHYSICAL by construction, where a
    geomspace grid's assigned DOF is nearly flat across the band.
    """
    plt = _lazy_plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.step(partition.f_rep, partition.n_per_bin, where="mid", lw=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("f [Hz]")
    ax.set_ylabel(r"$N_j$  (Fourier bins per coarse bin)")
    ax.axhline(1, ls=":", c="k", lw=0.8)
    n1 = int((partition.n_per_bin == 1).sum())
    ax.set_title(
        f"physical DOF profile: {n1} singleton bins, "
        f"max {int(partition.n_per_bin.max())}, mean {partition.n_per_bin.mean():.2f}"
    )
    ax.grid(alpha=0.3)
    return _save(fig, path)


def fig02_mosaic(
    x: np.ndarray,
    path: str | Path,
    *,
    freqs: np.ndarray | None = None,
    presence: np.ndarray | None = None,
    title: str = "",
    symmetric: bool = False,
) -> Path:
    """One `(n_seg x n_cg)` panel per channel (plus `presence`) for ONE sample."""
    plt = _lazy_plt()
    x = np.asarray(x)
    n_seg, n_ch, n_cg = x.shape
    n_panels = n_ch + (1 if presence is not None else 0)
    ncols = 5
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 1.9 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for c in range(n_ch):
        ax = axes[c]
        img = x[:, c, :]
        if symmetric:
            v = float(np.nanpercentile(np.abs(img), 99)) or 1.0
            ax.imshow(img, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v,
                      interpolation="nearest")
        else:
            ax.imshow(img, aspect="auto", interpolation="nearest")
        ax.set_title(f"ch {c}", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    if presence is not None:
        ax = axes[n_ch]
        ax.imshow(np.asarray(presence)[:, None] * np.ones((1, n_cg)),
                  aspect="auto", cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title("presence", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[n_panels:]:
        ax.axis("off")
    fig.suptitle(title or "segment x frequency mosaic", fontsize=10)
    return _save(fig, path)


def fig02b_residual_mosaic(
    x: np.ndarray,
    model_mean: np.ndarray,
    path: str | Path,
    block_of_segment: np.ndarray,
    *,
    presence: np.ndarray | None = None,
) -> tuple[Path, dict[str, float]]:
    """The block-stripe RESIDUAL mosaic, plus its detection statistics.

    Returns `(path, stats)` so the numbers reach `checks/summary.json` and the
    figure is not the only record.
    """
    resid = np.asarray(x) - np.asarray(model_mean)
    stats = mosaic_residual_statistics(resid, block_of_segment)
    p = fig02_mosaic(
        resid, path, presence=presence, symmetric=True,
        title=(
            "residual vs the per-block MODEL mean — must be structureless. "
            f"max|row corr| {stats['max_row_correlation']:.3f}, "
            f"between-block F {stats['between_block_F']:.2f}, "
            f"segment trend r2 {stats['segment_trend_r2']:.3f}"
        ),
    )
    return p, stats


def fig03_envelope(
    x_many: np.ndarray, path: str | Path, freqs: np.ndarray | None = None
) -> Path:
    """p1 / p50 / p99 per channel over the prior, one panel per channel."""
    plt = _lazy_plt()
    x = np.asarray(x_many)
    x = x.reshape(-1, x.shape[-2], x.shape[-1])               # (N*, n_ch, n_cg)
    n_ch, n_cg = x.shape[1], x.shape[2]
    f = np.arange(n_cg) if freqs is None else np.asarray(freqs)
    ncols = 5
    nrows = int(np.ceil(n_ch / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 1.9 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for c in range(n_ch):
        ax = axes[c]
        lo, mid, hi = np.percentile(x[:, c, :], [1, 50, 99], axis=0)
        ax.fill_between(f, lo, hi, alpha=0.3, lw=0)
        ax.plot(f, mid, lw=1.0)
        if freqs is not None:
            ax.set_xscale("log")
        ax.set_title(f"ch {c}", fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes[n_ch:]:
        ax.axis("off")
    fig.suptitle("per-channel envelope over the prior (p1 / p50 / p99)", fontsize=10)
    return _save(fig, path)


def fig03b_block_ladder(
    empirical: np.ndarray, injected: np.ndarray, path: str | Path,
    *, component_labels: tuple[str, ...] = ("OMS", "TM"),
) -> Path:
    """Per-block empirical level against the injected `d_b`.

    `empirical` and `injected` are both `(n_component, n_block)`. The OMS
    ladder should sit tight on the diagonal and the TM one visibly looser: a
    block's TM level is far less constrained than its OMS level.
    """
    plt = _lazy_plt()
    emp = np.atleast_2d(np.asarray(empirical))
    inj = np.atleast_2d(np.asarray(injected))
    n_comp = emp.shape[0]
    fig, axes = plt.subplots(1, n_comp, figsize=(4.0 * n_comp, 3.4), squeeze=False)
    for k in range(n_comp):
        ax = axes[0, k]
        ax.plot(inj[k], emp[k], "o")
        lim = [min(inj[k].min(), emp[k].min()), max(inj[k].max(), emp[k].max())]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xlabel(f"injected $d_b$ ({component_labels[k]})")
        ax.set_ylabel("empirical level")
        ax.grid(alpha=0.3)
    fig.suptitle("per-block level ladder: recovered vs injected", fontsize=10)
    return _save(fig, path)


def fig04_whitening_audit(
    freqs: np.ndarray,
    reg_over_null: np.ndarray,
    cond: np.ndarray,
    mkk_envelope: tuple[np.ndarray, np.ndarray, np.ndarray],
    path: str | Path,
) -> Path:
    """The whitening numerics panel: regulariser, conditioning, `M_kk`."""
    plt = _lazy_plt()
    lo, mid, hi = mkk_envelope
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].loglog(freqs, reg_over_null)
    axes[0].axhline(1.0, c="r", ls="--", lw=0.8)
    axes[0].set_title("reg floor / true null eigenvalue")
    axes[0].set_xlabel("f [Hz]")
    axes[1].loglog(freqs, cond)
    axes[1].set_title(r"cond($C_{\rm noise}$)")
    axes[1].set_xlabel("f [Hz]")
    axes[2].fill_between(freqs, lo, hi, alpha=0.3, lw=0)
    axes[2].plot(freqs, mid, lw=1.0)
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_title(r"$M_{kk}$ envelope over the prior")
    axes[2].set_xlabel("f [Hz]")
    for ax in axes:
        ax.grid(alpha=0.3)
    return _save(fig, path)


def fig05_glitch_overlay(
    x_clean: np.ndarray, x_glitch: np.ndarray, path: str | Path,
    *, segment: int = 0,
) -> Path:
    """Clean against glitched, per channel, for one chunk."""
    plt = _lazy_plt()
    a = np.asarray(x_clean)[segment]
    b = np.asarray(x_glitch)[segment]
    n_ch = a.shape[0]
    ncols = 5
    nrows = int(np.ceil(n_ch / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 1.9 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for c in range(n_ch):
        ax = axes[c]
        ax.plot(a[c], lw=0.7, label="clean")
        ax.plot(b[c], lw=0.7, label="glitched")
        ax.set_title(f"ch {c}", fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes[n_ch:]:
        ax.axis("off")
    axes[0].legend(fontsize=6)
    fig.suptitle(f"glitch overlay, chunk {segment}", fontsize=10)
    return _save(fig, path)


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path
