"""TARP expected-coverage curve and SBC rank histograms."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def plot_coverage(alphas, coverage, ax=None, label: str = "empirical"):
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(4.0, 4.0))
    else:
        fig = ax.figure
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    ax.plot(alphas, coverage, marker="o", label=label)
    ax.set_xlabel("credibility α")
    ax.set_ylabel("empirical coverage")
    ax.legend()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    return fig


def plot_rank_histogram(
    ranks: np.ndarray,
    param_names: Sequence[str],
    *,
    n_post: int | None = None,
    n_bins: int = 20,
    pvalues: Sequence[float] | None = None,
    max_cols: int = 7,
):
    """SBC rank histograms, normalised so that 1.0 is the expected height.

    Two choices make it readable:

    **Amplitude.** The ranks are mapped to `u` in [0,1] and the counts are
    divided by their expectation `n_trials/n_bins`, so **the flat line is at
    exactly 1.0** and a bar at 1.3 is 30% high, readable without arithmetic. (A
    `density=True` histogram of RAW ranks, range 0..n_post, has its uniform
    level at `1/n_post`, not `1/n_bins`, so a reference line drawn at `1/n_bins`
    is off by a factor `n_post/n_bins`.)

    **A null band.** Under H0 each bin's count is `Binomial(n_trials, 1/n_bins)`,
    so the band is exact and needs no Gaussian approximation, which matters at
    small `n_trials` (at 256 trials and 20 bins the expected count is 12.8,
    where a normal approximation is poor). The EXACT binomial 5-95% and
    0.5-99.5% intervals are shaded.

    Read it as POINTWISE, not simultaneous: the bins are negatively correlated (they
    sum to `n_trials`), so with 20 bins about 2 excursions outside the 90% band are
    expected even for a perfect posterior. The panel title carries the KS p-value
    when `pvalues` is given, which is the test; the band is for the eye.

    `n_post` is only needed to map ranks to [0,1]; it defaults to `ranks.max()`,
    which is right whenever any trial attained the top rank.
    """
    import matplotlib.pyplot as plt
    from scipy.stats import binom

    ranks = np.asarray(ranks)
    if ranks.ndim == 1:
        ranks = ranks[:, None]
    n_trials, d = ranks.shape
    if n_post is None:
        n_post = int(np.max(ranks)) if ranks.size else 1
    n_post = max(int(n_post), 1)

    # rank in [0, n_post] -> u in [0, 1]. The +1 in the denominator is the same
    # convention `inference.rank_stats.rank_to_uniform` uses; the randomisation is
    # omitted here because a histogram of 20 bins cannot see it.
    u = (np.asarray(ranks, dtype=np.float64) + 0.5) / (n_post + 1.0)

    expected = n_trials / float(n_bins)
    lo90, hi90 = binom.ppf(0.05, n_trials, 1.0 / n_bins) / expected, \
        binom.ppf(0.95, n_trials, 1.0 / n_bins) / expected
    lo99, hi99 = binom.ppf(0.005, n_trials, 1.0 / n_bins) / expected, \
        binom.ppf(0.995, n_trials, 1.0 / n_bins) / expected

    ncol = min(int(max_cols), d)
    nrow = int(np.ceil(d / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.5 * ncol, 2.5 * nrow),
                             sharey=True, squeeze=False)
    flat = axes.ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ymax = 1.0
    for j in range(d):
        ax = flat[j]
        counts, _ = np.histogram(u[:, j], bins=edges)
        h = counts / expected
        ymax = max(ymax, float(h.max()))
        ax.axhspan(lo99, hi99, color="0.88", lw=0,
                   label="binomial 99% (pointwise)" if j == 0 else None)
        ax.axhspan(lo90, hi90, color="0.72", lw=0,
                   label="binomial 90% (pointwise)" if j == 0 else None)
        ax.axhline(1.0, color="k", lw=0.9, ls="--",
                   label="expected" if j == 0 else None)
        ax.stairs(h, edges, color="C0", lw=1.4)
        out90 = int(((h < lo90) | (h > hi90)).sum())
        title = param_names[j] if j < len(param_names) else f"p{j}"
        col = "k"
        if pvalues is not None and j < len(pvalues) and np.isfinite(pvalues[j]):
            title += f"\np = {pvalues[j]:.3f}"
            if pvalues[j] < 0.05:
                col = "crimson"
        else:
            title += f"\n{out90}/{n_bins} outside 90%"
        ax.set_title(title, fontsize=8, color=col)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.tick_params(labelsize=7)
    for j in range(d, flat.size):
        flat[j].axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("count / expected", fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("rank quantile", fontsize=8)
    flat[0].set_ylim(0.0, max(1.6, ymax * 1.08))
    fig.legend(loc="lower center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.015))
    fig.suptitle(
        f"SBC rank histograms -- {n_trials} trials x {n_post} draws, {n_bins} bins. "
        f"Flat at 1.0 = calibrated; band is POINTWISE so ~{0.1 * n_bins:.0f} of "
        f"{n_bins} bins land outside the 90% band even when correct.",
        fontsize=9, y=1.0,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    return fig
