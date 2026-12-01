"""Corner plots of posterior samples.

Env-neutral: only uses matplotlib + numpy (scipy for KDE). Can be imported
from either env or a notebook.

An optional `obs_overlay` panel is rendered in the corner's upper-right
whitespace: a dual view of the same observation showing the raw 3x3
sample-covariance diagonals on the left y-axis (what the Wishart/Whittle
reference posterior consumes) and the matrix-whitened, z-scored auto channels
on the right y-axis (what the score network sees). Without `obs_overlay` the
figure is the plain corner. The overlay placement is parameterised on
`theta_dim` so it scales with the corner: for theta_dim < 4 the overlay is
silently skipped (too few upper-triangle cells to host it).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..core.parameters import ParameterSchema


# ---------------------------------------------------------------------------
# Style constants for the obs overlay.
# ---------------------------------------------------------------------------

# Corner panel fonts (mild bump from matplotlib defaults so the d×d grid is
# legible at production sizes). Applied via rc_context inside `plot_corner`
# so they're scoped to this call only.
_CORNER_AXLABEL_FONTSIZE = 12
_CORNER_TICKLABEL_FONTSIZE = 10

# Corner posterior colours + 2D-density rendering. The off-diagonal panels draw
# filled KDE credible regions (not raw scatter) so the primary (Simformer) and
# the reference (eryn / MCMC) posteriors stay BOTH visible regardless of sample
# count: a dense reference cloud cannot bury the primary by overplotting.
# Diagonals keep step histograms in the matching colours.
_CORNER_COLOR_PRIMARY = "tab:blue"      # Simformer / primary samples
_CORNER_COLOR_REFERENCE = "tab:orange"  # reference (eryn / MCMC) overlay
_CORNER_CREDIBLE_MASSES = (0.5, 0.9)    # filled HPD credible levels (50% / 90%)
_CORNER_KDE_GRIDSIZE = 80               # per-axis KDE evaluation grid
_CORNER_KDE_MAX_SAMPLES = 5000          # cap per distribution (KDE cost + smoothness)

# Overlay fonts and line widths.
_OVERLAY_TITLE_FONTSIZE = 18
_OVERLAY_AXLABEL_FONTSIZE = 17
_OVERLAY_TICKLABEL_FONTSIZE = 14
_OVERLAY_LEGEND_FONTSIZE = 22
_OVERLAY_LW = 1.9

# Channel colour pairs: raw uses saturated tab colours, whitened uses a
# lighter / adjacent shade in the same family so the per-channel pairing
# stays readable while all 6 lines remain individually distinguishable.
_OVERLAY_COLOR_RAW: dict[str, str] = {"X": "tab:red",   "Y": "tab:green",  "Z": "tab:blue"}
_OVERLAY_COLOR_NET: dict[str, str] = {"X": "tab:orange", "Y": "yellowgreen", "Z": "cyan"}

# Whitened channels are z-scored (mean 0, std 1) by sim-side bootstrap, so
# 99.99% of glitch-free bins sit inside ±4. Glitched bins overshoot and
# clip, by design: the raw axis carries the full magnitude, while the
# whitened axis stays a stable reference so one loud outlier can't squash
# the noise structure on every other line.
_OVERLAY_RIGHT_YLIM: tuple[float, float] = (-4.0, 4.0)


# ---------------------------------------------------------------------------
# Public helper for callers that have the obs npz + freq grid in hand.
# ---------------------------------------------------------------------------

def build_obs_overlay_bundle(
    obs_npz: Mapping[str, Any],
    freqs: np.ndarray,
    obs_idx: int | None = None,
) -> dict[str, Any]:
    """Pack the bits `plot_corner(obs_overlay=...)` needs.

    obs_npz: a `np.lib.npyio.NpzFile` or any mapping with keys
      - "x_raw" (n_cg, 3, 3) complex: the raw coarse 3x3 sample-cov
      - "x"     (9, n_cg) float: the matrix-whitened, band-ordered,
                z-scored 9-channel network input
      - "presence" (optional) bool: per-chunk presence, segmented obs
                only (`x_raw` and `x` then carry a leading chunk axis,
                and `x` has 22 channels)
      - "preset" (optional) str: title chip for the overlay
    freqs: (n_cg,) coarse frequency grid in Hz.
    obs_idx: optional int used in the overlay title.
    """
    bundle: dict[str, Any] = {
        "freqs": np.asarray(freqs, dtype=np.float64),
        "x_raw": np.asarray(obs_npz["x_raw"]),
        "x":     np.asarray(obs_npz["x"], dtype=np.float64),
    }
    # Segmented obs: both arrays carry a leading CHUNK axis and `presence`
    # says which chunks are real. `_draw_overlay` reduces over it; an absent
    # chunk is exactly zero and would drag the mean toward zero if included.
    if "presence" in obs_npz:
        bundle["presence"] = np.asarray(obs_npz["presence"], dtype=bool)
    if "preset" in obs_npz:
        bundle["preset"] = str(obs_npz["preset"])
    if obs_idx is not None:
        bundle["obs_idx"] = int(obs_idx)
    return bundle


# ---------------------------------------------------------------------------
# Internal: placement + rendering of the overlay panel.
# ---------------------------------------------------------------------------

def _resolve_overlay_rect(d: int) -> tuple[float, float, float, float] | None:
    """Upper-right rectangle for the overlay in figure fractions, or None
    if the corner is too small (d < 4).

    Anchors the overlay's bottom-left corner just above the corner's mid
    diagonal cell so the overlay never intrudes on the diagonal histograms
    or the lower-triangle scatter, whatever d is.
    """
    if d < 4:
        return None
    k = d // 2 - 1
    x_diag = (k + 1.0) / d         # right edge of the mid-diagonal cell
    y_diag = 1.0 - (k + 1.0) / d   # top edge of the mid-diagonal cell
    pad = 0.015
    x0 = x_diag + pad
    y0 = y_diag + pad
    return (x0, y0, 0.98 - x0, 0.97 - y0)


def _draw_overlay(fig, rect: tuple[float, float, float, float],
                  bundle: Mapping[str, Any]) -> None:
    """Render the dual-view obs panel onto `fig` at `rect` (figure fractions)."""
    ax_left = fig.add_axes(list(rect))
    ax_right = ax_left.twinx()

    freqs = np.asarray(bundle["freqs"])
    x_raw = np.asarray(bundle["x_raw"])
    x_net = np.asarray(bundle["x"], dtype=np.float64)

    # SEGMENTED obs carry a leading chunk axis: `x_raw` is
    # `(n_seg, n_cg, 3, 3)` and `x` is `(n_seg, 22, n_cg)`. Reduce it here,
    # over the PRESENT chunks only, and keep the across-chunk spread as a band:
    # that spread is the per-block noise level, the thing a segmented run
    # measures, so hiding it in a mean would be the wrong summary.
    # Without this reduction `ax.plot` receives a 2-D y, returns n_seg lines,
    # and the `ln, =` unpacking below raises "too many values to unpack".
    spread = None
    if x_raw.ndim == 4:
        pres = np.asarray(bundle.get("presence", np.ones(x_raw.shape[0], bool)))
        pres = pres if pres.any() else np.ones(x_raw.shape[0], bool)
        d = np.real(np.diagonal(x_raw[pres], axis1=-2, axis2=-1))     # (n_p, n_cg, 3)
        d = np.moveaxis(d, -1, 0)                                     # (3, n_p, n_cg)
        log10_per_chunk = np.log10(np.maximum(d, 1e-100))
        log10_diag = log10_per_chunk.mean(axis=1)                     # (3, n_cg)
        spread = (log10_per_chunk.min(axis=1), log10_per_chunk.max(axis=1))
        # channels 0-2 of the 22-channel pooled block are the z-scored
        # log10 diag(S~)
        whitened_diag = x_net[pres][:, :3, :].mean(axis=0)            # (3, n_cg)
    else:
        # Raw 3x3 sample-cov diagonals → log10 PSD per channel.
        diag_raw = np.real(np.diagonal(x_raw, axis1=-2, axis2=-1)).T   # (3, n_cg)
        log10_diag = np.log10(np.maximum(diag_raw, 1e-100))            # (3, n_cg)
        # Whitened band-ordered autos are channels [0, 1, 2] of the 9-channel
        # tensor (the 6 cross channels are not shown here; the overlay focuses
        # on the diagonal because it's the directly-comparable view).
        whitened_diag = x_net[:3]

    labels = ("X", "Y", "Z")
    raw_lines, net_lines = [], []
    for k, lab in enumerate(labels):
        ln, = ax_left.plot(
            freqs, log10_diag[k], color=_OVERLAY_COLOR_RAW[lab],
            lw=_OVERLAY_LW, ls="-", alpha=0.95, label=f"{lab} (raw)",
        )
        raw_lines.append(ln)
        if spread is not None:
            ax_left.fill_between(
                freqs, spread[0][k], spread[1][k],
                color=_OVERLAY_COLOR_RAW[lab], alpha=0.15, lw=0,
            )
    for k, lab in enumerate(labels):
        ln, = ax_right.plot(
            freqs, whitened_diag[k], color=_OVERLAY_COLOR_NET[lab],
            lw=_OVERLAY_LW, ls="-", alpha=0.7, label=f"{lab} (whitened)",
        )
        net_lines.append(ln)

    ax_left.set_xscale("log")
    ax_left.set_xlabel("frequency [Hz]", fontsize=_OVERLAY_AXLABEL_FONTSIZE)
    ax_left.set_ylabel(r"$\log_{10}$ raw PSD diag", fontsize=_OVERLAY_AXLABEL_FONTSIZE)
    ax_right.set_ylabel("z-scored whitened auto", fontsize=_OVERLAY_AXLABEL_FONTSIZE)
    ax_right.set_ylim(*_OVERLAY_RIGHT_YLIM)
    ax_left.tick_params(axis="both", labelsize=_OVERLAY_TICKLABEL_FONTSIZE)
    ax_right.tick_params(axis="both", labelsize=_OVERLAY_TICKLABEL_FONTSIZE)

    title_bits: list[str] = []
    if "obs_idx" in bundle:
        title_bits.append(f"obs{int(bundle['obs_idx'])}")
    if "preset" in bundle:
        title_bits.append(f"preset='{bundle['preset']}'")
    title_bits.append("dual view of the same observation")
    ax_left.set_title(" | ".join(title_bits), fontsize=_OVERLAY_TITLE_FONTSIZE)

    ax_left.legend(
        raw_lines + net_lines,
        [ln.get_label() for ln in raw_lines + net_lines],
        loc="lower right", ncol=2, fontsize=_OVERLAY_LEGEND_FONTSIZE,
        framealpha=0.85,
    )
    ax_left.grid(True, which="both", alpha=0.25)


# ---------------------------------------------------------------------------
# Internal: 2D KDE credible-region rendering for the off-diagonal panels.
# ---------------------------------------------------------------------------

def _pad_range(v: np.ndarray, frac: float = 0.05) -> tuple[float, float]:
    """Min/max of `v` padded by `frac` of its span (a non-degenerate window)."""
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (-0.5, 0.5)
    lo = float(np.min(v))
    hi = float(np.max(v))
    if hi <= lo:
        return (lo - 0.5, lo + 0.5)
    pad = frac * (hi - lo)
    return (lo - pad, hi + pad)


def _subsample_for_kde(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically cap a paired (x, y) sample at `_CORNER_KDE_MAX_SAMPLES`.

    A fixed-seed RNG keeps the plot reproducible while avoiding the contiguous
    autocorrelated head of an MCMC chain.
    """
    n = int(a.shape[0])
    if n <= _CORNER_KDE_MAX_SAMPLES:
        return a, b
    idx = np.random.default_rng(0).choice(n, _CORNER_KDE_MAX_SAMPLES, replace=False)
    return a[idx], b[idx]


def _credible_levels(z: np.ndarray, masses: Sequence[float]) -> list[float]:
    """Density thresholds enclosing the given HPD probability masses.

    Sort grid densities descending, accumulate normalised mass, and read off the
    density at each target mass. Returned in the same order as `masses`.
    """
    flat = np.sort(z.ravel())[::-1]
    csum = np.cumsum(flat)
    total = float(csum[-1])
    if not np.isfinite(total) or total <= 0:
        raise ValueError("degenerate density")
    csum = csum / total
    out: list[float] = []
    for m in masses:
        idx = min(int(np.searchsorted(csum, m)), flat.size - 1)
        out.append(float(flat[idx]))
    return out


def _draw_2d_density(ax, x: np.ndarray, y: np.ndarray, color: str,
                     xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    """Filled KDE credible regions for one distribution on `ax`.

    Overlaid translucent fills (outer level first) give the nested HPD look; thin
    contour lines sharpen the edges. Falls back to a light rasterised scatter if
    the KDE is degenerate (e.g. a near-fixed / conditioned coordinate with ~zero
    variance, or a singular covariance), so a pathological panel can never crash
    the whole corner.
    """
    from scipy.stats import gaussian_kde

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    try:
        xs, ys = _subsample_for_kde(x, y)
        kde = gaussian_kde(np.vstack([xs, ys]))
        gx = np.linspace(xlim[0], xlim[1], _CORNER_KDE_GRIDSIZE)
        gy = np.linspace(ylim[0], ylim[1], _CORNER_KDE_GRIDSIZE)
        mx, my = np.meshgrid(gx, gy)
        z = kde(np.vstack([mx.ravel(), my.ravel()])).reshape(mx.shape)
        zmax = float(np.max(z))
        if not np.isfinite(zmax) or zmax <= 0:
            raise ValueError("degenerate density")
        # Ascending density; keep only strictly in-range, distinct levels.
        levels = sorted(set(_credible_levels(z, _CORNER_CREDIBLE_MASSES)))
        levels = [lv for lv in levels if 0.0 < lv < zmax]
        if not levels:
            raise ValueError("collapsed credible levels")
        for lv in levels:
            ax.contourf(mx, my, z, levels=[lv, zmax], colors=[color], alpha=0.30)
        ax.contour(mx, my, z, levels=levels, colors=color, linewidths=0.8, alpha=0.9)
    except Exception:
        xs, ys = _subsample_for_kde(x, y)
        ax.scatter(xs, ys, s=1, alpha=0.4, color=color, rasterized=True)


# ---------------------------------------------------------------------------
# Public entry point.
# ---------------------------------------------------------------------------

def plot_corner(
    samples: np.ndarray,
    schema: ParameterSchema,
    theta_true: np.ndarray | None = None,
    reference_samples: np.ndarray | None = None,
    figure=None,
    primary_label: str = "Simformer",
    reference_label: str = "Reference",
    obs_overlay: Mapping[str, Any] | None = None,
    param_indices: Sequence[int] | None = None,
):
    """1D/2D marginal corner plot via matplotlib.

    Diagonals are step histograms; off-diagonals are filled KDE credible regions
    (50% / 90% HPD). When `reference_samples` is given, both posteriors are drawn
    as translucent overlaid contours in distinct colours (primary = blue,
    reference = orange), so a denser reference (e.g. a long MCMC chain) can never
    bury the primary by overplotting. Degenerate panels fall back to scatter.

    samples:        (N, theta_dim)
    reference_samples: optional (N_ref, theta_dim) overlaid distribution
    theta_true:     optional (theta_dim,) ground-truth point
    obs_overlay:    optional dict from `build_obs_overlay_bundle(...)`.
                    When provided AND `theta_dim >= 4`, a dual-view
                    observation panel is rendered into the corner's
                    upper-right whitespace (raw 3x3 diag + matrix-whitened
                    auto channels, shared log-frequency x-axis). Without it
                    the figure is the plain corner.
    """
    import matplotlib.pyplot as plt

    samples = np.asarray(samples)
    # `param_indices`: draw a SUBSET corner. At theta = 27 one full corner is
    # 729 panels and unreadable, so a large schema is shown as subset corners
    # (e.g. the science parameters, the spline knots) plus a ladder for the
    # block deviations (a priori independent, so a corner of them would assert
    # structure that is not there; see `viz.segment_posterior`). Defaults to
    # None = every parameter.
    labels = list(schema.labels)
    if param_indices is not None:
        sel = list(param_indices)
        samples = samples[:, sel]
        labels = [labels[i] for i in sel]
        if theta_true is not None:
            theta_true = np.asarray(theta_true).reshape(-1)[sel]
        if reference_samples is not None:
            reference_samples = np.asarray(reference_samples)[:, sel]
    d = samples.shape[1]

    # Modest font bump on the corner panels themselves so labels / ticks
    # remain legible at d around 13. Scoped to this call only.
    with plt.rc_context({
        "axes.labelsize": _CORNER_AXLABEL_FONTSIZE,
        "xtick.labelsize": _CORNER_TICKLABEL_FONTSIZE,
        "ytick.labelsize": _CORNER_TICKLABEL_FONTSIZE,
    }):
        if figure is None:
            fig, axes = plt.subplots(d, d, figsize=(2.2 * d, 2.2 * d))
        else:
            fig = figure
            axes = fig.axes
            axes = np.asarray(axes).reshape(d, d)

        for i in range(d):
            for j in range(d):
                ax = axes[i, j]
                if i < j:
                    ax.set_visible(False)
                    continue
                if i == j:
                    ax.hist(samples[:, i], bins=40, histtype="step", density=True,
                            color=_CORNER_COLOR_PRIMARY, label=primary_label)
                    if reference_samples is not None:
                        ax.hist(
                            reference_samples[:, i], bins=40, histtype="step",
                            density=True, color=_CORNER_COLOR_REFERENCE,
                            label=reference_label,
                        )
                    if theta_true is not None:
                        ax.axvline(theta_true[i], color="red", lw=1.0)
                else:
                    # Filled KDE credible regions (not raw scatter): a dense
                    # reference overlay cannot bury the primary by sheer point
                    # count. Shared per-panel limits over BOTH sample sets keep
                    # the two posteriors directly comparable. (The fills are
                    # contourf, so a vector PDF stays small; the scatter
                    # fallback in `_draw_2d_density` keeps `rasterized=True`
                    # for the rare degenerate panel.)
                    xcat, ycat = samples[:, j], samples[:, i]
                    if reference_samples is not None:
                        xcat = np.concatenate([xcat, reference_samples[:, j]])
                        ycat = np.concatenate([ycat, reference_samples[:, i]])
                    xlim = _pad_range(xcat)
                    ylim = _pad_range(ycat)
                    _draw_2d_density(ax, samples[:, j], samples[:, i],
                                     _CORNER_COLOR_PRIMARY, xlim, ylim)
                    if reference_samples is not None:
                        _draw_2d_density(ax, reference_samples[:, j],
                                         reference_samples[:, i],
                                         _CORNER_COLOR_REFERENCE, xlim, ylim)
                    ax.set_xlim(*xlim)
                    ax.set_ylim(*ylim)
                    if theta_true is not None:
                        ax.axvline(theta_true[j], color="red", lw=0.5)
                        ax.axhline(theta_true[i], color="red", lw=0.5)
                if i == d - 1:
                    ax.set_xlabel(labels[j])
                if j == 0 and i > 0:
                    ax.set_ylabel(labels[i])

        if d >= 2:
            from matplotlib.patches import Patch
            handles = [Patch(facecolor=_CORNER_COLOR_PRIMARY, alpha=0.6,
                             edgecolor=_CORNER_COLOR_PRIMARY, label=primary_label)]
            if reference_samples is not None:
                handles.append(Patch(facecolor=_CORNER_COLOR_REFERENCE, alpha=0.6,
                                     edgecolor=_CORNER_COLOR_REFERENCE,
                                     label=reference_label))
            axes[0, 0].legend(handles=handles, fontsize=8, loc="upper left")
        fig.tight_layout()

        # Obs overlay (optional), placed AFTER tight_layout so the corner
        # bboxes are final and the overlay sits at predictable figure
        # fractions. Silently skipped if the corner is too small to host it
        # (theta_dim < 4), so this kwarg is safe to pass unconditionally.
        if obs_overlay is not None:
            rect = _resolve_overlay_rect(d)
            if rect is not None:
                _draw_overlay(fig, rect, obs_overlay)

    return fig
