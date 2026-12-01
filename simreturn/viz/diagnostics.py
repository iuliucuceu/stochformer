"""Training-loss and simulator-diagnostic plots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_history(path: str | Path) -> list[dict]:
    lines = Path(path).read_text().splitlines()
    return [json.loads(l) for l in lines if l.strip()]


# Per-parameter panels: how a demoted (noise) curve is drawn. One colour, no
# legend entry, low alpha, behind the science curves.
_NOISE_COLOUR = "#9aa0a6"
_NOISE_ALPHA = 0.30

# A parameter is a NOISE parameter if its name starts with one of these. This is
# the instrument model: the OMS and TM spline knots and the per-block level
# deviations. Everything else counts as science: the galactic confusion and
# cosmological SGWB parameters, and also any name not listed here (the per-link
# noise amplitudes and offsets among them). Matched on the name rather than on
# `ParameterSpec.group` because this module reads a history JSONL and never sees
# the schema.
_NOISE_PREFIXES = ("c_oms_", "c_tm_", "d_oms_blk", "d_tm_blk")


def _split_science_noise(names: list[str]) -> tuple[list[str], list[str]]:
    """`(science, noise)` split, but ONLY once there are enough noise curves.

    At theta = 27 (a segmented schema) the per-parameter panels carry 27 curves
    of which 22 are instrument noise, and the legend alone crowds out the five
    parameters anyone reads the panel for. So the noise curves get demoted to a
    single grey at low alpha with no legend entry: still visible as an
    envelope, no longer competing.

    Below the threshold (12 noise curves) nothing changes: a theta = 17 schema
    with 10 noise parameters keeps a readable legend. The threshold is on the
    NOISE count, not the total, because that is what actually crowds the
    legend.
    """
    noise = [n for n in names if n.startswith(_NOISE_PREFIXES)]
    if len(noise) < 12:
        return list(names), []
    sci = [n for n in names if not n.startswith(_NOISE_PREFIXES)]
    return sci, noise


def _monitor_prefixes(rows: list[dict], base: str) -> list[str]:
    """Column prefixes under which `base`-series appear, in a stable order.

    A list-valued `posterior_monitor.obs_idx` (e.g. `[0, 9]`) prefixes every
    monitor column with `obs<i>_`; a scalar `obs_idx` keeps them UNPREFIXED.
    Matching `startswith("post_std_")` alone would drop the whole
    posterior-width panel for a list-valued monitor (the columns are in the
    JSONL, the plot would just never look for them). Returns `[""]` for the
    scalar case.
    """
    import re

    pat = re.compile(r"^(obs\d+_)?" + re.escape(base))
    found: set[str] = set()
    for r in rows:
        for k in r:
            m = pat.match(k)
            if m:
                found.add(m.group(1) or "")
    return sorted(found, key=lambda s: (s != "", s))


# Linestyles cycled per monitored observation when the monitor watches a list.
_MONITOR_LINESTYLES = ("-", "--", ":", "-.")


def _distinct_colours(n: int):
    """`n` visually-distinct colours sampled across a continuous colormap, so
    per-parameter curves never share a colour regardless of the parameter count
    (the default 10-colour cycle repeats past 10 params, and theta often exceeds
    10)."""
    if n <= 0:
        return []
    try:
        import matplotlib
        cmap = matplotlib.colormaps["turbo"]   # cm.get_cmap goes away in mpl 3.11
        return [cmap(i / max(n - 1, 1)) for i in range(n)]
    except Exception:
        return [None] * n


def plot_training_history(history_path: str | Path):
    """Multi-panel training overview.

    Tolerates per-row column absences: every panel is `None`-safe. The top
    panel always shows the loss, its EMA (`loss_ema`) and the lr, plus the
    validation curve when logged; lower panels appear only when the
    corresponding probe columns are present in at least one row.

    Plotted columns (all optional):
      gnorm, unorm                  : grad / update norms
      val_loss, val_loss_p05/p95    : validation curve + CI band
      [obs<i>_]post_std_<param>     : posterior-monitor widths (one linestyle
                                      per monitored observation)
      sbc_ks_<param>                : mini-SBC p-values
      tarp_excess_50, tarp_excess_90 : mini-TARP excess
      tarp_c_hat / tarp_se           : scheduled-TARP width factor + its SE
      tarp_c_min_param / _max_param  : narrowest / broadest coordinate
      score_l2 / velocity_l2 / denoiser_l2 / score_head_l2 : output-head magnitude
      score_residual_t_bucket_<i>   : DSM ε-residual probe per σ-bucket
      velocity_residual_t_bucket_<i>: FM/dual velocity residual per t-bucket
      denoiser_residual_t_bucket_<i>: dual denoiser residual per t-bucket
      score_selfconsistency_t_bucket_<i> : dual velocity<->denoiser score agreement
      loss          : comparable train loss (static total loss_v + w*loss_s for dual)
      loss_optim    : dual ema_norm only: the EMA-normalised optimiser objective
      loss_velocity / loss_denoiser : dual per-term loss breakdown (overlaid on loss)
      gnorm_vel / gnorm_den         : dual per-head grad norms (overlaid on norms)

    Logged but not plotted here: `post_mean_resid_<param>` (posterior-monitor
    mean residuals) and `dual_ema_v` / `dual_ema_s` (dual per-term running
    magnitudes).
    """
    import matplotlib.pyplot as plt

    rows = load_history(history_path)
    if not rows:
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.text(0.5, 0.5, "no history rows", ha="center", va="center")
        return fig

    def col(name: str) -> list:
        return [r.get(name) for r in rows]

    steps = [r["step"] for r in rows]
    loss = col("loss")
    loss_ema = col("loss_ema")
    lr = [r.get("lr", 0.0) for r in rows]

    has_val = any(r.get("val_loss") is not None for r in rows)
    has_gnorm = any(r.get("gnorm") is not None for r in rows)
    post_std_pfx = _monitor_prefixes(rows, "post_std_")
    has_post_std = bool(post_std_pfx)
    has_tarp = any(r.get("tarp_excess_50") is not None for r in rows)
    # The scheduled TARP probe (`tarp_probe.run_tarp`) logs a width factor, and
    # a history may carry it without `tarp_excess_50`, so the calibration panel
    # keys on the width column as well.
    has_width = any(r.get("tarp_c_hat") is not None for r in rows)
    has_sbc = any(any(k.startswith("sbc_ks_") for k in r) for r in rows)
    # Output-head magnitude panel: DSM logs `score_l2`; FM/dual log `velocity_l2`
    # (+ `denoiser_l2` for the dual head). Plot whichever are present.
    _MAG_KEYS = ("score_l2", "velocity_l2", "denoiser_l2", "score_head_l2")
    has_score = any(any(r.get(k) is not None for k in _MAG_KEYS) for r in rows)
    # Dual per-term loss breakdown + per-head grad norms (overlay panels).
    has_loss_break = any(r.get("loss_velocity") is not None for r in rows)
    has_grad_heads = any(r.get("gnorm_vel") is not None for r in rows)
    # Residual-by-t-bucket panel: DSM logs `score_residual_t_bucket_*` (x-axis σ);
    # FM/dual log `velocity_residual_t_bucket_*` (x-axis t); the dual head ALSO logs
    # `denoiser_residual_t_bucket_*`. Plot every prefix the run produced on ONE
    # panel (velocity solid / denoiser dashed) so the two heads' per-t signal is
    # read off one figure. The self-consistency curve gets its own panel.
    _RESID_GRID_SUFFIXES = ("_sigma_min", "_sigma_max", "_t_min", "_t_max", "_err")
    _RESID_PREFIXES = (
        "score_residual_t_bucket_", "velocity_residual_t_bucket_",
        "denoiser_residual_t_bucket_",
    )

    def _prefix_present(pfx: str) -> bool:
        return any(any(k.startswith(pfx) and not k.endswith(_RESID_GRID_SUFFIXES)
                       for k in r) for r in rows)

    present_resid = [pfx for pfx in _RESID_PREFIXES if _prefix_present(pfx)]
    has_resid = bool(present_resid)
    _SC_PREFIX = "score_selfconsistency_t_bucket_"
    has_selfcons = _prefix_present(_SC_PREFIX)

    n_extra = sum([has_gnorm, has_post_std, has_tarp or has_sbc or has_width, has_score,
                   has_resid, has_selfcons])
    n_panels = 1 + n_extra
    fig, axes = plt.subplots(n_panels, 1, figsize=(7, 2.4 * n_panels), sharex=True)
    axes = np.atleast_1d(axes)

    def _series(key):
        ys = [r.get(key) for r in rows]
        mask = [v is not None and np.isfinite(v) for v in ys]
        xs = [s for s, m in zip(steps, mask) if m]
        yk = [v for v, m in zip(ys, mask) if m]
        return xs, yk

    ax = axes[0]
    ax.plot(steps, loss, label="train loss", lw=0.8)
    if any(v is not None for v in loss_ema):
        ax.plot(steps, [v if v is not None else float("nan") for v in loss_ema],
                label="EMA", lw=1.2, color="tab:cyan")
    # Dual + ema_norm: the EMA-normalised optimiser objective (~1+w, flat) is logged
    # separately as `loss_optim`; overlay it dotted so it is never confused with the
    # comparable `loss` (the static total, on the val scale).
    loss_optim = col("loss_optim")
    if any(v is not None for v in loss_optim):
        ax.plot(steps, [v if v is not None else float("nan") for v in loss_optim],
                label="optim (ema-norm)", lw=0.8, ls=":", alpha=0.7, color="tab:gray")
    # Dual: overlay the RAW per-term losses (L_velocity / L_denoiser) on the total.
    if has_loss_break:
        for key, lbl, col in (("loss_velocity", "L_velocity", "tab:green"),
                              ("loss_denoiser", "L_denoiser", "tab:purple")):
            xs, ys = _series(key)
            if xs:
                ax.plot(xs, ys, label=lbl, lw=0.8, alpha=0.8, color=col)
    if has_val:
        # Plot only the steps that actually have a val_loss. Inserting NaN at the
        # non-validation rows breaks the line into invisible isolated points
        # whenever validation_every > log_every (e.g. validate every 1000 steps
        # but log every 500); a marker keeps single points visible.
        v = [(s, r.get("val_loss")) for s, r in zip(steps, rows) if r.get("val_loss") is not None]
        if v:
            xs_v, ys_v = zip(*v)
            ax.plot(xs_v, ys_v, label="val", lw=1.0, color="tab:red",
                    marker="o", markersize=2)
        if any(r.get("val_loss_p05") is not None for r in rows):
            p05 = [r.get("val_loss_p05") for r in rows]
            p95 = [r.get("val_loss_p95") for r in rows]
            mask = [a is not None and b is not None for a, b in zip(p05, p95)]
            xs = [s for s, m in zip(steps, mask) if m]
            lo = [a for a, m in zip(p05, mask) if m]
            hi = [b for b, m in zip(p95, mask) if m]
            if xs:
                ax.fill_between(xs, lo, hi, alpha=0.2, color="tab:red", label="val 5–95%")
    ax.set_ylabel("loss"); ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(steps, lr, color="tab:orange", alpha=0.5)
    ax2.set_ylabel("lr", color="tab:orange")

    panel = 1
    if has_gnorm:
        ax = axes[panel]; panel += 1
        for key, lbl, col in (("gnorm", "gnorm", "tab:blue"),
                              ("unorm", "unorm", "tab:purple")):
            xs, ys = _series(key)
            if xs:
                ax.plot(xs, ys, label=lbl, lw=0.8, color=col)
        # Dual: per-head grad norms (velocity vs denoiser/score head), dashed, so
        # we can confirm the denoiser head receives meaningful gradient.
        if has_grad_heads:
            for key, lbl, col in (("gnorm_vel", "gnorm vel", "tab:green"),
                                  ("gnorm_den", "gnorm den", "tab:red")):
                xs, ys = _series(key)
                if xs:
                    ax.plot(xs, ys, label=lbl, lw=0.8, ls="--", color=col)
        ax.set_yscale("log"); ax.set_ylabel("norms")
        ax.legend(fontsize=7, ncol=2)

    if has_post_std:
        ax = axes[panel]; panel += 1
        param_keys = sorted({
            k.removeprefix(pfx).removeprefix("post_std_")
            for pfx in post_std_pfx
            for r in rows for k in r if k.startswith(pfx + "post_std_")
        })
        sci, noise = _split_science_noise(param_keys)
        _cols = _distinct_colours(len(sci))
        # Colour = parameter, linestyle = monitored observation. With one
        # observation there is a single linestyle.
        for j, pfx in enumerate(post_std_pfx):
            ls = _MONITOR_LINESTYLES[j % len(_MONITOR_LINESTYLES)]
            for i, name in enumerate(sci):
                xs, ys_ok = _series(f"{pfx}post_std_{name}")
                if xs:
                    # Label once (first observation); the rest are the same
                    # colour in another linestyle, keyed in the legend below.
                    ax.plot(xs, ys_ok, label=name if j == 0 else None, lw=0.8,
                            ls=ls, marker="o", markersize=2, color=_cols[i])
            for name in noise:
                xs, ys_ok = _series(f"{pfx}post_std_{name}")
                if xs:
                    ax.plot(xs, ys_ok, lw=0.6, ls=ls, color=_NOISE_COLOUR,
                            alpha=_NOISE_ALPHA, zorder=1)
        ax.set_yscale("log"); ax.set_ylabel("post_std")
        if noise:
            ax.plot([], [], lw=0.6, color=_NOISE_COLOUR, alpha=_NOISE_ALPHA,
                    label=f"noise ({len(noise)}), unlabelled")
        if len(post_std_pfx) > 1:
            for j, pfx in enumerate(post_std_pfx):
                ax.plot([], [], lw=0.9, color="k",
                        ls=_MONITOR_LINESTYLES[j % len(_MONITOR_LINESTYLES)],
                        label=pfx.rstrip("_"))
        ax.legend(fontsize=6, ncol=3)

    if has_tarp or has_sbc or has_width:
        ax = axes[panel]; panel += 1
        if has_tarp:
            for label, key in [("TARP excess α=0.5", "tarp_excess_50"),
                               ("TARP excess α=0.9", "tarp_excess_90")]:
                ys = [r.get(key) for r in rows]
                mask = [v is not None for v in ys]
                xs = [s for s, m in zip(steps, mask) if m]
                ys_ok = [v for v, m in zip(ys, mask) if m]
                if xs:
                    ax.plot(xs, ys_ok, label=label, marker="o", markersize=3)
        if has_sbc:
            sbc_keys = sorted({
                k.removeprefix("sbc_ks_") for r in rows for k in r if k.startswith("sbc_ks_")
            })
            ax2b = ax.twinx()
            s_sci, s_noise = _split_science_noise(sbc_keys)
            _scols = _distinct_colours(len(s_sci))
            for i, name in enumerate(s_sci):
                xs, ys_ok = _series(f"sbc_ks_{name}")
                if xs:
                    ax2b.plot(xs, ys_ok, lw=0.6, alpha=0.7,
                              label=f"SBC KS {name}", color=_scols[i])
            for name in s_noise:
                xs, ys_ok = _series(f"sbc_ks_{name}")
                if xs:
                    ax2b.plot(xs, ys_ok, lw=0.5, color=_NOISE_COLOUR,
                              alpha=_NOISE_ALPHA, zorder=1)
            ax2b.set_ylabel("SBC KS p")
        if has_width:
            # The scheduled TARP probe's own statistic, the posterior width
            # factor. It is logged only (the trainer never stops on it), and a
            # history that has only this column still gets the calibration
            # panel. Drawn on its own axis: 1.0 = reference width, the band is
            # +-1 standard error (`tarp_se`).
            ax3 = ax.twinx()
            ax3.spines["right"].set_position(("axes", 1.12)) if has_sbc else None
            for key, lbl, colr, mk in (
                ("tarp_c_hat", "width factor $\\hat{c}$ (gate)", "tab:red", "s"),
                ("tarp_c_min_param", "narrowest param", "tab:orange", "v"),
                ("tarp_c_max_param", "broadest param", "tab:purple", "^"),
            ):
                xs, ys_ok = _series(key)
                if xs:
                    ax3.plot(xs, ys_ok, label=lbl, marker=mk, markersize=3,
                             lw=0.9, color=colr,
                             alpha=1.0 if key == "tarp_c_hat" else 0.5)
            xs, ys_ok = _series("tarp_c_hat")
            se_x, se_y = _series("tarp_se")
            if xs and se_x == xs:
                lo = [a - b for a, b in zip(ys_ok, se_y)]
                hi = [a + b for a, b in zip(ys_ok, se_y)]
                ax3.fill_between(xs, lo, hi, color="tab:red", alpha=0.15, lw=0)
            ax3.axhline(1.0, color="tab:red", lw=0.5, ls="--", alpha=0.6)
            ax3.set_ylabel("posterior width factor")
            ax3.legend(fontsize=6, loc="upper right")
        ax.axhline(0.0, color="k", lw=0.4, ls=":")
        ax.set_ylabel("calibration")
        # `has_width` alone leaves the primary axis empty (the width factor is
        # drawn on the twin), and matplotlib warns on an empty legend.
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, loc="upper left")

    if has_score:
        ax = axes[panel]; panel += 1
        for key, lbl, col in (("score_l2", "score L2", "tab:blue"),
                              ("velocity_l2", "velocity L2", "tab:green"),
                              ("denoiser_l2", "denoiser L2", "tab:purple"),
                              ("score_head_l2", "score-head L2", "tab:red")):
            xs, ys = _series(key)
            if xs:
                ax.plot(xs, ys, lw=0.8, label=lbl, color=col)
        ax.set_yscale("log"); ax.set_ylabel("output L2")
        ax.legend(fontsize=7)

    def _plot_bucket_panel(ax, pfx, *, is_score, linestyle="-", label_buckets=True):
        """One line per t/σ bucket (low blue -> high red). DSM score residual uses
        a log-σ x-grid; FM/dual velocity/denoiser/self-consistency use linear t."""
        bucket_keys = sorted(
            {k for r in rows for k in r
             if k.startswith(pfx) and not k.endswith(_RESID_GRID_SUFFIXES)},
            key=lambda k: int(k.removeprefix(pfx)),
        )
        lo_key, hi_key = (
            (pfx + "sigma_min", pfx + "sigma_max") if is_score
            else (pfx + "t_min", pfx + "t_max")
        )
        g_lo = next((r[lo_key] for r in rows if lo_key in r), None)
        g_hi = next((r[hi_key] for r in rows if hi_key in r), None)
        cmap = None
        try:
            import matplotlib.cm as cm
            cmap = cm.get_cmap("viridis")
        except Exception:
            pass
        n_b = max(len(bucket_keys), 1)
        for idx, key in enumerate(bucket_keys):
            xs, ys = _series(key)
            if not xs:
                continue
            label_i = int(key.removeprefix(pfx))
            if g_lo is not None and g_hi is not None and n_b > 1 and label_i < n_b:
                if is_score:
                    edges = np.linspace(np.log(float(g_lo)), np.log(float(g_hi)), n_b + 1)
                    mids = 0.5 * (edges[:-1] + edges[1:])
                    label = f"σ≈{float(np.exp(mids[label_i])):.2g}"
                else:
                    edges = np.linspace(float(g_lo), float(g_hi), n_b + 1)
                    mids = 0.5 * (edges[:-1] + edges[1:])
                    label = f"t≈{float(mids[label_i]):.2g}"
            else:
                label = f"b{label_i}"
            colour = cmap(idx / max(n_b - 1, 1)) if cmap is not None else None
            ax.plot(xs, ys, lw=0.8, ls=linestyle, color=colour,
                    label=(label if label_buckets else None))

    if has_resid:
        ax = axes[panel]; panel += 1
        # DSM: one prefix (score_residual, σ-axis). Dual: velocity (solid) +
        # denoiser (dashed) on the SAME panel, so the heads' per-t signal is one
        # figure. Label only the velocity (solid) buckets to keep the legend sane.
        _styles = {
            "score_residual_t_bucket_": ("-", True),
            "velocity_residual_t_bucket_": ("-", True),
            "denoiser_residual_t_bucket_": ("--", False),
        }
        for pfx in present_resid:
            ls, lab = _styles.get(pfx, ("-", True))
            _plot_bucket_panel(ax, pfx, is_score=pfx.startswith("score_residual"),
                               linestyle=ls, label_buckets=lab)
        ax.set_yscale("log")
        ax.legend(fontsize=6, ncol=2)
        ax.axhline(1.0, color="k", lw=0.4, ls=":")  # zero-network (ε / denoiser) baseline
        if len(present_resid) > 1:
            ax.set_ylabel("residual² / bucket\nvelocity (solid) · denoiser (dashed)")
        elif present_resid and present_resid[0].startswith("score_residual"):
            ax.set_ylabel("ε-residual² / bucket")
        else:
            ax.set_ylabel("velocity-residual² / bucket")

    if has_selfcons:
        ax = axes[panel]; panel += 1
        _plot_bucket_panel(ax, _SC_PREFIX, is_score=False)
        ax.set_yscale("log")
        ax.legend(fontsize=6, ncol=2)
        ax.set_ylabel("score self-consistency\n‖η_v−η_d‖²/‖η_d‖² per t-bucket")

    axes[-1].set_xlabel("step")
    fig.tight_layout()
    return fig


def plot_divergence_matrix(matrix: np.ndarray, labels, *, title: str = "symmetric kNN-KL"):
    """Heatmap of a pairwise posterior-divergence matrix.

    `matrix` is the (N, N) symmetric divergence matrix; `labels` the obs ids.
    Annotates each cell so a single saturated scalar can never hide the
    cross-observation structure. Returns the figure.
    """
    import matplotlib.pyplot as plt

    m = np.asarray(matrix, dtype=float)
    n = m.shape[0]
    fig, ax = plt.subplots(figsize=(0.6 * n + 2.5, 0.6 * n + 2))
    im = ax.imshow(m, cmap="viridis", aspect="equal")
    ax.set_xticks(range(n)); ax.set_xticklabels([str(l) for l in labels], fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels([str(l) for l in labels], fontsize=7)
    ax.set_xlabel("obs"); ax.set_ylabel("obs"); ax.set_title(title, fontsize=10)
    vmax = float(np.nanmax(m)) if np.isfinite(m).any() else 1.0
    for i in range(n):
        for j in range(n):
            v = m[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2g}", ha="center", va="center", fontsize=6,
                        color="white" if v < 0.6 * vmax else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def plot_lc2st_map(probs_at_obs: np.ndarray, z_obs: np.ndarray, names, p_value: float,
                   *, obs_idx: int = 0, saturated: bool = False,
                   null_median: float | None = None):
    """L-C2ST per-theta calibration map at one observation.

    `probs_at_obs[i]` is the trained classifier's predicted "joint" probability
    d = p / (p + q) on the i-th posterior draw `z_obs[i] ~ q(.|x_o)`. Under local
    calibration it sits at 0.5 everywhere.

    DIRECTION:

        d > 0.5  =>  p > q  =>  q UNDER-populates that region,
        d < 0.5  =>  q > p  =>  q OVER-populates that region.

    So a curve that rises above 0.5 in the TAILS and dips below it in the CORE
    is an OVER-CONFIDENT (too narrow) posterior, which is the dangerous failure;
    the mirror shape is over-dispersion. A monotone tilt across a marginal is a
    bias, pointing towards the side where d is low. The original paper's Figure 4
    colours by the class-0 probability 1 - d, so its verbal convention is the
    mirror of this one.

    The top panel is the distribution of those probabilities (the test statistic
    is its spread away from 0.5, ceiling 0.25); the lower grid is the binned mean
    probability along each parameter axis, i.e. WHERE the miscalibration lives.
    Only 1-D marginals are drawn, so a wrong CORRELATION is not visible here.
    Returns the figure.
    """
    import matplotlib.pyplot as plt

    p = np.asarray(probs_at_obs, dtype=float)
    Z = np.asarray(z_obs, dtype=float)
    d = Z.shape[1]
    names = list(names)
    ncol = min(4, d)
    nrow = 1 + int(np.ceil(d / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.2 * nrow))
    axes = np.atleast_2d(axes)

    # Top row: histogram of d(z, x_o) with the 0.5 calibration line.
    for c in range(ncol):
        axes[0, c].axis("off")
    top = fig.add_subplot(nrow, 1, 1)
    top.hist(p, bins=30, range=(0, 1), color="tab:blue", alpha=0.8)
    top.axvline(0.5, color="k", ls="--", lw=1)
    top.set_xlabel(r"classifier $d(\theta, x_o) = p/(p+q)$    "
                   r"($0.5$ = calibrated; $<0.5$: $q$ has excess mass, "
                   r"$>0.5$: $q$ is missing mass)", fontsize=8)
    top.set_ylabel("count")
    # "not rejected" is deliberately NOT "calibrated": the sufficiency half of
    # the L-C2ST theorem assumes a Bayes-optimal classifier, so a large p-value
    # certifies nothing unless the classifier is known to have power. When the
    # permutation null has saturated it certifies nothing at all, and the title
    # says so instead of printing a reassuring word.
    if saturated:
        flag = "NO POWER: null saturated, verdict meaningless"
    elif p_value < 0.05:
        flag = "REJECTED: locally miscalibrated"
    else:
        flag = "not rejected"
    extra = "" if null_median is None else f", null median={null_median:.3f}/0.25"
    top.set_title(f"L-C2ST obs{obs_idx}: p={p_value:.3f} ({flag}){extra}",
                  fontsize=10)

    # Lower grid: binned mean probability along each parameter axis.
    for j in range(d):
        ax = axes[1 + j // ncol, j % ncol]
        lo, hi = float(Z[:, j].min()), float(Z[:, j].max())
        if hi <= lo:
            ax.axis("off"); continue
        edges = np.linspace(lo, hi, 11)
        idx = np.clip(np.digitize(Z[:, j], edges) - 1, 0, len(edges) - 2)
        mids = 0.5 * (edges[:-1] + edges[1:])
        mean_p = np.array([p[idx == b].mean() if np.any(idx == b) else np.nan for b in range(len(mids))])
        ax.plot(mids, mean_p, marker="o", ms=3, lw=0.8)
        ax.axhline(0.5, color="k", ls=":", lw=0.6)
        ax.set_ylim(0, 1)
        ax.set_xlabel(names[j], fontsize=7)
        ax.tick_params(labelsize=6)
    # Hide any trailing empty axes.
    for j in range(d, ncol * (nrow - 1)):
        axes[1 + j // ncol, j % ncol].axis("off")
    fig.tight_layout()
    return fig


def plot_simulator_check(x: np.ndarray, log_psd_model: np.ndarray | None = None, freqs: np.ndarray | None = None):
    """Plot a single periodogram alongside the model PSD at the same θ."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    if freqs is None:
        freqs = np.arange(x.shape[-1])
    ax.plot(freqs, x, label="log10 periodogram", lw=0.6)
    if log_psd_model is not None:
        ax.plot(freqs, log_psd_model, label="log10 model PSD", lw=1.0, color="tab:orange")
    ax.set_xlabel("coarse bin or frequency [Hz]")
    ax.set_ylabel(r"$\log_{10}$ [PSD]")
    ax.legend()
    return fig
