"""Two stratified diagnostic panels for the segmented layouts, both reference-free.

**Segment-count panel.** Posterior width and coverage as a function of how many of
the `n_seg` chunks are present. It tests the reason gaps are trained for at all: a
network trained only on complete observations is out of distribution with a chunk
missing and will be OVERCONFIDENT there.

The subtlety that makes or breaks it: `gaps.max_run` bounds how many chunks a
TRAINING sample can lose. With `max_run = 3` and 35 chunks the training distribution
covers 32-35 present chunks and NOTHING below 32, so 30 or 25 present chunks is an
EXTRAPOLATION probe where overconfidence is expected and is not a defect. Reporting
those alongside 34 as though they were the same measurement would conflate "handles
a gap it was trained for" with "extrapolates", and only the first is the claim.
`in_distribution` is therefore carried per row.

**Glitch-multiplicity panel**, the quantitative form of the claim that no tractable
likelihood exists at realistic glitch multiplicity. Bins the SBC trials by how many
chunks carried a glitch and reports the rank statistics per bin. It is free: the SBC
pass has already drawn everything, and `DatasetShard.glitch_mask` carries the count.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

__all__ = ["segment_count_panel", "glitch_multiplicity_panel",
           "glitched_chunk_counts"]


def _width_stats(draws: np.ndarray, theta_true: np.ndarray, names: Sequence[str],
                 n_post: int, seed: int) -> dict[str, Any]:
    """Median marginal width, plus the rank statistics, for one stratum."""
    from .rank_stats import (
        combine_pvalues_fisher, rank_statistics, rank_to_uniform,
    )

    ranks = (draws < theta_true[:, None, :]).sum(1)
    u = rank_to_uniform(ranks, n_post, rng=np.random.default_rng(seed))
    per = {names[j]: rank_statistics(u[:, j]) for j in range(len(names))}
    widths = draws.std(1)                                  # (n_trials, p)
    # The WORST single parameter, not just the mean over them: a defect confined
    # to two of 27 coordinates is diluted to nothing by the mean, and the mean is
    # what a stratum row would otherwise be read on. Signed, so the sign still
    # names the direction; "worst" = largest |z|.
    _worst = max(names, key=lambda n: abs(per[n]["var_z"]))
    return {
        "n_trials": int(draws.shape[0]),
        "median_width": {names[j]: float(np.median(widths[:, j]))
                         for j in range(len(names))},
        "mean_var_z": float(np.mean([per[n]["var_z"] for n in names])),
        "worst_var_z": float(per[_worst]["var_z"]),
        "worst_var_param": str(_worst),
        "combined_var_p": combine_pvalues_fisher(per[n]["var"] for n in names),
        "combined_ks_p": combine_pvalues_fisher(per[n]["ks"] for n in names),
        "mean_sd_u": float(np.mean([per[n]["sd_u"] for n in names])),
        "per_param": per,
    }


def segment_count_panel(
    sample_fn: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
    theta_true: np.ndarray,
    x_true: np.ndarray,
    names: Sequence[str],
    *,
    n_present_in_dist: Sequence[int],
    n_present_extrapolation: Sequence[int] = (),
    n_seg: int,
    seg_per_block: int,
    n_post: int = 64,
    n_trials: int = 512,
    seed: int = 0,
) -> dict[str, Any]:
    """Width + coverage vs the number of present chunks.

    `sample_fn(x_masked, presence, n_post) -> (n_post, p)` draws a posterior for one
    already-masked observation. The caller supplies it so this module needs neither
    JAX nor a checkpoint and stays testable.

    The gap is CONTIGUOUS and starts on a noise-block boundary, like the
    boundary-snapped share of the training augmentation
    (`gaps.block_boundary_fraction`) and the designed gapped observation, so the
    masked observations are inside the training distribution rather than a
    third, untested pattern. A gap that would run past the last chunk wraps to
    the first ones, which training never does (it clamps the start); only rows
    with more than `seg_per_block` chunks dropped can wrap.

    Every row carries `in_distribution`. A row with `in_distribution=False` is an
    extrapolation probe: overconfidence there is the EXPECTED result and must not be
    reported as a calibration failure.
    """
    rng = np.random.default_rng(seed)
    n_avail = int(theta_true.shape[0])
    n = min(int(n_trials), n_avail)
    idx = rng.permutation(n_avail)[:n]
    th, xx = np.asarray(theta_true)[idx], np.asarray(x_true)[idx]

    rows: list[dict[str, Any]] = []
    todo = ([(int(v), True) for v in n_present_in_dist]
            + [(int(v), False) for v in n_present_extrapolation])
    for n_present, in_dist in todo:
        n_drop = int(n_seg) - n_present
        if n_drop < 0:
            raise ValueError(f"n_present={n_present} exceeds n_seg={n_seg}")
        draws = np.empty((n, int(n_post), len(names)), dtype=np.float64)
        for t in range(n):
            presence = np.ones(int(n_seg), dtype=bool)
            if n_drop:
                # contiguous, starting on a block boundary; which boundary rotates
                # with the trial so one particular block is not special.
                n_bounds = max(int(n_seg) // int(seg_per_block), 1)
                start = int(seg_per_block) * (t % n_bounds)
                sel = (start + np.arange(n_drop)) % int(n_seg)
                presence[sel] = False
            x_masked = np.asarray(xx[t]).copy()
            # the layout zeroes absent chunks, exactly as the writer does
            x_masked[~presence] = 0.0
            draws[t] = np.asarray(sample_fn(x_masked, presence, int(n_post)))
        st = _width_stats(draws, th, list(names), int(n_post), seed + 11 + n_present)
        st.update(n_present=n_present, n_dropped=n_drop, in_distribution=bool(in_dist))
        rows.append(st)

    # The reference behaviour: information scales with the number of present
    # chunks, so a calibrated posterior's width should grow like sqrt(n_seg / n).
    full = next((r for r in rows if r["n_present"] == int(n_seg)), None)
    for r in rows:
        r["expected_width_ratio"] = float(np.sqrt(int(n_seg) / max(r["n_present"], 1)))
        if full is not None:
            ratios = [r["median_width"][nm] / full["median_width"][nm]
                      for nm in names if full["median_width"][nm] > 0]
            r["measured_width_ratio"] = float(np.median(ratios)) if ratios else float("nan")
            r["width_ratio_over_expected"] = float(
                r["measured_width_ratio"] / r["expected_width_ratio"]
            )
    return {"rows": rows, "n_seg": int(n_seg), "n_post": int(n_post)}


def glitched_chunk_counts(shard_npz: Any, n_trials: int | None = None) -> np.ndarray:
    """Per-sample count of chunks carrying at least one glitch, from a shard.

    On a segmented shard (`glitch_mask` `(n, n_seg, n_max)`) that is the number
    of chunks with an active slot; on an unsegmented one (`(n, n_max)`) it is the
    number of active slots. Returns zeros (not an error) when the shard has no
    `glitch_mask`, which is the glitch-free case: a glitch-free shard must not
    crash the panel. `n_trials` truncates only that zero vector.
    """
    files = getattr(shard_npz, "files", ())
    if "glitch_mask" not in files:
        n = int(np.asarray(shard_npz["theta"]).shape[0])
        return np.zeros(n if n_trials is None else min(n, n_trials), dtype=np.int64)
    gm = np.asarray(shard_npz["glitch_mask"])
    if gm.size == 0:
        n = int(np.asarray(shard_npz["theta"]).shape[0])
        return np.zeros(n if n_trials is None else min(n, n_trials), dtype=np.int64)
    counts = gm.reshape(gm.shape[0], gm.shape[1], -1).any(-1).sum(-1)
    return np.asarray(counts, dtype=np.int64)


def glitch_multiplicity_panel(
    draws: np.ndarray,
    theta_true: np.ndarray,
    names: Sequence[str],
    n_glitched_chunks: np.ndarray,
    *,
    bins: Sequence[Sequence[int]],
    n_post: int,
    seed: int = 0,
    min_trials: int = 32,
) -> dict[str, Any]:
    """Rank statistics and widths, stratified by glitched-chunk count.

    `bins` is a list of inclusive `[lo, hi]` pairs. A bin with fewer than
    `min_trials` members is reported as SKIPPED rather than given a statistic on
    too little data: an under-powered bin that reads "clean" is worse than a
    missing row, because it looks like evidence.

    This panel turns the no-tractable-likelihood claim from an assertion into a
    curve: if the posterior degrades monotonically with multiplicity, that is the
    quantitative statement that the likelihood becomes inaccessible; if it is flat,
    the network is ignoring the glitches and is overconfident.
    """
    draws = np.asarray(draws, dtype=np.float64)
    theta_true = np.asarray(theta_true, dtype=np.float64)
    counts = np.asarray(n_glitched_chunks, dtype=np.int64)
    if not (len(draws) == len(theta_true) == len(counts)):
        raise ValueError(
            f"draws ({len(draws)}), theta_true ({len(theta_true)}) and "
            f"n_glitched_chunks ({len(counts)}) must have equal length"
        )
    rows: list[dict[str, Any]] = []
    for k, (lo, hi) in enumerate(bins):
        sel = (counts >= int(lo)) & (counts <= int(hi))
        rec: dict[str, Any] = {"lo": int(lo), "hi": int(hi),
                               "n_trials": int(sel.sum())}
        if sel.sum() < int(min_trials):
            rec["skipped"] = True
            rec["detail"] = (f"only {int(sel.sum())} trial(s) in [{lo}, {hi}]; "
                             f"need {min_trials}. An under-powered bin that reads "
                             "'clean' is worse than a missing row.")
            rows.append(rec)
            continue
        rec["skipped"] = False
        rec.update(_width_stats(draws[sel], theta_true[sel], list(names),
                                int(n_post), seed + 31 + k))
        rows.append(rec)
    ok = [r for r in rows if not r.get("skipped")]
    out: dict[str, Any] = {"rows": rows, "n_post": int(n_post),
                           "count_histogram": np.bincount(counts).tolist()}
    if len(ok) >= 2:
        base = ok[0]
        for r in ok:
            ratios = [r["median_width"][nm] / base["median_width"][nm]
                      for nm in names if base["median_width"][nm] > 0]
            r["width_ratio_vs_first_bin"] = (float(np.median(ratios)) if ratios
                                             else float("nan"))
        mono = all(ok[i]["width_ratio_vs_first_bin"]
                   <= ok[i + 1]["width_ratio_vs_first_bin"] + 1e-9
                   for i in range(len(ok) - 1))
        out["width_monotone_in_multiplicity"] = bool(mono)
    return out
