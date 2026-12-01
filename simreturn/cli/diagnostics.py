"""End-of-training diagnostics driver: produces the full report bundle.

Run as:

    python -m simreturn.cli.diagnostics --save-dir runs/<run>/checkpoints [--config <train.yaml>]

Or invoked in-process at end of training when `training.diagnostics.enabled` and
`run_after_training` are set.

Produces under `<save_dir>/` (`diagnostics/` becomes `diagnostics/<diag_subdir>/`
when one is given):

    figs/sbc_ranks.png           # per-param rank histograms
    figs/tarp.png                # centred + Lemos random-ref overlay
    figs/corner_obs{i}.png       # per obs (segmented: one per corner group, + panels)
    figs/training_history.png    # final replot
    figs/report.pdf              # summary pages composed from the above
    diagnostics/sbc_ranks.npz, sbc_statistics.json
    diagnostics/tarp_centred.npz, tarp_random_ref.npz, tarp_statistics.json
    diagnostics/posterior_obs{i}.npz    # the draws `cli.compare` scores
    diagnostics/posterior_summary.csv, width_ratio_table.csv
    diagnostics/c2st.csv         # self-guardrail + vs prior always; vs reference if cached
    diagnostics/manifest.json    # checkpoint, sampler, seed, sizes, skipped stages, wall time

and, when enabled: divergences.csv + divergence_matrix.npz, lc2st.csv +
lc2st_obs{i}.npz, segment_panels.json, sweep_summary.npz (shared sweep) and the
appendix figures.

Cached reference posteriors (eryn's `posterior_mcmc_obs{i}.npz`, or a legacy
`ns_obs{i}.npz`; `core.reference_obs` sets where and in which order) are folded
into C2ST + corner overlays *if present*; the driver never launches eryn/dynesty
itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np


# ---------------------------------------------------------------------------
# Obs-bundle ordering
# ---------------------------------------------------------------------------

_OBS_STEM_RE = re.compile(r"^(?:posterior_mcmc_)?obs(\d+)$")


def obs_index_from_path(path: Path | str) -> int:
    """Integer obs index parsed from an obs-bundle filename.

    Accepts `obs<i>.npz` and `posterior_mcmc_obs<i>.npz` stems; raises
    ValueError on anything else. Lives in this import-light module (stdlib +
    numpy only at module scope) so the sim-side writer, the standalone eryn
    CLI and the CPU unit tests can all share it without pulling the full
    simulator module graph.
    """
    m = _OBS_STEM_RE.match(Path(path).stem)
    if m is None:
        raise ValueError(f"not an obs-bundle filename: {path!r}")
    return int(m.group(1))


def sort_obs_files_numeric(paths: Iterable[Path | str]) -> list[Path]:
    """Sort obs-bundle paths by INTEGER obs index.

    Lexicographic `sorted(dir.glob("obs[0-9]*.npz"))` orders
    obs0 < obs1 < obs10 < obs11 < obs12 < obs2 < ..., so a `[:n_obs]` slice
    would select obs{0,1,10,11,12} instead of obs{0..4} (the hand-designed
    presets come first, then the prior draws). Sorting on the parsed integer
    gives the canonical 0..N order.
    """
    return sorted((Path(p) for p in paths), key=obs_index_from_path)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class _SbcCfg:
    # `enabled=False` skips the SBC recomputation; an existing
    # diagnostics/sbc_ranks.npz is reused for the report page if present.
    enabled: bool = True
    n_trials: int = 500
    n_post: int = 300
    # Meant to select the rank statistics computed alongside KS, but NOT READ:
    # every statistic in `inference.rank_stats.STATISTICS` is computed. A one-sided
    # rank-VARIANCE test has far more power than KS against a width error, and it
    # reports the DIRECTION of the miscalibration. KS is always computed and saved
    # under `ks_pvalues`.
    statistic: tuple[str, ...] = ("var", "ks", "chi2", "outer")
    # The JOINT highest-posterior-density coverage rank. Aggregates all p
    # coordinates into one statistic, so its power GROWS with dimension instead of
    # paying a multiple-comparison penalty. Its exact split-half SELF-NULL is
    # saved beside it and MUST be checked before the statistic is interpreted: a
    # construction in which the draws define the metric while the truth does not
    # rejects even a perfect posterior. This flag keeps the SBC draws; the joint
    # block is computed whenever draws are kept (L-C2ST reuse keeps them too).
    radius_statistic: bool = True
    # Parameter families for the Fisher-combined per-family verdict. Empty = derive
    # from the schema's group names.
    families: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass
class _TarpCfg:
    enabled: bool = True
    n_trials: int = 500
    n_post: int = 300


@dataclass
class _SegmentCountCfg:
    """Posterior width and coverage vs the number of PRESENT chunks.

    `n_present` and `n_present_extrapolation` are SEPARATE on purpose. With
    `gaps.max_run = 3` the training distribution covers 32-35 present chunks and
    nothing below, so reporting 30 or 25 in the same column as 34 would conflate
    "handles a gap it was trained for" (a calibration claim) with "extrapolates"
    (where overconfidence is expected and is not a defect). Disabled by default:
    it is the one panel that pays for its own posterior sampling.
    """

    enabled: bool = False
    n_present: tuple[int, ...] = (35, 34, 33, 32)
    n_present_extrapolation: tuple[int, ...] = (30, 25)
    n_trials: int = 512
    n_post: int = 64


@dataclass
class _GlitchMultiplicityCfg:
    """SBC / width stratified by the number of glitched chunks.

    A re-binning of the SBC pass, so it is free, provided that pass kept its
    draws. Bins that fall under `stratified_panels`' minimum trial count are
    reported as SKIPPED rather than scored, because a rank statistic on 12 trials
    is not a measurement and reading one as a pass is worse than having no panel.
    """

    enabled: bool = False
    bins: tuple[tuple[int, int], ...] = ((0, 0), (1, 12), (13, 18), (19, 24), (25, 35))


@dataclass
class _C2stCfg:
    n_samples: int = 2000
    n_folds: int = 5
    # `vs_reference=False` disables ONLY the C2ST-vs-MCMC-reference rows (a
    # direct MCMC-vs-SDE sample test). The reference-free self-guardrail and
    # vs-prior rows, and the MCMC corner OVERLAYS (a plot, not a sample test),
    # are unaffected.
    vs_reference: bool = True


@dataclass
class _CornersCfg:
    #: Draws per observation. This array is saved as `posterior_obs<i>.npz` and
    #: is what `cli.compare` scores against eryn, so it sets the POWER of every
    #: per-observation statistic: the comparison is made at this size (the
    #: smaller cloud), and the C2ST/W1/JSD null widths all fall as 1/sqrt(n). The
    #: per-observation loop's cost is linear in it; the draw is chunked by
    #: `sampler.batch_size`, and the obs0 report-page corner stays capped at 2000
    #: because it is only a plot.
    n_samples: int = 10000


@dataclass
class _DivCfg:
    """KL/JSD cross-checks between simformer and reference posteriors."""
    enabled: bool = True
    k: int = 5       # kNN-KL neighbour count
    bins: int = 50   # per-param JSD histogram bins


@dataclass
class _Lc2stCfg:
    """L-C2ST local calibration test (Linhart et al. 2023).

    `n_cal` is the one knob that must not be cut for speed. The classifier is fit
    on `2 * n_cal` rows against `theta_dim + x_dim` features, and if it can
    memorise them the test keeps its type I error but loses ALL power (both the
    statistic and its permutation null saturate at the 0.25 ceiling; n_cal in the
    low hundreds against ~30 features does this). The diagnostic reports
    `null_median` and a `saturated` flag so a saturated test is visible.
    """
    # TRUE by default. L-C2ST's class-Q sample (one draw theta' ~ q(.|x_i) per test
    # pair) would be expensive to draw from scratch, but the SBC pass draws n_post
    # samples at exactly those x_i, so draw 0 of each SBC trial IS a class-Q sample
    # and `reuse_sbc_draws` hands them over for free. L-C2ST is the only diagnostic
    # here that is at once reference-free, LOCAL to one observation, and a
    # NECESSARY AND SUFFICIENT condition for q(.|x_o) = p(.|x_o); SBC and TARP are
    # necessary only.
    enabled: bool = True
    # Take class Q from the SBC pass instead of resampling. If the SBC pass kept no
    # draws, L-C2ST is SKIPPED (recorded in the manifest); set this false to opt in
    # to fresh sampling (`n_cal` posterior draws, the expensive path).
    reuse_sbc_draws: bool = True
    n_cal: int = 2048
    n_obs_draws: int = 400  # reuse the corner posterior if already drawn
    n_null: int = 100
    x_dim: int = 16
    use_embedder: bool = True
    max_obs: int = 16       # cap how many reference obs L-C2ST runs on


@dataclass
class DiagnosticsConfig:
    """End-of-training driver options. Each sub-block tunes one diagnostic.

    `use_reference_if_present` means *exactly* "look for a cached reference
    posterior (`core.reference_obs.load_reference_posterior_samples`), fold it in
    if found, else skip silently". There is no knob to launch eryn/dynesty.
    """
    enabled: bool = False
    run_after_training: bool = True
    n_obs: int = 5
    sbc: _SbcCfg = field(default_factory=_SbcCfg)
    tarp: _TarpCfg = field(default_factory=_TarpCfg)
    c2st: _C2stCfg = field(default_factory=_C2stCfg)
    corners: _CornersCfg = field(default_factory=_CornersCfg)
    divergences: _DivCfg = field(default_factory=_DivCfg)
    lc2st: _Lc2stCfg = field(default_factory=_Lc2stCfg)
    segment_count_panel: _SegmentCountCfg = field(default_factory=_SegmentCountCfg)
    glitch_multiplicity_panel: _GlitchMultiplicityCfg = field(
        default_factory=_GlitchMultiplicityCfg)
    save_report_pdf: bool = True
    use_reference_if_present: bool = True

    # Appendix pages, appended to report.pdf when enabled (off by default).
    forward_process_plot: bool = False
    attention_mask_preview: bool = False

    # The SBC/TARP sweep route for the in-process `run_after_training` call (the
    # argparse front end has its own flags). "legacy" (the default) draws SBC and
    # TARP in two separate loops; "shared" draws once through the batched sweep
    # (`inference.sweep`) and reduces the same draws into both, which for a run
    # that diagnoses itself inside its own job can decide whether the suite
    # finishes before the partition cap.
    sweep_mode: str = "legacy"       # "legacy" | "shared"
    obs_chunk: int = 32              # vmap width AND global block size of the sweep


def parse_diagnostics_config(block: dict | None) -> DiagnosticsConfig:
    if not block:
        return DiagnosticsConfig()

    def _sub(name: str, factory):
        v = block.get(name)
        if isinstance(v, dict):
            return factory(**{k: v[k] for k in factory.__dataclass_fields__ if k in v})
        # Bare-bool convenience: `divergences: false` == `divergences: {enabled: false}`.
        if isinstance(v, bool) and "enabled" in factory.__dataclass_fields__:
            return factory(enabled=v)
        return factory()

    return DiagnosticsConfig(
        enabled=bool(block.get("enabled", False)),
        run_after_training=bool(block.get("run_after_training", True)),
        n_obs=int(block.get("n_obs", 5)),
        sbc=_sub("sbc", _SbcCfg),
        tarp=_sub("tarp", _TarpCfg),
        c2st=_sub("c2st", _C2stCfg),
        corners=_sub("corners", _CornersCfg),
        divergences=_sub("divergences", _DivCfg),
        lc2st=_sub("lc2st", _Lc2stCfg),
        segment_count_panel=_sub("segment_count_panel", _SegmentCountCfg),
        glitch_multiplicity_panel=_sub("glitch_multiplicity_panel",
                                       _GlitchMultiplicityCfg),
        save_report_pdf=bool(block.get("save_report_pdf", True)),
        use_reference_if_present=bool(block.get("use_reference_if_present", True)),
        forward_process_plot=bool(block.get("forward_process_plot", False)),
        attention_mask_preview=bool(block.get("attention_mask_preview", False)),
        sweep_mode=str(block.get("sweep_mode", "legacy")),
        obs_chunk=int(block.get("obs_chunk", 32)),
    )


# ---------------------------------------------------------------------------
# Cached-pair SBC + TARP (no `task.simulate`: the simformer-env constraint)
# ---------------------------------------------------------------------------

class _SkipLc2st(Exception):
    """Internal: L-C2ST was skipped for a reason already printed and recorded."""


def _sbc_cached(
    ckpt: Any, theta_true: np.ndarray, x_true: np.ndarray,
    *, n_post: int, seed: int = 0, keep_draws: bool = False,
    trial_offset: int = 0, statistics: bool = True,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SBC ranks against cached pairs, like `inference.sbi_checks.compute_rank_statistics`.

    The ranks are the same; the KS p-values come from randomised ranks
    (`inference.rank_stats.rank_to_uniform`), not from `ranks / n_post`.

    Returns `(ranks, ks_p_values)`, plus `draws` when `keep_draws`: `ranks` is
    `(n, theta_dim)` int, `ks_p_values` is `(theta_dim,)` per-param uniformity
    p-values and `draws` is `(n, n_post, theta_dim)` float32.

    `trial_offset` is the GLOBAL index of `theta_true[0]` within the sweep, so a
    CHUNKED sweep (several jobs, each a slice of the trials) keys its per-trial
    `PRNGKey` on the global index and therefore draws exactly the posteriors a
    single-job sweep would (`simreturn.cli.diag_chunk`). The default 0 is the
    single-job sweep.

    `statistics=False` returns `ks_p_values` as an all-NaN array of the right
    shape and skips the per-parameter KS pass. A chunk must not compute them:
    `rank_to_uniform` randomises from ONE `default_rng(seed + 1)` stream over the
    whole rank matrix, so the only correct place to compute any rank statistic is
    the merge, from the concatenated ranks.
    """
    import jax
    from scipy.stats import kstest

    from ..inference.sampling import sample_posterior
    from ..training.config import sampler_config_from_dict

    sampler_cfg = sampler_config_from_dict((ckpt.training_config or {}).get("sampler"))
    schema = ckpt.simulation_metadata.schema
    n_trials = int(theta_true.shape[0])
    ranks = np.empty((n_trials, schema.theta_dim), dtype=np.int64)
    # The joint radius statistic needs the DRAWS, not just their ranks, and
    # re-sampling for it would double the cost of the most expensive diagnostic in
    # the suite. `keep_draws` retains them: n_trials x n_post x theta_dim float32,
    # which at 4096 x 64 x 27 is 28 MB.
    draws = (np.empty((n_trials, int(n_post), schema.theta_dim), dtype=np.float32)
             if keep_draws else None)
    for t in range(n_trials):
        key = jax.random.PRNGKey(seed + 17 + trial_offset + t)
        ps = sample_posterior(
            ckpt, x_obs=x_true[t], n_samples=int(n_post),
            sampling_method=sampler_cfg.method,
            num_steps=int(sampler_cfg.num_steps),
            sampling_batch_size=int(sampler_cfg.batch_size),
            rng=key,
            **dict(sampler_cfg.extras),
        )
        for j in range(schema.theta_dim):
            ranks[t, j] = int((ps.theta[:, j] < theta_true[t, j]).sum())
        if draws is not None:
            draws[t] = np.asarray(ps.theta[: int(n_post)], dtype=np.float32)

    # Shared with the trainer's mini-SBC probe via `inference.rank_stats`; see the
    # note there for why plain `ranks / n_post` is not used.
    from ..inference.rank_stats import rank_statistics, rank_to_uniform

    if statistics:
        u = rank_to_uniform(ranks, n_post, rng=np.random.default_rng(seed + 1))
        ks = np.empty(schema.theta_dim, dtype=np.float64)
        for j in range(schema.theta_dim):
            ks[j] = rank_statistics(u[:, j])["ks"]
    else:
        ks = np.full(schema.theta_dim, np.nan, dtype=np.float64)
    return (ranks, ks, draws) if keep_draws else (ranks, ks)


def _sbc_extra_statistics(
    ranks: np.ndarray, n_post: int, names: list[str], *, schema: Any,
    seed: int = 0, families: dict[str, Any] | None = None,
    theta_true: np.ndarray | None = None, draws: np.ndarray | None = None,
) -> dict[str, Any]:
    """Every rank statistic from already-computed SBC ranks. No extra sampling.

    Returns `{"arrays": ..., "json": ...}`: the arrays go into `sbc_ranks.npz`
    beside the existing keys, the json into `sbc_statistics.json`.

    Families default to the schema's own `group` field, which keeps the verdict
    readable at high theta dimension: a per-parameter table with a Bonferroni
    threshold hides a coherent family-wide effect.
    """
    from ..inference.rank_stats import (
        STATISTICS, family_statistics, rank_statistics, rank_to_uniform,
    )

    u = rank_to_uniform(ranks, n_post, rng=np.random.default_rng(seed + 1))
    # `n_post` switches on the EFFECT SIZE (`c_hat` +- SE). At large trial counts
    # `var_z` rejects the null for a width error of a percent or two, so a p-value
    # is not the reportable quantity; the width factor with an interval is.
    per = {names[j]: rank_statistics(u[:, j], n_post=int(n_post))
           for j in range(len(names))}
    if families is None:
        families = {}
        for spec in schema.specs:
            families.setdefault(str(getattr(spec, "group", "all")), []).append(spec.name)
    fam = family_statistics(per, families)

    arrays: dict[str, np.ndarray] = {"u_randomised": u}
    for stat in STATISTICS:
        arrays[f"{stat}_pvalues"] = np.array([per[n][stat] for n in names])
    for z in ("var_z", "outer_z"):
        arrays[f"{z}_values"] = np.array([per[n][z] for n in names])

    out_json: dict[str, Any] = {
        "n_trials": int(ranks.shape[0]), "n_post": int(n_post),
        "per_param": per, "per_family": fam,
    }
    # The joint statistic, and its self-null. The self-null is NOT optional
    # reporting: it is the only thing that distinguishes "the posterior is
    # miscalibrated" from "the statistic is biased".
    if draws is not None and theta_true is not None:
        out_json["joint"] = _joint_statistics(
            np.asarray(theta_true, dtype=np.float64),
            np.asarray(draws, dtype=np.float64),
            arrays=arrays, seed=seed,
        )
        # Back-compatible keys: older bundles carry `radius` / `radius_self_null`
        # and their readers expect the keys, so the pooled ordering keeps writing
        # them.
        pooled = out_json["joint"].get("pooled") or {}
        if "stats" in pooled:
            out_json["radius"] = pooled["stats"]
            out_json["radius_self_null"] = pooled["self_null"]
        elif "error" in pooled:
            out_json["radius_error"] = pooled["error"]
    return {"arrays": arrays, "json": out_json}


#: The three joint orderings, and why each is here. See
#: `inference.rank_stats.joint_ranks`.
JOINT_KINDS: tuple[str, ...] = ("pooled", "per_trial", "knn")


def _joint_statistics(
    theta_true: np.ndarray, draws: np.ndarray, *, arrays: dict, seed: int,
) -> dict[str, Any]:
    """Every joint rank statistic, its self-null, its ECP curve and its EFFECT SIZE.

    THE EFFECT SIZE IS BUILT ON THE MEAN, not the variance, and that is the
    opposite of both the marginal SBC statistic and TARP's DRP rank. The reason
    is structural rather than empirical: a marginal rank deforms SYMMETRICALLY
    under a width error, so its mean is pinned at 1/2 and only the variance moves
    (Talts et al. 2018's U/inverted-U shapes; Modrak et al. 2025 propose FOLDED
    ranks for exactly this). A joint radius/density rank is one-sided, so a
    too-wide posterior pushes the truth systematically inward and the mean moves
    at first order.

    That is also the reading the coverage literature already uses: Hermans et al.
    2021 (arXiv:2110.06581) define expected coverage on the HPD region
    `{theta: p(theta|x) >= gamma}` and call an estimator conservative when its
    curve lies ABOVE the diagonal, which is exactly `mean(u) < 1/2` here.

    The ECP curve is the primary object and `c_hat` is a summary of it, not the
    other way round: the width-factor inversion is a model (an isotropic width
    error), while the curve is just the data.
    """
    from ..inference.rank_stats import (
        joint_mean_calibration, joint_ranks, rank_statistics,
    )

    n_trials, n_post, p = draws.shape
    alphas = np.linspace(0.0, 1.0, 21)
    # sigma_frac sets the calibration's operating point and is MEASURED from the
    # sweep itself, via the exact variance decomposition
    #     Var(theta) = Var(E[theta|x]) + E[Var(theta|x)]
    # so  sigma_prior^2 = sd(posterior means)^2 + sigma_post^2
    # over the prior-predictive, which these trials ARE. That needs no prior
    # bounds and is exact for any prior shape, where the box sd
    # `(hi - lo)/sqrt(12)` is exact only for a uniform prior (it overstates a
    # clipped normal's sd two to three times) and needs the schema.
    post_sd_j = np.median(draws.std(axis=1, ddof=1), axis=0)
    mean_sd_j = draws.mean(axis=1).std(axis=0, ddof=1)
    frac_j = post_sd_j / np.sqrt(mean_sd_j ** 2 + post_sd_j ** 2)
    sigma_frac = float(np.clip(np.median(frac_j[np.isfinite(frac_j)]), 1e-3, 0.95))

    out: dict[str, Any] = {"n_trials": int(n_trials), "n_post": int(n_post),
                           "theta_dim": int(p), "sigma_frac": sigma_frac,
                           "alphas": alphas.tolist()}
    for k_i, kind in enumerate(JOINT_KINDS):
        try:
            u, un = joint_ranks(theta_true, draws, kind=kind,
                                rng=np.random.default_rng(seed + 2 + 100 * k_i))
        except ValueError as exc:
            # per_trial refuses when the centre half cannot support a p x p
            # covariance. That is a REFUSAL, not a fallback: silently dropping to
            # the pooled metric would report a different statistic under this
            # key. It is recorded and the other orderings still run.
            out[kind] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        arrays[f"joint_u_{kind}"] = u
        arrays[f"joint_u_self_null_{kind}"] = un
        st, sn = rank_statistics(u), rank_statistics(un)
        ecp = np.array([float((u <= a).mean()) for a in alphas])
        ecp_null = np.array([float((un <= a).mean()) for a in alphas])
        rec: dict[str, Any] = {
            "stats": st, "self_null": sn,
            "ecp": ecp.tolist(), "ecp_self_null": ecp_null.tolist(),
            # Hermans et al.'s sign convention, stated so the table is readable
            # without the paper: ECP above the diagonal = CONSERVATIVE.
            "ecp_minus_alpha_mean": float(np.mean(ecp - alphas)),
            "mean_u": float(u.mean()),
            "mean_u_null": 0.5,
            "mean_u_null_sd": float(np.sqrt(1.0 / (12.0 * n_trials))),
            "self_null_usable": bool(sn["ks"] > 0.01),
        }
        rec["mean_z"] = float((rec["mean_u"] - 0.5) / rec["mean_u_null_sd"])
        try:
            cal = joint_mean_calibration(p, n_post, sigma_frac, kind=kind,
                                         seed=seed + 3 + 100 * k_i)
            # mean(u) DECREASES with c, so sort ascending for np.interp.
            rec["c_hat"] = float(np.interp(rec["mean_u"], cal["mean_sorted"],
                                           cal["c_sorted"]))
            g = np.gradient(cal["mean_grid"], cal["c_grid"])
            slope = float(np.interp(rec["c_hat"], cal["c_grid"], g))
            rec["c_hat_se"] = (float(rec["mean_u_null_sd"] / abs(slope))
                               if slope else float("nan"))
            rec["calibration"] = {
                "c_grid": cal["c_grid"].tolist(),
                "mean_grid": cal["mean_grid"].tolist(),
                "null_anchor_shift": float(cal["null_anchor_shift"]),
                "n_mc": int(cal["n_mc"]),
            }
        except Exception as exc:  # noqa: BLE001
            rec["c_hat_error"] = f"{type(exc).__name__}: {exc}"
        out[kind] = rec
    return out


def _print_joint_verdict(joint: dict[str, Any]) -> None:
    """The joint block. SELF-NULLS FIRST: a failing one means DISCARD, not 'bad'."""
    if not joint:
        return
    print(f"[diag] JOINT rank statistics at n_trials={joint.get('n_trials')}, "
          f"n_post={joint.get('n_post')}, sigma_post/sigma_prior="
          f"{joint.get('sigma_frac', float('nan')):.3f}", flush=True)
    print("[diag]   (c_hat > 1 = too BROAD = ECP above the diagonal = "
          "CONSERVATIVE, Hermans et al. 2021)", flush=True)
    print(f"[diag]   {'ordering':>10} {'mean u':>8} {'mean z':>9} "
          f"{'c_hat':>17} {'ECP-alpha':>10}   self-null", flush=True)
    for kind in JOINT_KINDS:
        rec = joint.get(kind)
        if not rec:
            continue
        if "error" in rec:
            print(f"[diag]   {kind:>10}  UNAVAILABLE: {rec['error']}", flush=True)
            continue
        ch = (f"{rec['c_hat']:.4f}+-{rec['c_hat_se']:.4f}" if "c_hat" in rec
              else "n/a")
        sn = ("OK" if rec["self_null_usable"]
              else f"FAILED (KS {rec['self_null']['ks']:.1e}) -> DISCARD THIS ROW")
        print(f"[diag]   {kind:>10} {rec['mean_u']:8.4f} {rec['mean_z']:+9.1f} "
              f"{ch:>17} {rec['ecp_minus_alpha_mean']:+10.4f}   {sn}", flush=True)


def _print_sbc_verdict(stats: dict[str, Any], names: list[str]) -> None:
    """One readable block, because a per-parameter p-value table is not a verdict.

    `var_z < 0` means the ranks are concentrated in the middle, i.e. the posterior
    is OVER-dispersed; `> 0` means UNDER-dispersed (overconfident). The direction
    is the actionable half and a two-sided KS cannot report it.
    """
    fam = stats.get("per_family") or {}
    if not fam:
        return
    print(f"[diag] SBC verdict at n_trials={stats['n_trials']}, "
          f"n_post={stats['n_post']} (var_z < 0 = OVER-dispersed):", flush=True)
    print(f"[diag]   {'family':>22} {'n':>3} {'KS':>10} {'var':>10} "
          f"{'mean var z':>11} {'c_hat':>16}   call", flush=True)
    for name, rec in sorted(fam.items(), key=lambda kv: kv[1].get("var", 1.0)):
        z = rec.get("mean_var_z", float("nan"))
        call = ("OVER-dispersed" if rec.get("var", 1.0) < 0.05 and z < 0 else
                "UNDER-dispersed" if rec.get("var", 0.0) > 0.95 and z > 0 else
                "flagged (shape)" if min(rec.get("ks", 1.0),
                                         rec.get("chi2", 1.0)) < 0.05 else "clean")
        ch = (f"{rec['c_hat']:.4f}+-{rec['c_hat_se_indep']:.4f}"
              if "c_hat" in rec else "n/a")
        print(f"[diag]   {name:>22} {int(rec['n_params']):>3} {rec.get('ks', float('nan')):10.3e} "
              f"{rec.get('var', float('nan')):10.3e} {z:11.2f} {ch:>16}   {call}",
              flush=True)
    _print_joint_verdict(stats.get("joint") or {})


def _tarp_refs_and_jitter(
    schema: Any, n_trials: int, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every rng-derived input of a TARP sweep, in the MONOLITHIC stream order.

    Split out of `_tarp_cached` so a CHUNKED sweep (several jobs, each doing a
    slice of the trials) reproduces the single-job result bit-for-bit. Three
    things are drawn from one `default_rng(seed + 999)` stream, and the order is
    load-bearing:

      1. `n_trials` prior reference points (`sample_prior` consumes the stream
         COLUMN-BLOCK-wise, one block of `n_trials` per parameter, so a chunk
         must draw the full length and slice it, never draw only its own slice);
      2. one jitter per trial for the random-reference credibility value;
      3. one jitter per trial for the centred credibility value.

    `rng.random(n)` returns exactly the same n doubles as n scalar `rng.random()`
    calls, so drawing (2) and (3) as vectors gives the same stream as drawing (2)
    once per trial inside the trial loop and (3) in a second loop.
    `tests/test_diag_chunk_parity.py` asserts that, and it is the only reason a
    chunked sweep can be called the same measurement.

    A chunk gets its slice of all three arrays and never touches the rng again.
    """
    from ..core.priors import sample_prior

    rng = np.random.default_rng(seed + 999)
    theta_refs = sample_prior(schema, int(n_trials), rng).astype(np.float32)
    jitter_random_ref = rng.random(int(n_trials))
    jitter_centred = rng.random(int(n_trials))
    return theta_refs, jitter_random_ref, jitter_centred


def _tarp_trial_counts(
    ckpt: Any, theta_true: np.ndarray, x_true: np.ndarray, theta_refs: np.ndarray,
    *, n_post: int, seed: int = 0, trial_offset: int = 0,
) -> dict[str, np.ndarray]:
    """The SAMPLING half of a TARP sweep: per-trial integer counts, no rng.

    One `sample_posterior` call per trial, which is the entire cost of the
    diagnostic (seconds per call, flat in `n_post`). Everything returned is an
    exact integer count, so the reduction that turns counts into credibility
    values can happen anywhere later: in this process for a single-job sweep, or
    in a merge job for a chunked one.

    `trial_offset` is the GLOBAL index of `theta_true[0]` within the sweep. The
    per-trial `PRNGKey` is keyed on the global index, so trial 3000 draws the
    same posterior whether it ran in a monolithic sweep or as element 24 of
    chunk 6.
    """
    import jax

    from ..inference.sampling import sample_posterior
    from ..training.config import sampler_config_from_dict

    sampler_cfg = sampler_config_from_dict((ckpt.training_config or {}).get("sampler"))
    schema = ckpt.simulation_metadata.schema
    n = int(theta_true.shape[0])
    theta_true_n = np.asarray(schema.normalize(theta_true.astype(np.float32)))
    theta_refs_n = np.asarray(schema.normalize(np.asarray(theta_refs, dtype=np.float32)))

    centred_count = np.empty(n, dtype=np.int64)
    centred_size = np.empty(n, dtype=np.int64)
    random_ref_count = np.empty(n, dtype=np.int64)

    for t in range(n):
        key = jax.random.PRNGKey(seed + 47 + trial_offset + t)
        ps = sample_posterior(
            ckpt, x_obs=x_true[t], n_samples=int(n_post),
            sampling_method=sampler_cfg.method,
            num_steps=int(sampler_cfg.num_steps),
            sampling_batch_size=int(sampler_cfg.batch_size),
            rng=key,
            **dict(sampler_cfg.extras),
        )
        # Centred (posterior-mean) coverage in physical space, SPLIT-HALF.
        #
        # The mean must come from draws that are NOT the ones the truth is ranked
        # against. Taking both from the same draws deflates the draws' distances
        # toward a centre they helped define while leaving the truth's alone, so the
        # truth ranks outward and the coverage reads LOW by ~1/n_post. Same defect
        # class as the joint radius statistic's self-reference.
        post = ps.theta
        half = max(int(n_post) // 2, 1)
        mean = post[:half].mean(axis=0)
        d_true_c = float(np.linalg.norm(theta_true[t] - mean))
        d_post_c = np.linalg.norm(post[half:] - mean[None, :], axis=-1)
        centred_count[t] = int((d_post_c < d_true_c).sum())
        centred_size[t] = int(d_post_c.size)

        # Lemos random-ref coverage in normalised space. The RANDOMISATION of the
        # count happens in `_tarp_reduce`; see there for why the raw lattice
        # cannot be KS-tested.
        post_n = np.asarray(schema.normalize(post.astype(np.float32)))
        d_post = np.linalg.norm(post_n - theta_refs_n[t][None, :], axis=-1)
        d_true = float(np.linalg.norm(theta_true_n[t] - theta_refs_n[t]))
        random_ref_count[t] = int((d_post < d_true).sum())

    return {
        "centred_count": centred_count,
        "centred_size": centred_size,
        "random_ref_count": random_ref_count,
    }


def _tarp_reduce(
    counts: dict[str, np.ndarray],
    jitter_random_ref: np.ndarray, jitter_centred: np.ndarray,
    *, n_post: int, alphas: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Counts + jitter -> credibility values -> the two coverage curves. No sampling.

    RANDOMISED, both variants: the raw `mean(d_post < d_true)` is a lattice of
    n_post+1 values, and a KS test against a CONTINUOUS uniform sees the lattice
    and rejects once the KS critical value drops below the lattice step (at 6144
    trials the critical value is 0.0174 against a step of 1/64 = 0.0156). Same
    defect class as `rank / n_post` in SBC. `tests/test_tarp_construction.py` is
    the guard.
    """
    alphas = np.linspace(0.0, 1.0, 21) if alphas is None else np.asarray(alphas)
    rr_count = np.asarray(counts["random_ref_count"], dtype=np.float64)
    c_count = np.asarray(counts["centred_count"], dtype=np.float64)
    c_size = np.asarray(counts["centred_size"], dtype=np.float64)

    random_ref_ranks = (rr_count + np.asarray(jitter_random_ref)) / (int(n_post) + 1.0)
    centred_ranks = (c_count + np.asarray(jitter_centred)) / (c_size + 1.0)

    coverage_centred = np.array(
        [float((centred_ranks < a).mean()) for a in alphas], dtype=np.float64
    )
    coverage_random_ref = np.zeros_like(alphas, dtype=np.float64)
    for i, a in enumerate(alphas):
        coverage_random_ref[i] = float(np.mean(random_ref_ranks <= float(a)))

    return {
        "alphas": alphas,
        "coverage_centred": coverage_centred,
        "coverage_random_ref": coverage_random_ref,
        "random_ref_ranks": random_ref_ranks,
        # Both credibility arrays, so a downstream test can KS them directly. They
        # are already randomised, so a KS against the continuous uniform is valid.
        "centred_ranks": centred_ranks,
    }


def _tarp_cached(
    ckpt: Any, theta_true: np.ndarray, x_true: np.ndarray,
    *, n_post: int, seed: int = 0, alphas: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Both TARP variants from the same posterior sweep: cached-pair edition.

    Returns a dict with `alphas`, `coverage_centred`, `coverage_random_ref`,
    plus the randomised credibility arrays (`random_ref_ranks`, `centred_ranks`).

    Composition of the three pieces above, kept as the single-job entry point. A
    chunked sweep calls the pieces directly (see `simreturn.cli.diag_chunk`).
    """
    schema = ckpt.simulation_metadata.schema
    n_trials = int(theta_true.shape[0])
    theta_refs, jit_rr, jit_c = _tarp_refs_and_jitter(schema, n_trials, seed)
    counts = _tarp_trial_counts(
        ckpt, theta_true, x_true, theta_refs,
        n_post=n_post, seed=seed, trial_offset=0,
    )
    return _tarp_reduce(counts, jit_rr, jit_c, n_post=n_post, alphas=alphas)


# ---------------------------------------------------------------------------
# C2ST: RandomForest k-fold AUROC
# ---------------------------------------------------------------------------

def _c2st_auroc(
    samples_a: np.ndarray, samples_b: np.ndarray,
    *, n_folds: int = 5, seed: int = 42, n_max: int | None = None,
) -> dict[str, float]:
    """Hardened C2ST AUROC (thin wrapper over `inference.sample_compare`).

    AUROC ~ 0.5 means indistinguishable. `sample_compare.c2st_auroc`
    random-subsamples both sets to a common size (the first rows of a
    chain-ordered eryn posterior are a clustered, autocorrelated head that a
    classifier separates even when the posteriors agree) and standardises inside
    each CV fold; see its docstring.
    """
    from ..inference.sample_compare import c2st_auroc

    return c2st_auroc(samples_a, samples_b, n_folds=n_folds, seed=seed, n_max=n_max)


# ---------------------------------------------------------------------------
# Driver helpers
# ---------------------------------------------------------------------------

def _find_checkpoint(save_dir: Path, name: str | None = None) -> Path:
    """Priority: checkpoint_best.pkl > checkpoint_final.pkl > checkpoint_latest.pkl
    > the last `checkpoint_step*.pkl`.

    `name` pins one file instead. Pin `checkpoint_final.pkl` to compare runs:
    `checkpoint_best` is selected on the EMA val loss, which does not track
    posterior quality through an anneal (the DSM val loss can rise while the
    posterior width keeps improving to the last step), so `best` lands at a
    different fraction of the schedule in every run.
    """
    if name:
        p = save_dir / name
        if not p.exists():
            raise FileNotFoundError(f"--checkpoint {name}: no such file under {save_dir}")
        return p
    for name_ in ("checkpoint_best.pkl", "checkpoint_final.pkl", "checkpoint_latest.pkl"):
        p = save_dir / name_
        if p.exists():
            return p
    steps = sorted(save_dir.glob("checkpoint_step*.pkl"))
    if steps:
        return steps[-1]
    raise FileNotFoundError(f"No checkpoint*.pkl found in {save_dir}")


def tarp_statistics(
    tarp: dict[str, np.ndarray], *, n_post: int, theta_dim: int,
    sigma_frac: float | None = None, seed: int = 0,
) -> dict[str, Any]:
    """TARP with a NULL, not just a coverage curve.

    `_tarp_reduce` already randomises both credibility arrays, so they are exactly
    uniform under H0 and every statistic in `rank_stats.rank_statistics` applies
    directly, including `Var`, whose null is exactly 1/12 with sd
    `sqrt(1/(180 n))`. That matters because the signed coverage area is
    FIRST-ORDER BLIND to a width error at the informativeness these posteriors
    have (posterior sd a few percent of the prior's), while the rank variance is
    not.

    The area is still reported, with its own null, but labelled low-power rather
    than left to be read as if it were a test.

    `sigma_frac` (the posterior sd as a fraction of the prior sd, measured from
    the same sweep) switches on the model-based `Var -> c` calibration. Without it
    the variance is reported with its exact null and no width factor, which is the
    honest fallback.
    """
    from ..inference.rank_stats import drp_var_calibration, rank_statistics

    alphas = np.asarray(tarp["alphas"], dtype=np.float64)
    out: dict[str, Any] = {"n_post": int(n_post), "theta_dim": int(theta_dim)}
    if sigma_frac is not None:
        out["sigma_frac"] = float(sigma_frac)

    cal = None
    if sigma_frac is not None and np.isfinite(sigma_frac) and 0.0 < sigma_frac < 1.0:
        cal = drp_var_calibration(int(theta_dim), int(n_post), float(sigma_frac),
                                  seed=int(seed))
        out["calibration"] = {
            "c_grid": cal["c_grid"].tolist(),
            "var_grid": cal["var_grid"].tolist(),
            "var_grid_raw": cal["var_grid_raw"].tolist(),
            "n_mc": int(cal["n_mc"]), "smooth_deg": int(cal["smooth_deg"]),
            "null_anchor_shift": float(cal["null_anchor_shift"]),
            "smooth_residual_sd": float(cal["smooth_residual_sd"]),
        }

    for label, key, cov_key in (("random_ref", "random_ref_ranks", "coverage_random_ref"),
                                ("centred", "centred_ranks", "coverage_centred")):
        u = np.asarray(tarp[key], dtype=np.float64).reshape(-1)
        # `n_post` is passed for `var_u`; the SBC width inversion it also computes
        # is a MARGINAL-Gaussian map and does not apply to a joint DRP rank, so it
        # is dropped here rather than left to be misread.
        rec = dict(rank_statistics(u, n_post=int(n_post)))
        rec.pop("c_hat", None)
        rec.pop("c_hat_se", None)
        rec.pop("c_hat_se_null", None)
        n = u.size
        # The signed area, with a null. sd(area) follows from the coverage curve
        # being an ECDF: var of the trapezoid of (F_n(a) - a) over a uniform grid.
        cov = np.asarray(tarp[cov_key], dtype=np.float64)
        exc = cov - alphas
        rec["area"] = float(np.sum(0.5 * (exc[1:] + exc[:-1]) * np.diff(alphas)))
        rec["area_null_sd"] = float(_area_null_sd(alphas, n))
        rec["area_z"] = float(rec["area"] / rec["area_null_sd"]) if rec["area_null_sd"] \
            else float("nan")
        rec["area_note"] = ("FIRST-ORDER BLIND to a width error at this "
                            "informativeness; read `var_z`, not this")
        rec["excess_at_0.5"] = float(np.interp(0.5, alphas, cov) - 0.5)
        rec["excess_at_0.9"] = float(np.interp(0.9, alphas, cov) - 0.9)
        rec["var_null"] = 1.0 / 12.0
        rec["var_null_sd"] = float(np.sqrt(1.0 / (180.0 * n)))
        if cal is not None:
            rec["c_hat_drp"] = float(np.interp(float(u.var()),
                                               cal["var_sorted"], cal["c_sorted"]))
            # SE by propagating the null sd through the local calibration slope.
            g = np.gradient(cal["var_grid"], cal["c_grid"])
            slope = float(np.interp(rec["c_hat_drp"], cal["c_grid"], g))
            rec["c_hat_drp_se"] = float(rec["var_null_sd"] / abs(slope)) if slope \
                else float("nan")
        out[label] = rec
    return out


def _ks_from_ranks(ranks: np.ndarray, n_post: int, seed: int) -> np.ndarray:
    """Per-parameter KS p-values, keyed exactly as `_sbc_cached` keys them.

    Split out so the shared-sweep branch produces byte-identical `ks_pvalues` to
    the legacy loop given the same ranks; `run_diagnostics` asserts that this
    and `_sbc_extra_statistics` agree, and that assertion is worth keeping.
    """
    from ..inference.rank_stats import rank_statistics, rank_to_uniform

    u = rank_to_uniform(ranks, n_post, rng=np.random.default_rng(seed + 1))
    return np.array([rank_statistics(u[:, j])["ks"] for j in range(u.shape[1])],
                    dtype=np.float64)


def _sigma_frac_from_sweep(shared: dict | None, schema: Any) -> float | None:
    """Median posterior sd as a fraction of the PRIOR sd, over the sweep.

    This is the `s` that decides how sensitive TARP's DRP rank is, so measuring it
    from the sweep is what keeps the `Var -> c` calibration from being an
    assumption. Returns None when there is no sweep to measure it from, in which
    case `tarp_statistics` reports the variance with its exact null and no width
    factor.
    """
    if shared is None or "post_sd" not in shared:
        return None
    from ..core.priors import prior_bounds_array

    b = prior_bounds_array(schema)
    # Prior sd per coordinate, as the box sd (hi-lo)/sqrt(12). Uniform boxes
    # dominate the schemas here; for a truncated normal the bounds are the clip at
    # 4-5 scales, so the box sd overstates it two to three times (the median over
    # coordinates moves much less). It only sets the calibration's operating
    # point, which the statistic is not sensitive to at the second decimal.
    span = np.asarray(b[:, 1] - b[:, 0], dtype=np.float64)
    prior_sd = span / np.sqrt(12.0)
    frac = np.median(np.asarray(shared["post_sd"], dtype=np.float64) / prior_sd[None, :])
    return float(np.clip(frac, 1e-3, 0.95))


def _save_sweep_arrays(
    diag_dir: Path, shared: dict, idx: np.ndarray, theta_true: np.ndarray,
    names: list[str], *, n_post: int, save_draws: bool = False,
) -> None:
    """`sweep_summary.npz`: the POPULATION width table, and everything to redo it.

    `post_sd` over the full sweep turns a comparison between runs into a paired
    population measurement: runs that share a test shard have IDENTICAL test
    theta, so a per-parameter width ratio between two runs is paired at theta
    even though the data realisations differ. It costs nothing: the draws are
    already in memory. `save_draws` also writes every draw to `sweep_draws.npz`.
    """
    payload = {
        "test_idx": np.asarray(idx, dtype=np.int64),
        "theta_true": np.asarray(theta_true, dtype=np.float32),
        "post_mean": np.asarray(shared["post_mean"], dtype=np.float32),
        "post_sd": np.asarray(shared["post_sd"], dtype=np.float32),
        "ranks": np.asarray(shared["ranks"], dtype=np.int64),
        "centred_count": np.asarray(shared["centred_count"], dtype=np.int64),
        "centred_size": np.asarray(shared["centred_size"], dtype=np.int64),
        "random_ref_count": np.asarray(shared["random_ref_count"], dtype=np.int64),
        "param_names": np.array(names),
        "n_post": np.int64(int(n_post)),
    }
    np.savez(diag_dir / "sweep_summary.npz", **payload)
    print(f"[diag] wrote {diag_dir}/sweep_summary.npz "
          f"({payload['post_sd'].shape[0]} trials x {len(names)} params)", flush=True)
    if save_draws and "draws" in shared:
        d = np.asarray(shared["draws"], dtype=np.float32)
        np.savez(diag_dir / "sweep_draws.npz", draws=d,
                 test_idx=payload["test_idx"], param_names=payload["param_names"])
        print(f"[diag] wrote {diag_dir}/sweep_draws.npz "
              f"({d.nbytes / 1e6:.0f} MB) -- every later statistic can be redone "
              "off this without a GPU", flush=True)


def _print_tarp_verdict(stats: dict[str, Any]) -> None:
    """One readable block. `var_z < 0` = OVER-dispersed, same sign convention as SBC."""
    print(f"[diag] TARP verdict (var_z < 0 = OVER-dispersed; the AREA is "
          f"first-order blind here, do not read it as a test):", flush=True)
    for label in ("random_ref", "centred"):
        r = stats.get(label)
        if not r:
            continue
        c = (f"  c_hat_drp {r['c_hat_drp']:.4f} +- {r['c_hat_drp_se']:.4f}"
             if "c_hat_drp" in r else "  c_hat_drp n/a (no sweep sigma)")
        print(f"[diag]   {label:>11}: n {int(r['n_trials']):>6}  var {r['var_u']:.6f} "
              f"(null {r['var_null']:.6f} +- {r['var_null_sd']:.6f})  z {r['var_z']:+.2f}"
              f"  KS p {r['ks']:.3e}{c}", flush=True)
        print(f"[diag]   {'':>11}  area {r['area']:+.5f} +- {r['area_null_sd']:.5f} "
              f"(z {r['area_z']:+.2f}, LOW POWER)  excess@0.5 {r['excess_at_0.5']:+.4f}",
              flush=True)


def _area_null_sd(alphas: np.ndarray, n: int) -> float:
    """sd of the trapezoidal signed coverage area under H0, for `n` uniform ranks.

    area = int (F_n(a) - a) da, and for one rank u the contribution to
    `int F_n(a) da` over [0, 1] is `1 - u` (exactly, in the continuum), so
    area = mean(1 - u) - 1/2 and its null sd is `sd(u)/sqrt(n) = 1/sqrt(12 n)`.
    The trapezoid over a 21-point grid differs from the continuum by O(1/20^2),
    which is far inside the Monte-Carlo error at any n used here.
    """
    del alphas
    return float(np.sqrt(1.0 / (12.0 * int(n))))


def _load_test_pairs(
    data_root: Path, schema: Any = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Same loader as `training.probes.load_test_shard`, kept local to avoid
    pulling in the full probes module on a vanilla diagnostics run.

    `schema` enables the same RAW-theta bounds assertion: the SBC/TARP code below
    compares `theta` against raw posterior draws, so a shard holding
    normalised + z-scored theta must fail loudly rather than produce a
    uniformly-failing SBC.
    """
    p = data_root / "shards" / "test" / "test_000.npz"
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as npz:
        theta = np.asarray(npz["theta"], dtype=np.float32)
        x = np.asarray(npz["x"], dtype=np.float32)
    if schema is not None:
        from ..core.priors import prior_bounds_array

        bounds = prior_bounds_array(schema)
        lo, hi = bounds[:, 0], bounds[:, 1]
        span = np.maximum(hi - lo, 1e-12)
        bad = (theta < lo - 1e-3 * span) | (theta > hi + 1e-3 * span)
        if bad.any():
            j = int(np.argmax(bad.any(axis=0)))
            raise ValueError(
                f"{p} stores theta OUTSIDE the prior support (first offender: "
                f"{list(schema.names)[j]}). The test shard must hold RAW theta; "
                "regenerate it (delete the file, the producer's seeded Phase A "
                "rewrites it)."
            )
    return theta, x


def _build_forward_process_figure(
    ckpt: Any, x_obs: np.ndarray, theta_true: np.ndarray | None,
):
    """Forward-SDE visualisation at a few t values; returns the figure.

    Builds the joint `[θ || x]`, runs the SDE forward at four (T_min, low,
    mid, T_max) and plots the noisy joint vs token index. Confirms σ_min/σ_max
    bounds match what the schedule says. Returns the matplotlib figure
    (caller decides whether to save standalone, embed in PdfPages, or both).
    Returns `None` when `theta_true` is missing.

    Layout dispatch:
      - `matrix9_xyz` (XYZ): `x_obs` is either complex `(n_cg, 3, 3)` raw sample
        covariance or float `(9, n_cg)` un-z-scored banded form. Both go
        through `_preprocess_x_obs_xyz` so the data block ends up as the flat
        `(k · n_cg,)` row-major layout the trainer feeds the network, including
        the embedder's channel selection (an auto-only embedder slices to
        3·n_cg here).
      - any other layout (e.g. `periodogram_1ch`, single channel X or A):
        `x_obs` is flattened and concatenated directly.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import jax
    import jax.numpy as jnp

    from ..inference.sampling import _effective_sampler_kind, _preprocess_x_obs_xyz
    from ..model.sde import init_sde

    # FM/dual checkpoints stamp sde_name="vesde" too, but their training path
    # is the FM interpolant, not the VESDE forward process: plotting the VESDE
    # noising here would depict a process the model never saw.
    if _effective_sampler_kind(ckpt) != "score_sde":
        print("[diagnostics] forward-process plot skipped: non-DSM checkpoint "
              "(the VESDE forward process is not this model's training path)")
        return None

    schema = ckpt.simulation_metadata.schema
    if theta_true is None:
        return None
    layout = getattr(ckpt, "data_layout", "periodogram_1ch")
    if layout == "matrix9_xyz":
        x_data_flat = _preprocess_x_obs_xyz(x_obs, ckpt)
    else:
        x_data_flat = np.asarray(x_obs, dtype=np.float32).reshape(-1)
    joint = np.concatenate([theta_true.astype(np.float32), x_data_flat])
    sde, T_min, T_max, _, _, _ = init_sde(
        jnp.asarray(joint).reshape(1, -1, 1),
        sde_name=ckpt.diffusion_metadata.sde_name,
        beta_min=ckpt.diffusion_metadata.beta_min,
        beta_max=ckpt.diffusion_metadata.beta_max,
        sigma_min=ckpt.diffusion_metadata.sigma_min or 0.01,
        sigma_max=ckpt.diffusion_metadata.sigma_max or 10.0,
        T_min=ckpt.diffusion_metadata.T_min,
        T_max=ckpt.diffusion_metadata.T_max,
        scale_min=getattr(ckpt.diffusion_metadata, "scale_min", None),
    )
    ts = np.array([T_min, 0.05, 0.5, T_max])
    rng = jax.random.PRNGKey(0)
    fig, axes = plt.subplots(len(ts), 1, figsize=(8, 1.6 * len(ts)), sharex=True)
    axes = np.atleast_1d(axes)
    for i, t in enumerate(ts):
        rng, subkey = jax.random.split(rng)
        mean = sde.marginal_mean(jnp.asarray([t]), jnp.asarray(joint))
        std = sde.marginal_stddev(jnp.asarray([t]), jnp.asarray(joint))
        eps = jax.random.normal(subkey, shape=joint.shape)
        noisy = np.asarray(mean + std * eps).reshape(-1)
        axes[i].plot(noisy, lw=0.6)
        axes[i].axvline(schema.theta_dim - 0.5, color="k", lw=0.4, ls=":")
        axes[i].set_ylabel(f"t={float(t):.2g}", fontsize=8)
    axes[-1].set_xlabel("token index (θ left of dotted line, x right)")
    fig.suptitle(
        f"Forward SDE — sigma_min={ckpt.diffusion_metadata.sigma_min}  "
        f"sigma_max={ckpt.diffusion_metadata.sigma_max}", fontsize=10,
    )
    fig.tight_layout()
    return fig


def _plot_forward_process(ckpt: Any, x_obs: np.ndarray, theta_true: np.ndarray | None,
                          *, save_path: Path) -> Path | None:
    """Build + save standalone. Wrapper around `_build_forward_process_figure`."""
    import matplotlib.pyplot as plt

    fig = _build_forward_process_figure(ckpt, x_obs, theta_true)
    if fig is None:
        return None
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def _plot_attention_masks(ckpt: Any, save_dir: Path) -> list[Path]:
    """Render the attention mask for each available mode.

    Builds `make_attention_mask(mode, theta_dim, n_cg, band_ranges)` for
    `mode ∈ {full, block_theta_data, band_local}` and saves heatmaps to
    `<save_dir>/figs/attention_masks/{mode}.png`.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..model.conditioning import make_attention_mask

    out_dir = save_dir / "figs" / "attention_masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = ckpt.simulation_metadata.schema
    n_cg = ckpt.simulation_metadata.freq.n_cg
    band_ranges = list(ckpt.token_metadata.band_ranges) if ckpt.token_metadata.band_ranges else [(0, n_cg)]

    written: list[Path] = []
    for mode in ("full", "block_theta_data", "band_local"):
        try:
            m = make_attention_mask(mode, schema.theta_dim, n_cg, band_ranges)
        except Exception:
            continue
        if m is None:
            # `full` returns None: render the all-ones equivalent for visual symmetry.
            n = schema.theta_dim + len(band_ranges)
            arr = np.ones((n, n), dtype=np.float32)
        else:
            arr = np.asarray(m, dtype=np.float32)
        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(arr, cmap="gray_r", aspect="equal", vmin=0, vmax=1)
        ax.axhline(schema.theta_dim - 0.5, color="tab:red", lw=0.5)
        ax.axvline(schema.theta_dim - 0.5, color="tab:red", lw=0.5)
        ax.set_title(f"attention mask — {mode}", fontsize=10)
        ax.set_xlabel("key token"); ax.set_ylabel("query token")
        fig.colorbar(im, ax=ax, fraction=0.04)
        out = out_dir / f"{mode}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(out)
    return written


def _maybe_load_reference_posterior(
    save_dir: Path, obs_idx: int, *, data_root: Path | None = None,
) -> tuple[np.ndarray, str] | None:
    """Cached reference posterior samples for obs `i`, if present.

    Thin wrapper over `core.reference_obs.load_reference_posterior_samples`
    so the diagnostics + training-side probes share one source of truth on
    where reference posteriors live (sim-side eryn output, training-side
    eryn output, or legacy NS cache; see that helper for the priority
    order and key conventions).
    """
    from ..core.reference_obs import load_reference_posterior_samples

    return load_reference_posterior_samples(
        int(obs_idx), data_root=data_root, save_dir=save_dir,
    )


# Back-compat alias for callers that expect only the array (or None).
def _maybe_load_reference_ns(save_dir: Path, obs_idx: int) -> np.ndarray | None:
    res = _maybe_load_reference_posterior(save_dir, obs_idx)
    return None if res is None else res[0]


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def _obs_array_for_network(npz) -> np.ndarray:
    """Thin alias kept for call-site stability; see `core.reference_obs`.

    The definition lives in `core.reference_obs.obs_array_for_network`, shared
    verbatim with the training probes.
    """
    from ..core.reference_obs import obs_array_for_network

    return obs_array_for_network(npz)


def run_diagnostics(
    save_dir: Path | str,
    cfg: DiagnosticsConfig | None = None,
    *,
    data_root: Path | str | None = None,
    rng_seed: int = 2026,
    sampler_batch_size: int | None = None,
    sampler_method: str | None = None,
    diag_subdir: str | None = None,
    checkpoint_name: str | None = None,
    sweep_mode: str = "legacy",
    obs_chunk: int = 32,
    save_sweep_draws: bool = False,
    sampler_time_grid: str | None = None,
) -> Path:
    """Generate the full report bundle. Returns the path of `report.pdf`.

    Looks for a checkpoint at the standard locations under `save_dir`, or at
    `checkpoint_name` when pinned (see `_find_checkpoint`).
    `data_root` defaults to `ckpt.training_config["data_root"]`.

    `sweep_mode` selects how SBC and TARP get their posterior draws:

      "legacy"  DEFAULT. The two independent per-trial-keyed loops
                (`_sbc_cached`, `_tarp_cached`).
      "shared"  ONE batched sweep feeds both, plus the population width table
                (`inference.sweep`). Both diagnostics draw from the same
                `perm[:n_trials]` pairs, so a second sweep only buys a second
                Monte-Carlo realisation of the same observations at full price.
                Halves the cost, and the batched path is faster again (most of
                all for the velocity-ODE). The statistics become Monte-Carlo
                dependent as well as data dependent; say so when reporting them.

    A chunked run drives the shared sweep through `cli.diag_chunk sweep`, where it
    is the only mode, so this parameter matters only for a monolithic in-driver
    run. The default stays "legacy" so an earlier run's diagnostics reproduce.

    `sampler_batch_size` overrides the checkpoint's stored
    `training_config["sampler"]["batch_size"]` for every posterior draw the
    suite takes. It is a pure wall-clock knob and it is a big one: the per-CALL
    cost is compile-dominated (scoresbibm passes fresh drift/diffusion closures
    as `static_argnums`, so nothing caches between calls), so `n_post = 64` at
    batch 32 pays TWO compiles per trial; a batch of `n_post` pays one, for
    roughly twice the peak memory. The training config keeps its smaller batch
    for the in-training probe budget; the diagnostics job is free to raise it and
    should.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from ..core.reference_obs import obs_seed
    from ..inference.sampling import sample_posterior
    from ..inference.sbi_checks import posterior_summary
    from ..training.checkpoint import load_checkpoint
    from ..training.config import sampler_config_from_dict
    from ..viz.coverage import plot_coverage, plot_rank_histogram
    from ..core.priors import sample_prior
    from ..viz.corner import build_obs_overlay_bundle, plot_corner
    from ..viz.segment_posterior import (
        ck_plus_db_statistics,
        plot_block_level_ladder,
        plot_ck_plus_db_recovery,
        plot_per_block_sbc,
        plot_ridge_panel,
        per_block_sbc_statistics,
        ridge_statistics,
        segment_corner_groups,
        theta_groups,
    )
    from ..viz.diagnostics import plot_training_history

    cfg = cfg or DiagnosticsConfig(enabled=True)
    save_dir = Path(save_dir)
    figs_dir = save_dir / "figs"
    # `diag_subdir` keeps two sampler routes' artifacts apart
    # (`diagnostics/sde/`, `diagnostics/ode/`) so neither overwrites the other's
    # ranks, corners or per-observation posteriors. `simreturn.cli.compare` reads
    # exactly this layout. None => the flat `diagnostics/`.
    diag_dir = save_dir / "diagnostics"
    if diag_subdir:
        diag_dir = diag_dir / str(diag_subdir)
    figs_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    print(f"[diag] save_dir={save_dir}", flush=True)
    t0 = time.time()
    ckpt_path = _find_checkpoint(save_dir, checkpoint_name)
    print(f"[diag] using checkpoint {ckpt_path.name}", flush=True)
    ckpt = load_checkpoint(ckpt_path)
    print(
        f"[diag] data_layout={getattr(ckpt, 'data_layout', 'periodogram_1ch')}  "
        f"channels={ckpt.simulation_metadata.channels}  "
        f"draw_method={ckpt.simulation_metadata.simulator_draw_method}",
        flush=True,
    )
    if sampler_batch_size is not None:
        # Every sampling site in this module reads the batch size off the
        # checkpoint, so overriding it here reaches SBC, TARP, the panels and the
        # corners at once. Recorded in manifest.json by the sampler block below.
        tc = dict(ckpt.training_config or {})
        sblk = dict(tc.get("sampler") or {})
        was = sblk.get("batch_size")
        sblk["batch_size"] = int(sampler_batch_size)
        tc["sampler"] = sblk
        ckpt.training_config = tc
        print(f"[diag] sampler.batch_size override: {was} -> "
              f"{int(sampler_batch_size)}", flush=True)

    if sampler_method is not None:
        # The SAME mechanism, for the reverse-dynamics flavour. Every sampling
        # site in this module reads `sampler.method` off the checkpoint, so
        # overriding it here reaches SBC, TARP, L-C2ST, the corners and the
        # per-observation posteriors at once.
        #
        # Running the population suite on BOTH samplers is then two driver runs,
        # into two `diag_subdir`s. That matters because importance sampling is
        # FORCED onto the PF-ODE (the weight divides by the PF-ODE density, so the
        # draws must come from the same map), and certifying calibration with the
        # SDE while shipping IS-corrected ODE posteriors would certify a different
        # object than the one reported.
        tc = dict(ckpt.training_config or {})
        sblk = dict(tc.get("sampler") or {})
        was = sblk.get("method")
        sblk["method"] = str(sampler_method)
        tc["sampler"] = sblk
        ckpt.training_config = tc
        print(f"[diag] sampler.method override: {was} -> {sampler_method}", flush=True)

    if sampler_time_grid is not None:
        # The SAME mechanism again, for the velocity-ODE's time grid
        # (`inference.time_grids`): every sampling site reads it off the
        # checkpoint, the corners and the per-observation posteriors included.
        tc = dict(ckpt.training_config or {})
        sblk = dict(tc.get("sampler") or {})
        was = sblk.get("time_grid") or "uniform"
        sblk["time_grid"] = str(sampler_time_grid)
        tc["sampler"] = sblk
        ckpt.training_config = tc
        print(f"[diag] sampler.time_grid override: {was} -> {sampler_time_grid}",
              flush=True)

    sampler_cfg = sampler_config_from_dict((ckpt.training_config or {}).get("sampler"))
    # Report the EFFECTIVE sampler family (DSM->score_sde; FM->velocity_ode;
    # dual->epsilon_interpolant by default). `sampler.method` is the scoresbibm
    # reverse-dynamics flavour, consulted ONLY for score_sde and inert for the
    # FM/dual samplers, so keying a warning off it would misfire on every FM/dual
    # run. sample_posterior dispatches the family internally via the same resolver.
    from ..inference.sampling import _effective_sampler_kind
    eff_kind = _effective_sampler_kind(ckpt)
    if eff_kind == "score_sde":
        if sampler_cfg.method != "sde":
            print(f"[diag] note: score-SDE reverse-dynamics flavour is "
                  f"{sampler_cfg.method!r} (not 'sde').", flush=True)
    else:
        print(f"[diag] sampler: effective kind={eff_kind!r} "
              f"(method={sampler_cfg.method!r} is inert for FM/dual).", flush=True)

    # Resolve data root.
    if data_root is None:
        dr_str = (ckpt.training_config or {}).get("data_root")
        if not dr_str:
            raise RuntimeError(
                "diagnostics: --data-root not given and ckpt.training_config['data_root'] is unset."
            )
        data_root = Path(dr_str)
    else:
        data_root = Path(data_root)

    schema = ckpt.simulation_metadata.schema
    # Read below as `metadata.segments.{n_seg, n_block, sigma_block_level}` from
    # inside broad `except Exception` blocks that print "... failed; continuing",
    # so an unbound name there would be swallowed and the segment panels would
    # silently never run.
    metadata = ckpt.simulation_metadata
    # Coarse freq grid is run-fixed; build it once for the obs-overlay bundles
    # below (XYZ obs files; legacy single-channel obs don't have the `x` key
    # the overlay needs and we skip in that case).
    coarse_freqs = ckpt.simulation_metadata.freq.coarse_freqs()
    n_obs = max(1, int(cfg.n_obs))

    # ── SBC + TARP from cached test shard ──────────────────────────────
    # `skipped` collects the names of diagnostics explicitly disabled via the
    # config/CLI switches; it lands in manifest.json so a bundle with missing
    # outputs is self-describing (no silent NaN placeholders).
    skipped: list[str] = []
    # Segment-panel statistics, written to diagnostics/segment_panels.json so
    # the numbers behind the panels are readable without reopening figures.
    segment_panel_stats: dict = {}
    sbc_results: dict | None = None
    tarp_results: dict | None = None
    # L-C2ST's calibration draws. Filled either by a live SBC pass below or, in a
    # STAGED/CHUNKED run, from the `q_draw0` + `test_idx` keys the earlier SBC
    # wrote into sbc_ranks.npz, so a TARP-only stage can still run the local
    # calibration test that the earlier SBC already paid for.
    sbc_draws_for_lc2st: np.ndarray | None = None
    sbc_idx_for_lc2st: np.ndarray | None = None
    test_pairs = _load_test_pairs(data_root, schema)

    if not cfg.sbc.enabled:
        skipped.append("sbc")
        prior_sbc = diag_dir / "sbc_ranks.npz"
        if prior_sbc.exists():
            with np.load(prior_sbc, allow_pickle=False) as npz:
                ranks_prev = np.asarray(npz["ranks"])
                # A file without the `n_post` key: the max attained rank is an
                # exact stand-in for any non-degenerate SBC sweep.
                n_post_prev = (
                    int(npz["n_post"]) if "n_post" in npz.files
                    else max(1, int(ranks_prev.max()))
                )
                sbc_results = {
                    "ranks": ranks_prev,
                    "ks_pvalues": np.asarray(npz["ks_pvalues"]),
                    "n_post": n_post_prev,
                }
                # L-C2ST needs ONE q-draw per SBC trial (`z_q` is
                # `draws[:, 0, :]`), plus the test-shard row each trial used. Every
                # SBC pass writes both, so a TARP-only or merge-only stage can
                # still run the local calibration test.
                if "q_draw0" in npz.files and "test_idx" in npz.files:
                    sbc_draws_for_lc2st = np.asarray(
                        npz["q_draw0"], dtype=np.float32
                    )[:, None, :]
                    sbc_idx_for_lc2st = np.asarray(npz["test_idx"], dtype=np.int64)
            # Also pick up the family/statistic verdicts from the same earlier
            # pass. Without them a STAGED run (SBC in one stage, TARP and the
            # report in another) would compose a report whose SBC page has
            # ranks but no verdict block, which reads as "the statistics were not
            # computed" rather than "they were computed in the other job".
            prior_stats = diag_dir / "sbc_statistics.json"
            if prior_stats.exists():
                try:
                    with open(prior_stats) as _f:
                        sbc_results["statistics"] = json.load(_f)
                    _print_sbc_verdict(sbc_results["statistics"], list(schema.names))
                except (OSError, json.JSONDecodeError) as exc:
                    print(f"[diag] note: could not reuse {prior_stats.name} "
                          f"({type(exc).__name__})", flush=True)
            print(f"[diag] SBC disabled (sbc.enabled=false); reusing existing "
                  f"{prior_sbc} for the report page", flush=True)
            if sbc_idx_for_lc2st is not None:
                print(f"[diag] ... and its {len(sbc_idx_for_lc2st)} cached "
                      "q-draws, so L-C2ST can still run here", flush=True)
        else:
            print("[diag] SBC disabled (sbc.enabled=false); no existing "
                  "sbc_ranks.npz to reuse", flush=True)
    if not cfg.tarp.enabled:
        skipped.append("tarp")
        # Same reuse contract as SBC above, and for the same staging reason:
        # a stage that skips TARP should still report the TARP an earlier stage
        # measured, rather than leaving the coverage page blank.
        prior_c = diag_dir / "tarp_centred.npz"
        prior_r = diag_dir / "tarp_random_ref.npz"
        if prior_c.exists() and prior_r.exists():
            with np.load(prior_c, allow_pickle=False) as _c, \
                    np.load(prior_r, allow_pickle=False) as _r:
                tarp_results = {
                    "alphas": np.asarray(_c["alphas"]),
                    "coverage_centred": np.asarray(_c["coverage"]),
                    "coverage_random_ref": np.asarray(_r["coverage"]),
                    "random_ref_ranks": (
                        np.asarray(_r["ranks"]) if "ranks" in _r.files else None
                    ),
                }
            print(f"[diag] TARP disabled (tarp.enabled=false); reusing existing "
                  f"{prior_c.name} + {prior_r.name} for the report page",
                  flush=True)
        else:
            print("[diag] TARP disabled (tarp.enabled=false); no existing "
                  "tarp_*.npz to reuse", flush=True)

    if test_pairs is None:
        if cfg.sbc.enabled or cfg.tarp.enabled:
            print(f"[diag] WARNING: no test shard at {data_root}/shards/test/test_000.npz "
                  "→ SBC and TARP skipped.", flush=True)
    else:
        theta_all, x_all = test_pairs
        n_avail = int(theta_all.shape[0])
        n_trials_sbc = min(int(cfg.sbc.n_trials), n_avail)
        n_trials_tarp = min(int(cfg.tarp.n_trials), n_avail)
        rng = np.random.default_rng(rng_seed)
        perm = rng.permutation(n_avail)

        # ── ONE sweep for both diagnostics ─────────────────────────────────
        # `idx_sbc` and `idx_tarp` are both PREFIXES of the same permutation, so a
        # single sweep at max(n_sbc, n_tarp) contains each of them exactly. See
        # `inference.sweep` for why the block tiling is global and what that buys.
        _shared: dict[str, np.ndarray] | None = None
        if sweep_mode == "shared" and (cfg.sbc.enabled or cfg.tarp.enabled):
            from ..inference.sweep import block_tiling, run_sweep

            if int(cfg.sbc.n_post) != int(cfg.tarp.n_post):
                raise SystemExit(
                    f"sweep_mode='shared' needs one draw set, so sbc.n_post "
                    f"({cfg.sbc.n_post}) and tarp.n_post ({cfg.tarp.n_post}) must "
                    "agree. Set them equal or pass --sweep-mode legacy."
                )
            n_shared = max(n_trials_sbc if cfg.sbc.enabled else 0,
                           n_trials_tarp if cfg.tarp.enabled else 0)
            idx_shared = perm[:n_shared]
            theta_refs_all, _jit_rr0, _jit_c0 = _tarp_refs_and_jitter(
                schema, n_shared, rng_seed)
            n_blocks = len(block_tiling(n_shared, int(obs_chunk)))
            print(f"[diag] shared sweep: n_trials={n_shared}  "
                  f"n_post={cfg.sbc.n_post}  obs_chunk={obs_chunk}  "
                  f"{n_blocks} blocks", flush=True)
            _shared = run_sweep(
                ckpt, theta_all[idx_shared], x_all[idx_shared], theta_refs_all,
                n_post=int(cfg.sbc.n_post), seed=rng_seed, obs_chunk=int(obs_chunk),
                use_batched=True, keep_draws=True,
            )
            print(f"[diag] shared sweep done in {float(_shared['seconds']) / 60.0:.1f} "
                  f"min ({float(_shared['seconds']) / max(n_shared, 1):.2f} s/trial)",
                  flush=True)
            _save_sweep_arrays(diag_dir, _shared, idx_shared,
                               theta_all[idx_shared], list(schema.names),
                               n_post=int(cfg.sbc.n_post),
                               save_draws=bool(save_sweep_draws))

        if cfg.sbc.enabled:
            idx_sbc = perm[:n_trials_sbc]
            print(f"[diag] SBC: n_trials={n_trials_sbc}  n_post={cfg.sbc.n_post}", flush=True)
            # Keep the draws when EITHER the radius statistic or L-C2ST wants
            # them: both are free riders on a pass that has already been paid for.
            _want_radius = bool(cfg.sbc.radius_statistic)
            _want_lc2st_reuse = bool(cfg.lc2st.enabled
                                     and getattr(cfg.lc2st, "reuse_sbc_draws", True))
            _keep = _want_radius or _want_lc2st_reuse
            if _shared is not None:
                sbc_ranks = np.asarray(_shared["ranks"][:n_trials_sbc])
                sbc_draws = np.asarray(_shared["draws"][:n_trials_sbc]) if _keep else None
                sbc_ks = _ks_from_ranks(sbc_ranks, int(cfg.sbc.n_post), rng_seed)
            else:
                _out = _sbc_cached(
                    ckpt, theta_all[idx_sbc], x_all[idx_sbc],
                    n_post=cfg.sbc.n_post, seed=rng_seed, keep_draws=_keep,
                )
                sbc_draws = _out[2] if _keep else None
                sbc_ranks, sbc_ks = _out[0], _out[1]
            if _want_lc2st_reuse and sbc_draws is not None:
                sbc_draws_for_lc2st = sbc_draws
                sbc_idx_for_lc2st = idx_sbc
            # Every rank statistic from the SAME ranks, via the one shared
            # implementation (`inference.rank_stats`). `ks_pvalues` keeps its key
            # and its meaning; the rest are additive.
            extra = _sbc_extra_statistics(
                sbc_ranks, int(cfg.sbc.n_post), list(schema.names),
                schema=schema, seed=rng_seed,
                families=dict(cfg.sbc.families) or None,
                theta_true=theta_all[idx_sbc], draws=sbc_draws,
            )
            # `extra["arrays"]` also carries `ks_pvalues` ("ks" is in
            # `rank_stats.STATISTICS`), and passing it twice is a TypeError. The
            # two are computed from the same ranks with the same rng seed, so they
            # agree (checked below); the EXPLICIT one wins.
            _explicit = {"ranks", "ks_pvalues", "param_names", "n_post",
                         "q_draw0", "test_idx"}
            if "ks_pvalues" in extra["arrays"]:
                _d = float(np.max(np.abs(
                    np.asarray(extra["arrays"]["ks_pvalues"]) - np.asarray(sbc_ks))))
                if _d > 1e-9:
                    raise AssertionError(
                        f"the two KS p-value computations disagree by {_d:.2e}; they "
                        "read the same ranks and must share the rng seed "
                        "(_sbc_cached and _sbc_extra_statistics both use seed + 1)"
                    )
            # `q_draw0` + `test_idx` are what a LATER stage needs to run L-C2ST
            # off this pass (see the --skip-sbc reuse branch above). One draw per
            # trial and one index per trial: 8192 x 7 float32 + 8192 int64 is
            # 0.3 MB, against re-sampling n_cal draws per observation.
            _extra_save = {k: v for k, v in extra["arrays"].items()
                           if k not in _explicit}
            if sbc_draws is not None:
                _extra_save["q_draw0"] = np.asarray(
                    sbc_draws[:, 0, :], dtype=np.float32
                )
                _extra_save["test_idx"] = np.asarray(idx_sbc, dtype=np.int64)
            np.savez(diag_dir / "sbc_ranks.npz", ranks=sbc_ranks, ks_pvalues=sbc_ks,
                     param_names=np.array(list(schema.names)),
                     n_post=int(cfg.sbc.n_post), **_extra_save)
            with open(diag_dir / "sbc_statistics.json", "w") as _f:
                json.dump(extra["json"], _f, indent=1)
            sbc_results = {"ranks": sbc_ranks, "ks_pvalues": sbc_ks,
                           "n_post": int(cfg.sbc.n_post),
                           "statistics": extra["json"]}
            _print_sbc_verdict(extra["json"], list(schema.names))

            # SBC histogram PDF.
            # `n_post` and the p-values are passed so the plot can normalise its
            # amplitude correctly and flag a failing parameter in its title.
            fig = plot_rank_histogram(
                sbc_ranks, list(schema.names),
                n_post=int(cfg.sbc.n_post), pvalues=list(np.asarray(sbc_ks)),
            )
            fig.savefig(figs_dir / "sbc_ranks.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

            # Per-BLOCK SBC. Are the end blocks of the record as calibrated as
            # the middle ones? A genuinely new failure
            # mode with a natural null. The two-sample ends-vs-middle test is
            # the load-bearing one: a global miscalibration makes every
            # per-parameter KS fail without the ends being special.
            if theta_groups(schema).is_segmented:
                pb = per_block_sbc_statistics(
                    sbc_ranks, list(schema.names), int(cfg.sbc.n_post),
                )
                segment_panel_stats["per_block_sbc"] = pb
                fig = plot_per_block_sbc(
                    sbc_ranks, list(schema.names), int(cfg.sbc.n_post), pb,
                )
                fig.savefig(figs_dir / "sbc_per_block.png", dpi=150,
                            bbox_inches="tight")
                plt.close(fig)

            # The glitch-multiplicity panel. A RE-BINNING of the SBC pass just
            # computed, so it costs nothing extra, but only if the draws were kept
            # (they are kept only when the radius statistic or L-C2ST asked for
            # them). If they were not, say so rather than silently omitting the
            # panel: an absent panel would read as "no effect".
            if cfg.glitch_multiplicity_panel.enabled:
                if sbc_draws is None:
                    skipped.append("glitch_multiplicity_panel")
                    print("[diag] glitch multiplicity panel SKIPPED: the SBC pass "
                          "did not keep its draws (set sbc.radius_statistic or "
                          "lc2st.reuse_sbc_draws)", flush=True)
                else:
                    try:
                        from ..inference.stratified_panels import (
                            glitch_multiplicity_panel, glitched_chunk_counts,
                        )

                        shard = data_root / "shards" / "test" / "test_000.npz"
                        with np.load(shard, allow_pickle=False) as _npz:
                            counts = glitched_chunk_counts(_npz)[idx_sbc]
                        gm = glitch_multiplicity_panel(
                            sbc_draws, theta_all[idx_sbc], list(schema.names),
                            counts, bins=[list(b) for b in
                                          cfg.glitch_multiplicity_panel.bins],
                            n_post=int(cfg.sbc.n_post), seed=rng_seed,
                        )
                        segment_panel_stats["glitch_multiplicity"] = gm
                        # The panel returns `rows` (not `bins`). A key it does not
                        # emit would raise into the `except` below and the panel
                        # would be silently SKIPPED; `tests/test_stratified_panels.py`
                        # checks that this loop reads only keys the panels emit.
                        for b in gm["rows"]:
                            tag = f"[{b['lo']},{b['hi']}]"
                            if b.get("skipped"):
                                print(f"[diag]   glitch bin {tag}: SKIPPED "
                                      f"({b['n_trials']} trials, under-powered)",
                                      flush=True)
                            else:
                                _wr = b.get("width_ratio_vs_first_bin")
                                _wr_s = "  --  " if _wr is None else f"{_wr:.3f}x"
                                print(f"[diag]   glitch bin {tag}: "
                                      f"n={b['n_trials']}  width vs first bin "
                                      f"{_wr_s}  worst var_z "
                                      f"{b['worst_var_z']:+.2f} "
                                      f"({b['worst_var_param']})  mean var_z "
                                      f"{b['mean_var_z']:+.2f}", flush=True)
                        if "width_monotone_in_multiplicity" in gm:
                            print(f"[diag]   width monotone in multiplicity: "
                                  f"{gm['width_monotone_in_multiplicity']}",
                                  flush=True)
                    except Exception as exc:  # noqa: BLE001
                        skipped.append("glitch_multiplicity_panel")
                        print(f"[diag] WARNING: glitch multiplicity panel failed "
                              f"({type(exc).__name__}: {exc}); continuing",
                              flush=True)

        if cfg.tarp.enabled:
            idx_tarp = perm[:n_trials_tarp]
            print(f"[diag] TARP: n_trials={n_trials_tarp}  n_post={cfg.tarp.n_post}", flush=True)
            if _shared is not None:
                # The reference points and BOTH jitter vectors must come from a
                # draw of length n_trials_tarp, exactly as `_tarp_cached` does, or
                # the credibility values would not match a monolithic TARP run.
                _r, _jrr, _jc = _tarp_refs_and_jitter(schema, n_trials_tarp, rng_seed)
                tarp = _tarp_reduce(
                    {k: np.asarray(_shared[k][:n_trials_tarp])
                     for k in ("centred_count", "centred_size", "random_ref_count")},
                    _jrr, _jc, n_post=cfg.tarp.n_post,
                )
            else:
                tarp = _tarp_cached(
                    ckpt, theta_all[idx_tarp], x_all[idx_tarp],
                    n_post=cfg.tarp.n_post, seed=rng_seed,
                )
            np.savez(diag_dir / "tarp_centred.npz",
                     alphas=tarp["alphas"], coverage=tarp["coverage_centred"],
                     ranks=tarp["centred_ranks"])
            np.savez(diag_dir / "tarp_random_ref.npz",
                     alphas=tarp["alphas"], coverage=tarp["coverage_random_ref"],
                     ranks=tarp["random_ref_ranks"])
            tarp_results = tarp

            # TARP WITH A NULL, not just a coverage picture.
            _sfrac = _sigma_frac_from_sweep(_shared, schema)
            _tstats = tarp_statistics(
                tarp, n_post=int(cfg.tarp.n_post), theta_dim=int(schema.theta_dim),
                sigma_frac=_sfrac, seed=rng_seed,
            )
            with open(diag_dir / "tarp_statistics.json", "w") as _f:
                json.dump(_tstats, _f, indent=1)
            _print_tarp_verdict(_tstats)

            fig, ax = plt.subplots(figsize=(4.5, 4.5))
            plot_coverage(tarp["alphas"], tarp["coverage_centred"], ax=ax,
                          label="centred (post-mean)")
            ax.plot(tarp["alphas"], tarp["coverage_random_ref"], marker="o",
                    label="random-ref (Lemos)")
            ax.legend(fontsize=8)
            fig.savefig(figs_dir / "tarp.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

        # The gap panel: posterior width and coverage against the number of
        # PRESENT chunks, the direct test of calibration when chunks are missing
        # (in the trained-for range and beyond it). Unlike the multiplicity panel
        # it needs its own posterior sampling (it MASKS chunks out of x, which the
        # SBC pass never saw), so it is the one panel that costs real time:
        # n_trials x n_post draws per present-chunk count.
        if cfg.segment_count_panel.enabled and theta_groups(schema).is_segmented:
            try:
                import jax

                from ..inference.sampling import sample_posterior
                from ..inference.stratified_panels import segment_count_panel
                from ..training.config import sampler_config_from_dict

                _scfg = sampler_config_from_dict(
                    (ckpt.training_config or {}).get("sampler"))

                def _sample_fn(x_one, _pres, n_post, _c=ckpt, _s=_scfg):
                    ps = sample_posterior(
                        _c, x_obs=x_one, n_samples=int(n_post),
                        sampling_method=_s.method, num_steps=int(_s.num_steps),
                        sampling_batch_size=int(_s.batch_size),
                        rng=jax.random.PRNGKey(rng_seed + 991),
                        **dict(_s.extras),
                    )
                    return np.asarray(ps.theta, dtype=np.float32)

                n_gp = int(cfg.segment_count_panel.n_trials)
                idx_gp = perm[:min(n_gp, n_avail)]
                print(f"[diag] segment-count panel: n_trials={len(idx_gp)} "
                      f"in-dist={list(cfg.segment_count_panel.n_present)} "
                      f"extrap={list(cfg.segment_count_panel.n_present_extrapolation)}",
                      flush=True)
                sc = segment_count_panel(
                    _sample_fn, theta_all[idx_gp], x_all[idx_gp],
                    list(schema.names),
                    n_present_in_dist=list(cfg.segment_count_panel.n_present),
                    n_present_extrapolation=list(
                        cfg.segment_count_panel.n_present_extrapolation),
                    n_seg=int(metadata.segments.n_seg),
                    # SegmentConfig stores the BLOCK COUNT, not chunks-per-block.
                    seg_per_block=int(metadata.segments.n_seg
                                      // metadata.segments.n_block),
                    n_post=int(cfg.segment_count_panel.n_post),
                    n_trials=len(idx_gp), seed=rng_seed,
                )
                segment_panel_stats["segment_count"] = sc
                # Read only keys the panel returns (`in_distribution`,
                # `measured_width_ratio`, ...). `width_ratio_over_expected` is the
                # headline number (measured width against the sqrt(n_seg/n)
                # reference), so it is printed rather than left in the JSON.
                for r in sc["rows"]:
                    _m = r.get("measured_width_ratio", float("nan"))
                    _e = r.get("expected_width_ratio", float("nan"))
                    _o = r.get("width_ratio_over_expected", float("nan"))
                    print(f"[diag]   {r['n_present']:>2} present "
                          f"({'in-dist' if r['in_distribution'] else 'EXTRAP'}): "
                          f"width {_m:.3f}x vs sqrt(35/n) = {_e:.3f}x "
                          f"-> {_o:.3f}  worst var_z {r['worst_var_z']:+.2f} "
                          f"({r['worst_var_param']})", flush=True)
            except Exception as exc:  # noqa: BLE001
                skipped.append("segment_count_panel")
                print(f"[diag] WARNING: segment-count panel failed "
                      f"({type(exc).__name__}: {exc}); continuing", flush=True)

    # ── Per-obs corner + posterior summary + width ratios + C2ST ───────
    summary_rows: list[dict] = []
    width_rows: list[dict] = []
    c2st_rows: list[dict] = []
    # Collected for the KL/JSD + L-C2ST cross-checks after the loop.
    sim_sets: list[np.ndarray] = []
    ref_sets: list[np.ndarray | None] = []
    obs_labels: list[int] = []
    obs_x: list[np.ndarray] = []
    prior_low, prior_high = schema.prior_low_high()
    prior_std = (prior_high - prior_low) / np.sqrt(12.0)

    if not cfg.c2st.vs_reference:
        skipped.append("c2st_vs_reference")
        print("[diag] C2ST vs reference disabled (c2st.vs_reference=false); "
              "self-guardrail + vs-prior rows and MCMC corner overlays are kept.",
              flush=True)

    for i in range(n_obs):
        ref = data_root / "reference" / f"obs{i}.npz"
        if not ref.exists():
            print(f"[diag] obs{i}: no reference bundle at {ref}; skipping", flush=True)
            continue
        import jax
        with np.load(ref, allow_pickle=False) as npz:
            # Preserve dtype: XYZ obs files store `x_raw` as (n_cg, 3, 3)
            # complex128 (eryn input format); casting to float32 would emit
            # a ComplexWarning and silently drop the imaginary part of the
            # off-diagonals, which then crashes `_preprocess_x_obs_xyz`'s
            # shape/dtype check. Casting to complex64 is also unsafe: c64
            # element-wise quantization at LISA TDI magnitude ~1e-42 sits at
            # ~1e-49, right at the simulator's regularizer floor, and flips
            # the smallest eigenvalue negative on rank-deficient bins,
            # which makes the multi-channel Wishart loglik diverge.
            # `sample_posterior` dispatches on dtype + shape, so the complex
            # array flows through correctly. Segmented obs carry the
            # packed `x` instead; see `_obs_array_for_network`.
            x_obs = _obs_array_for_network(npz)
            theta_true = (
                np.asarray(npz["theta_true"], dtype=np.float32)
                if "theta_true" in npz.files else None
            )
            # Build the obs-overlay bundle while the npz is open. XYZ obs
            # files store the additional `x` (network-side band-ordered
            # 9-channel view); single-channel legacy obs files don't.
            obs_overlay = (
                build_obs_overlay_bundle(npz, coarse_freqs, obs_idx=i)
                if "x" in npz.files else None
            )
        ps = sample_posterior(
            ckpt, x_obs=x_obs, n_samples=int(cfg.corners.n_samples),
            # Batched like the SBC and TARP call sites: `_sdeint_on_grid`
            # materialises the whole trajectory, `(n_steps, n_samples,
            # theta_dim + n_data)` float32, which for a segmented layout
            # (n_data ~1e5) runs to tens of GiB in one call.
            sampling_batch_size=int(sampler_cfg.batch_size),
            rng=jax.random.PRNGKey(int(obs_seed(i))),
        )
        ps.save(diag_dir / f"posterior_obs{i}.npz")

        if cfg.use_reference_if_present:
            ref_loaded = _maybe_load_reference_posterior(
                save_dir, i, data_root=data_root,
            )
        else:
            ref_loaded = None
        ref_samples = None if ref_loaded is None else ref_loaded[0]
        ref_label = None if ref_loaded is None else ref_loaded[1]

        # --- corner(s) ------------------------------------------------
        # Corner policy for segmented runs: one corner over every parameter is
        # unreadable, AND a corner of the a-priori-independent block deviations
        # would assert structure that is not there. So a segmented run gets one
        # corner per `segment_corner_groups` group (e.g. `science5`) and three
        # dedicated panels instead of one omnibus figure. Non-segmented runs take
        # the `else` branch (one corner).
        seg_groups = segment_corner_groups(schema)
        g_theta = theta_groups(schema)
        if g_theta.is_segmented:
          # The segment panels are wrapped as a block: they run AFTER the SBC and
          # TARP sweeps (hours of the job), so a raise here would throw that away
          # along with the summary tables, the C2ST rows and the report. A failed
          # panel is recorded in the manifest's skipped list and the loop carries
          # on, the same contract every other optional stage has.
          try:
              for gname, gidx in seg_groups.items():
                  fig = plot_corner(
                      ps.theta, schema, theta_true=theta_true,
                      reference_samples=ref_samples,
                      reference_label=ref_label or "ref",
                      obs_overlay=obs_overlay if gname == "science5" else None,
                      param_indices=gidx,
                  )
                  fig.savefig(figs_dir / f"corner_{gname}_obs{i}.png",
                              dpi=150, bbox_inches="tight")
                  plt.close(fig)

              fig = plot_block_level_ladder(
                  ps.theta, schema, theta_true=theta_true,
                  prior_sd=float(metadata.segments.sigma_block_level),
              )
              fig.savefig(figs_dir / f"block_level_ladder_obs{i}.png",
                          dpi=150, bbox_inches="tight")
              plt.close(fig)

              prior_draws = np.asarray(
                  sample_prior(schema, 4000, np.random.default_rng(rng_seed + 7))
              )
              fig = plot_ridge_panel(
                  ps.theta, schema, theta_prior=prior_draws, theta_true=theta_true,
              )
              fig.savefig(figs_dir / f"ridge_panel_obs{i}.png",
                          dpi=150, bbox_inches="tight")
              plt.close(fig)
              segment_panel_stats[f"obs{i}"] = {
                  "ridge": ridge_statistics(ps.theta, schema, theta_prior=prior_draws),
              }
              if theta_true is not None:
                  fig = plot_ck_plus_db_recovery(ps.theta, schema, theta_true)
                  fig.savefig(figs_dir / f"ck_plus_db_obs{i}.png",
                              dpi=150, bbox_inches="tight")
                  plt.close(fig)
                  segment_panel_stats[f"obs{i}"]["ck_plus_db"] = ck_plus_db_statistics(
                      ps.theta, schema, theta_true,
                  )
          except Exception as exc:  # noqa: BLE001
              skipped.append(f"segment_panels_obs{i}")
              print(f"[diag] WARNING: run-45 segment panels failed on obs{i} "
                    f"({type(exc).__name__}: {exc}); continuing", flush=True)
        else:
            fig = plot_corner(
                ps.theta, schema, theta_true=theta_true,
                reference_samples=ref_samples,
                reference_label=ref_label or "ref",
                obs_overlay=obs_overlay,
            )
            fig.savefig(figs_dir / f"corner_obs{i}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

        # Posterior summary + width ratios.
        ps_summary = posterior_summary(ps.theta)
        for j, name in enumerate(schema.names):
            sf_std = float(ps.theta[:, j].std())
            ns_std = float(ref_samples[:, j].std()) if ref_samples is not None else float("nan")
            summary_rows.append({
                "obs_idx": i, "param": name,
                "mean": ps_summary["mean"][j], "median": ps_summary["median"][j],
                "std": ps_summary["std"][j],
                "ci68_lo": ps_summary["ci68"][j][0], "ci68_hi": ps_summary["ci68"][j][1],
                "ci95_lo": ps_summary["ci95"][j][0], "ci95_hi": ps_summary["ci95"][j][1],
                "theta_true": float(theta_true[j]) if theta_true is not None else None,
            })
            width_rows.append({
                "obs_idx": i, "param": name,
                "sf_std": sf_std, "prior_std": float(prior_std[j]),
                "ns_std": ns_std,
                "sf_over_prior": sf_std / float(prior_std[j]),
                "sf_over_ns": (sf_std / ns_std) if np.isfinite(ns_std) else float("nan"),
            })

        # Collect for the post-loop KL/JSD + L-C2ST cross-checks.
        sim_sets.append(np.asarray(ps.theta))
        ref_sets.append(None if ref_samples is None else np.asarray(ref_samples))
        obs_labels.append(i)
        obs_x.append(x_obs)

        # C2ST self-consistency guardrail: split the simformer posterior in
        # half and classify the halves; a correct C2ST returns AUROC ~ 0.5 here
        # by construction. If this row is NOT ~0.5 the bug is in the C2ST
        # machinery itself, not in the posteriors being compared.
        from ..inference.sample_compare import c2st_self_consistency

        guard = c2st_self_consistency(np.asarray(ps.theta),
                                      n_folds=int(cfg.c2st.n_folds), seed=rng_seed + 500 + i)
        guard.update({"obs_idx": i, "vs": "self_guardrail"})
        c2st_rows.append(guard)

        # C2ST: vs prior always; vs reference if cached. Both inputs are in
        # physical units here; the parity report below confirms it, so a
        # coordinate-space mismatch (which saturates the C2ST) cannot pass silently.
        from ..core.priors import sample_prior as _sp
        prior_samples = _sp(
            schema, max(int(cfg.c2st.n_samples), len(ps.theta)),
            np.random.default_rng(rng_seed + 100 + i),
        )[: len(ps.theta)].astype(np.float32)
        c2st_prior = _c2st_auroc(ps.theta, prior_samples,
                                 n_folds=int(cfg.c2st.n_folds), seed=rng_seed + i)
        c2st_prior.update({"obs_idx": i, "vs": "prior"})
        c2st_rows.append(c2st_prior)
        c2st_ref: dict | None = None
        if ref_samples is not None and cfg.c2st.vs_reference:
            from ..inference.sample_compare import coordinate_parity_report

            parity = coordinate_parity_report(np.asarray(ps.theta), np.asarray(ref_samples),
                                              names=list(schema.names))
            if not parity["parity_ok"]:
                print(f"[diag] obs{i}: WARNING C2ST coordinate parity: {parity['message']}", flush=True)
            c2st_ref = _c2st_auroc(ps.theta, ref_samples,
                                   n_folds=int(cfg.c2st.n_folds), seed=rng_seed + 1000 + i)
            c2st_ref.update({"obs_idx": i, "vs": "reference", "ref_label": ref_label or "ref",
                             "parity_ok": bool(parity["parity_ok"])})
            c2st_rows.append(c2st_ref)
        print(
            f"[diag] obs{i}: C2ST guardrail={guard['auroc']:.3f} vs prior={c2st_prior['auroc']:.3f}"
            + (
                f", vs {ref_label or 'ref'}={c2st_ref['auroc']:.3f}"
                if c2st_ref is not None else ""
            ),
            flush=True,
        )

    # CSV outputs.
    if summary_rows:
        fields = list(summary_rows[0].keys())
        with (diag_dir / "posterior_summary.csv").open("w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
            csv.DictWriter(f, fieldnames=fields).writerows(summary_rows)
    if width_rows:
        fields = list(width_rows[0].keys())
        with (diag_dir / "width_ratio_table.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(width_rows)
    if c2st_rows:
        fields = sorted({k for r in c2st_rows for k in r})
        with (diag_dir / "c2st.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(c2st_rows)

    # ── KL/JSD cross-checks (simformer vs reference; obs-vs-obs matrix) ──
    if not cfg.divergences.enabled:
        skipped.append("divergences")
        print("[diag] KL/JSD divergences disabled (divergences.enabled=false); "
              "no divergences.csv / divergence_matrix.npz emitted.", flush=True)
    if cfg.divergences.enabled and sim_sets:
        from ..inference.sbi_checks import cross_observation_divergences
        from ..viz.diagnostics import plot_divergence_matrix

        div = cross_observation_divergences(
            sim_sets, ref_sets, names=list(schema.names), labels=obs_labels,
            k=int(cfg.divergences.k), bins=int(cfg.divergences.bins),
        )
        if div["rows"]:
            fields = sorted({k for r in div["rows"] for k in r})
            with (diag_dir / "divergences.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(div["rows"])
        np.savez(diag_dir / "divergence_matrix.npz",
                 sim_kl_matrix=div["sim_kl_matrix"], labels=np.asarray(obs_labels))
        if len(sim_sets) > 1:
            fig = plot_divergence_matrix(div["sim_kl_matrix"], obs_labels,
                                         title="simformer obs-vs-obs symmetric kNN-KL")
            fig.savefig(figs_dir / "divergence_matrix.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        kl0 = div["rows"][0].get("sym_kl_knn") if div["rows"] else None
        print(f"[diag] KL/JSD: wrote divergences.csv ({len(div['rows'])} obs rows)"
              + (f"; obs0 sym-KL(sf,ref)={kl0:.3g}" if kl0 is not None else ""), flush=True)

    # ── L-C2ST local calibration (Linhart 2023) ─────────────────────────
    sbc_draws_for_lc2st = locals().get("sbc_draws_for_lc2st")
    sbc_idx_for_lc2st = locals().get("sbc_idx_for_lc2st")
    if cfg.lc2st.enabled and test_pairs is not None and sim_sets:
        from ..inference.sbi_checks import lc2st_diagnostic
        from ..viz.diagnostics import plot_lc2st_map

        theta_all_lc, x_all_lc = test_pairs
        n_lc = min(int(cfg.lc2st.max_obs), len(obs_labels))
        # Class Q from the SBC pass: draw 0 of every SBC trial is a draw
        # theta' ~ q(.|x_i) at exactly the pair L-C2ST wants, so reusing it makes
        # this diagnostic nearly free. `lc2st_zq` is a full-length array aligned
        # row-for-row with `theta_all_lc`, NaN where no SBC trial covered that row;
        # `lc2st_diagnostic` selects the finite rows.
        lc2st_zq = None
        _reuse = bool(getattr(cfg.lc2st, "reuse_sbc_draws", True))
        if _reuse and sbc_draws_for_lc2st is None:
            # SKIP, do not fall back. L-C2ST defaults ON precisely because reusing
            # the SBC draws makes it nearly free; with no draws the fallback is
            # `n_cal` FRESH posterior samples (2048 by default), which costs more
            # than the whole rest of the suite. A default-on diagnostic must not
            # quietly become the most expensive stage in the job because SBC
            # happened to be off. Set `lc2st.reuse_sbc_draws: false` to opt in to
            # the fresh-sampling path deliberately.
            skipped.append("lc2st")
            print("[diag] L-C2ST SKIPPED: reuse_sbc_draws is set but the SBC pass "
                  "produced no draws (sbc.enabled is false, or both "
                  "sbc.radius_statistic and lc2st.reuse_sbc_draws are off). Set "
                  f"lc2st.reuse_sbc_draws: false to sample {cfg.lc2st.n_cal} fresh "
                  "q-draws instead.", flush=True)
            n_lc = 0
        elif _reuse:
            lc2st_zq = np.full((len(theta_all_lc), schema.theta_dim), np.nan,
                               dtype=np.float32)
            lc2st_zq[sbc_idx_for_lc2st] = sbc_draws_for_lc2st[:, 0, :]
            print(f"[diag] L-C2ST: reusing {len(sbc_idx_for_lc2st)} q-draws from "
                  f"the SBC pass (no fresh sampling)", flush=True)
        if n_lc:
            print(f"[diag] L-C2ST: running on {n_lc} obs (n_cal={cfg.lc2st.n_cal}, "
                  f"n_null={cfg.lc2st.n_null})", flush=True)
        lc2st_rows: list[dict] = []
        # ONE batched call, not a loop. The calibration set, the PCA and the
        # n_null permutation fits do not depend on the observation, so a loop
        # would repeat all of it per observation. The batched path is pinned
        # bit-identical to the loop by tests/test_lc2st_batched.py.
        _zo = [sim_sets[k][: int(cfg.lc2st.n_obs_draws)] for k in range(n_lc)]
        res = None
        try:
            if not n_lc:
                raise _SkipLc2st
            res = lc2st_diagnostic(
                ckpt, theta_all_lc, x_all_lc, [obs_x[k] for k in range(n_lc)],
                z_obs=_zo,
                n_cal=int(cfg.lc2st.n_cal), n_null=int(cfg.lc2st.n_null),
                x_dim=int(cfg.lc2st.x_dim), use_embedder=bool(cfg.lc2st.use_embedder),
                seed=rng_seed + 7000, sampler=sampler_cfg,
                z_q=lc2st_zq,
                log=lambda m: print(f"[diag] {m}", flush=True),
            )
        except _SkipLc2st:
            pass                       # already reported and already in `skipped`
        except Exception as exc:  # noqa: BLE001
            res = None
            skipped.append("lc2st")
            print(f"[diag] L-C2ST FAILED ({type(exc).__name__}: {exc}); skip",
                  flush=True)
        for k in range(n_lc if res is not None else 0):
            probs_k = np.asarray(res["probs_at_obs"])[:, k]
            stat_k = float(np.asarray(res["stat"])[k])
            p_k = float(np.asarray(res["p_value"])[k])
            nullmed_k = float(np.asarray(res["null_median"])[k])
            sat_k = bool(np.asarray(res["saturated"])[k])
            np.savez(diag_dir / f"lc2st_obs{obs_labels[k]}.npz",
                     probs_at_obs=probs_k,
                     null_stats=np.asarray(res["null_stats"])[:, k],
                     z_obs=_zo[k][: res["n_obs_draws"]], stat=stat_k, p_value=p_k,
                     null_median=nullmed_k, saturated=sat_k)
            lc2st_rows.append({
                "obs_idx": obs_labels[k], "stat": stat_k, "p_value": p_k,
                "null_median": nullmed_k, "saturated": sat_k,
                "auroc_train": res["auroc_train"], "n_cal": res["n_cal"],
                "x_dim": res["x_dim"], "embedding_kind": res["embedding_kind"],
            })
            fig = plot_lc2st_map(probs_k, _zo[k][: res["n_obs_draws"]],
                                 list(schema.names), p_k, obs_idx=obs_labels[k],
                                 saturated=sat_k, null_median=nullmed_k)
            fig.savefig(figs_dir / f"lc2st_obs{obs_labels[k]}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            # The saturation flag has to be LOUD. Without it a reader sees a
            # comfortable p-value column and concludes the posterior is locally
            # calibrated, when in fact the test had no power to say anything.
            verdict = ("NO POWER (null saturated)" if sat_k
                       else "REJECTED" if p_k < 0.05 else "not rejected")
            print(f"[diag] L-C2ST obs{obs_labels[k]}: stat={stat_k:.4f} "
                  f"p={p_k:.3f} null_median={nullmed_k:.4f}/0.25 -> {verdict} "
                  f"({res['embedding_kind']}, x_dim={res['x_dim']})", flush=True)
        if lc2st_rows:
            fields = list(lc2st_rows[0].keys())
            with (diag_dir / "lc2st.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(lc2st_rows)

    # ── Appendix plots ─────────────────────────────────────────────────
    forward_png: Path | None = None
    attn_pngs: list[Path] = []
    if cfg.forward_process_plot:
        obs0 = data_root / "reference" / "obs0.npz"
        if obs0.exists():
            with np.load(obs0, allow_pickle=False) as npz:
                # Preserve dtype: XYZ obs files store `x_raw` as complex
                # (n_cg, 3, 3); `_build_forward_process_figure` dispatches
                # on `ckpt.data_layout` and runs the XYZ preprocessing chain
                # internally for that case.
                x_raw = np.asarray(npz["x_raw"])
                theta_true = (
                    np.asarray(npz["theta_true"], dtype=np.float32)
                    if "theta_true" in npz.files else None
                )
            forward_png = _plot_forward_process(
                ckpt, x_raw, theta_true,
                save_path=figs_dir / "forward_process.png",
            )
    if cfg.attention_mask_preview:
        attn_pngs = _plot_attention_masks(ckpt, save_dir)

    # ── Training history figure (final replot) ─────────────────────────
    history_path = save_dir / "training_history.jsonl"
    history_png = figs_dir / "training_history.png"
    if history_path.exists():
        fig = plot_training_history(history_path)
        fig.savefig(history_png, dpi=110, bbox_inches="tight")
        plt.close(fig)

    # ── report.pdf composition ─────────────────────────────────────────
    report_path = figs_dir / "report.pdf"
    if cfg.save_report_pdf:
        with PdfPages(report_path) as pdf:
            # Page 1: training history.
            if history_path.exists():
                fig = plot_training_history(history_path)
                pdf.savefig(fig, dpi=150, bbox_inches="tight"); plt.close(fig)
            # Page 2: TARP + SBC.
            if sbc_results is not None or tarp_results is not None:
                fig, axes = plt.subplots(1, 2, figsize=(10, 4))
                if tarp_results is not None:
                    plot_coverage(
                        tarp_results["alphas"], tarp_results["coverage_centred"],
                        ax=axes[0], label="centred",
                    )
                    axes[0].plot(tarp_results["alphas"], tarp_results["coverage_random_ref"],
                                 marker="o", label="random-ref")
                    axes[0].legend(fontsize=8)
                else:
                    axes[0].text(0.5, 0.5, "TARP n/a", ha="center")
                if sbc_results is not None:
                    ranks = sbc_results["ranks"]
                    # Pool all params into one histogram on axes[1] for compactness;
                    # the per-param multipanel sits in figs/sbc_ranks.png already.
                    # `n_post` comes from sbc_results (not cfg): with sbc.enabled=false
                    # the ranks may be reused from a previous sweep with different knobs.
                    axes[1].hist(
                        ranks.ravel() / float(sbc_results.get("n_post", cfg.sbc.n_post)),
                        bins=20, histtype="step", density=True,
                    )
                    axes[1].axhline(1.0, color="red", lw=0.6, ls="--", label="uniform")
                    axes[1].set_xlabel("rank / n_post")
                    axes[1].set_title(
                        f"SBC pooled  (KS p min={sbc_results['ks_pvalues'].min():.3f})",
                        fontsize=10,
                    )
                    axes[1].legend(fontsize=8)
                else:
                    axes[1].text(0.5, 0.5, "SBC n/a", ha="center")
                pdf.savefig(fig, dpi=150, bbox_inches="tight"); plt.close(fig)

            # Page 3: corner for obs0 (once the per-obs loop has run).
            if width_rows:
                if cfg.use_reference_if_present:
                    ref_loaded0 = _maybe_load_reference_posterior(
                        save_dir, 0, data_root=data_root,
                    )
                else:
                    ref_loaded0 = None
                ref_for_corner = None if ref_loaded0 is None else ref_loaded0[0]
                ref_for_corner_label = None if ref_loaded0 is None else ref_loaded0[1]
                obs0_path = data_root / "reference" / "obs0.npz"
                if obs0_path.exists():
                    # Preserve dtype: complex obs (XYZ) must reach
                    # `_preprocess_x_obs_xyz` as complex (n_cg, 3, 3), not
                    # cast to float32. See the comment in the per-obs corner
                    # loop above for the failure mode.
                    obs0_npz = np.load(obs0_path)
                    ps0 = sample_posterior(
                        ckpt,
                        x_obs=_obs_array_for_network(obs0_npz),
                        n_samples=min(2000, int(cfg.corners.n_samples)),
                    )
                    theta_true_0 = np.asarray(obs0_npz["theta_true"], dtype=np.float32)
                    obs_overlay0 = (
                        build_obs_overlay_bundle(obs0_npz, coarse_freqs, obs_idx=0)
                        if "x" in obs0_npz.files else None
                    )
                    fig = plot_corner(
                        ps0.theta, schema, theta_true=theta_true_0,
                        reference_samples=ref_for_corner,
                        reference_label=ref_for_corner_label or "ref",
                        obs_overlay=obs_overlay0,
                    )
                    pdf.savefig(fig, dpi=150, bbox_inches="tight"); plt.close(fig)

            # Appendix pages (forward-process, attention masks).
            if forward_png is not None and forward_png.exists():
                obs0 = data_root / "reference" / "obs0.npz"
                if obs0.exists():
                    with np.load(obs0, allow_pickle=False) as npz:
                        # Preserve dtype: complex (XYZ) flows through to the
                        # forward-process helper's layout dispatch.
                        x_raw = _obs_array_for_network(npz)
                        tt = (
                            np.asarray(npz["theta_true"], dtype=np.float32)
                            if "theta_true" in npz.files else None
                        )
                    fig = _build_forward_process_figure(ckpt, x_raw, tt)
                    if fig is not None:
                        pdf.savefig(fig, dpi=150, bbox_inches="tight"); plt.close(fig)
            if attn_pngs:
                # One page per mask mode.
                from ..model.conditioning import make_attention_mask
                schema_local = ckpt.simulation_metadata.schema
                n_cg_local = ckpt.simulation_metadata.freq.n_cg
                band_ranges_local = (
                    list(ckpt.token_metadata.band_ranges)
                    if ckpt.token_metadata.band_ranges else [(0, n_cg_local)]
                )
                for mode in ("full", "block_theta_data", "band_local"):
                    try:
                        m = make_attention_mask(
                            mode, schema_local.theta_dim, n_cg_local, band_ranges_local,
                        )
                    except Exception:
                        continue
                    if m is None:
                        n = schema_local.theta_dim + len(band_ranges_local)
                        arr = np.ones((n, n), dtype=np.float32)
                    else:
                        arr = np.asarray(m, dtype=np.float32)
                    fig, ax = plt.subplots(figsize=(4, 4))
                    ax.imshow(arr, cmap="gray_r", aspect="equal", vmin=0, vmax=1)
                    ax.axhline(schema_local.theta_dim - 0.5, color="tab:red", lw=0.5)
                    ax.axvline(schema_local.theta_dim - 0.5, color="tab:red", lw=0.5)
                    ax.set_title(f"attention mask — {mode}", fontsize=10)
                    pdf.savefig(fig, dpi=150, bbox_inches="tight"); plt.close(fig)

    # ── Manifest ───────────────────────────────────────────────────────
    manifest = {
        "save_dir": str(save_dir),
        "data_root": str(data_root),
        "checkpoint": ckpt_path.name,
        "ckpt_step": int(getattr(ckpt, "step", 0)),
        "ckpt_best_loss": (
            float(ckpt.best_loss)
            if getattr(ckpt, "best_loss", None) is not None else None
        ),
        "sampler": {
            "kind": eff_kind,                       # the EFFECTIVE family (provenance)
            "method": sampler_cfg.method,           # scoresbibm flavour (score_sde only)
            "num_steps": int(sampler_cfg.num_steps),
            "batch_size": int(sampler_cfg.batch_size),
            "epsilon_level": float(sampler_cfg.epsilon_level),
            "epsilon_taper": str(sampler_cfg.epsilon_taper),
            "time_grid": str(sampler_cfg.time_grid),  # velocity_ode only
        },
        "rng_seed": int(rng_seed),
        "n_obs": n_obs,
        "wall_time_s": time.time() - t0,
        # Which sweep produced the ranks. A "shared" bundle's SBC and TARP are
        # Monte-Carlo dependent as well as data dependent, and that has to travel
        # with the numbers rather than live in a commit message.
        "sweep_mode": str(sweep_mode),
        "obs_chunk": int(obs_chunk),
        "n_trials_sbc": int(cfg.sbc.n_trials),
        "n_trials_tarp": int(cfg.tarp.n_trials),
        "n_post_sbc": int(cfg.sbc.n_post),
        "n_post_tarp": int(cfg.tarp.n_post),
        "use_reference_if_present": bool(cfg.use_reference_if_present),
        # Explicit switch states + the resulting skip list, so a bundle with
        # missing outputs is self-describing (skipped != failed).
        "sbc_enabled": bool(cfg.sbc.enabled),
        "tarp_enabled": bool(cfg.tarp.enabled),
        "c2st_vs_reference": bool(cfg.c2st.vs_reference),
        "divergences_enabled": bool(cfg.divergences.enabled),
        "skipped": skipped,
    }
    (diag_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if segment_panel_stats:
        # The numbers behind the segment panels, so they are readable (and
        # diff-able across runs) without reopening a figure.
        #
        # MERGE, do not overwrite. Several panels share this file and a STAGED
        # suite computes them in different jobs (`glitch_multiplicity` rides on
        # the SBC draws, `segment_count` needs its own sampling), so a plain write
        # would delete an earlier stage's panel without any error. Keys this
        # invocation produced win; everything else is carried forward.
        panels_path = diag_dir / "segment_panels.json"
        merged: dict = {}
        if panels_path.exists():
            try:
                prev = json.loads(panels_path.read_text())
                if isinstance(prev, dict):
                    merged.update(prev)
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[diag] note: {panels_path.name} was unreadable "
                      f"({type(exc).__name__}); rewriting from this run only",
                      flush=True)
        merged.update(segment_panel_stats)
        panels_path.write_text(json.dumps(merged, indent=2, default=float))
    print(f"[diag] done in {manifest['wall_time_s']:.1f}s; report at {report_path}", flush=True)
    return report_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-of-training simreturn diagnostics.")
    parser.add_argument("--save-dir", required=True, help="Path to <run>/checkpoints/ root.")
    parser.add_argument("--data-root", default=None,
                        help="Override training_config['data_root'] from the checkpoint.")
    # THE TRAIN YAML AS THE SOURCE OF TRUTH. With `--config` the YAML's
    # `training.diagnostics` block is the base and any flag given explicitly
    # overrides it; that is the only way a standalone job reaches the fields that
    # have no flag (the panels, `sbc.radius_statistic`, `sbc.families`). With no
    # `--config` the CLI's own defaults apply (`_pick`'s third argument, which
    # differ from `DiagnosticsConfig`'s).
    parser.add_argument("--config", default=None,
                        help="Train YAML whose training.diagnostics block seeds "
                             "the configuration (explicit flags still win).")
    parser.add_argument("--n-obs", type=int, default=None)
    parser.add_argument("--n-trials-sbc", type=int, default=None)
    parser.add_argument("--n-post-sbc", type=int, default=None)
    parser.add_argument("--n-trials-tarp", type=int, default=None)
    parser.add_argument("--n-post-tarp", type=int, default=None)
    parser.add_argument("--n-corner-samples", type=int, default=None)
    parser.add_argument("--sampler-method", default=None,
                        help="Override the checkpoint's sampler.method ('sde' or "
                             "'ode') for EVERY posterior draw in the suite. run54 "
                             "runs the population suite on both routes, because "
                             "importance sampling is forced onto the PF-ODE and a "
                             "calibration certificate from the SDE would describe "
                             "a different object. Pair with --diag-subdir.")
    parser.add_argument("--diag-subdir", default=None,
                        help="Write artifacts to diagnostics/<SUBDIR>/ instead of "
                             "diagnostics/. Use 'sde'/'ode' so the two sampler "
                             "routes do not overwrite each other; this is the "
                             "layout simreturn.cli.compare reads.")
    parser.add_argument("--sampler-batch-size", type=int, default=None,
                        help="Override the checkpoint's sampler.batch_size for "
                             "every posterior draw. [measured, H100] 64 is 1.71x "
                             "faster than 32 at n_post=64 (8.82 vs 15.12 s per "
                             "trial) for 12.2 GiB peak. Cheapest knob in the job.")
    parser.add_argument("--sampler-time-grid", default=None,
                        choices=("uniform", "lnsigma"),
                        help="Override the checkpoint's sampler.time_grid for every "
                             "velocity-ODE draw (inert for the score-SDE). 'uniform' "
                             "is the pre-2026-10-09 grid, which broadens posterior "
                             "directions narrower than ~0.01 network units; "
                             "'lnsigma' does not. Must match the grid the sweep "
                             "chunks were drawn on. Pair with --diag-subdir.")
    parser.add_argument("--no-report", action="store_true",
                        help="Don't compose figs/report.pdf (still emits per-figure PNGs).")
    parser.add_argument("--skip-sbc", action="store_true",
                        help="Skip the SBC recomputation. An existing "
                             "diagnostics/sbc_ranks.npz is reused for the report page.")
    parser.add_argument("--skip-tarp", action="store_true",
                        help="Skip TARP (both variants). Existing "
                             "diagnostics/tarp_*.npz are reused for the report page.")
    # STAGE CONTROL. A large suite does not fit one partition slot, so it is
    # split across jobs. The couplings that decide the split: the
    # glitch-multiplicity panel is a re-binning of the SBC pass and L-C2ST reuses
    # its draws, so both must run in the SBC process, while TARP, the corners and
    # the segment panel are independent.
    parser.add_argument("--skip-segment-panel", action="store_true",
                        help="Skip the segment-count (gap) generalisation panel.")
    parser.add_argument("--segment-panel-trials", type=int, default=None,
                        help="Override segment_count_panel.n_trials. The panel is "
                             "the one that needs its OWN sampling (it masks chunks "
                             "the SBC pass never saw), so it costs n_trials x "
                             "n_post x len(n_present) draws: at 512 x 64 x 6 that "
                             "is ~7.5 h. Lower it to rehearse the stage.")
    parser.add_argument("--skip-glitch-panel", action="store_true",
                        help="Skip the glitch-multiplicity panel (free when SBC "
                             "runs; meaningless without it).")
    # NOT a stage flag: the per-observation loop also builds the C2ST sample
    # sets and the posterior summaries. It runs in every stage and is idempotent
    # (the per-obs RNG is keyed on `obs_seed(i)`), so every stage's report
    # carries it.
    parser.add_argument("--skip-c2st-vs-reference", action="store_true",
                        help="Skip the C2ST-vs-MCMC-reference rows. The reference-free "
                             "self-guardrail + vs-prior rows and the MCMC corner "
                             "overlays are kept.")
    parser.add_argument("--skip-divergences", action="store_true",
                        help="Skip the kNN-KL/JSD reference divergences.")
    # L-C2ST (Linhart et al. 2023): the LOCAL calibration test. Without `--config`
    # it runs only with `--lc2st`; with `--config` the YAML decides (on by default,
    # reusing the SBC draws), and `--no-lc2st` forces it off. See the `lc2st=`
    # block below.
    parser.add_argument("--lc2st", action="store_true",
                        help="Run the L-C2ST local calibration test.")
    parser.add_argument("--no-lc2st", action="store_true",
                        help="Force L-C2ST off even if --config enables it.")
    parser.add_argument("--lc2st-n-cal", type=int, default=None,
                        help="Calibration draws per obs (cost scales with this).")
    parser.add_argument("--lc2st-n-null", type=int, default=None,
                        help="Null-hypothesis permutations for the p-value.")
    parser.add_argument("--lc2st-n-obs-draws", type=int, default=None,
                        help="Posterior draws per obs evaluated on the L-C2ST map.")
    parser.add_argument("--lc2st-max-obs", type=int, default=None,
                        help="How many reference obs to run L-C2ST on.")
    parser.add_argument("--lc2st-x-dim", type=int, default=None)
    parser.add_argument("--lc2st-no-embedder", action="store_true",
                        help="Condition on raw x instead of the trained embedding.")
    parser.add_argument("--checkpoint", default=None,
                        help="Pin one checkpoint file under --save-dir, e.g. "
                             "'checkpoint_final.pkl'. Default is the historical "
                             "best > final > latest. Section III pins `final`: "
                             "checkpoint_best lands at a different fraction of "
                             "the schedule in every arm (232k-398k) while every "
                             "arm completed its anneal.")
    parser.add_argument("--sweep-mode", default="legacy", choices=("shared", "legacy"),
                        help="'legacy' (default): the two independent "
                             "per-trial-keyed loops, bit-identical to every sweep "
                             "taken before 2026-08-27, so no existing run's "
                             "diagnostics change under this flag's default. "
                             "'shared': ONE batched sweep feeds SBC, TARP and the "
                             "population width table (they already selected the "
                             "same test pairs). Section III runs the shared sweep "
                             "through `cli.diag_chunk sweep`, which is explicit, so "
                             "this flag only matters for a monolithic in-driver run.")
    parser.add_argument("--obs-chunk", type=int, default=32,
                        help="vmap width of the shared sweep. MEASURE IT: the "
                             "batched path was 0.53x at 2 and 1.31x at 8 on run54's "
                             "weights, and 2.1x at 32 on run55's. scripts/"
                             "sweep_timing.py reports s/trial per arm.")
    parser.add_argument("--save-sweep-draws", action="store_true",
                        help="Persist every posterior draw of the sweep "
                             "(~71 MB at 16384 x 64 x 17). Makes every later "
                             "statistic recomputable without a GPU.")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    # Base configuration: the train YAML's `training.diagnostics` block when
    # --config is given, else the CLI's own defaults. `_pick` keeps the
    # precedence one-directional and explicit (CLI over YAML over default),
    # which is why every overridable flag defaults to None above.
    base = DiagnosticsConfig()
    if args.config:
        import yaml

        with open(args.config) as fh:
            doc = yaml.safe_load(fh) or {}
        blk = ((doc.get("training") or {}).get("diagnostics")) or {}
        if not blk:
            raise SystemExit(
                f"--config {args.config}: no `training.diagnostics:` block found. "
                "Point it at the run's TRAIN yaml."
            )
        base = parse_diagnostics_config(blk)
        print(f"[diag] configuration seeded from {args.config}", flush=True)

    def _pick(cli, yaml_value, default):
        if cli is not None:
            return cli
        return yaml_value if args.config else default

    cfg = DiagnosticsConfig(
        enabled=True, run_after_training=False,
        n_obs=int(_pick(args.n_obs, base.n_obs, 5)),
        sbc=replace(
            base.sbc,
            enabled=base.sbc.enabled and not args.skip_sbc,
            n_trials=int(_pick(args.n_trials_sbc, base.sbc.n_trials, 200)),
            n_post=int(_pick(args.n_post_sbc, base.sbc.n_post, 200)),
        ),
        tarp=replace(
            base.tarp,
            enabled=base.tarp.enabled and not args.skip_tarp,
            n_trials=int(_pick(args.n_trials_tarp, base.tarp.n_trials, 200)),
            n_post=int(_pick(args.n_post_tarp, base.tarp.n_post, 200)),
        ),
        c2st=replace(base.c2st,
                     vs_reference=base.c2st.vs_reference
                     and not args.skip_c2st_vs_reference),
        corners=replace(
            base.corners,
            n_samples=int(_pick(args.n_corner_samples, base.corners.n_samples, 2000)),
        ),
        divergences=replace(base.divergences,
                            enabled=base.divergences.enabled
                            and not args.skip_divergences),
        lc2st=replace(
            base.lc2st,
            # `_Lc2stCfg.enabled` DEFAULTS TRUE (it rides on the SBC pass), but a
            # bare CLI invocation (no --config) runs it only with --lc2st: with
            # fresh sampling it is the one genuinely expensive diagnostic.
            enabled=((base.lc2st.enabled if args.config else False)
                     or bool(args.lc2st)) and not args.no_lc2st,
            n_cal=int(_pick(args.lc2st_n_cal, base.lc2st.n_cal, 128)),
            n_null=int(_pick(args.lc2st_n_null, base.lc2st.n_null, 100)),
            n_obs_draws=int(_pick(args.lc2st_n_obs_draws, base.lc2st.n_obs_draws, 400)),
            max_obs=int(_pick(args.lc2st_max_obs, base.lc2st.max_obs, 5)),
            x_dim=int(_pick(args.lc2st_x_dim, base.lc2st.x_dim, 16)),
            use_embedder=base.lc2st.use_embedder and not args.lc2st_no_embedder,
        ),
        segment_count_panel=replace(
            base.segment_count_panel,
            enabled=base.segment_count_panel.enabled and not args.skip_segment_panel,
            n_trials=int(_pick(args.segment_panel_trials,
                               base.segment_count_panel.n_trials, 512)),
        ),
        glitch_multiplicity_panel=replace(
            base.glitch_multiplicity_panel,
            enabled=(base.glitch_multiplicity_panel.enabled
                     and not args.skip_glitch_panel),
        ),
        save_report_pdf=base.save_report_pdf and not args.no_report,
        use_reference_if_present=base.use_reference_if_present,
        forward_process_plot=base.forward_process_plot,
        attention_mask_preview=base.attention_mask_preview,
    )
    run_diagnostics(args.save_dir, cfg, data_root=args.data_root,
                    rng_seed=int(args.seed),
                    sampler_batch_size=args.sampler_batch_size,
                    sampler_method=args.sampler_method,
                    sampler_time_grid=args.sampler_time_grid,
                    diag_subdir=args.diag_subdir,
                    checkpoint_name=args.checkpoint,
                    sweep_mode=args.sweep_mode,
                    obs_chunk=int(args.obs_chunk),
                    save_sweep_draws=bool(args.save_sweep_draws))
    return 0


if __name__ == "__main__":
    sys.exit(main())
