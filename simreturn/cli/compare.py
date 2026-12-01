#!/usr/bin/env python
"""`comparisons.csv`: every posterior-comparison number, each WITH ITS NULL.

One tidy row per `(observation, sampler, correction, metric)`, with a `null`
column. That column is the point of this module: a calibration statistic quoted
without its null is not a measurement, and making the null a field of the output
format makes that structural rather than a habit. Only note rows
(`c2st/most_sensitive`) and metrics that failed leave it empty.

    correction = "raw"     the network posterior as drawn
                 "is"      after importance-sampling reweighting (weighted rows)
                 "is_sir"  the SIR resample of the IS draws (JSD and C2ST only)

    sampler    = "sde" | "ode"   (`--samplers`, default both): certifying
                 calibration with one sampler while reporting corners from the
                 other would compare different objects. IS is ODE-only, so its
                 rows carry sampler "ode".

Metrics, and where each null comes from:

    c2st/<clf>       AUROC per classifier, null = the same classifier run on a
                     SPLIT OF THE REFERENCE (the self-guardrail), pooled over
                     references at the panel's own size, so the null absorbs
                     sample size, dimension and classifier together
    w1_scaled/<p>    per-parameter W1 in reference-sigma units, null from
                     `wasserstein_self_null`
    sliced_w1        joint W1 over random projections, same null
    mahalanobis_r2   truth's squared radius, null = chi^2_p (mean p, sd sqrt(2p))
    mahalanobis_u    distribution-free radius rank, null = Uniform(0, 1)
                     (unweighted rows only)
    jsd/<p>          per-parameter Jensen-Shannon, null from reference splits

Inputs, under `--run-dir`: `reference/posterior_mcmc_obs<i>.npz` (the eryn
reference; a chain that failed its convergence gate is skipped unless
`--use-failed-references`) with `reference/obs<i>.npz` (the truth),
`checkpoints/diagnostics/<sampler>/posterior_obs<i>.npz` and, when present,
`checkpoints/diagnostics/is/is_obs<i>.npz` (an importance-sampling driver's output).

Runs in EITHER env: it reads npz files and needs no model and no likelihood.

    python -m simreturn.cli.compare --run-dir runs/<run_id>
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _load_theta(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=True) as z:
        if "theta" not in z.files:
            return None
        return np.asarray(z["theta"], dtype=np.float64)


def _obs_indices(run_dir: Path) -> list[int]:
    out = []
    for p in (run_dir / "reference").glob("posterior_mcmc_obs*.npz"):
        try:
            out.append(int(p.stem.split("obs")[-1]))
        except ValueError:
            continue
    return sorted(out)


def _eryn_is_usable(run_dir: Path, idx: int, require_gate: bool) -> tuple[bool, str]:
    """Honour the reference convergence gate written by `reference/runners.py`."""
    import json

    p = run_dir / "reference" / f"posterior_mcmc_obs{idx}.npz"
    with np.load(p, allow_pickle=True) as z:
        if "extras_json" not in z.files:
            return True, "no extras (pre-gate chain)"
        e = json.loads(str(z["extras_json"]))
    if "converged" not in e:
        return True, "pre-gate chain: no verdict recorded"
    if e["converged"]:
        return True, f"tau_ratio {e.get('gate_tau_ratio', float('nan')):.1f}, ESS {e.get('ess', 0):.0f}"
    why = "; ".join(e.get("gate_reasons", []))
    return (not require_gate), f"FAILED GATE: {why}"


CSV_FIELDS = ["obs", "sampler", "correction", "metric", "value", "null",
              "null_sd", "z", "n_samples", "n_reference", "note"]


def _write_rows(out_path: Path, rows: list[dict[str, Any]]) -> None:
    """Rewrite the whole CSV atomically. Called after every observation."""
    tmp = out_path.with_name(out_path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out_path)


#: Sizes the pooled C2ST null is measured at. A panel is scored at the largest
#: grid value it can fill, so a run with 20 differently sized SIR clouds needs a
#: handful of pools instead of 20. The cost of snapping down is a few hundred
#: discarded draws; the cost of NOT matching is a z inflated by sqrt(n_pool/n).
C2ST_SIZE_GRID: tuple[int, ...] = (250, 500, 1000, 2000, 4000, 8000, 10000)


def c2st_grid_size(n: int) -> int:
    """Largest `C2ST_SIZE_GRID` value <= n (or the smallest grid value)."""
    ok = [g for g in C2ST_SIZE_GRID if g <= int(n)]
    return max(ok) if ok else int(min(C2ST_SIZE_GRID))


def effective_n(theta: np.ndarray, weights: np.ndarray | None) -> int:
    """The sample size a statistic on `theta` actually carries.

    Unweighted: the row count. Weighted (the IS rows): Kish's effective sample
    size `1 / sum(w^2)`, because a 5000-draw cloud whose weights collapse onto
    300 points is a 300-point measurement and must be scored against a
    300-point null.
    """
    n = int(len(theta))
    if weights is None:
        return n
    w = np.asarray(weights, dtype=np.float64)
    s = float(np.sum(w ** 2))
    return int(np.clip(round(1.0 / s) if s > 0 else n, 2, n))


def downsample_reference(ref: np.ndarray, n: int, *, seed: int) -> np.ndarray:
    """A RANDOM `n`-row subsample of the reference chain.

    eryn returns ~1e6 draws where the network returns ~1e3, and every
    two-sample statistic here has a finite-sample floor set by the SMALLER
    cloud. At mixed sizes the null (two large reference halves) sits far below
    the value's own floor (by about sqrt(n_half / n) for the W1 statistics), so
    the verdict is wrong. Matching BOTH sides to `n` also makes the
    symmetric self-null exact rather than sqrt(2) conservative, because the value
    and the null are then the same construction.

    RANDOM, never a contiguous head: early chain samples are autocorrelated and
    unrepresentative (see `inference.sample_compare._balanced_random_subsample`).
    """
    ref = np.asarray(ref, dtype=np.float64)
    if n >= len(ref):
        return ref
    rng = np.random.default_rng(seed)
    return ref[rng.permutation(len(ref))[:n]]


def reference_nulls(
    ref: np.ndarray, n: int, *, n_rep: int, n_proj: int, seed: int,
) -> dict[str, Any]:
    """W1, sliced-W1 and JSD nulls, all at `n` per side, from reference splits.

    Depends only on `(ref, n, seed)`, so the caller computes it ONCE per
    (observation, n) and shares it across samplers and corrections. Each rep
    draws two DISJOINT random `n`-row halves of the reference, which is the
    same construction as the reported statistic (network `n` vs reference `n`),
    so the comparison is like-for-like rather than sqrt(2) conservative.
    """
    from simreturn.inference.posterior_metrics import wasserstein_self_null
    from simreturn.inference.sample_compare import jsd_per_param

    ref = np.asarray(ref, dtype=np.float64)
    out = dict(wasserstein_self_null(ref, n_rep=n_rep, n_proj=n_proj,
                                     seed=seed, n_sub=int(n)))
    rng = np.random.default_rng(seed + 31)
    h = min(int(n), len(ref) // 2)
    js = []
    for _ in range(int(n_rep)):
        perm = rng.permutation(len(ref))
        js.append(jsd_per_param(ref[perm[:h]], ref[perm[h:2 * h]]))
    out["jsd_null_median"] = np.median(np.asarray(js, dtype=np.float64), axis=0)
    out["n_sub"] = int(h)
    return out


def _rows_for(
    obs: int, sampler: str, correction: str,
    theta: np.ndarray, ref: np.ndarray, names: list[str],
    theta_true: np.ndarray | None,
    weights: np.ndarray | None,
    *, n_proj: int, null_reps: int, c2st_n: int, seed: int,
    skip_c2st: bool, c2st_null: dict | None = None,
    ref_null: dict[str, Any] | None = None,
    metrics: tuple[str, ...] = ("wasserstein", "jsd", "mahalanobis", "c2st"),
) -> list[dict[str, Any]]:
    from simreturn.inference.posterior_metrics import (
        mahalanobis_rank,
        mahalanobis_truth,
        sliced_wasserstein,
        wasserstein_per_param,
        wasserstein_self_null,
    )
    from simreturn.inference.sample_compare import C2ST_CLASSIFIERS, c2st_panel, jsd_per_param

    rows: list[dict[str, Any]] = []
    n_full = int(len(ref))
    n_eff = effective_n(theta, weights)
    # Every statistic below is evaluated against a reference downsampled to the
    # size the network posterior actually carries. See `downsample_reference`.
    ref = downsample_reference(ref, n_eff, seed=seed + 7919 + obs)
    size_note = f"eryn downsampled {n_full} -> {len(ref)} to match n_eff={n_eff}"

    def add(metric, value, null=None, null_sd=None, z=None, note=""):
        rows.append({
            "obs": obs, "sampler": sampler, "correction": correction,
            "metric": metric, "value": value, "null": null,
            "null_sd": null_sd, "z": z,
            "n_samples": int(len(theta)), "n_reference": int(len(ref)),
            "note": note,
        })

    # --- Wasserstein --------------------------------------------------------
    # `ref_null` is the reference-only null, hoisted to the caller: it is a
    # function of (ref, obs, n_eff) alone, so recomputing it for every
    # (sampler, correction) would repeat the same number 2-4 times.
    if "wasserstein" in metrics:
        w = wasserstein_per_param(theta, ref, samples_weights=weights)
        sw = sliced_wasserstein(theta, ref, samples_weights=weights,
                                n_proj=n_proj, seed=seed + obs)
        null = ref_null if ref_null is not None else reference_nulls(
            ref, n_eff, n_rep=null_reps, n_proj=n_proj, seed=seed + obs)
        for j, nm in enumerate(names):
            add(f"w1_scaled/{nm}", float(w["w1_scaled"][j]),
                float(null["w1_scaled_null_median"][j]),
                note=f"units: reference marginal sigma; {size_note}")
        add("sliced_w1", sw["sliced_w1"], null["sliced_w1_null_median"],
            note=f"{n_proj} projections, reference-whitened; {size_note}")

    # --- Jensen-Shannon -----------------------------------------------------
    if "jsd" in metrics:
        try:
            j_obs = jsd_per_param(theta, ref)
            null = ref_null if ref_null is not None else reference_nulls(
                ref, n_eff, n_rep=null_reps, n_proj=n_proj, seed=seed + obs)
            j_null = null["jsd_null_median"]
            for j, nm in enumerate(names):
                add(f"jsd/{nm}", float(np.asarray(j_obs)[j]),
                    float(np.asarray(j_null)[j]), note=size_note)
        except Exception as e:  # noqa: BLE001
            add("jsd", float("nan"), note=f"unavailable: {type(e).__name__}: {e}")

    # --- Mahalanobis --------------------------------------------------------
    if theta_true is not None and "mahalanobis" in metrics:
        m = mahalanobis_truth(theta, theta_true, weights=weights)
        add("mahalanobis_r2", m["r2"], m["chi2_null_mean"], m["chi2_null_sd"],
            (m["r2"] - m["chi2_null_mean"]) / m["chi2_null_sd"],
            note=f"implied width ratio {m['implied_width_ratio']:.3f}")
        if weights is None:
            u = mahalanobis_rank(theta, theta_true, seed=seed + obs)
            add("mahalanobis_u", u["u"], 0.5, float(np.sqrt(1 / 12.0)),
                note="distribution-free; null is Uniform(0,1)")

    # --- C2ST ---------------------------------------------------------------
    if not skip_c2st and "c2st" in metrics:
        panel = c2st_panel(theta, ref, n_max=c2st_n, seed=seed + obs,
                           null_reps=null_reps, null=c2st_null)
        for clf in C2ST_CLASSIFIERS:
            r = panel.get(clf)
            if not isinstance(r, dict):
                continue
            add(f"c2st/{clf}", r["auroc"], r["null_mean"], r["null_sd"], r["z"],
                note=f"n={r['n']} per class"
                     + (f", pooled null over {r['null_reps']} splits"
                        if r.get("null_pooled") else ""))
        if "most_sensitive" in panel:
            add("c2st/most_sensitive", float("nan"),
                note=f"{panel['most_sensitive']} saw the largest z")
    return rows


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None, help="default <run-dir>/checkpoints/diagnostics/comparisons.csv")
    ap.add_argument("--samplers", default="sde,ode")
    ap.add_argument("--c2st-n", type=int, default=10000)
    ap.add_argument("--n-proj", type=int, default=200)
    ap.add_argument("--null-reps", type=int, default=8,
                    help="per-observation null reps, used only when the pooled null is unavailable")
    ap.add_argument("--null-from", type=int, default=8,
                    help="how many references feed the POOLED C2ST null")
    ap.add_argument("--null-reps-per-ref", type=int, default=2,
                    help="splits per reference in the pooled null")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--skip-c2st", action="store_true",
                    help="Wasserstein/JSD/Mahalanobis only (C2ST dominates the runtime)")
    ap.add_argument("--use-failed-references", action="store_true",
                    help="include eryn chains that FAILED the convergence gate "
                         "(off by default: a chain that failed is not evidence)")
    args = ap.parse_args(argv)

    from simreturn.core.contracts import read_metadata_sidecar

    run_dir = Path(args.run_dir)
    diag = run_dir / "checkpoints" / "diagnostics"
    out_path = Path(args.out) if args.out else diag / "comparisons.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    names = [s.name for s in read_metadata_sidecar(run_dir).schema.specs]
    samplers = [s.strip() for s in args.samplers.split(",") if s.strip()]

    obs_all = _obs_indices(run_dir)

    # The C2ST null is pooled across references rather than estimated per
    # observation: it is only weakly a property of WHICH reference is split, and
    # pooling gives more replicates for less compute.
    #
    # It is STRONGLY a property of the sample size (the AUROC null width falls
    # like 1/sqrt(n)): a pool measured at a larger n than the panel inflates
    # every z by sqrt(n_pool / n). So the pool is built PER SIZE, lazily, and
    # each panel is run at the size its pool was measured at. Sizes are snapped
    # to `C2ST_SIZE_GRID`, so a run needs a handful of pools, not one per
    # observation.
    refs: list[np.ndarray] = []
    if not args.skip_c2st:
        for o in obs_all[: args.null_from]:
            ok, _ = _eryn_is_usable(run_dir, o, not args.use_failed_references)
            r = _load_theta(run_dir / "reference" / f"posterior_mcmc_obs{o}.npz")
            if ok and r is not None:
                refs.append(r)

    c2st_pools: dict[int, dict] = {}

    def c2st_null_at(n: int) -> tuple[dict | None, int]:
        """The pooled null measured at `n` per class, and the `n` to score at."""
        n = c2st_grid_size(int(min(n, args.c2st_n)))
        if not refs or n < 100:
            return None, n
        if n not in c2st_pools:
            from simreturn.inference.sample_compare import c2st_null_pool

            print(f"[compare] pooling the C2ST null at n={n} per class from "
                  f"{len(refs)} references x {args.null_reps_per_ref} splits ...",
                  flush=True)
            t0 = time.time()
            c2st_pools[n] = c2st_null_pool(
                refs, n_max=n, seed=args.seed,
                reps_per_reference=args.null_reps_per_ref,
            )
            for clf, v in c2st_pools[n].items():
                print(f"[compare]   {clf:14s} null = {v['null_mean']:.4f} "
                      f"+- {v['null_sd']:.4f}  ({v['null_reps']} splits)", flush=True)
            print(f"[compare]   pool at n={n} took {time.time() - t0:.0f} s", flush=True)
        return c2st_pools[n], n

    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for obs in obs_all:
        ok, why = _eryn_is_usable(run_dir, obs, not args.use_failed_references)
        if not ok:
            skipped.append(f"obs{obs}: {why}")
            print(f"[compare] obs{obs}: SKIPPED -- {why}", flush=True)
            continue
        ref_path = run_dir / "reference" / f"posterior_mcmc_obs{obs}.npz"
        ref = _load_theta(ref_path)
        if ref is None:
            continue
        with np.load(run_dir / "reference" / f"obs{obs}.npz", allow_pickle=False) as z:
            truth = (np.asarray(z["theta_true"], dtype=np.float64)
                     if "theta_true" in z.files else None)

        # The reference-only nulls depend on (ref, obs, n) alone. Build each ONCE
        # and share it across samplers and corrections (3-4 uses per observation;
        # each costs minutes on a 1e6-draw chain).
        null_cache: dict[int, dict[str, Any]] = {}

        def nulls_for(n: int) -> dict[str, Any]:
            if n not in null_cache:
                null_cache[n] = reference_nulls(
                    ref, n, n_rep=args.null_reps, n_proj=args.n_proj,
                    seed=args.seed + obs)
            return null_cache[n]

        t_obs = time.time()
        for sampler in samplers:
            th = _load_theta(diag / sampler / f"posterior_obs{obs}.npz")
            if th is None:
                continue
            n_raw = effective_n(th, None)
            null_raw, c2st_n_raw = c2st_null_at(min(n_raw, len(ref)))
            rows += _rows_for(obs, sampler, "raw", th, ref, names, truth, None,
                              n_proj=args.n_proj, null_reps=args.null_reps,
                              c2st_n=c2st_n_raw, seed=args.seed,
                              skip_c2st=args.skip_c2st, c2st_null=null_raw,
                              ref_null=nulls_for(n_raw))

        # IS is ODE-only by construction.
        is_path = diag / "is" / f"is_obs{obs}.npz"
        if is_path.exists():
            with np.load(is_path, allow_pickle=False) as z:
                th_is = np.asarray(z["theta"], dtype=np.float64)
                lw = np.asarray(z["log_w"], dtype=np.float64)
            good = np.isfinite(lw)
            wts = np.zeros_like(lw)
            wts[good] = np.exp(lw[good] - lw[good].max())
            if wts.sum() > 0:
                wts /= wts.sum()
                rows += _rows_for(obs, "ode", "is", th_is, ref, names, truth, wts,
                                  n_proj=args.n_proj, null_reps=args.null_reps,
                                  c2st_n=args.c2st_n, seed=args.seed,
                                  skip_c2st=True,  # weighted: classifier needs the SIR cloud
                                  ref_null=nulls_for(effective_n(th_is, wts)))
                sir = np.asarray(np.load(is_path)["theta_sir"], dtype=np.float64)
                if len(sir) >= 100 and not args.skip_c2st:
                    # The SIR cloud is capped at the ESS, so C2ST here is scored
                    # on exactly as many points as the weights actually carry.
                    # `metrics=` restricts this call to JSD and C2ST: the
                    # Wasserstein block is the slow one, and the weighted `is`
                    # rows above already carry it.
                    null_sir, c2st_n_sir = c2st_null_at(min(len(sir), len(ref)))
                    rows += _rows_for(
                        obs, "ode", "is_sir", sir, ref, names, truth, None,
                        n_proj=args.n_proj, null_reps=args.null_reps,
                        c2st_n=c2st_n_sir, seed=args.seed,
                        skip_c2st=False, c2st_null=null_sir,
                        ref_null=nulls_for(effective_n(sir, None)),
                        metrics=("jsd", "c2st"))

        # Write after EVERY observation: the job runs under a partition time cap,
        # and a wall-clock kill must not discard the observations already done.
        _write_rows(out_path, rows)
        print(f"[compare] obs{obs}: {len(rows)} rows so far "
              f"({time.time() - t_obs:.0f} s this observation)", flush=True)

    if not rows:
        print("[compare] no comparable posteriors found; nothing written")
        return 1

    _write_rows(out_path, rows)
    print(f"[compare] wrote {len(rows)} rows -> {out_path}")
    if skipped:
        print(f"[compare] {len(skipped)} observation(s) excluded by the reference "
              f"convergence gate:")
        for s in skipped:
            print(f"[compare]   {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
