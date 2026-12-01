"""Framework-agnostic sample-comparison metrics for posterior diagnostics.

Everything here consumes plain numpy arrays of posterior samples and knows
nothing about checkpoints, JAX, embedders, or the simulator. That keeps the
science (the statistic + its calibration) decoupled from the architecture, so
these functions are unit-testable in isolation and stay valid when the network
or embedder changes.

Contents:

  c2st_auroc            : hardened two-sample classifier AUROC (the fixed C2ST).
  make_c2st_classifier / c2st_panel / c2st_null_pool
                        : C2ST over three classifiers, each with its own null.
  c2st_self_consistency : the synthetic identical-samples guardrail (-> 0.5).
  coordinate_parity_report : per-axis scale/location audit of two sample sets.
  kl_divergence_knn     : Kozachenko-Leonenko / Wang kNN estimator of KL(P||Q);
                          `symmetric_kl_knn` symmetrises it.
  jsd_per_param         : per-parameter (1-D) Jensen-Shannon divergence.
  posterior_divergences : KL (symmetrised) + per-param JSD between two sets;
                          `divergence_matrix` over a list of sets.
  lc2st_local           : L-C2ST (Linhart et al. 2023) core on precomputed
                          (Z, X) features; returns the local statistic, a
                          permutation-null p-value, and the per-theta map.

Design note on the C2ST subsample: `c2st_auroc` draws a RANDOM balanced
subsample of both inputs, never their first `n` rows. For an eryn chain
flattened in (step, walker) order the head is a tiny, highly autocorrelated,
spatially-clustered piece of the posterior, which an RF trivially separates
from a well-mixed simformer set even when the two posteriors agree
(`test_c2st_random_subsample_defeats_chain_order_artifact`). Standardisation is
fit per fold (no train/test leakage). The synthetic guardrail
(`c2st_self_consistency`) returns ~0.5 and pins the behaviour.
"""

from __future__ import annotations

import contextlib
import os
import warnings

import numpy as np

from typing import Any, Callable, Sequence


# The L-C2ST statistic is mean((d - 0.5)**2) with d a probability, so its range
# is EXACTLY [0, 0.25]: the ceiling is attained when the classifier is perfectly
# confident (d in {0, 1}) on every evaluation draw. Because the dynamic range is
# known in closed form, the saturation threshold is stated as a FRACTION of it
# rather than as a bare number.
#
# The flag means "the verdict is meaningless", not "power is reduced", so the
# line sits at HALF the ceiling: a null median above it means the classifier
# has memorised its rows.
#
# `null_median` is returned unconditionally, so a reader can judge the degraded
# middle ground rather than relying on the boolean alone.
LC2ST_STAT_CEILING = 0.25
LC2ST_SATURATION_FRACTION = 0.5


# ---------------------------------------------------------------------------
# C2ST (classifier two-sample test)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _nullctx():
    yield


def _balanced_random_subsample(
    a: np.ndarray, b: np.ndarray, *, n_max: int | None, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Draw a common-size RANDOM subsample of both sets.

    This is the core of the C2ST fix: never take a contiguous head of either
    array (chain-ordered MCMC samples are autocorrelated and unrepresentative).
    Returns `(a_sub, b_sub, n)` with `n = min(len(a), len(b), n_max)`.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    n = min(len(a), len(b))
    if n_max is not None:
        n = min(n, int(n_max))
    ia = rng.permutation(len(a))[:n]
    ib = rng.permutation(len(b))[:n]
    return a[ia], b[ib], n


def c2st_auroc(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 42,
    n_max: int | None = None,
    classifier: Any = None,
    n_jobs: int | None = None,
) -> dict[str, float]:
    """Classifier two-sample test: k-fold AUROC between two sample sets.

    AUROC ~ 0.5 means the two sets are indistinguishable (the posteriors
    agree); AUROC -> 1 means a classifier can perfectly tell them apart.

    Hardening:
      - both inputs are RANDOMLY subsampled to a common size (never a
        contiguous head; see the module docstring);
      - standardisation is fit INSIDE each CV fold via a Pipeline (no
        train/test leakage);
      - the RNG seed drives both the subsample and the CV split.

    Both inputs must already be in the SAME coordinate space (physical
    units); see `coordinate_parity_report` to check that up front.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    if n_jobs is None:
        # Serial by default (see the note at the `cross_val_score` call).
        # `SIMRETURN_C2ST_JOBS` overrides it if a future panel gets big enough
        # for process-level parallelism to pay for itself.
        n_jobs = int(os.environ.get("SIMRETURN_C2ST_JOBS", 0)) or 1

    a, b, n = _balanced_random_subsample(samples_a, samples_b, n_max=n_max, rng=rng)
    if n < max(50, n_folds):
        return {"auroc": float("nan"), "auroc_std": float("nan"), "n": int(n)}

    X = np.concatenate([a, b], axis=0)
    y = np.concatenate([np.ones(n), np.zeros(n)])
    if classifier is None:
        # n_jobs=1: this runs in the JAX env whose XLA CPU backend already holds a
        # per-core thread pool; a second one just oversubscribes. RF on a
        # few-thousand-row, ~13-column table is fast single-threaded anyway.
        classifier = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed)
    elif isinstance(classifier, str):
        classifier = make_c2st_classifier(classifier, seed=seed)
    clf = make_pipeline(StandardScaler(), classifier)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    # PIN BLAS TO ONE THREAD. These matrices are tiny (`quad_logreg` is
    # 3200 x 170 after the degree-2 expansion at n = 2000 per class and
    # theta_dim = 17) and far too small to amortise a fork/join across every
    # core the node has: on many BLAS threads a fit is almost all
    # thread-synchronisation overhead, at an unchanged iteration count.
    #
    # Folds stay SERIAL, which is not the obvious choice: once each fit is that
    # cheap, joblib's process pool costs more than the work it distributes. The
    # AUROC does not depend on either setting.
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:                                      # pragma: no cover
        threadpool_limits = None
    ctx = threadpool_limits(limits=1) if threadpool_limits is not None else _nullctx()
    with ctx:
        scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc", n_jobs=n_jobs)
    return {"auroc": float(scores.mean()), "auroc_std": float(scores.std()), "n": int(n)}


# ---------------------------------------------------------------------------
# Three classifiers, each with its own measured null
# ---------------------------------------------------------------------------

#: Classifier family for `c2st_panel`. Three, because no single one is right for
#: every way two posteriors can differ, and which one wins is itself a clue.
C2ST_CLASSIFIERS: tuple[str, ...] = ("quad_logreg", "random_forest", "mlp")


def make_c2st_classifier(name: str, *, seed: int = 42):
    """Build one of the three C2ST classifiers by name.

    `quad_logreg`: logistic regression on degree-2 polynomial features.
        For two Gaussians differing in SCALE the Bayes-optimal discriminant is a
        function of the quadratic form `z^T Sigma^-1 z`, which polynomial
        features represent EXACTLY and axis-aligned trees approximate badly, so
        against a known width error it recovers far more of the Bayes signal
        than RandomForest. Over-broadening is the dominant failure mode in this
        project, so this is the sensitive probe. Its blind spot is the flip side
        of the same fact: it cannot express a multimodal or heavy-tailed
        difference.

    `random_forest`: the historical default, kept UNCHANGED so older numbers
        stay comparable, and kept at all because it is the stronger of the three
        against exactly what `quad_logreg` cannot see.

    `mlp`: what the C2ST literature and the `sbi` package actually use. Adam
        with early stopping; `lbfgs` saturates in-sample (see
        `_default_lc2st_classifier`), so it is deliberately not an option here.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures

    if name == "quad_logreg":
        return make_pipeline(
            PolynomialFeatures(2, include_bias=False),
            LogisticRegression(C=1.0, max_iter=3000, random_state=seed),
        )
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed)
    if name == "mlp":
        # Tuned for cost, not shrunk blindly: (32, 32) with early stopping, a
        # loose tol and batch 256 keeps the sensitivity of a (64, 64) default at
        # a fraction of its cost (most of that cost was convergence-criterion
        # slack, not capacity), while a single 64-unit layer loses it. The MLP is
        # the most sensitive of the three on a pure scale difference and still
        # the slowest, which is why `c2st_null_pool` exists.
        return MLPClassifier(
            hidden_layer_sizes=(32, 32), max_iter=300,
            early_stopping=True, tol=1e-3, n_iter_no_change=5,
            batch_size=256, random_state=seed,
        )
    raise ValueError(f"unknown C2ST classifier {name!r}; expected one of {C2ST_CLASSIFIERS}")


def c2st_null_pool(
    references: Sequence[np.ndarray],
    *,
    classifiers: Sequence[str] = C2ST_CLASSIFIERS,
    n_folds: int = 5,
    seed: int = 42,
    n_max: int | None = None,
    reps_per_reference: int = 2,
) -> dict[str, dict[str, float]]:
    """Estimate the C2ST null ONCE, pooled over several reference clouds.

    The self-guardrail null is the distribution of AUROC under "both clouds are
    draws from the same distribution" at a given (n, dimension, classifier). It
    is only weakly a property of WHICH observation's reference is split, so
    estimating it per observation both costs N_obs times more and estimates it
    from fewer replicates. Pooling is cheaper AND better: with 20 references at
    2 reps each the null has 40 draws instead of 8.

    This matters because the null is the dominant cost: a per-observation null
    multiplies the fits by observations x samplers x reps, and an MLP fit is
    much slower than the linear classifiers'.
    """
    out: dict[str, dict[str, float]] = {}
    for name in classifiers:
        vals: list[float] = []
        for i, ref in enumerate(references):
            ref = np.asarray(ref, dtype=np.float64)
            if len(ref) < 200:
                continue
            rng = np.random.default_rng(seed + 1301 + i)
            # Only `2 * n_max` rows are ever used, so take the halves out of a
            # `2 * n_max` window of the permutation rather than gathering two
            # full halves of a large reference chain and letting
            # `_balanced_random_subsample` discard almost all of them. Two
            # disjoint random n_max-subsets either way, so the null is
            # distributionally unchanged.
            keep = len(ref) if n_max is None else min(len(ref), 2 * int(n_max))
            for r in range(int(reps_per_reference)):
                perm = rng.permutation(len(ref))[:keep]
                h = keep // 2
                v = c2st_auroc(ref[perm[:h]], ref[perm[h:2 * h]],
                               n_folds=n_folds, seed=seed + 17 * i + r,
                               n_max=n_max, classifier=name)["auroc"]
                if np.isfinite(v):
                    vals.append(float(v))
        a = np.asarray(vals, dtype=float)
        out[name] = {
            "null_mean": float(a.mean()) if a.size else float("nan"),
            "null_sd": float(a.std(ddof=1)) if a.size > 1 else float("nan"),
            "null_reps": int(a.size),
        }
    return out


def c2st_panel(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    *,
    classifiers: Sequence[str] = C2ST_CLASSIFIERS,
    n_folds: int = 5,
    seed: int = 42,
    n_max: int | None = None,
    null_reps: int = 8,
    null: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """C2ST across several classifiers, each reported WITH ITS OWN NULL.

    An AUROC is meaningless without the spread of the same statistic under "the
    two clouds are the same distribution", because that spread depends on the
    sample size, the dimension AND the classifier. So for every classifier this
    also splits `samples_b` in half and runs the identical test, `null_reps`
    times, and reports the resulting mean and sd. `z` is how many null standard
    deviations the observed AUROC sits above the null mean, and it is the number
    to read, not the AUROC.
    """
    a = np.asarray(samples_a, dtype=np.float64)
    b = np.asarray(samples_b, dtype=np.float64)
    out: dict[str, Any] = {"n_requested": None if n_max is None else int(n_max)}
    for name in classifiers:
        obs = c2st_auroc(a, b, n_folds=n_folds, seed=seed, n_max=n_max, classifier=name)
        if null is not None and name in null:
            # Pooled null (see `c2st_null_pool`): estimated once across many
            # references rather than per observation.
            mu = float(null[name]["null_mean"])
            sd = float(null[name]["null_sd"])
            reps = int(null[name].get("null_reps", 0))
            pooled = True
        else:
            nulls = []
            rng = np.random.default_rng(seed + 977)
            for r in range(int(null_reps)):
                perm = rng.permutation(len(b))
                h = len(b) // 2
                nulls.append(
                    c2st_auroc(b[perm[:h]], b[perm[h:2 * h]],
                               n_folds=n_folds, seed=seed + 100 + r,
                               n_max=n_max, classifier=name)["auroc"]
                )
            nulls = np.asarray([v for v in nulls if np.isfinite(v)], dtype=float)
            mu = float(nulls.mean()) if nulls.size else float("nan")
            sd = float(nulls.std(ddof=1)) if nulls.size > 1 else float("nan")
            reps = int(nulls.size)
            pooled = False
        z = (obs["auroc"] - mu) / sd if (np.isfinite(sd) and sd > 0) else float("nan")
        out[name] = {
            "auroc": obs["auroc"],
            "auroc_cv_std": obs["auroc_std"],
            "n": obs["n"],
            "null_mean": mu,
            "null_sd": sd,
            "null_reps": reps,
            "null_pooled": pooled,
            "z": float(z),
        }
    # Which classifier saw the most is diagnostic in itself: quad >> RF points at
    # a scale/shape (near-Gaussian) disagreement, RF >= quad at something the
    # quadratic form cannot express.
    scored = {k: v["z"] for k, v in out.items()
              if isinstance(v, dict) and np.isfinite(v.get("z", np.nan))}
    if scored:
        out["most_sensitive"] = max(scored, key=scored.get)
    return out


def c2st_self_consistency(
    samples: np.ndarray, *, n_folds: int = 5, seed: int = 42, n_max: int | None = None,
) -> dict[str, float]:
    """Synthetic guardrail: split ONE sample set in half and C2ST the halves.

    A correct C2ST returns AUROC ~ 0.5 here by construction (the two halves
    are draws from the same distribution). If this deviates from 0.5 by more
    than sampling noise, the bug is in the C2ST machinery itself, not in the
    posteriors being compared. Run it first.
    """
    s = np.asarray(samples)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(s))
    h = len(s) // 2
    out = c2st_auroc(
        s[perm[:h]], s[perm[h : 2 * h]],
        n_folds=n_folds, seed=seed + 1, n_max=n_max,
    )
    out["n_total"] = int(len(s))
    return out


# ---------------------------------------------------------------------------
# Coordinate-parity audit
# ---------------------------------------------------------------------------

def coordinate_parity_report(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    *,
    names: Sequence[str] | None = None,
    scale_ratio_tol: float = 100.0,
    location_gap_tol: float = 50.0,
) -> dict[str, Any]:
    """Per-axis scale/location audit: are A and B in the same coordinate space?

    Two genuinely-comparable posteriors can shift by a few pooled-sigma per
    axis (that is real disagreement, not a coordinate bug). A *coordinate*
    bug (one set normalised / z-scored, the other physical) shows up as an
    ORDER-OF-MAGNITUDE per-axis scale ratio or an enormous location gap.

    `parity_ok` is False only on those gross signatures:
      - any axis with std ratio > `scale_ratio_tol` (or < 1/tol), or
      - any axis with |mean_a - mean_b| > `location_gap_tol` * pooled_std.

    Returns a dict with `parity_ok` (bool), `message` (str), and per-axis
    `rows` (mean/std/range for each, plus the ratio and gap).
    """
    a = np.asarray(samples_a, dtype=np.float64)
    b = np.asarray(samples_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        return {
            "parity_ok": False,
            "message": f"shape mismatch: a={a.shape} b={b.shape}",
            "rows": [],
        }
    d = a.shape[1]
    names = list(names) if names is not None else [f"theta_{j}" for j in range(d)]
    rows: list[dict] = []
    bad: list[str] = []
    for j in range(d):
        ma, sa = float(a[:, j].mean()), float(a[:, j].std())
        mb, sb = float(b[:, j].mean()), float(b[:, j].std())
        pooled = float(np.sqrt(0.5 * (sa**2 + sb**2))) or 1e-300
        ratio = (sa / sb) if sb > 0 else float("inf")
        gap = abs(ma - mb) / pooled
        scale_bad = (ratio > scale_ratio_tol) or (ratio < 1.0 / scale_ratio_tol)
        loc_bad = gap > location_gap_tol
        if scale_bad or loc_bad:
            bad.append(names[j])
        rows.append({
            "param": names[j], "mean_a": ma, "std_a": sa, "mean_b": mb, "std_b": sb,
            "std_ratio": ratio, "loc_gap_pooled_sigma": gap,
            "flag": ("scale" if scale_bad else "") + ("loc" if loc_bad else ""),
        })
    parity_ok = not bad
    message = (
        "coordinate parity OK (all axes on a comparable scale)"
        if parity_ok
        else f"PARITY SUSPECT on axes {bad}: order-of-magnitude scale/location "
             "mismatch suggests one set is normalised/z-scored and the other physical"
    )
    return {"parity_ok": parity_ok, "message": message, "rows": rows}


# ---------------------------------------------------------------------------
# Divergences: kNN KL + per-parameter JSD
# ---------------------------------------------------------------------------

def kl_divergence_knn(
    p_samples: np.ndarray, q_samples: np.ndarray, *, k: int = 5,
) -> float:
    """kNN estimator of KL(P || Q) for continuous d-dim samples.

    Wang, Kulkarni & Verdu (2009) / Perez-Cruz (2008) k-nearest-neighbour
    estimator:

        KL(P||Q) ~ (d/n) * sum_i log( nu_k(i) / rho_k(i) ) + log( m / (n-1) )

    where rho_k(i) is the distance from p_i to its k-th NN within P (self
    excluded) and nu_k(i) the distance from p_i to its k-th NN in Q; n=|P|,
    m=|Q|, d = dimension. Captures the full joint (including correlations),
    unlike a per-axis estimate. May be slightly negative at finite sample
    size; that is expected and not an error.
    """
    from sklearn.neighbors import NearestNeighbors

    P = np.asarray(p_samples, dtype=np.float64)
    Q = np.asarray(q_samples, dtype=np.float64)
    n, d = P.shape
    m = Q.shape[0]
    if n <= k + 1 or m <= k:
        return float("nan")

    # k-th NN within P, excluding self -> query k+1 and take the last column.
    nn_p = NearestNeighbors(n_neighbors=k + 1).fit(P)
    rho, _ = nn_p.kneighbors(P)
    rho_k = rho[:, k]
    # k-th NN of each P point inside Q.
    nn_q = NearestNeighbors(n_neighbors=k).fit(Q)
    nu, _ = nn_q.kneighbors(P)
    nu_k = nu[:, k - 1]

    eps = np.finfo(np.float64).tiny
    ratio = np.log(np.maximum(nu_k, eps)) - np.log(np.maximum(rho_k, eps))
    return float((d / n) * np.sum(ratio) + np.log(m / (n - 1.0)))


def symmetric_kl_knn(
    a_samples: np.ndarray, b_samples: np.ndarray, *, k: int = 5,
) -> float:
    """Symmetrised kNN KL: 0.5 * (KL(A||B) + KL(B||A)), clipped at >= 0.

    A symmetric, non-negative divergence is the natural scalar to put in a
    posterior-vs-posterior comparison matrix.
    """
    kab = kl_divergence_knn(a_samples, b_samples, k=k)
    kba = kl_divergence_knn(b_samples, a_samples, k=k)
    val = 0.5 * (kab + kba)
    return float(max(val, 0.0)) if np.isfinite(val) else float("nan")


def jsd_per_param(
    samples_a: np.ndarray, samples_b: np.ndarray, *, bins: int = 50,
) -> np.ndarray:
    """Per-parameter Jensen-Shannon divergence (1-D, base-2, in [0, 1]).

    For each column a shared bin grid is built over the pooled range; the two
    normalised histograms give JSD = JS_distance**2 in bits. Bounded and
    symmetric, so it can never saturate the way a high-dim classifier can:
    the robust cross-check against C2ST. Returns a (d,) array.
    """
    from scipy.spatial.distance import jensenshannon

    a = np.asarray(samples_a, dtype=np.float64)
    b = np.asarray(samples_b, dtype=np.float64)
    d = a.shape[1]
    out = np.empty(d, dtype=np.float64)
    for j in range(d):
        lo = min(a[:, j].min(), b[:, j].min())
        hi = max(a[:, j].max(), b[:, j].max())
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            out[j] = float("nan")
            continue
        edges = np.linspace(lo, hi, bins + 1)
        pa, _ = np.histogram(a[:, j], bins=edges, density=False)
        pb, _ = np.histogram(b[:, j], bins=edges, density=False)
        js_dist = jensenshannon(pa, pb, base=2)  # NaN-safe in scipy for empty bins
        out[j] = float(js_dist) ** 2 if np.isfinite(js_dist) else float("nan")
    return out


def _match_sizes(a: np.ndarray, b: np.ndarray, *, max_n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random subsample both sets to a common size.

    The kNN KL estimator is size-biased and slow on wildly imbalanced inputs
    (an eryn posterior has ~1e6 draws, a simformer one ~1e3): comparing them at
    full size both blows up the estimate and forces a kNN query over 1e6 points.
    Subsampling both to `min(len_a, len_b, max_n)` gives a comparable, fast,
    sensible divergence.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    n = min(len(a), len(b), int(max_n))
    rng = np.random.default_rng(seed)
    return a[rng.permutation(len(a))[:n]], b[rng.permutation(len(b))[:n]]


def posterior_divergences(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    *,
    names: Sequence[str] | None = None,
    k: int = 5,
    bins: int = 50,
    max_n: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Bundle KL (symmetrised kNN, full joint) + per-param JSD between two sets.

    Both sets are randomly subsampled to a common size (`max_n`) first, so the
    divergence compares like-for-like and stays fast (see `_match_sizes`).
    Returns `{"sym_kl_knn", "jsd_mean", "jsd_per_param", "param_names"}`.
    """
    a, b = _match_sizes(samples_a, samples_b, max_n=max_n, seed=seed)
    jsd = jsd_per_param(a, b, bins=bins)
    d = a.shape[1]
    names = list(names) if names is not None else [f"theta_{j}" for j in range(d)]
    return {
        "sym_kl_knn": symmetric_kl_knn(a, b, k=k),
        "jsd_mean": float(np.nanmean(jsd)),
        "jsd_per_param": jsd,
        "param_names": names,
    }


def divergence_matrix(
    sample_sets: Sequence[np.ndarray], *, k: int = 5, max_n: int = 5000,
) -> np.ndarray:
    """Pairwise symmetric-kNN-KL matrix over a list of sample sets.

    `out[i, j]` = symmetric_kl_knn(set_i, set_j) on size-matched subsamples;
    diagonal is 0. Used to expose cross-observation structure (a saturated
    single metric can hide real agreement/disagreement; the matrix cannot).
    """
    n = len(sample_sets)
    out = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = _match_sizes(sample_sets[i], sample_sets[j], max_n=max_n, seed=i * 1000 + j)
            out[i, j] = out[j, i] = symmetric_kl_knn(a, b, k=k)
    return out


# ---------------------------------------------------------------------------
# L-C2ST (Linhart et al. 2023) core
# ---------------------------------------------------------------------------

def _default_lc2st_classifier(seed: int):
    """Small MLP probabilistic classifier (Linhart's / sbibm's default family).

    `early_stopping=True` is the load-bearing setting, not a detail. It holds out
    10% of the rows and stops when validation score stops improving, and it is
    the ONLY thing here preventing the classifier from memorising its training
    set. That matters more than it sounds: L-C2ST's statistic is
    mean((d - 0.5)**2), so a memorising classifier drives every predicted
    probability to 0 or 1, saturating BOTH the observed statistic and the
    permutation null at the 0.25 ceiling. The p-value stays uniform (type I error
    survives) but the test loses all power, and a comfortable p-value then means
    nothing at all. See `LC2ST_SATURATION_FRACTION`.

    `solver="lbfgs"` without early stopping memorises: its permutation null sits
    much closer to the ceiling, against a smaller signal, and it is also slower.
    The fit count does not grow with the number of observations (`lc2st_local`
    batches them: one observed fit, `n_null` permutation fits and one in-sample
    AUROC fit), so speed per fit matters less than a clean null.

    A linear model is NOT an acceptable substitute here: logistic regression
    detects a mean shift but misses a pure dispersion error entirely, which is
    the failure mode L-C2ST exists to catch. Pass `clf_factory` to `lc2st_local`
    to override.

    `n_iter_no_change=50` is sbibm's value and is NOT interchangeable with a
    smaller one. At 20 the stopping rule fires on validation noise: it can stop
    while the classifier is still near-constant and miss a gross defect.

    Residual caveat, worth knowing before trusting a marginal result: this config
    buys its clean null by running at SMALL absolute effect sizes, which leaves
    it closer to the underfitting boundary than `solver="lbfgs", alpha=10` would
    be. The saturation guard cannot see underfitting, so if L-C2ST ever needs to
    defend a NON-rejection, verify with a positive control rather than with the
    flag alone.
    """
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(
        hidden_layer_sizes=(64,), activation="relu", solver="adam",
        alpha=1e-2, max_iter=1000, early_stopping=True, n_iter_no_change=50,
        random_state=seed,
    )


def lc2st_local(
    z_joint: np.ndarray,
    x_joint: np.ndarray,
    z_q: np.ndarray,
    x_q: np.ndarray,
    z_obs: np.ndarray,
    x_obs_summary: np.ndarray,
    *,
    n_null: int = 100,
    seed: int = 0,
    clf_factory: Callable[[int], Any] | None = None,
) -> dict[str, Any]:
    """L-C2ST local calibration test at a single observation x_o.

    Linhart, Gramfort, Rodrigues (NeurIPS 2023), "L-C2ST: Local Diagnostics for
    Posterior Approximations in SBI" (arXiv:2306.03580). Likelihood-free: it
    needs NO samples from the true posterior, only samples from the joint
    p(theta, x) (here the cached test pairs) and from the estimator q(.|x).

    Construction (all features precomputed, array-only):
      class JOINT (label 1): (z_joint, x_joint) with (theta, x) ~ p(theta, x).
      class Q     (label 0): (z_q,     x_q)     with x ~ p(x), theta ~ q(.|x).
    A probabilistic classifier d(z, x) is trained to separate them. Under
    H0 (q == p(.|x) for all x) the two joint distributions over (z, x)
    coincide, so for ANY fixed x_o the classifier outputs 0.5 on draws
    theta ~ q(.|x_o).

    Local statistic at x_o:  T = mean_i ( d(z_obs_i, x_o) - 0.5 )**2 ,
    with z_obs_i ~ q(.|x_o). The null distribution of T is obtained by
    retraining on label-PERMUTED data `n_null` times (a calibration that
    needs no extra simulations); p-value = P(T_null >= T_obs).

    DIRECTION OF THE MAP (do not flip this by accident). `probs_at_obs` is the
    probability of class 1, and class 1 is the
    TRUE JOINT, so d = p / (p + q). Therefore

        d > 0.5  <=>  p > q  =>  q UNDER-populates that region,
        d < 0.5  <=>  q > p  =>  q OVER-populates that region.

    Reading it backwards turns an OVER-CONFIDENT posterior (too narrow: d > 0.5
    in the tails) into a diagnosis of over-dispersion, which is the opposite of
    the failure that matters. The original paper's Figure 4 colours by the
    class-0 probability 1 - d, so its verbal convention is the mirror of this
    one. The statistic itself is unaffected: (d - 0.5)**2 is symmetric under
    d -> 1 - d. `tests/test_c2st_audit.py` pins the sign.

    Returns:
      stat        : the observed local statistic T_obs.
      p_value     : permutation-null p-value (small => locally miscalibrated).
      null_stats  : (n_null,) null statistics.
      probs_at_obs: (n_obs,) classifier d(z_obs_i, x_o): the per-theta
                    calibration map (0.5 = calibrated; >0.5 region = q
                    UNDER-populates it vs the true posterior, <0.5 = over).
      auroc_train : in-sample separability (diagnostic only).
      null_median : median of `null_stats`. The power gauge: see `saturated`.
      saturated   : True when the classifier has memorised its training set, so
                    the test has no power and a large p-value means nothing.

    WHAT `saturated=False` DOES NOT MEAN. It rules out the OVERFITTING failure
    (classifier memorises, statistic and null both pinned at the 0.25 ceiling).
    It does NOT rule out the opposite one: a classifier too weak to see anything
    outputs ~0.5 everywhere, so BOTH the statistic and the null go to zero, the
    flag stays False, and a faithful-looking p-value again means nothing. The two
    are not separable from the statistic alone, because "no signal" and "no
    classifier" look identical. Catching the weak-classifier case needs a
    POSITIVE CONTROL: deliberately corrupt q and check that the test rejects it.
    That is Linhart et al.'s own advice and is not implemented here.
    """
    rng = np.random.default_rng(seed)
    clf_factory = clf_factory or _default_lc2st_classifier

    z_joint = np.asarray(z_joint, dtype=np.float64)
    x_joint = np.asarray(x_joint, dtype=np.float64)
    z_q = np.asarray(z_q, dtype=np.float64)
    x_q = np.asarray(x_q, dtype=np.float64)
    # `z_obs` / `x_obs_summary` accept EITHER one observation (arrays, as before)
    # or a list of them, in which case every returned field gains a trailing
    # observation axis. See the note above `_fit_predict` for why this matters.
    batched = isinstance(z_obs, (list, tuple))
    z_obs_list = [np.asarray(z, dtype=np.float64) for z in (z_obs if batched else [z_obs])]
    _xs = x_obs_summary if batched else [x_obs_summary]
    x_obs_list = [np.asarray(x, dtype=np.float64).reshape(1, -1) for x in _xs]
    if len(z_obs_list) != len(x_obs_list):
        raise ValueError(
            f"z_obs has {len(z_obs_list)} observations but x_obs_summary has "
            f"{len(x_obs_list)}"
        )

    feat_joint = np.concatenate([z_joint, x_joint], axis=1)
    feat_q = np.concatenate([z_q, x_q], axis=1)
    X = np.concatenate([feat_joint, feat_q], axis=0)
    y = np.concatenate([np.ones(len(feat_joint)), np.zeros(len(feat_q))])

    # Standardise features once (shared across the observed + null fits so the
    # permutation null sees the same geometry).
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd

    # Evaluation features: each z_obs[k] paired with its own FIXED x_o summary.
    #
    # The classifier's TRAINING data (Xs, y) does not depend on the observation;
    # only these evaluation features do. So one set of `n_null` permutation fits
    # serves every observation, and running them per observation would multiply
    # the cost by the number of observations for nothing.
    feat_obs_s = []
    for zo, xo in zip(z_obs_list, x_obs_list):
        f = np.concatenate([zo, np.repeat(xo, len(zo), axis=0)], axis=1)
        feat_obs_s.append((f - mu) / sd)
    n_obs = len(feat_obs_s)
    n_draws = {f.shape[0] for f in feat_obs_s}
    if len(n_draws) != 1:
        raise ValueError(
            f"every observation must supply the same number of q-draws; got "
            f"{sorted(f.shape[0] for f in feat_obs_s)}. The statistic is a mean "
            "over draws, so unequal counts would give the null a different "
            "variance per observation and make the p-values incomparable."
        )
    feat_obs_all = np.concatenate(feat_obs_s, axis=0)
    n_per = feat_obs_s[0].shape[0]

    def _fit_predict(labels: np.ndarray, fit_seed: int) -> np.ndarray:
        """Returns (n_draws, n_obs): one column per observation, one fit total."""
        clf = clf_factory(fit_seed)
        clf.fit(Xs, labels)
        # Probability of the JOINT class (label 1).
        classes = list(clf.classes_)
        col = classes.index(1.0) if 1.0 in classes else classes.index(1)
        pr = clf.predict_proba(feat_obs_all)[:, col]
        return pr.reshape(n_obs, n_per).T

    probs_obs = _fit_predict(y, int(rng.integers(0, 2**31 - 1)))
    stat_obs = np.mean((probs_obs - 0.5) ** 2, axis=0)   # (n_obs,)

    null_stats = np.empty((int(n_null), n_obs), dtype=np.float64)
    for i in range(int(n_null)):
        y_perm = rng.permutation(y)
        probs_n = _fit_predict(y_perm, int(rng.integers(0, 2**31 - 1)))
        null_stats[i] = np.mean((probs_n - 0.5) ** 2, axis=0)

    # in-sample AUROC of the real classifier (separability diagnostic).
    try:
        from sklearn.metrics import roc_auc_score

        clf = clf_factory(int(rng.integers(0, 2**31 - 1)))
        clf.fit(Xs, y)
        col = list(clf.classes_).index(1.0) if 1.0 in list(clf.classes_) else list(clf.classes_).index(1)
        auroc_train = float(roc_auc_score(y, clf.predict_proba(Xs)[:, col]))
    except Exception:
        auroc_train = float("nan")

    p_value = (np.sum(null_stats >= stat_obs[None, :], axis=0) + 1.0) / (int(n_null) + 1.0)

    # Power gauge. Under PERMUTED labels there is no signal by construction, so a
    # healthy classifier outputs ~0.5 and the null statistic sits near 0. A LARGE
    # null median therefore cannot be the posterior's fault: it means the
    # classifier memorised its rows and is emitting near-0/1 probabilities on
    # everything. The observed statistic then saturates at the same ceiling, the
    # permutation absorbs it, and the p-value stays uniform. Type I error is
    # still controlled, but the test has no power left and a non-rejection means
    # nothing. See `LC2ST_STAT_CEILING` for why the threshold is a fraction of a
    # KNOWN dynamic range rather than an arbitrary number.
    null_median = np.median(null_stats, axis=0)                       # (n_obs,)
    saturated = null_median > LC2ST_SATURATION_FRACTION * LC2ST_STAT_CEILING
    if saturated.any():
        warnings.warn(
            f"L-C2ST has little or no statistical power: the permutation null "
            f"itself has median {float(np.max(null_median)):.3f} against a "
            f"ceiling of {LC2ST_STAT_CEILING}, and the in-sample AUROC is "
            f"{auroc_train:.3f}. The classifier has memorised its "
            f"{len(y)} training rows ({X.shape[1]} features), so both the "
            f"observed statistic and the null saturate and a large p-value is "
            f"NOT evidence of calibration. Raise n_cal, shrink the classifier "
            f"or the x-summary, or regularise harder.",
            RuntimeWarning, stacklevel=2,
        )

    if not batched:
        return {
            "stat": float(stat_obs[0]),
            "p_value": float(p_value[0]),
            "null_stats": null_stats[:, 0],
            "probs_at_obs": probs_obs[:, 0],
            "auroc_train": auroc_train,
            "null_median": float(null_median[0]),
            "saturated": bool(saturated[0]),
        }
    return {
        "stat": stat_obs,                       # (n_obs,)
        "p_value": p_value,                     # (n_obs,)
        "null_stats": null_stats,               # (n_null, n_obs)
        "probs_at_obs": probs_obs,              # (n_draws, n_obs)
        "auroc_train": auroc_train,
        "null_median": null_median,             # (n_obs,)
        "saturated": saturated,                 # (n_obs,) bool
    }
