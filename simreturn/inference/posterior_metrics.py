"""Posterior-comparison metrics, all NULL-AWARE by construction.

A calibration statistic quoted without its null is not a measurement. Every
comparison statistic here either returns a null alongside itself or is paired
with a `*_null` helper that produces one from a split of the reference itself.

* `wasserstein_per_param` / `sliced_wasserstein` (null: `wasserstein_self_null`):
  built on scipy's 1-D `wasserstein_distance`, which is present in BOTH envs
  (`wasserstein_distance_nd` needs scipy >= 1.13, which the simformer env does
  not have) and accepts weights, which is what lets the IS-corrected posterior
  be scored without resampling it.
* `mahalanobis_truth` / `mahalanobis_rank`: the truth's squared Mahalanobis
  radius under the posterior, against BOTH its chi^2_p null (powerful, assumes
  posterior Gaussianity) and a distribution-free rank null (assumption-free,
  less powerful).
* `pareto_k`: the PSIS reliability diagnostic for importance sampling
  (Vehtari et al.). ESS alone can look healthy while one weight dominates;
  k > 0.7 means the IS estimate is not trustworthy. `ess_from_log_weights`
  gives the Kish ESS, and `resample_capped_at_ess` an SIR resample no larger
  than it.

Everything is numpy and scipy only, env-neutral: no jax, no haiku, so the
backgrounds env can call it on posterior npz files without a model.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import chi2, wasserstein_distance

__all__ = [
    "wasserstein_per_param",
    "sliced_wasserstein",
    "wasserstein_self_null",
    "mahalanobis_truth",
    "mahalanobis_rank",
    "pareto_k",
    "ess_from_log_weights",
    "resample_capped_at_ess",
]


# ---------------------------------------------------------------------------
# Wasserstein
# ---------------------------------------------------------------------------

def _as_weights(w: Any, n: int) -> np.ndarray | None:
    if w is None:
        return None
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    if w.shape[0] != n:
        raise ValueError(f"weights have length {w.shape[0]}, expected {n}")
    if not np.all(np.isfinite(w)) or w.min() < 0:
        raise ValueError("weights must be finite and non-negative")
    s = w.sum()
    if s <= 0:
        raise ValueError("weights sum to zero")
    return w / s


def _w1_columns(
    pa: np.ndarray, pb: np.ndarray, wa: Any = None, wb: Any = None,
) -> np.ndarray:
    """Column-wise 1-D W1 between two (n, k) and (m, k) stacks.

    For EQUAL-SIZE UNWEIGHTED samples the 1-D Wasserstein-1 distance is exactly
    the mean absolute difference of the order statistics, so all `k` columns
    collapse to two vectorised sorts instead of `k` calls into scipy. This is an
    identity, not an approximation (`test_w1_columns_matches_scipy_exactly` pins
    it).

    `sliced_wasserstein` runs k = 200 projections by default, so this is its hot
    path. Weighted or unequal-size inputs (the importance-sampled rows) fall back
    to the general scipy path.
    """
    pa = np.asarray(pa, dtype=np.float64)
    pb = np.asarray(pb, dtype=np.float64)
    if wa is None and wb is None and pa.shape[0] == pb.shape[0]:
        return np.abs(np.sort(pa, axis=0) - np.sort(pb, axis=0)).mean(axis=0)
    return np.array([
        wasserstein_distance(pa[:, k], pb[:, k], u_weights=wa, v_weights=wb)
        for k in range(pa.shape[1])
    ])


def wasserstein_per_param(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    samples_weights: Any = None,
    reference_weights: Any = None,
    scale: Any = None,
) -> dict[str, Any]:
    """Per-parameter 1-D W1, reported IN UNITS OF THE REFERENCE MARGINAL SIGMA.

    The normalisation is what makes the number readable: `w1_scaled[j] = 0.04`
    means "the two posteriors' j-th marginals differ by 0.04 reference standard
    deviations", which is comparable across parameters whose physical units span
    `log_Agal ~ -42` to `n_t ~ 0` and comparable across observations.

    `scale` overrides the reference sigma (pass the same vector for every
    observation if you want one common normalisation).
    """
    a = np.asarray(samples, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    wa = _as_weights(samples_weights, len(a))
    wb = _as_weights(reference_weights, len(b))
    if scale is None:
        # Weighted std of the REFERENCE, which is the thing we are calling truth.
        if wb is None:
            sd = b.std(axis=0, ddof=1)
        else:
            mu = wb @ b
            sd = np.sqrt(np.maximum(wb @ (b - mu) ** 2, 0.0))
    else:
        sd = np.asarray(scale, dtype=np.float64).reshape(-1)
    sd = np.where(sd > 0, sd, 1.0)

    raw = _w1_columns(a, b, wa, wb)
    return {
        "w1": raw,
        "w1_scaled": raw / sd,
        "reference_sigma": sd,
        "n_samples": int(len(a)),
        "n_reference": int(len(b)),
    }


def sliced_wasserstein(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    samples_weights: Any = None,
    reference_weights: Any = None,
    n_proj: int = 200,
    seed: int = 0,
    whiten: bool = True,
) -> dict[str, Any]:
    """Sliced-W1: the mean 1-D W1 over `n_proj` random directions.

    Marginal W1 is blind to a difference that lives only in the CORRELATIONS:
    two posteriors can have identical marginals and different orientation. The
    sliced form sees that, at O(n log n) per projection, and (unlike exact
    multivariate OT) needs no new dependency and keeps the weight support.

    `whiten=True` first standardises both clouds by the REFERENCE's mean and
    Cholesky factor, so directions are sampled uniformly in a space where the
    reference is isotropic. Without it the projections are dominated by whichever
    parameter happens to have the largest physical units.
    """
    a = np.asarray(samples, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    wa = _as_weights(samples_weights, len(a))
    wb = _as_weights(reference_weights, len(b))
    d = a.shape[1]

    if whiten:
        if wb is None:
            mu, cov = b.mean(0), np.cov(b, rowvar=False)
        else:
            mu = wb @ b
            cen = b - mu
            cov = (cen * wb[:, None]).T @ cen
        cov = np.atleast_2d(cov)
        # Ridge on the trace scale: a posterior can be near-degenerate in a
        # direction, and an unregularised inverse would then let projection
        # noise dominate the statistic.
        cov = cov + np.eye(d) * (1e-10 * max(np.trace(cov) / d, 1e-300))
        L = np.linalg.cholesky(cov)
        a = np.linalg.solve(L, (a - mu).T).T
        b = np.linalg.solve(L, (b - mu).T).T

    rng = np.random.default_rng(seed)
    V = rng.normal(size=(n_proj, d))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    pa, pb = a @ V.T, b @ V.T
    vals = _w1_columns(pa, pb, wa, wb)
    return {
        "sliced_w1": float(vals.mean()),
        "sliced_w1_sem": float(vals.std(ddof=1) / np.sqrt(n_proj)) if n_proj > 1 else float("nan"),
        "n_proj": int(n_proj),
        "whitened": bool(whiten),
    }


def wasserstein_self_null(
    reference: np.ndarray,
    *,
    n_rep: int = 20,
    n_proj: int = 200,
    seed: int = 0,
    n_sub: int | None = None,
) -> dict[str, Any]:
    """The null for both Wasserstein statistics: split the REFERENCE in half.

    W1 between two finite samples of the same distribution is NOT zero (it
    falls like n^(-1/2)), so an unnormalised W1 is uninterpretable on its own.
    This returns the distribution of the statistic under "the two clouds are the
    same", at `n_sub` draws per side (default half the reference; set it to the
    reported value's sample size), which is what every reported value is quoted
    against.
    """
    b = np.asarray(reference, dtype=np.float64)
    rng = np.random.default_rng(seed)
    per, sli = [], []
    for _ in range(n_rep):
        perm = rng.permutation(len(b))
        h = len(b) // 2 if n_sub is None else min(int(n_sub), len(b) // 2)
        x, y = b[perm[:h]], b[perm[h:2 * h]]
        per.append(wasserstein_per_param(x, y)["w1_scaled"])
        sli.append(sliced_wasserstein(x, y, n_proj=n_proj, seed=int(rng.integers(1 << 30)))["sliced_w1"])
    per = np.asarray(per)
    return {
        "w1_scaled_null_median": np.median(per, axis=0),
        "w1_scaled_null_p95": np.percentile(per, 95, axis=0),
        "sliced_w1_null_median": float(np.median(sli)),
        "sliced_w1_null_p95": float(np.percentile(sli, 95)),
        "n_rep": int(n_rep),
    }


# ---------------------------------------------------------------------------
# Mahalanobis
# ---------------------------------------------------------------------------

def mahalanobis_truth(
    samples: np.ndarray,
    theta_true: np.ndarray,
    *,
    weights: Any = None,
    ridge: float = 1e-10,
) -> dict[str, Any]:
    """Squared Mahalanobis radius of the truth under the posterior, + chi^2 null.

    Under perfect calibration `r^2 ~ chi^2_p`. Under a posterior that is `c`
    times too broad, `E[r^2] = p / c^2`, and since `sd(chi^2_p) = sqrt(2p)` the
    detectable effect over N observations is
        z = (p - p/c^2) / (sqrt(2p) / sqrt(N)).
    At p = 7 and N = 256 that is 5.2 sigma against c = 1.10 and 2.8 sigma
    against c = 1.05: powered enough to be a calibration GATE, not powered
    enough to be a fine-grained checkpoint selector.

    ASSUMES the posterior is well described by its first two moments. It is the
    powerful-but-parametric option; `mahalanobis_rank` is the assumption-free
    one. Report both.
    """
    s = np.asarray(samples, dtype=np.float64)
    t = np.asarray(theta_true, dtype=np.float64).reshape(-1)
    p = s.shape[1]
    if t.shape[0] != p:
        raise ValueError(f"theta_true has {t.shape[0]} entries, samples have {p}")
    w = _as_weights(weights, len(s))
    if w is None:
        mu, cov = s.mean(0), np.cov(s, rowvar=False)
    else:
        mu = w @ s
        cen = s - mu
        cov = (cen * w[:, None]).T @ cen
    cov = np.atleast_2d(cov)
    cov = cov + np.eye(p) * (ridge * max(np.trace(cov) / p, 1e-300))
    d = t - mu
    r2 = float(d @ np.linalg.solve(cov, d))
    return {
        "r2": r2,
        "dim": int(p),
        "chi2_null_mean": float(p),
        "chi2_null_sd": float(np.sqrt(2 * p)),
        # Two-sided tail probability: SMALL p means miscalibrated in either
        # direction (too broad -> r2 too small; too narrow -> r2 too large).
        "chi2_pvalue": float(2 * min(chi2.cdf(r2, p), 1.0 - chi2.cdf(r2, p))),
        "implied_width_ratio": float(np.sqrt(p / r2)) if r2 > 0 else float("inf"),
    }


def mahalanobis_rank(
    samples: np.ndarray,
    theta_true: np.ndarray,
    *,
    seed: int = 0,
    ridge: float = 1e-10,
) -> dict[str, Any]:
    """Distribution-free twin: rank the truth's radius among HELD-OUT draws.

    The metric (mean and covariance) is estimated on one half of the draws and
    the radii of the OTHER half are ranked against the truth's. The split is not
    cosmetic: if the draws that define the metric are the same draws being
    ranked, the truth is systematically disadvantaged and the statistic rejects
    a perfectly calibrated posterior. Under calibration the returned `u` is
    Uniform(0, 1).
    """
    s = np.asarray(samples, dtype=np.float64)
    t = np.asarray(theta_true, dtype=np.float64).reshape(-1)
    p = s.shape[1]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(s))
    h = len(s) // 2
    fit, held = s[perm[:h]], s[perm[h:]]
    if len(fit) <= p or len(held) < 2:
        return {"u": float("nan"), "n_held": int(len(held)), "dim": int(p)}
    mu, cov = fit.mean(0), np.atleast_2d(np.cov(fit, rowvar=False))
    cov = cov + np.eye(p) * (ridge * max(np.trace(cov) / p, 1e-300))
    Li = np.linalg.inv(np.linalg.cholesky(cov))
    r_held = np.einsum("ij,nj->ni", Li, held - mu)
    r_true = Li @ (t - mu)
    q_held = (r_held ** 2).sum(1)
    q_true = float((r_true ** 2).sum())
    below = int((q_held < q_true).sum())
    ties = int((q_held == q_true).sum())
    u = (below + 0.5 * ties) / len(q_held)
    return {"u": float(u), "n_held": int(len(q_held)), "dim": int(p),
            "r2_truth": q_true, "r2_held_median": float(np.median(q_held))}


# ---------------------------------------------------------------------------
# Importance-sampling reliability
# ---------------------------------------------------------------------------

def ess_from_log_weights(log_w: np.ndarray) -> dict[str, Any]:
    """Kish ESS and the max normalised weight, from UNNORMALISED log weights."""
    lw = np.asarray(log_w, dtype=np.float64).reshape(-1)
    finite = np.isfinite(lw)
    lw = lw[finite]
    if lw.size == 0:
        return {"ess": 0.0, "ess_frac": 0.0, "max_weight": float("nan"),
                "n": 0, "n_nonfinite": int((~finite).sum())}
    w = np.exp(lw - lw.max())
    w /= w.sum()
    ess = float(1.0 / np.sum(w ** 2))
    return {
        "ess": ess,
        "ess_frac": ess / float(lw.size),
        "max_weight": float(w.max()),
        "n": int(lw.size),
        "n_nonfinite": int((~finite).sum()),
    }


def pareto_k(log_w: np.ndarray, *, tail_frac: float = 0.2) -> dict[str, Any]:
    """PSIS shape parameter `k` of the importance-weight tail (Vehtari et al.).

    Fits a generalised Pareto to the exceedances of the largest weights by the
    empirical-Bayes profile of Zhang & Stephens (2009), the same estimator the
    `loo` package uses. Interpretation, and the reason this is not optional:

        k < 0.5   the weight variance is finite; IS is reliable
        0.5 - 0.7 finite mean, infinite variance; usable but the ESS estimate
                  is optimistic
        k > 0.7   NOT reliable: the estimate is dominated by a few draws and
                  the Kish ESS is meaningless

    ESS alone cannot tell you this: a cloud with one dominant weight and a long
    thin tail can report a comfortable ESS while every reported quantity is set
    by a handful of draws.
    """
    lw = np.asarray(log_w, dtype=np.float64).reshape(-1)
    lw = lw[np.isfinite(lw)]
    S = lw.size
    if S < 25:
        return {"k": float("nan"), "n_tail": 0, "n": int(S),
                "verdict": "too few finite weights to fit a tail"}
    w = np.sort(np.exp(lw - lw.max()))
    M = int(min(np.floor(tail_frac * S), np.floor(3.0 * np.sqrt(S))))
    if M < 5:
        return {"k": float("nan"), "n_tail": int(M), "n": int(S),
                "verdict": "tail too short to fit"}
    u = w[-(M + 1)]                       # threshold = the (M+1)-th largest
    x = w[-M:] - u                        # exceedances, ascending
    if x[-1] <= 0:
        return {"k": float("nan"), "n_tail": int(M), "n": int(S),
                "verdict": "degenerate tail (all weights equal)"}

    # Zhang & Stephens (2009) empirical-Bayes estimator of the GPD (k, sigma).
    m = 30 + int(np.floor(np.sqrt(M)))
    jj = np.arange(1, m + 1)
    b = 1.0 / x[-1] + (1.0 - np.sqrt(m / (jj - 0.5))) / (3.0 * x[int(M / 4 + 0.5) - 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        k_b = np.array([np.mean(np.log1p(-bi * x)) for bi in b])
        L = M * (np.log(np.where(b / -k_b > 0, b / -k_b, np.nan)) - k_b - 1.0)
    ok = np.isfinite(L)
    if not ok.any():
        return {"k": float("nan"), "n_tail": int(M), "n": int(S),
                "verdict": "GPD profile did not converge"}
    # The profile weight is `1 / sum_j exp(L_j - L_i)`, i.e. exactly a softmax of
    # L. Computing it in that literal form overflows for well-separated profiles
    # (L spans hundreds here), so use the shifted form.
    Lo = L[ok] - np.max(L[ok])
    wgt = np.exp(Lo)
    wgt /= wgt.sum()
    b_hat = float(np.sum(b[ok] * wgt))
    k_hat = float(np.mean(np.log1p(-b_hat * x)))
    # Small-sample bias correction toward 0.5, as in `loo::gpdfit`:
    #     k <- (M * k + 10 * 0.5) / (M + 10)
    k_hat = (M * k_hat + 10.0 * 0.5) / (M + 10.0)
    verdict = ("reliable (k < 0.5)" if k_hat < 0.5 else
               "usable, ESS optimistic (0.5 <= k < 0.7)" if k_hat < 0.7 else
               "NOT RELIABLE (k >= 0.7): the estimate is set by a few draws")
    return {"k": k_hat, "n_tail": int(M), "n": int(S), "threshold": float(u),
            "verdict": verdict}


def resample_capped_at_ess(
    theta: np.ndarray, log_w: np.ndarray, *, seed: int = 0, cap: int | None = None,
) -> dict[str, Any]:
    """SIR resample whose SIZE IS CAPPED AT THE MEASURED ESS.

    This exists to prevent a specific false result. C2ST and JSD need a point
    cloud, so a weighted posterior has to be resampled, but drawing `n` points
    from an effective sample of `ess << n` produces a cloud full of DUPLICATES,
    and a classifier distinguishes duplicates from a smooth reference trivially.
    The resulting "the IS posterior disagrees with the reference" would be pure
    resampling artefact. Capping at the ESS means the returned cloud carries no
    more information than the weights actually contain.
    """
    th = np.asarray(theta, dtype=np.float64)
    lw = np.asarray(log_w, dtype=np.float64).reshape(-1)
    good = np.isfinite(lw)
    th, lw = th[good], lw[good]
    stats = ess_from_log_weights(lw)
    n = int(np.floor(stats["ess"]))
    if cap is not None:
        n = min(n, int(cap))
    n = max(n, 0)
    if n < 2:
        return {"theta": th[:0], "n": 0, "ess": stats["ess"],
                "note": "ESS below 2; nothing to resample"}
    w = np.exp(lw - lw.max())
    w /= w.sum()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(th), size=n, replace=True, p=w)
    return {"theta": th[idx], "n": n, "ess": stats["ess"],
            "unique_frac": float(len(np.unique(idx)) / n)}
