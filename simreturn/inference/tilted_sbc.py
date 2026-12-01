"""Tilted-prior SBC: calibration of an amortized posterior in the region of ONE observation.

What this is
------------
Prior SBC certifies q(theta | x) averaged over the whole prior predictive. Its
verdict is dominated by whatever regime holds the most divergence, which says
nothing about the observation one is about to plot. Tilted SBC draws the
pseudo-truths from the prior TILTED towards the observation's posterior,
pi_g = pi g / Z_g, simulates fresh data at them, and ranks the truth among the
estimator's draws with an exact importance-weighted rank:

    u = [ sum_k w_k 1(f_k < f_0) + V (w_0 + sum_k w_k 1(f_k = f_0)) ] / (w_0 + sum_k w_k),
    w_j = g(theta_j), w_0 = g(theta'), V ~ U(0, 1).

Under H0 (q(.|x) = p(.|x) on the tilted predictive) u is EXACTLY U(0, 1) for every
tilt g, every number of draws K and every posterior shape, provided the truth's own
weight w_0 is in the normaliser (the conditional importance-sampling identity of
Andrieu, Doucet, Holenstein 2010). Dropping w_0 (self-normalised IS, as in Picchini
arXiv:2609.39712) is NOT exact at finite K.

The estimator under test is the network trained on the ORIGINAL prior pi. Nothing is
refitted; the tilt only decides where the check looks.

Design decisions
----------------
* Tilt: a Gaussian built from the PLAIN covariance of the obs-x posterior pool, width
  factor k (3), Lambda_g = [(k^2 Sigma)^-1 - Lambda_0]_+ in prior-whitened units
  (Lambda_0 = the prior's own Gaussian precision, 0 on box coordinates). The positive
  part leaves prior-dominated directions untilted.
* One tilt per RUNG, from the UNION of that rung's estimator pools (equal weight), so
  every estimator of the rung is checked on the same pseudo-truths and data (paired).
* Fixed axes: the tightest eigen-directions (smallest eigenvalues, the most
  data-dominated) of the TRIMMED covariance of the same union pool (robust to tails),
  in prior-whitened units. Only the meaningful dominant ones (`n_axes`, default 2),
  never a full decomposition.
* Test quantities are theta-only (marginals + fixed axes; per-trial directions, the
  per-trial HPD and the log prior as a secondary layer). By Modrak et al. 2023 Thm 7 a
  network that ignores part of x passes every theta-only quantity exactly: this check
  certifies calibration, never sharpness.
* Presentation: rank ECDF-difference with simultaneous bands, histograms, ECP. c_hat /
  delta are the affine-Gaussian summary of two rank moments and carry that disclaimer.
  KL_mom is a guaranteed LOWER bound on E_x KL(p_g || q_g) for any shape.

Env: numpy + scipy only (the prior comes in as a `core` schema object), so it imports
in both the backgrounds env and the frozen simformer env.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import ndtri
from scipy.stats import binom, truncnorm

TILT_FORMAT_VERSION = 1

__all__ = [
    "RungTilt", "prior_whitening", "trimmed_cov", "build_rung_tilt", "sample_tilted_prior",
    "weights_from_log_g", "weighted_rank", "weighted_self_null", "kish_ess", "kl_mom",
    "summarise_u", "chat_delta", "ecp_curve", "simultaneous_ecdf_band", "null_kl_quantiles",
    "flat_coordinate_kl", "inject_along", "remove_tail",
]


# ---------------------------------------------------------------------------
# prior geometry
# ---------------------------------------------------------------------------

def prior_whitening(schema) -> dict[str, np.ndarray]:
    """Per-coordinate prior scale and the prior's Gaussian factor, in whitened units.

    Returns `sd` (prior sd: (hi - lo)/sqrt(12) for a box, the truncated-normal sd for a
    normal spec), `lam0` (precision of the prior's Gaussian factor in whitened units,
    (sd/scale)^2 for normal specs, 0 for boxes), `centre` (its centre, loc/sd, whitened)
    and the hard support `lo`, `hi` (physical).
    """
    sd, lam0, centre, lo, hi = [], [], [], [], []
    for s in schema.specs:
        if s.prior == "uniform":
            sd.append((float(s.high) - float(s.low)) / np.sqrt(12.0))
            lam0.append(0.0)
            centre.append(0.0)
        elif s.prior == "normal":
            a = (float(s.low) - float(s.loc)) / float(s.scale)
            b = (float(s.high) - float(s.loc)) / float(s.scale)
            sdj = float(truncnorm(a, b, loc=float(s.loc), scale=float(s.scale)).std())
            sd.append(sdj)
            lam0.append((sdj / float(s.scale)) ** 2)
            centre.append(float(s.loc) / sdj)
        else:
            # log_uniform is refused, although `core.priors` draws it uniformly in
            # the stored (log) coordinate, i.e. as a box here.
            raise ValueError(f"tilted SBC: prior kind {s.prior!r} ({s.name}) is not supported")
        lo.append(float(s.low))
        hi.append(float(s.high))
    return {"sd": np.asarray(sd), "lam0": np.asarray(lam0), "centre": np.asarray(centre),
            "lo": np.asarray(lo), "hi": np.asarray(hi)}


def trimmed_cov(X: np.ndarray, frac: float = 0.025, passes: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance after iteratively dropping the `frac` largest Mahalanobis radii."""
    X = np.asarray(X, dtype=np.float64)
    keep = np.ones(len(X), dtype=bool)
    for _ in range(int(passes)):
        mu = X[keep].mean(0)
        C = np.atleast_2d(np.cov(X[keep].T))
        r2 = np.einsum("np,pq,nq->n", X - mu, np.linalg.inv(C), X - mu)
        keep = r2 <= np.quantile(r2, 1.0 - float(frac))
    return X[keep].mean(0), np.atleast_2d(np.cov(X[keep].T))


def _sign_fix(V: np.ndarray) -> np.ndarray:
    """Columns of V with their largest-|loading| component made positive."""
    idx = np.abs(V).argmax(0)
    return V * np.sign(V[idx, np.arange(V.shape[1])])[None, :]


# ---------------------------------------------------------------------------
# the tilt
# ---------------------------------------------------------------------------

@dataclass
class RungTilt:
    """A fixed tilt g and fixed axes, defined before any trial. All arrays whitened by `sd`."""

    names: tuple[str, ...]
    sd: np.ndarray
    lam0: np.ndarray
    centre: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    k: float
    mu_w: np.ndarray                  # tilt centre (whitened)
    Lambda_w: np.ndarray              # tilt precision (whitened), PSD
    axes_w: np.ndarray                # (m, d) fixed axes, whitened unit vectors
    trimmed_eigvals: np.ndarray       # all d eigenvalues of the trimmed pool covariance (whitened)
    extra_dirs_w: dict = field(default_factory=dict)   # named whitened unit vectors (injections)
    sources: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def d(self) -> int:
        return len(self.names)

    def in_support(self, theta: np.ndarray) -> np.ndarray:
        th = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        return np.all((th >= self.lo) & (th <= self.hi), axis=-1)

    def log_g(self, theta: np.ndarray) -> np.ndarray:
        """log g(theta), physical theta (..., d); -inf outside the prior support."""
        th = np.asarray(theta, dtype=np.float64)
        u = th / self.sd - self.mu_w
        lg = -0.5 * np.einsum("...p,pq,...q->...", u, self.Lambda_w, u)
        inside = np.all((th >= self.lo) & (th <= self.hi), axis=-1)
        return np.where(inside, lg, -np.inf)

    def project_axes(self, theta: np.ndarray) -> np.ndarray:
        """Projections on the fixed axes, (..., m). Physical theta in, whitened projection out."""
        return (np.asarray(theta, dtype=np.float64) / self.sd) @ self.axes_w.T

    def axis_loadings(self) -> list[dict[str, float]]:
        """Each axis as a unit vector in PHYSICAL units (for naming it in the text)."""
        out = []
        for v in self.axes_w:
            vp = v / self.sd
            vp = vp / np.linalg.norm(vp)
            out.append({n: float(x) for n, x in zip(self.names, vp)})
        return out

    # --- serialisation ------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        arr = lambda a: np.asarray(a, dtype=np.float64).tolist()  # noqa: E731
        return {
            "format_version": TILT_FORMAT_VERSION, "names": list(self.names), "k": float(self.k),
            "sd": arr(self.sd), "lam0": arr(self.lam0), "centre": arr(self.centre),
            "lo": arr(self.lo), "hi": arr(self.hi), "mu_w": arr(self.mu_w),
            "Lambda_w": arr(self.Lambda_w), "axes_w": arr(self.axes_w),
            "trimmed_eigvals": arr(self.trimmed_eigvals),
            "extra_dirs_w": {k_: arr(v) for k_, v in self.extra_dirs_w.items()},
            "axis_loadings_physical": self.axis_loadings(),
            "sources": list(self.sources), "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RungTilt":
        if int(d.get("format_version", -1)) != TILT_FORMAT_VERSION:
            raise ValueError(f"tilt format {d.get('format_version')} != {TILT_FORMAT_VERSION}")
        a = lambda key: np.asarray(d[key], dtype=np.float64)  # noqa: E731
        return cls(names=tuple(d["names"]), sd=a("sd"), lam0=a("lam0"), centre=a("centre"),
                   lo=a("lo"), hi=a("hi"), k=float(d["k"]), mu_w=a("mu_w"),
                   Lambda_w=a("Lambda_w"), axes_w=np.atleast_2d(a("axes_w")),
                   trimmed_eigvals=a("trimmed_eigvals"),
                   extra_dirs_w={k_: np.asarray(v, dtype=np.float64)
                                 for k_, v in dict(d.get("extra_dirs_w", {})).items()},
                   sources=list(d.get("sources", [])), meta=dict(d.get("meta", {})))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "RungTilt":
        return cls.from_dict(json.loads(Path(path).read_text()))


def build_rung_tilt(
    pools: Mapping[str, np.ndarray],
    schema,
    *,
    k: float = 3.0,
    n_axes: int = 2,
    trim_frac: float = 0.025,
    trim_passes: int = 3,
    seed: int = 0,
    extra_group: Sequence[str] | None = ("log_Agal", "log_fr1", "log_frk"),
    sources: list | None = None,
    axes_group: Sequence[str] | None = None,
) -> RungTilt:
    """Build the rung tilt and the fixed axes from the estimators' posterior pools at x_obs.

    `pools`: label -> (n_i, d) PHYSICAL draws of q(theta | x_obs), one per estimator of
    the rung. Each pool is subsampled (without replacement) to the smallest pool size so
    the union weights every estimator equally.

    `extra_group`: if every name is in the schema, the widest direction of the TRIMMED
    covariance restricted to that block is stored as `extra_dirs_w["group_wide"]` (a
    direction for injected positive controls). Pass None to skip.

    `axes_group`: None (default) takes the fixed axes as the tightest directions of the
    whole trimmed covariance. A tuple of names takes them as the tightest directions of
    the trimmed covariance RESTRICTED to that block, embedded in the full space with zero
    loadings elsewhere: for when the global tightest directions are single coordinates
    (e.g. OMS spline knots, duplicates of their own marginals) while a block (e.g. the
    galaxy plane) is what the axes are meant to test.
    """
    pw = prior_whitening(schema)
    names = tuple(s.name for s in schema.specs)
    d = len(names)
    rng = np.random.default_rng(int(seed))
    n_min = min(int(np.asarray(p).shape[0]) for p in pools.values())
    if n_min < 10 * d:
        raise ValueError(f"smallest pool has {n_min} draws; need >= {10 * d} for a {d}-d covariance")
    parts = []
    for lab, p in pools.items():
        p = np.asarray(p, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != d:
            raise ValueError(f"pool {lab!r} has shape {p.shape}, expected (n, {d})")
        if not np.isfinite(p).all():
            raise ValueError(f"pool {lab!r} has non-finite draws")
        parts.append(p[rng.choice(p.shape[0], n_min, replace=False)])
    U = np.concatenate(parts) / pw["sd"]

    mu_w = U.mean(0)
    Sig = np.atleast_2d(np.cov(U.T))
    M = np.linalg.inv(float(k) ** 2 * Sig) - np.diag(pw["lam0"])
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    Lambda_w = (V * np.clip(w, 0.0, None)) @ V.T
    Lambda_w = 0.5 * (Lambda_w + Lambda_w.T)

    _, Ct = trimmed_cov(U, frac=trim_frac, passes=trim_passes)
    lt, Vt = np.linalg.eigh(Ct)                       # ascending: most data-dominated first
    Vt = _sign_fix(Vt)
    if axes_group is None:
        axes_w = Vt[:, : int(n_axes)].T.copy()
        axes_eigs = lt
    else:
        missing = [n for n in axes_group if n not in names]
        if missing:
            raise ValueError(f"axes_group names not in the schema: {missing}")
        gidx = [names.index(n) for n in axes_group]
        if int(n_axes) > len(gidx):
            raise ValueError(f"n_axes={n_axes} exceeds the size of axes_group ({len(gidx)})")
        lb_, Vb_ = np.linalg.eigh(Ct[np.ix_(gidx, gidx)])
        Vb_ = _sign_fix(Vb_)
        axes_w = np.zeros((int(n_axes), d))
        for a in range(int(n_axes)):
            axes_w[a, gidx] = Vb_[:, a]
        axes_eigs = lb_

    extra = {}
    if extra_group is not None and all(n in names for n in extra_group):
        idx = [names.index(n) for n in extra_group]
        lb, Vb = np.linalg.eigh(Ct[np.ix_(idx, idx)])
        v = np.zeros(d)
        v[idx] = Vb[:, -1]                            # widest direction inside the block
        v /= np.linalg.norm(v)
        extra["group_wide"] = v * np.sign(v[np.abs(v).argmax()])

    meta = {
        "n_per_pool": int(n_min), "pool_labels": list(pools.keys()), "trim_frac": float(trim_frac),
        "trim_passes": int(trim_passes), "n_axes": int(n_axes),
        "n_clipped_directions": int((w < 0).sum()),
        "trimmed_gap_after_axes": (float(axes_eigs[int(n_axes)] / axes_eigs[int(n_axes) - 1])
                                   if n_axes < len(axes_eigs) else None),
        "tilt_sd_ratio_along_axes": [float(np.sqrt(1.0 / (a @ Lambda_w @ a))) if a @ Lambda_w @ a > 0 else None
                                     for a in axes_w],
    }
    if axes_group is not None:
        # Only recorded when used, so a default tilt.json stays key-for-key as before.
        meta["axes_group"] = list(axes_group)
        meta["axes_trimmed_eigvals"] = [float(x) for x in axes_eigs[: int(n_axes)]]
    return RungTilt(names=names, sd=pw["sd"], lam0=pw["lam0"], centre=pw["centre"], lo=pw["lo"],
                    hi=pw["hi"], k=float(k), mu_w=mu_w, Lambda_w=Lambda_w, axes_w=axes_w,
                    trimmed_eigvals=lt, extra_dirs_w=extra, sources=list(sources or []), meta=meta)


def sample_tilted_prior(
    tilt: RungTilt, n: int, rng: np.random.Generator, *, batch: int | None = None,
    min_acceptance: float = 1e-3,
) -> tuple[np.ndarray, float]:
    """Exact draws from pi_g = pi g / Z_g, PHYSICAL units, (n, d) float64.

    pi g is a Gaussian with precision P = Lambda_g + diag(lam0) and mean
    P^-1 (Lambda_g mu + diag(lam0) centre) (whitened), restricted to the support box;
    P >= (k^2 Sigma)^-1 > 0 by construction, so rejection from the unrestricted Gaussian
    is exact. Returns (draws, acceptance rate).
    """
    d = tilt.d
    P = tilt.Lambda_w + np.diag(tilt.lam0)
    P = 0.5 * (P + P.T)
    b = tilt.Lambda_w @ tilt.mu_w + tilt.lam0 * tilt.centre
    m = np.linalg.solve(P, b)
    L = np.linalg.cholesky(np.linalg.inv(P))
    batch = int(batch or max(4 * n, 1024))
    out, n_tried = [], 0
    while sum(len(o) for o in out) < n:
        u = m + rng.standard_normal((batch, d)) @ L.T
        th = u * tilt.sd
        ok = np.all((th >= tilt.lo) & (th <= tilt.hi), axis=1)
        out.append(th[ok])
        n_tried += batch
        acc = sum(len(o) for o in out) / n_tried
        if n_tried >= 20 * batch and acc < min_acceptance:
            raise RuntimeError(f"tilted-prior acceptance {acc:.2e} < {min_acceptance}: tilt outside the support?")
    th = np.concatenate(out)[:n]
    return th, float(sum(len(o) for o in out) / n_tried)


# ---------------------------------------------------------------------------
# the exact weighted rank
# ---------------------------------------------------------------------------

def weights_from_log_g(lg_truth: np.ndarray, lg_draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-trial weights w_0 (N,), w_k (N, K) from log g, rescaled by the trial's max.

    Ranks only use weight RATIOS within a trial, so subtracting the per-trial maximum
    over truth and draws is exact and keeps exp() away from underflow. -inf (outside
    the support) maps to weight 0. The truth is always inside the support (it is a
    pi_g draw), so w_0 > 0.
    """
    lg_truth = np.asarray(lg_truth, dtype=np.float64)
    lg_draws = np.asarray(lg_draws, dtype=np.float64)
    if not np.isfinite(lg_truth).all():
        raise ValueError("a pseudo-truth has g = 0: it was not drawn from the tilted prior")
    top = np.maximum(lg_truth, np.max(np.where(np.isfinite(lg_draws), lg_draws, -np.inf), axis=1))
    return np.exp(lg_truth - top), np.exp(lg_draws - top[:, None])


def weighted_rank(
    f_draws: np.ndarray, f_truth: np.ndarray, w_draws: np.ndarray, w_truth: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """The exact weighted randomised rank of the module docstring, ties included.

    f_draws (N, K), f_truth (N,), w_draws (N, K) >= 0, w_truth (N,) > 0, v (N,) ~ U(0, 1).
    At w = 1 it is the ordinary randomised rank (r + V (ties + 1)) / (K + 1).
    """
    f_draws = np.asarray(f_draws, dtype=np.float64)
    f_truth = np.asarray(f_truth, dtype=np.float64)
    below = (w_draws * (f_draws < f_truth[:, None])).sum(1)
    tie = (w_draws * (f_draws == f_truth[:, None])).sum(1)
    return (below + v * (w_truth + tie)) / (w_truth + w_draws.sum(1))


def weighted_self_null(f_draws: np.ndarray, w_draws: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """i-SIR self-null: a draw J ~ w as the pseudo-truth, ranked among the other draws.

    Exactly U(0, 1) WHATEVER q is, so it checks the rank code
    and the weights, not H0. Trials whose draws all carry zero weight return NaN.
    """
    f_draws = np.asarray(f_draws, dtype=np.float64)
    N, K = f_draws.shape
    W = w_draws.sum(1)
    out = np.full(N, np.nan)
    ok = W > 0
    cw = np.cumsum(w_draws[ok], axis=1) / W[ok, None]
    J = (cw < rng.random(ok.sum())[:, None]).sum(1)
    J = np.minimum(J, K - 1)
    rows = np.flatnonzero(ok)
    fJ = f_draws[rows, J]
    wJ = w_draws[rows, J]
    others = np.ones((len(rows), K), dtype=bool)
    others[np.arange(len(rows)), J] = False
    wo = w_draws[rows] * others
    below = (wo * (f_draws[rows] < fJ[:, None])).sum(1)
    tie = (wo * (f_draws[rows] == fJ[:, None])).sum(1)
    out[rows] = (below + rng.random(len(rows)) * (wJ + tie)) / W[ok]
    return out


def kish_ess(w_draws: np.ndarray) -> np.ndarray:
    w = np.asarray(w_draws, dtype=np.float64)
    s2 = (w ** 2).sum(1)
    return np.where(s2 > 0, w.sum(1) ** 2 / np.where(s2 > 0, s2, 1.0), 0.0)


# ---------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------

def kl_mom(u: np.ndarray) -> float:
    """Two-moment Gaussian KL of Phi^-1(u) from N(0, 1): a LOWER bound on KL(law u || U)."""
    z = ndtri(np.clip(np.asarray(u, dtype=np.float64), 1e-12, 1 - 1e-12))
    m, var = z.mean(), z.var()
    return float(0.5 * (var + m * m - 1.0 - np.log(var)))


def chat_delta(u: np.ndarray) -> tuple[float, float]:
    """(c_hat, delta) from the probit moments. AFFINE-GAUSSIAN SUMMARY ONLY.

    c_hat = estimator width / truth spread (< 1 over-confident), delta = shift in units
    of the truth's spread. Exact only if the error is a constant affine map of a
    Gaussian posterior; real network errors are not (per-trial scatter, tails,
    curved shape), so report these only as the affine correction restoring two moments.
    """
    z = ndtri(np.clip(np.asarray(u, dtype=np.float64), 1e-12, 1 - 1e-12))
    c = 1.0 / np.sqrt(z.var())
    return float(c), float(-z.mean() * c)


def summarise_u(u: np.ndarray) -> dict[str, float]:
    u = np.asarray(u, dtype=np.float64)
    u = u[np.isfinite(u)]
    N = u.size
    c, dl = chat_delta(u)
    return {"N": int(N), "mean_u": float(u.mean()), "var_u": float(u.var()),
            "zmean": float((u.mean() - 0.5) / np.sqrt(1.0 / (12.0 * N))),
            "zvar": float((u.var() - 1.0 / 12.0) / np.sqrt(1.0 / (180.0 * N))),
            "KLmom": kl_mom(u), "KLnull_mean": 1.0 / N, "KLnull_95": 3.0 / N,
            "c_hat_affine": c, "delta_affine": dl}


def ecp_curve(u: np.ndarray, levels: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Expected coverage of central credible intervals: P(|u - 1/2| <= a/2) for each level a."""
    u = np.asarray(u, dtype=np.float64)
    u = u[np.isfinite(u)]
    lv = np.linspace(0.0, 1.0, 101) if levels is None else np.asarray(levels, dtype=np.float64)
    return lv, np.array([(np.abs(u - 0.5) <= a / 2.0).mean() for a in lv])


def simultaneous_ecdf_band(
    N: int, *, alpha: float = 0.05, n_grid: int = 99, n_sim: int = 4000, seed: int = 0,
) -> dict[str, np.ndarray]:
    """Simultaneous (1 - alpha) band for the ECDF difference F_N(z) - z of N iid U(0, 1).

    Pointwise binomial intervals at the grid with a common level gamma, gamma tuned by
    simulation so that the band holds SIMULTANEOUSLY with probability 1 - alpha
    (Sailynoja, Burkner, Vehtari 2022, Stat. Comput. 32:32). The randomised ranks here are
    continuous and exactly uniform under H0, so this band is exact up to Monte Carlo error.
    """
    rng = np.random.default_rng(int(seed))
    z = np.arange(1, n_grid + 1) / (n_grid + 1.0)
    counts = np.empty((n_sim, n_grid), dtype=np.int64)
    for r in range(n_sim):
        counts[r] = np.searchsorted(np.sort(rng.random(N)), z, side="right")

    def coverage(gamma: float) -> float:
        lo = binom.ppf(gamma / 2.0, N, z)
        hi = binom.ppf(1.0 - gamma / 2.0, N, z)
        return float(np.all((counts >= lo) & (counts <= hi), axis=1).mean())

    g_lo, g_hi = 1e-6, alpha
    for _ in range(40):
        g = np.sqrt(g_lo * g_hi)
        if coverage(g) >= 1.0 - alpha:
            g_lo = g
        else:
            g_hi = g
    gamma = g_lo
    lo = binom.ppf(gamma / 2.0, N, z) / N - z
    hi = binom.ppf(1.0 - gamma / 2.0, N, z) / N - z
    return {"z": z, "lower": lo, "upper": hi, "gamma": np.float64(gamma),
            "coverage": np.float64(coverage(gamma))}


def null_kl_quantiles(N: int, n_quantities: int = 1, qs: Sequence[float] = (0.95, 0.99),
                      n_sim: int = 4000, seed: int = 0) -> dict[str, float]:
    """Null quantiles of KL_mom at N trials, for one quantity or the max of n independent ones.

    Independence makes the max quantile conservative for correlated batteries.
    """
    rng = np.random.default_rng(int(seed))
    vals = np.empty(n_sim)
    for r in range(n_sim):
        z = ndtri(rng.random((int(n_quantities), int(N))))
        m, var = z.mean(1), z.var(1)
        vals[r] = (0.5 * (var + m * m - 1.0 - np.log(var))).max()
    return {f"q{int(round(100 * q))}": float(np.quantile(vals, q)) for q in qs} | {"mean": float(vals.mean())}


def flat_coordinate_kl(k: float, *, width: float = 1.0, shift: float = 0.0) -> float:
    """Predicted KL_mom of a fixed-direction rank under a k-tilt, flat coordinate, large K.

    The law: c_eff^2 = c^2 (c^2 + k^2) / (c^4 + k^2), Delta z = -b k / (c sqrt(c^2 + k^2))
    (b in posterior sd).
    """
    c, b = float(width), float(shift)
    ce2 = c * c * (c * c + k * k) / (c ** 4 + k * k)
    dz = -b * k / (c * np.sqrt(c * c + k * k))
    return float(0.5 * (1.0 / ce2 + dz * dz - 1.0 + np.log(ce2)))


# ---------------------------------------------------------------------------
# injected estimators (positive controls on an exact posterior)
# ---------------------------------------------------------------------------

def inject_along(
    draws: np.ndarray, tilt: RungTilt, v_w: np.ndarray, centre_w: np.ndarray, sd_v: np.ndarray,
    *, width: float = 1.0, shift_sd: float = 0.0, random_sign: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """A different, valid estimator: draws stretched by `width` and shifted by `shift_sd`
    (in units of `sd_v`) along the whitened unit direction v_w, per trial.

    draws (N, K, d) physical; centre_w (N, d) whitened and sd_v (N,) MUST come from draws
    that are not ranked (e.g. a disjoint subset of the same exact posterior), so each
    trial's transform is a function of x only and the ranked draws stay i.i.d.
    """
    U = np.asarray(draws, dtype=np.float64) / tilt.sd
    p = np.einsum("nkp,p->nk", U - centre_w[:, None, :], v_w)
    s = float(shift_sd) * np.asarray(sd_v, dtype=np.float64)
    if random_sign:
        if rng is None:
            raise ValueError("random_sign needs an rng")
        s = s * rng.choice([-1.0, 1.0], size=s.shape[0])
    U2 = U + ((float(width) - 1.0) * p + s[:, None])[:, :, None] * v_w[None, None, :]
    return U2 * tilt.sd


def remove_tail(
    draws: np.ndarray, tilt: RungTilt, v_w: np.ndarray, centre_w: np.ndarray, sd_v: np.ndarray,
    rng: np.random.Generator, *, cut_sd: float = 3.0,
) -> np.ndarray:
    """A valid estimator with the one-sided (+) tail beyond `cut_sd` along v_w removed:
    offending draws are replaced by resampling the trial's kept draws."""
    out = np.array(draws, dtype=np.float64, copy=True)
    p = np.einsum("nkp,p->nk", out / tilt.sd - centre_w[:, None, :], v_w)
    cut = float(cut_sd) * np.asarray(sd_v, dtype=np.float64)
    for i in range(out.shape[0]):
        bad = p[i] > cut[i]
        if bad.any() and (~bad).any():
            out[i, bad] = out[i, ~bad][rng.integers(0, int((~bad).sum()), int(bad.sum()))]
    return out
