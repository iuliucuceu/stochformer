"""Sliced Wasserstein-2 through OTT-JAX (backgrounds env only).

    sW_p(x, y) = ( mean_k W_p^p(<v_k, x>, <v_k, y>) )^(1/p)

with both clouds whitened by the REFERENCE y's mean and Cholesky factor (trace ridge 1e-10, the
`posterior_metrics.sliced_wasserstein` convention) and v_k uniform on the unit sphere of that
space. OTT solves every 1-D problem EXACTLY (`uniform_solver`: sort and pair, for equal-size
unweighted clouds; `quantile_solver`: the quantile-function integral, otherwise), so the only
approximations are the direction average (relative sd ~ K^-1/2) and finite samples (a null floor
~ n^-1/2). There is no iterative solver involved.

Checks (`tests/test_sliced_ott.py`, backgrounds env):
  * per-slice parity with the independent numpy oracle below (relative 1e-12 for equal-size
    unweighted clouds, 1e-9 weighted with unequal sizes);
  * a dilation by r about the mean gives sW2 = |r - 1| for ANY shape (each projection is
    dilated, W2 = |r - 1| times its sd = 1 after whitening), checked on a banana. A rigid
    shift Delta (whitened units) gives |Delta| / sqrt(d).

Traps, all avoided here: `ott.tools.sliced.sliced_wasserstein` returns mean W_p^p (take the
root); its default SqEuclidean evaluates |x|^2 + |y|^2 - 2xy and PNormP(2) is |z|^2 / 2, so the
cost is EuclideanP(p) (|x - y|^p from the difference); `rng=None` silently fixes the directions,
so they are passed explicitly as a traced argument (one compile per shape).

Cost: XLA's CPU sort is single-threaded and much slower than numpy's sort, and it dominates
(linear in K). Every call checks itself against the numpy oracle on its first `check_parity`
directions.

x64: requires JAX_ENABLE_X64=True in the environment. This module never calls
`jax.config.update` (importing a module that flips x64 corrupts the simformer-env CPU tests).
"""
from __future__ import annotations

import functools
from typing import Any

import numpy as np


def _require_x64() -> None:
    import jax

    if not jax.config.jax_enable_x64:
        raise RuntimeError("sliced_ott needs float64: set JAX_ENABLE_X64=True before importing jax "
                           "(this module deliberately never flips x64 itself)")


def unit_directions(d: int, n_proj: int, seed: int = 0) -> np.ndarray:
    """Uniform directions on S^(d-1); the same construction as posterior_metrics.sliced_wasserstein."""
    V = np.random.default_rng(seed).normal(size=(int(n_proj), int(d)))
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def whiten_by_reference(reference: np.ndarray, *others: np.ndarray, reference_weights: Any = None):
    """Whiten `reference` and `others` by the reference's (weighted) mean and Cholesky factor."""
    b = np.asarray(reference, np.float64)
    d = b.shape[1]
    if reference_weights is None:
        mu, cov = b.mean(0), np.cov(b, rowvar=False)
    else:
        w = np.asarray(reference_weights, np.float64)
        w = w / w.sum()
        mu = w @ b
        cen = b - mu
        cov = (cen * w[:, None]).T @ cen
    cov = np.atleast_2d(cov) + np.eye(d) * (1e-10 * max(np.trace(cov) / d, 1e-300))
    L = np.linalg.cholesky(cov)
    f = lambda z: np.linalg.solve(L, (np.asarray(z, np.float64) - mu).T).T
    return (f(b),) + tuple(f(o) for o in others)


def _proj(z, V):
    return z @ V.T


@functools.lru_cache(maxsize=None)
def _kernels():
    import jax
    from ott.geometry import costs
    from ott.tools import sliced

    @functools.partial(jax.jit, static_argnames=("p",))
    def uniform(x, y, V, p):
        _, out = sliced.sliced_wasserstein(x, y, cost_fn=costs.EuclideanP(p), proj_fn=_proj, V=V)
        return out.ot_costs

    @functools.partial(jax.jit, static_argnames=("p",))
    def weighted(x, y, a, b, V, p):
        _, out = sliced.sliced_wasserstein(x, y, a, b, cost_fn=costs.EuclideanP(p), proj_fn=_proj, V=V)
        return out.ot_costs

    return uniform, weighted


def ott_slice_costs(x, y, V, *, p: float = 2.0, a=None, b=None, chunk: int = 1000) -> np.ndarray:
    """Per-direction W_p^p, shape (n_proj,), from OTT's exact univariate solvers, chunked over
    directions (memory ~ 16 n chunk bytes per cloud)."""
    _require_x64()
    import jax.numpy as jnp

    uniform, weighted = _kernels()
    x = jnp.asarray(x, jnp.float64)
    y = jnp.asarray(y, jnp.float64)
    use_w = a is not None or b is not None
    if use_w:
        a = np.full(x.shape[0], 1.0 / x.shape[0]) if a is None else np.asarray(a, np.float64) / np.sum(a)
        b = np.full(y.shape[0], 1.0 / y.shape[0]) if b is None else np.asarray(b, np.float64) / np.sum(b)
        a, b = jnp.asarray(a), jnp.asarray(b)
    out = []
    for s in range(0, len(V), chunk):
        Vc = jnp.asarray(V[s:s + chunk], jnp.float64)
        out.append(np.asarray(weighted(x, y, a, b, Vc, float(p)) if use_w else uniform(x, y, Vc, float(p))))
    return np.concatenate(out)


def _wp_1d(x, y, p, wx=None, wy=None) -> float:
    """Exact int_0^1 |F^-1(u) - G^-1(u)|^p du for two weighted empirical measures (both quantile
    functions are constant between merged CDF breakpoints, so evaluate them at the midpoints)."""
    wx = np.full(len(x), 1.0 / len(x)) if wx is None else np.asarray(wx, np.float64) / np.sum(wx)
    wy = np.full(len(y), 1.0 / len(y)) if wy is None else np.asarray(wy, np.float64) / np.sum(wy)
    ix, iy = np.argsort(x, kind="stable"), np.argsort(y, kind="stable")
    xs, ys = x[ix], y[iy]
    cx, cy = np.cumsum(wx[ix]), np.cumsum(wy[iy])
    cx[-1] = cy[-1] = 1.0
    u = np.unique(np.concatenate([cx, cy]))
    du = np.diff(np.concatenate([[0.0], u]))
    um = u - 0.5 * du
    qx = xs[np.minimum(np.searchsorted(cx, um, side="left"), len(xs) - 1)]
    qy = ys[np.minimum(np.searchsorted(cy, um, side="left"), len(ys) - 1)]
    return float(np.sum(du * np.abs(qx - qy) ** p))


def np_slice_costs(x, y, V, *, p: float = 2.0, a=None, b=None) -> np.ndarray:
    """numpy oracle for `ott_slice_costs` (an independent implementation; `sliced_w2` checks the
    two agree to `parity_rtol`)."""
    px, py = np.asarray(x, np.float64) @ V.T, np.asarray(y, np.float64) @ V.T
    if a is None and b is None and len(px) == len(py):
        return (np.abs(np.sort(px, 0) - np.sort(py, 0)) ** p).mean(0)
    return np.array([_wp_1d(px[:, k], py[:, k], p, a, b) for k in range(px.shape[1])])


def _summary(c: np.ndarray, p: float) -> tuple[float, float]:
    m = float(np.mean(c))
    se_m = float(np.std(c, ddof=1) / np.sqrt(len(c))) if len(c) > 1 else float("nan")
    val = m ** (1.0 / p)
    se = se_m / (p * m ** ((p - 1.0) / p)) if m > 0 else float("nan")
    return val, se


def sliced_w2(samples: np.ndarray, reference: np.ndarray, *, n_proj: int = 5000, seed: int = 0,
              whiten: bool = True, samples_weights: Any = None, reference_weights: Any = None,
              check_parity: int = 200, parity_rtol: float = 1e-9, chunk: int = 1000) -> dict[str, Any]:
    """sW2 of `samples` against `reference` (the whitening side), in reference-sd units.

    `sliced_w2_se_dir` is the Monte Carlo standard error from the directions alone. The first
    `check_parity` directions are recomputed by the numpy oracle and the call RAISES if they
    differ by more than `parity_rtol` (relative): a numerical defect must stop the caller.
    """
    x = np.asarray(samples, np.float64)
    y = np.asarray(reference, np.float64)
    if whiten:
        y, x = whiten_by_reference(y, x, reference_weights=reference_weights)
    V = unit_directions(x.shape[1], n_proj, seed)
    c = ott_slice_costs(x, y, V, p=2.0, a=samples_weights, b=reference_weights, chunk=chunk)
    k = min(int(check_parity), len(V))
    parity = float("nan")
    if k > 0:
        cn = np_slice_costs(x, y, V[:k], p=2.0, a=samples_weights, b=reference_weights)
        parity = float(np.max(np.abs(c[:k] - cn) / np.maximum(np.abs(cn), 1e-300)))
        if not parity <= parity_rtol:
            raise RuntimeError(f"OTT vs numpy parity {parity:.2e} > {parity_rtol:.0e}: numerical defect")
    val, se = _summary(c, 2.0)
    return {"sliced_w2": val, "sliced_w2_se_dir": se, "n_proj": int(n_proj), "parity_rel_diff": parity,
            "whitened": bool(whiten)}


def sliced_w2_self_null(reference: np.ndarray, *, n_sub: int, n_rep: int = 20, n_proj: int = 5000,
                        seed: int = 0) -> dict[str, Any]:
    """The null of `sliced_w2` at its own sample size: split the reference into two disjoint random
    halves of `n_sub` (the `posterior_metrics.wasserstein_self_null` construction) and score one
    against the other, `n_rep` times with fresh directions."""
    b = np.asarray(reference, np.float64)
    rng = np.random.default_rng(seed)
    h = min(int(n_sub), len(b) // 2)
    vals = []
    for _ in range(int(n_rep)):
        perm = rng.permutation(len(b))
        vals.append(sliced_w2(b[perm[:h]], b[perm[h:2 * h]], n_proj=n_proj,
                              seed=int(rng.integers(1 << 30)), check_parity=0)["sliced_w2"])
    v = np.asarray(vals)
    return {"null_mean": float(v.mean()), "null_sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
            "null_median": float(np.median(v)), "null_p95": float(np.percentile(v, 95)),
            "n_rep": int(len(v)), "n_sub": int(h), "values": v.tolist()}
