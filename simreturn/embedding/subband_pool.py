"""Sub-band pooling, as `FreqSeriesEmbedder` does it, for ONE token.

`FreqSeriesEmbedder._build_pool_basis` and `._pool` are methods: they read the
instance's edges and create per-token Haiku parameters (`lse_beta_{ti}`). That
class is left untouched (extend, never demolish), so the arithmetic is repeated
here as two module-level functions that the segmented embedder calls once per
chunk. The parity against `FreqSeriesEmbedder._pool` on random features is
pinned by `tests/test_segment_token_fse_alignment.py`
(`test_basis_pool_is_freq_series_pool`), so the two cannot drift silently.

Scope, deliberately narrower than the method it mirrors:

* full-resolution feature maps only (`n == n_cg`); the encoder-only pyramid
  resampling of `FreqSeriesEmbedder._pool` is not reproduced, and the caller
  refuses that combination;
* uniform per-bin weights only (`pool_weights: dof` is a no-op at K = 20 in
  practice);
* no learned attention pool.

The logsumexp temperature is passed IN as the raw (pre-softplus) parameter
rather than created here, so the caller owns its Haiku name and a parity test
can feed both implementations the same value.
"""

from __future__ import annotations

from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np

ALLOWED_BASIS_POOL_STATS: tuple[str, ...] = ("mean", "std", "max", "logsumexp")

#: `FreqSeriesEmbedder`'s initial raw temperature: softplus(0.5413) = 1.000.
LSE_BETA_INIT: float = 0.5413


def build_pool_basis(
    edges: Sequence[int], n_cg: int, legendre_order: int = 0
) -> dict[str, Any]:
    """Cold-path constants: per-sub-band mean weights, Legendre modes, masks.

    Identical to `FreqSeriesEmbedder._build_pool_basis` with
    `pool_weights="uniform"`: mode 0 is the sub-band mean, modes 1..P are the
    weighted LEAST-SQUARES polynomial coefficients on the bin-index axis mapped
    to [-1, 1] inside each sub-band (exactly zero on any lower-degree
    polynomial, which is what makes them readable as slope, curvature, ...).
    A sub-band with n bins supports at most degree n - 1; higher modes stay 0.
    """
    edges = [int(e) for e in edges]
    n_cg = int(n_cg)
    legendre_order = int(legendre_order)
    if edges[0] != 0 or edges[-1] != n_cg or any(b <= a for a, b in zip(edges[:-1], edges[1:])):
        raise ValueError(
            f"edges must start at 0, end at n_cg={n_cg} and be strictly increasing; got {edges}"
        )
    if legendre_order < 0:
        raise ValueError(f"legendre_order must be >= 0; got {legendre_order}")
    K = len(edges) - 1
    n_modes = 1 + legendre_order
    W = np.zeros((n_modes, K, n_cg), dtype=np.float64)
    M = np.zeros((K, n_cg), dtype=np.float64)
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        n = hi - lo
        w = np.full(n, 1.0 / n, dtype=np.float64)
        W[0, k, lo:hi] = w
        M[k, lo:hi] = 1.0
        if n_modes == 1:
            continue
        xi = np.zeros(1) if n == 1 else np.linspace(-1.0, 1.0, n)
        deg = min(legendre_order, n - 1)
        X = np.vander(xi, deg + 1, increasing=True)            # (n, deg+1)
        A = X.T * w[None, :]                                   # (deg+1, n)
        pinv = np.linalg.pinv(A @ X) @ A                       # (deg+1, n)
        for p in range(1, min(n_modes, deg + 1)):
            W[p, k, lo:hi] = pinv[p]
    # float64 on the numpy side, narrowed by `jnp.asarray` when x64 is off,
    # exactly as `FreqSeriesEmbedder` does (baking float32 in here would cap the
    # pool at ~1e-7 in an x64 context too).
    return {"W": jnp.asarray(W), "M": jnp.asarray(M), "n_modes": n_modes, "K": K}


def n_pooled_rows(pool_stats: Sequence[str], legendre_order: int) -> int:
    """Rows per sub-band in the pooled output (mean + slopes + order statistics)."""
    stats = tuple(pool_stats)
    return (
        ("mean" in stats) + int(legendre_order)
        + ("std" in stats) + ("max" in stats) + ("logsumexp" in stats)
    )


def pool_basis(
    h: jax.Array,
    basis: dict[str, Any],
    pool_stats: Sequence[str],
    *,
    raw_beta: jax.Array | None = None,
) -> jax.Array:
    """`(n_cg, F)` features -> `(K * n_rows * F,)`, K-major.

    Row order inside each sub-band is FIXED, whatever order `pool_stats` lists:
    mean, Legendre slopes 1..P, std, max, logsumexp. That is
    `FreqSeriesEmbedder._pool`'s order, which is what keeps its layout and this
    one interchangeable.
    """
    W, M = basis["W"], basis["M"]
    if h.shape[0] != W.shape[-1]:
        raise ValueError(
            f"pool_basis is full-resolution only: features have {h.shape[0]} bins, "
            f"the basis {W.shape[-1]}."
        )
    stats = tuple(pool_stats)
    counts = jnp.maximum(M.sum(axis=1), 1.0)
    out = []
    modes = jnp.einsum("pkn,nf->pkf", W, h)                     # (n_modes, K, F)
    wmean = modes[0]
    if "mean" in stats:
        out.append(wmean)
    for p in range(1, W.shape[0]):
        out.append(modes[p])
    if "std" in stats:
        sq = jnp.einsum("kn,nf->kf", W[0], h ** 2)
        out.append(jnp.sqrt(jnp.maximum(sq - wmean ** 2, 1e-12)))
    if "max" in stats:
        big = (1.0 - M) * jnp.asarray(1e30, h.dtype)
        out.append(jnp.max(M[:, :, None] * h[None] - big[:, :, None], axis=1))
    if "logsumexp" in stats:
        if raw_beta is None:
            raise ValueError("pool_stats has 'logsumexp' but no raw_beta was passed.")
        beta = jax.nn.softplus(raw_beta) + 1e-3
        z = beta * h
        zmax = jnp.max(M[:, :, None] * z[None] - (1.0 - M)[:, :, None] * 1e30, axis=1)
        ex = jnp.exp(z[None] - zmax[:, None, :]) * M[:, :, None]
        out.append(zmax / beta + jnp.log(ex.sum(axis=1) / counts[:, None]) / beta)
    # (n_out, K, F) -> (K, n_out, F) -> flat, i.e. K-major.
    return jnp.transpose(jnp.stack(out, axis=0), (1, 0, 2)).reshape(-1)
