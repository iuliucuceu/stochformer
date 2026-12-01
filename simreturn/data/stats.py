"""Picklable per-node z-score statistics.

The stats are plain numpy arrays on a regular dataclass, so they pickle
trivially and a pickled checkpoint loads without scoresbibm and without
rebuilding a closure (a closure-based z-score has to be stripped before pickling
and rebuilt after).

The offline writer fits them (`from_data`) and saves `zscore_stats.npz`; the
trainer reloads that sidecar and z-scores numpy arrays with `__call__` (undone
by `inverse`). `as_jax` hands `(mean, std)` to jitted code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


# MAD → Gaussian-σ conversion: for X ~ N(0, σ²), median |X - median(X)| =
# σ · Φ⁻¹(3/4), so dividing by Φ⁻¹(3/4) ≈ 0.6745 (i.e. multiplying by
# 1/0.6745 ≈ 1.4826) rescales MAD to be a drop-in replacement for σ on
# Gaussian-like inputs. Keeps downstream consumers (which assume `std`
# semantics) agnostic to the underlying estimator.
_MAD_TO_SIGMA: float = 1.4826


@dataclass
class ZScore:
    """Per-node z-score statistics.

    mean, std: (n_nodes,) float32 arrays over the writer's node ids: one node
    per theta parameter (0..theta_dim-1), then the layout's data nodes (one for
    `periodogram_1ch`, the six writer bands of `matrix9_xyz`, one per stored
    channel on the segmented layouts, shared across segments and bins).

    `kind` records which estimator was used (`"moment"` → mean/std,
    `"robust"` → median / 1.4826·MAD). Downstream code (`__call__`, `inverse`,
    `as_jax`) only ever sees the (mean, std) pair, so swapping `kind` does not
    require code changes elsewhere: it only affects how `from_data` computes
    them and what the pair represents on heavy-tailed inputs. Glitch-mixed XYZ
    shards have bright-tail outliers in the cross channels that can send
    moment-based stats orders of magnitude above the bulk's scale, squashing the
    SGWB + noise signal in the z-scored input; `kind="robust"` keeps those bands
    well-conditioned.

    Use `__call__(data, node_id)` to z-score; `inverse(data, node_id)` to undo.
    `data` is (..., n_tokens, 1) or (..., n_tokens); `node_id` is (n_tokens,) int.
    Always works in numpy. For JAX, call `.as_jax()` and use the returned tuple
    (mean_j, std_j) inside a jitted function.
    """

    mean: np.ndarray
    std: np.ndarray
    min_std: float = 1e-2  # remembered so rebuilds can reproduce the clip
    kind: str = "moment"   # "moment" (mean/std) or "robust" (median / 1.4826·MAD)

    # --- construction ----------------------------------------------------

    @classmethod
    def from_data(
        cls,
        joint_data: np.ndarray,
        node_id: np.ndarray,
        min_std: float = 1e-2,
        kind: str = "moment",
    ) -> "ZScore":
        """Compute per-node location/scale stats from a joint (theta || x) batch.

        joint_data: (N, n_tokens, 1) or (N, n_tokens), the simformer-style
        token-per-value layout with node_id labels.
        node_id:    (n_tokens,) int labels. Each unique id gets its own pair.
        min_std:    lower clip on every scale.
        kind:
          - "moment" (default): mean, std. Fragile on heavy-tailed inputs: k
            outliers of size A among N samples put the std near A sqrt(k / N),
            which swamps the bulk's scale when A is large, even for tiny k / N.
          - "robust": median, 1.4826·MAD. Coincides with mean/std on Gaussian
            inputs to within O(1/√N); on heavy-tailed inputs the outliers do
            not move the location/scale, so the bulk of the distribution
            z-scores correctly. Use this for glitch-mixed XYZ shards.
        """
        if kind not in ("moment", "robust"):
            raise ValueError(
                f"ZScore.from_data: unknown kind {kind!r}; expected 'moment' or 'robust'."
            )
        data = np.asarray(joint_data)
        if data.ndim == 3:
            # (N, n_tokens, 1) -> (N, n_tokens)
            data = data[..., 0]
        node_id = np.asarray(node_id, dtype=np.int64).reshape(-1)
        n_nodes = int(node_id.max()) + 1
        means = np.zeros(n_nodes, dtype=np.float32)
        stds = np.ones(n_nodes, dtype=np.float32)
        for i in range(n_nodes):
            mask = node_id == i
            if not mask.any():
                continue
            vals = data[:, mask]
            if kind == "moment":
                means[i] = float(np.mean(vals))
                stds[i] = float(max(np.std(vals), min_std))
            else:  # robust
                med = float(np.median(vals))
                mad = float(np.median(np.abs(vals - med)))
                means[i] = med
                stds[i] = float(max(mad * _MAD_TO_SIGMA, min_std))
        return cls(mean=means, std=stds, min_std=float(min_std), kind=str(kind))

    # --- numpy path ------------------------------------------------------

    def _broadcast_to(self, stat: np.ndarray, node_id: np.ndarray, data: np.ndarray) -> np.ndarray:
        """Index stat (n_nodes,) by node_id (n_tokens,), then pad trailing
        singletons so the result broadcasts against data of shape
        (..., n_tokens) or (..., n_tokens, 1)."""
        vals = np.asarray(stat)[np.asarray(node_id, dtype=np.int64)]  # (n_tokens,)
        # vals broadcasts as (n_tokens, 1) when data has a trailing singleton
        # axis, else as (n_tokens,).
        if data.ndim >= 2 and data.shape[-1] == 1 and vals.shape[0] == data.shape[-2]:
            return vals.reshape(-1, 1)
        return vals

    def __call__(self, data: np.ndarray, node_id: np.ndarray) -> np.ndarray:
        """z-score data: (data - mean[node_id]) / std[node_id]. Numpy path."""
        data = np.asarray(data)
        m = self._broadcast_to(self.mean, node_id, data)
        s = self._broadcast_to(self.std, node_id, data)
        return (data - m) / s

    def inverse(self, data: np.ndarray, node_id: np.ndarray) -> np.ndarray:
        data = np.asarray(data)
        m = self._broadcast_to(self.mean, node_id, data)
        s = self._broadcast_to(self.std, node_id, data)
        return data * s + m

    # --- JAX hand-off ----------------------------------------------------

    def as_jax(self) -> tuple[Any, Any]:
        """Return (mean_j, std_j) as jax.numpy (n_nodes, 1) arrays for use inside jit.

        Shape is chosen so that `mean_j[node_id]` yields (n_tokens, 1), matching
        the simformer convention where the per-token data axis has a trailing
        singleton. Lazy import so this module stays env-neutral.
        """
        import jax.numpy as jnp

        return jnp.asarray(self.mean).reshape(-1, 1), jnp.asarray(self.std).reshape(-1, 1)

    # --- pickle convenience ---------------------------------------------

    def __getstate__(self) -> dict:
        # Keep as plain numpy so pickles are portable across envs.
        return {
            "mean": np.asarray(self.mean),
            "std": np.asarray(self.std),
            "min_std": float(self.min_std),
            "kind": str(self.kind),
        }

    def __setstate__(self, state: dict) -> None:
        self.mean = np.asarray(state["mean"])
        self.std = np.asarray(state["std"])
        self.min_std = float(state.get("min_std", 1e-2))
        # A pickle without `kind` predates the robust option, so it is
        # "moment". Loaders that care can re-derive from the YAML's
        # preprocessing.zscore_kind if needed.
        self.kind = str(state.get("kind", "moment"))
