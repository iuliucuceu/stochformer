"""The simulator's Bayesian network, and the attention mask DERIVED from it.

The mask is derived from the DAG by probjax's conditioning update
(`probjax.utils.graph`), rather than hand-written as an adjacency whose sparsity
is asserted.

The DAG over the `theta_dim + n_seg` tokens (62 = 27 theta + 35 data for the
35-segment schema):

```
theta_s ---> x_c    for all c          shared signal: galaxy + cosmo
c_k     ---> x_c    for all c          the 12 global spline knots
d_b     ---> x_c    for c in block b   ONLY   per-block noise levels
```

With every data token conditioned, `faithfull_mask` (`probjax/utils/graph.py`)
does the conditioning update: a conditioned node's non-conditioned ANCESTORS
come to depend on it and on each other. (probjax computes the parents of common
children but never uses them, which `tests/test_dag_edge_mask.py` pins; for this
DAG it does not matter, because every parent of `x_c` is also an ancestor of
`x_c`, so the ancestor coupling already joins them.) From that it DERIVES, rather
than asserts:

* `d_b <- {x_c : c in b}` only, because `d_b` is an ancestor of nothing else;
* `theta_s <-> c <-> d_{b(c)}` coupled, because they share children;
* **`d_b <-> d_b'` ABSENT**, because two block deviations never share a child.

That last one is the whole point, and it is a property of the *parametrisation*:
a hard sum-to-zero constraint on the block levels would make the last block's
data a shared child and halve the sparsity, so the block-level parametrisation
affects what the network can learn.

Two caveats:

* **Exact at t = 0, an inductive bias at t > 0.** For
  `p(theta_s) prod_b p(d_b) prod_c p(x_c | theta_s, c, d_{b(c)})`,
  `grad_{d_b} log p` depends only on `d_b`, the globals and block `b`'s data:
  that is a theorem. But the network represents the score of the SMOOTHED
  distribution, and independent Gaussian smoothing does not preserve a graphical
  model's sparsity (for a Gaussian, `Lambda -> (Lambda^-1 + sigma^2 I)^-1` is
  generically dense). Gloeckler et al. present the mask as an inductive bias, and
  with 6 layers `d_b` reaches every data token in two hops via `theta_s`, so the
  mask restricts ROUTING, not information.
* **Ablate it.** arXiv:2604.20723, the closest published analogue, uses full
  attention with group IDs and does not ablate a mask. So the IDs are the
  mandatory half and the mask is the optional one; running both turns an
  assumption into a measured result. `edge_mask_mode: none` returns `None`,
  which the transformer treats as exactly full attention.

In posterior-only mode the condition mask is identical for every sample, so the
derived mask is a CONSTANT and a static `[T, T]` array suffices, matching
`conditioning.py`'s shape. A per-sample `[B, T, T]` mask would only be needed if
gaps were routed through the condition mask; they go through the presence flag
instead.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..core.metadata import SegmentConfig
from ..core.parameters import BLOCK_LEVEL_GROUP, PERLINK_GROUP, ParameterSchema


EDGE_MASK_MODES: tuple[str, ...] = ("none", "undirected", "faithfull", "min_faithfull")

# Schema groups whose parameters are SHARED across the whole record.
_SHARED_GROUPS: tuple[str, ...] = ("galactic", "cosmo")
# Schema groups holding the global (record-wide) spline knots.
########################################################################
###  PER-LINK NOISE                                                  ###
###  The per-link amplitudes / offsets are a property of the         ###
###  INSTRUMENT, so they are record-wide exactly like the spline     ###
###  knots: a parent of every segment, unlike the per-block levels   ###
###  which parent only their own block.                              ###
###                                                                  ###
###  They MUST be listed here. `token_layout` only collects indices  ###
###  from the groups named in these tuples, so an unlisted group     ###
###  contributes no DAG edges at all and `derive_edge_mask` would    ###
###  silently isolate its tokens: the network would see them but     ###
###  never attend to or from them.                                   ###
########################################################################
_GLOBAL_KNOT_GROUPS: tuple[str, ...] = (
    "inst_oms_spline", "inst_tm_spline",
    "inst_oms_analytic", "inst_tm_analytic",
    #### PER-LINK NOISE ####
    f"{PERLINK_GROUP}_oms", f"{PERLINK_GROUP}_tm",
)


def token_layout(schema: ParameterSchema, segments: SegmentConfig) -> dict[str, Any]:
    """Index bookkeeping for the `theta_dim + n_seg` token axis."""
    theta_dim = int(schema.theta_dim)
    n_seg = int(segments.n_seg)
    shared, knots = [], []
    for g in _SHARED_GROUPS:
        shared.extend(schema.indices_of_group(g))
    for g in _GLOBAL_KNOT_GROUPS:
        knots.extend(schema.indices_of_group(g))
    block_levels: dict[str, tuple[int, ...]] = {}
    for g in schema.groups:
        if g.startswith(f"{BLOCK_LEVEL_GROUP}_"):
            block_levels[g] = schema.indices_of_group(g)
    return dict(
        theta_dim=theta_dim,
        n_seg=n_seg,
        n_tokens=theta_dim + n_seg,
        shared=tuple(sorted(shared)),
        knots=tuple(sorted(knots)),
        block_levels=block_levels,
        data_token=lambda c: theta_dim + int(c),
    )


# --- orientation ------------------------------------------------------------
#
# `probjax.utils.graph.faithfull_mask` expects **rows = CHILDREN, columns =
# PARENTS**, i.e. the TRANSPOSE of what `scoresbibm/utils/edge_masks.py`'s comment
# states ("Rows are paraents, columns are children").
#
# On a 3-node chain `a -> b -> c` conditioned on `c`, where the true ancestors of
# `c` are `{a, b}`:
#
#   find_ancestors_jax(A,   2)  ->  [F, T, T]   # wrong: misses `a`
#   find_ancestors_jax(A.T, 2)  ->  [T, T, F]   # right: exactly {a, b}
#
# Feeding the documented orientation is not an error, it is WORSE than one: the
# mask comes back as the base DAG plus a diagonal entry per conditioned node, so
# none of the conditioning couplings appear and the "sparsity" is just the base
# DAG's own density.
#
# Both orientations give zero cross-block `d_b <-> d_b'` and `d_b <-> x_c` iff
# `c in b`, so the structural tests do NOT by themselves detect the mistake,
# which is why the orientation is pinned by its own tests
# (`tests/test_dag_edge_mask.py::TestProbjaxOrientation`).
_PROBJAX_EXPECTS_CHILDREN_ROWS: bool = True


def segmented_base_mask(
    schema: ParameterSchema, segments: SegmentConfig
) -> np.ndarray:
    """`(n_tokens, n_tokens)` bool DIRECTED adjacency: **rows parents, columns children**.

    This is the natural DAG orientation. `derive_edge_mask` transposes it before
    handing it to probjax; see `_PROBJAX_EXPECTS_CHILDREN_ROWS` for why.
    """
    lay = token_layout(schema, segments)
    n = lay["n_tokens"]
    A = np.zeros((n, n), dtype=bool)
    theta_dim = lay["theta_dim"]
    n_seg = lay["n_seg"]
    block_of = segments.block_of_segment()

    parents_of_every_chunk = list(lay["shared"]) + list(lay["knots"])
    for c in range(n_seg):
        tok = theta_dim + c
        for p in parents_of_every_chunk:
            A[p, tok] = True
        # the per-block levels reach ONLY their own block's chunks
        b = int(block_of[c])
        for idx in lay["block_levels"].values():
            if b < len(idx):
                A[idx[b], tok] = True
    return A


def posterior_condition_mask(
    schema: ParameterSchema, segments: SegmentConfig
) -> np.ndarray:
    """`(n_tokens,)` bool: theta free, every data token conditioned.

    This is `conditioning_mode: posterior`, and it is what makes the derived mask
    a constant.
    """
    lay = token_layout(schema, segments)
    m = np.zeros(lay["n_tokens"], dtype=bool)
    m[lay["theta_dim"]:] = True
    return m


def derive_edge_mask(
    schema: ParameterSchema,
    segments: SegmentConfig,
    mode: str = "faithfull",
    condition_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """The `(n_tokens, n_tokens)` attention mask, DERIVED from the DAG.

    `mode="none"` returns `None`, which `probjax.nn.transformers.Transformer`
    treats as full attention, so the ablation switch is a genuine no-op rather
    than an all-ones matrix that merely behaves like one.

    Delegates to `probjax.utils.graph` so there is exactly one implementation of
    the conditioning update in the tree.
    """
    if mode not in EDGE_MASK_MODES:
        raise KeyError(f"Unknown edge_mask_mode {mode!r}; known: {EDGE_MASK_MODES}")
    if mode == "none":
        return None

    import jax.numpy as jnp
    from probjax.utils.graph import faithfull_mask, min_faithfull_mask, moralize

    dag = segmented_base_mask(schema, segments)          # rows parents
    # The adapter. See `_PROBJAX_EXPECTS_CHILDREN_ROWS`.
    base = jnp.asarray(dag.T if _PROBJAX_EXPECTS_CHILDREN_ROWS else dag)
    if mode == "undirected":
        return np.asarray(moralize(base)).astype(bool)
    cond = jnp.asarray(
        posterior_condition_mask(schema, segments)
        if condition_mask is None else np.asarray(condition_mask, dtype=bool)
    )
    fn = faithfull_mask if mode == "faithfull" else min_faithfull_mask
    mask = np.asarray(fn(base, cond)).astype(bool)
    # Attention is symmetric: token i attends to j iff j attends to i. probjax's
    # update leaves the result directed, so symmetrise here rather than relying on
    # the transformer to do it.
    return mask | mask.T


def edge_mask_summary(
    schema: ParameterSchema, segments: SegmentConfig, mode: str = "faithfull"
) -> dict[str, Any]:
    """JSON-able description of the derived mask.

    Reports the kept-edge count and the removal fraction, and the number of
    cross-block `d_b <-> d_b'` edges (zero for a correct mask).
    """
    lay = token_layout(schema, segments)
    n = lay["n_tokens"]
    mask = derive_edge_mask(schema, segments, mode)
    if mask is None:
        return {"mode": mode, "n_tokens": n, "removal_fraction": 0.0}

    kept = int(mask.sum())
    total = n * n
    block_idx = [i for idx in lay["block_levels"].values() for i in idx]
    cross_block = 0
    for g_a, idx_a in lay["block_levels"].items():
        for g_b, idx_b in lay["block_levels"].items():
            for bi, ia in enumerate(idx_a):
                for bj, ib in enumerate(idx_b):
                    if ia == ib:
                        continue
                    # same block index across components is a legitimate pair
                    # (they share block b's children), different index is not
                    if bi != bj and (mask[ia, ib] or mask[ib, ia]):
                        cross_block += 1
    return {
        "mode": mode,
        "n_tokens": n,
        "n_edges_kept": kept,
        "n_edges_total": total,
        "removal_fraction": float(1.0 - kept / total),
        "n_block_level_tokens": len(block_idx),
        "n_cross_block_edges": cross_block,
    }
