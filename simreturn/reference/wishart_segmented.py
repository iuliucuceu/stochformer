"""Segmented central complex Wishart reference.

```
log L = sum_{c=0}^{n_seg-1} sum_j Wishart_{N_j}( S_c(j) ; C_bar_{b(c)}(j) )
C_bar_j = (1/N_j) sum_{k in bin j} C(f_k)          the EXACT bin mean
```

Two structural properties, both load-bearing:

* **`C_bar` comes from the simulator's own function.** This module calls
  `simulate_segmented.block_C_bar_jax`, the same `segment_sum` over the same
  fine-grid `C` that the simulator uses, not a re-derivation. That is what makes
  the coarse-graining bias identically zero BY CONSTRUCTION rather than by a
  tuned threshold, and the structural test
  (`test_reference_calls_the_simulators_own_c_bar`) is then a statement about
  which function is called rather than about two numbers agreeing to some
  tolerance.
* **The 7 chunks of a block SHARE their `C_bar`,** so the evaluation sums their
  sample covariances first and inverts once per block. The inverse / logdet count
  is `n_block x n_cg = 810`, not `n_seg x n_cg = 5670` (at 5 blocks x 7 chunks,
  `n_cg = 162`), which is why the exact-`C_bar` choice stays cheap: only the
  elementwise model build grows (`n_fine / n_cg = 5.15x`), and that is shared
  with the simulator anyway.

`backgrounds.analysis.wishart_loglikelihood` returns only
`-sum dof (tr(C^-1 S) + ln det C)`, dropping every theta-independent term,
including the `det(S)^{N-p}` factor that would be `0^{-2}` at `N_j = 1 < p = 3`.
The production hybrid grid (`n_cg = 162`) has 56 bins at `N_j = 1` and 76 below
`N_j = 3`, so that is not a corner case here; it is the normal regime, and it is
safe only because of that dropped term. `TestG13WhittleEqualsWishart` asserts it
explicitly, because a change of likelihood backend would reintroduce it
silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..core.metadata import SimulationMetadata
from ..core.parameters import ParameterSchema
from ..simulator.channels import is_single_channel


@dataclass
class SegmentedReferenceBundle:
    """Cold-path artefacts for the segmented reference likelihood."""

    metadata: SimulationMetadata
    schema: ParameterSchema
    ctx: Any                      # SegmentedSimulatorContext (carries the models)
    n_per_bin: np.ndarray         # (n_cg,) int64: N_j, the per-CHUNK Wishart DOF
    block_of_segment: np.ndarray  # (n_seg,) int64
    seg_per_block: int

    @property
    def n_seg(self) -> int:
        return int(self.ctx.n_seg)

    @property
    def n_block(self) -> int:
        return int(self.ctx.n_block)

    @property
    def n_cg(self) -> int:
        return int(self.ctx.n_cg)


def build_segmented_wishart_loglikelihood(
    metadata: SimulationMetadata,
    orbits_root: str | Path,
    *,
    models: Any = None,
    ctx: Any = None,
) -> tuple[Callable[[Any, Any], Any], SegmentedReferenceBundle]:
    """Build the JAX-jittable closure `(theta, x_obs[, presence]) -> log L`.

    `x_obs` is `(n_seg, n_cg, 3, 3)` complex: the raw coarse sample covariances
    the segmented simulator returns, BEFORE whitening (the reference works in the
    physical basis; whitening is a network-input transform only).

    Pass `ctx` (or `models`) to share the cold-path build with the simulator.
    That is not just a saving: sharing the context is what guarantees the
    reference and the simulator evaluate the SAME `C_bar`, so prefer it.
    """
    from ..simulator.simulate_segmented import build_segmented_simulator_context

    metadata.validate_segments()
    if is_single_channel(metadata.channels):
        raise NotImplementedError(
            "The segmented Wishart reference is multi-channel (XYZ / AET) only; "
            f"got channels={metadata.channels!r}."
        )
    if ctx is None:
        if models is None:
            from ..simulator.templates import make_noise_signal_models

            models = make_noise_signal_models(metadata, orbits_root=orbits_root)
        ctx = build_segmented_simulator_context(models, metadata)

    partition = ctx.partition
    bundle = SegmentedReferenceBundle(
        metadata=metadata,
        schema=metadata.schema,
        ctx=ctx,
        n_per_bin=partition.n_per_bin,
        block_of_segment=np.asarray(ctx.block_of_segment),
        seg_per_block=int(metadata.segments.seg_per_block),
    )

    import jax
    import jax.numpy as jnp
    from backgrounds.analysis import wishart_loglikelihood

    from ..simulator.simulate_segmented import block_C_bar_jax

    n_seg, n_block, n_cg = ctx.n_seg, ctx.n_block, ctx.n_cg
    # (n_block, n_seg) one-hot membership, so the per-block reduction is a
    # single matmul rather than 5 boolean gathers.
    membership = jnp.asarray(
        (np.asarray(ctx.block_of_segment)[None, :] == np.arange(n_block)[:, None]),
        dtype=jnp.float64,
    )
    N_j = jnp.asarray(partition.n_per_bin, dtype=jnp.float64)

    def loglikelihood(theta: Any, x_obs: Any, presence: Any = None) -> Any:
        """`theta (theta_dim,)`, `x_obs (n_seg, n_cg, 3, 3)` -> scalar log L.

        `presence` is an optional `(n_seg,)` boolean: absent chunks contribute
        nothing, and the block's DOF drops accordingly. That keeps the reference
        exact for a gapped observation.
        """
        C_bar = block_C_bar_jax(theta, ctx)                # (n_block, n_cg, 3, 3)

        w = (
            jnp.ones((n_seg,), dtype=jnp.float64) if presence is None
            else jnp.asarray(presence, dtype=jnp.float64)
        )
        # sum the block's chunks BEFORE inverting: same value, 7x fewer traces
        S_sum = jnp.einsum("bs,scij->bcij", membership * w[None, :], x_obs)
        n_per_block = membership @ w                        # (n_block,)
        safe_n = jnp.maximum(n_per_block, 1.0)
        S_mean = S_sum / safe_n[:, None, None, None]

        def one_block(C_b, S_b, n_b):
            # dof = N_j * n_b reproduces `-sum_j N_j (tr(C^-1 sum_c S_c)
            #                              + n_b ln det C_j)` exactly.
            ll = wishart_loglikelihood(C_b, S_b, N_j * n_b)
            return jnp.where(n_b > 0.0, ll, 0.0)

        return jnp.sum(jax.vmap(one_block)(C_bar, S_mean, safe_n * (n_per_block > 0)))

    return loglikelihood, bundle


def build_segmented_eryn_loglikelihood(
    metadata: SimulationMetadata,
    orbits_root: str | Path,
    *,
    models: Any = None,
    ctx: Any = None,
) -> tuple[Callable[[Any, Any], Any], SegmentedReferenceBundle]:
    """A TWO-argument `(theta, x_obs) -> log L` closure, for `run_eryn_mcmc`.

    `build_segmented_wishart_loglikelihood` takes `presence` as a third
    argument, and the eryn runner's contract is two arguments, because it wraps
    the closure in `jax.jit(jax.vmap(f, in_axes=(0, None)))` and binds `x_obs`
    once for the whole chain.

    Rather than widen that contract, this wrapper **infers presence from
    `x_obs` itself**, exactly as `SegmentTokenEmbedder` infers it from the
    packed data: an absent chunk is written as exactly zero by
    `_write_segmented_test_shards_and_obs_bundle`, and a present chunk's sample
    covariance is non-zero with probability one. So

        presence[c] = (sum_j sum_ik |x_obs[c, j, i, k]|) > 0

    which keeps ONE compiled likelihood for every obs in a bundle, gapped or
    not. Binding presence per obs with a fresh lambda would instead retrigger
    the `jax.jit` trace on every obs file.

    The reduction inside is per BLOCK, not per chunk: the seven chunks of a
    block share one `C_bar`, so their `S` are summed before the inverse, which
    is 5 inversions per evaluation rather than 35 (5 blocks of 7 chunks), which
    keeps long tempered GPU chains cheap.
    """
    import jax.numpy as jnp

    loglike3, bundle = build_segmented_wishart_loglikelihood(
        metadata, orbits_root, models=models, ctx=ctx,
    )

    def loglikelihood(theta: Any, x_obs: Any) -> Any:
        x = jnp.asarray(x_obs)
        presence = jnp.sum(jnp.abs(x), axis=(1, 2, 3)) > 0.0
        return loglike3(theta, x, presence)

    return loglikelihood, bundle


def blocked_proposal_groups(
    schema: ParameterSchema, segments: Any
) -> list[tuple[int, ...]]:
    """Theta index groups for a BLOCKED / Gibbs eryn proposal.

    `[(theta_shared + global knots), (d_*_blk0), (d_*_blk1), ...]`.

    Conditional on the shared parameters the 5 blocks are independent, so
    proposing them separately is the natural move. Plain 27-dim parallel
    tempering is the wrong default: the prior ridge between the global level and
    `mean(d)` (about 15:1) is exactly where a vanilla ensemble degrades without
    announcing it.

    Each per-block group holds that block's index from EVERY component
    (`d_oms_blk1` and `d_tm_blk1` move together), because they share block 1's
    chunks as children and are therefore correlated in the posterior, the same
    coupling the derived attention mask shows (`model/dag.py`).
    """
    from ..core.parameters import BLOCK_LEVEL_GROUP

    level_groups = [g for g in schema.groups if g.startswith(f"{BLOCK_LEVEL_GROUP}_")]
    level_idx = {g: schema.indices_of_group(g) for g in level_groups}
    all_levels = {i for idx in level_idx.values() for i in idx}
    globals_ = tuple(i for i in range(schema.theta_dim) if i not in all_levels)

    groups: list[tuple[int, ...]] = [globals_]
    for b in range(int(segments.n_block)):
        grp = tuple(idx[b] for idx in level_idx.values() if b < len(idx))
        if grp:
            groups.append(grp)
    return groups


def single_chunk_loglikelihood(
    C_bar_block: Any, S_chunk: Any, n_per_bin: Any
) -> Any:
    """One chunk's contribution, exposed so a test can sum them independently.

    Deliberately NOT used by the batched closure above: the point of having it
    is that summing `n_seg` of these must reproduce the blocked evaluation, which
    is a real check on the block reduction rather than a restatement of it.
    """
    import jax.numpy as jnp
    from backgrounds.analysis import wishart_loglikelihood

    return wishart_loglikelihood(
        C_bar_block, S_chunk, jnp.asarray(n_per_bin, dtype=jnp.float64)
    )
