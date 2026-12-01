"""Exact Gaussian (Whittle) reference on the full Fourier grid.

```
-log L = sum_c sum_k [ ln det(pi C_{b(c)}(f_k))
                       + (z_ck - mu_ck)^H C_{b(c)}(f_k)^{-1} (z_ck - mu_ck) ]
```

evaluated on the **raw, unwhitened** `z` the simulator draws, which the obs
sidecar must therefore carry at complex128 alongside `x_raw`.

What this buys over the segmented Wishart, and what it costs:

* **The coarse bin's mean bias disappears.** The segmented Wishart's exact
  `C_bar` corrects the coarse bin's *mean*; the full grid removes the bin, so
  there is no mean to correct.
* **The effective-DOF residual disappears.** On the coarse grid the within-bin
  spread of the model makes the variance of the bin statistic exceed its
  nominal value (`effective_dof_ratio_jax`, largest in the top bin, driven by
  the TDI 2.0 zero just above `f_max`). `segment_checks` reports that ratio
  (`a5b_effective_dof_ratio_max`) rather than correcting it, because
  `N_j -> N_j / ratio` would make the reference a moment-matched Wishart instead
  of the simulator's exact likelihood. On the full grid there is no within-bin
  spread, the ratio is 1 identically, and the dilemma does not arise: this
  Gaussian **is** the simulator's exact likelihood.
* **The cost is real.** The expensive spline-plus-response build is SHARED:
  `block_covariances_jax` already returns `(n_block, n_fine, 3, 3)` and the
  coarse path segment-sums it afterwards. What grows is the 3x3 inversion and
  logdet count, from `n_block x n_cg = 810` to `n_block x n_fine = 4170` (5.15x),
  plus `n_seg x n_fine = 29190` quadratic forms instead of `n_seg x n_cg = 5670`
  traces (at 5 blocks x 7 chunks, `n_cg = 162`, `n_fine = 834`;
  `TestCostShape` in `tests/test_whittle_segmented.py`). The exact-`C_bar`
  Wishart stays cheap precisely because its inversion count does NOT grow, and
  this path gives that up.

**The regulariser must match what the simulator actually drew from.**
The simulator adds `trace(C)/3 * SIM_CHOLESKY_REG_EPS` (`1e-12`, floored at
`SIM_CHOLESKY_ABS_FLOOR`) to the diagonal of `C` before the Cholesky, so
`z ~ CN(mu, C + eps I)`. That regulariser is tiny against the true null
eigenvalue at the bottom of the band, so the discrepancy is negligible, but this
path inverts `C` at EVERY fine bin including the worst-conditioned ones, so it
adds the same `eps` rather than relying on the argument.
`match_simulator_regulariser=False` turns that off for a test that measures how
much it matters.

Glitches: `mu = sum_g a_g m_g(f; tau_g, beta_g)` is LINEAR in the amplitudes, so
marginalising them is a closed-form Gaussian integral at any multiplicity, which
removes the rank-2 Bessel `ive` callbacks of `noncentral_wishart` and the
unsolved rank-3 `0F1`. The qualifier is not cosmetic: the glitch amplitude prior
is uniform in `log_dv`, i.e. log-uniform on the LINEAR amplitude, for which no
closed form exists. That marginalisation is therefore NOT implemented here; this
module provides the likelihood at a GIVEN `mu`, and the amplitude-prior decision
(change the prior, or reweight a Gaussian-marginal result by a 1-D quadrature
per glitch) is left explicit and open.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..core.metadata import SimulationMetadata
from ..core.parameters import ParameterSchema
from ..simulator.channels import is_single_channel
from ..simulator.simulate_segmented import (
    SIM_CHOLESKY_ABS_FLOOR,
    SIM_CHOLESKY_REG_EPS,
)


@dataclass
class SegmentedWhittleBundle:
    metadata: SimulationMetadata
    schema: ParameterSchema
    ctx: Any
    n_fine: int
    n_seg: int
    n_block: int
    regularised: bool


def build_segmented_whittle_loglikelihood(
    metadata: SimulationMetadata,
    orbits_root: str | Path,
    *,
    models: Any = None,
    ctx: Any = None,
    match_simulator_regulariser: bool = True,
) -> tuple[Callable[..., Any], SegmentedWhittleBundle]:
    """Build `(theta, z_obs[, mu][, presence]) -> log L`.

    `z_obs` is `(n_seg, n_fine, 3)` complex: the RAW Fourier amplitudes, i.e.
    what `simulate_batch_segmented_jax(..., return_amplitudes=True)` returns,
    not the whitened or `asinh`-compressed storage form.

    `mu` is an optional `(n_seg, n_fine, 3)` complex deterministic mean (the
    injected glitch waveform). `None` means the glitch-free model.

    Drops the theta-independent `-n log pi` per bin, matching
    `backgrounds.analysis.wishart_loglikelihood`'s convention so the two
    references are directly comparable up to a constant
    (`TestG13WhittleEqualsWishart`).
    """
    from ..simulator.simulate_segmented import build_segmented_simulator_context

    metadata.validate_segments()
    if is_single_channel(metadata.channels):
        raise NotImplementedError(
            "The segmented Whittle reference is multi-channel (XYZ / AET) only; "
            f"got channels={metadata.channels!r}."
        )
    if ctx is None:
        if models is None:
            from ..simulator.templates import make_noise_signal_models

            models = make_noise_signal_models(metadata, orbits_root=orbits_root)
        ctx = build_segmented_simulator_context(models, metadata)

    import jax
    import jax.numpy as jnp

    from ..simulator.simulate_segmented import block_covariances_jax

    n_seg, n_block = ctx.n_seg, ctx.n_block
    n_fine = ctx.n_fine
    block_ids = jnp.asarray(ctx.block_of_segment)
    reg = bool(match_simulator_regulariser)

    def loglikelihood(theta: Any, z_obs: Any, mu: Any = None, presence: Any = None) -> Any:
        C = block_covariances_jax(theta, ctx)              # (n_block, n_fine, 3, 3)
        if reg:
            # EXACTLY what the simulator adds before its Cholesky, so the
            # reference is the likelihood of the process actually drawn.
            tr = jnp.real(jnp.einsum("bnii->bn", C)) / 3.0
            eps = jnp.maximum(tr * SIM_CHOLESKY_REG_EPS, SIM_CHOLESKY_ABS_FLOOR)
            C = C + eps[:, :, None, None] * jnp.eye(3, dtype=C.dtype)[None, None]

        # One inverse and logdet per (block, fine bin): 4170, against the
        # Wishart path's 810 at the production shape (the 5.15x of the module
        # docstring).
        Cinv = jnp.linalg.inv(C)                            # (n_block, n_fine, 3, 3)
        sign, logabsdet = jnp.linalg.slogdet(C)
        del sign                                            # C is HPD

        r = z_obs if mu is None else (z_obs - mu)           # (n_seg, n_fine, 3)

        def one_chunk(r_c, b_c):
            q = jnp.real(
                jnp.einsum("ni,nij,nj->n", jnp.conjugate(r_c), Cinv[b_c], r_c)
            )
            return -jnp.sum(q + logabsdet[b_c])

        per_chunk = jax.vmap(one_chunk)(r, block_ids)       # (n_seg,)
        if presence is not None:
            per_chunk = per_chunk * jnp.asarray(presence, dtype=per_chunk.dtype)
        return jnp.sum(per_chunk)

    bundle = SegmentedWhittleBundle(
        metadata=metadata, schema=metadata.schema, ctx=ctx,
        n_fine=n_fine, n_seg=n_seg, n_block=n_block, regularised=reg,
    )
    return loglikelihood, bundle


def degenerate_partition_metadata(metadata: SimulationMetadata) -> SimulationMetadata:
    """A copy whose coarse grid is the FINE grid, i.e. every `N_j = 1`.

    The cross-check construction (`TestG13WhittleEqualsWishart`): at
    `n_cg = n_fine` the Wishart log-likelihood
    `sum[-ln det C - tr(C^-1 S)]` with `S = z z^H` equals the Whittle
    `sum[-ln det C - z^H C^-1 z]` **exactly**, because `tr(C^-1 z z^H) = z^H C^-1 z`.
    A cheap exact cross-check of the two reference implementations against each
    other; any disagreement in the THETA dependence is a bug in one of them.

    Safe against the obvious objection: at `N_j = 1 < p = 3` the complex Wishart
    density is degenerate and its normalisation carries `det(S)^{N-p} = 0^{-2}`.
    `backgrounds.analysis.wishart_loglikelihood` drops every theta-independent
    term and returns only `-sum dof (tr(C^-1 S) + ln det C)`, so the degeneracy
    never appears.
    """
    from dataclasses import replace

    part = metadata.freq.hybrid_partition()
    return replace(metadata, freq=replace(metadata.freq, n_cg=part.n_fine))
