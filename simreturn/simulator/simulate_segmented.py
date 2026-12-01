"""Segmented hot path: `n_seg` chunks in `n_block` noise blocks, one covariance build per block.

Selected by `simulator.draw_method = "segmented_fine_cholesky"`. The two other
paths (`simulate.py`'s fine-Cholesky and `simulate_direct_wishart.py`'s
per-coarse-bin Bartlett draw) do not depend on it.

The hot path, per sample (e.g. 35 chunks in 5 blocks):

```
for b in 0..n_block-1:                            # noise blocks
    theta_b   = theta with (c_oms += d_oms[b], c_tm += d_tm[b])
    C_b(f_k)  = C_oms + C_tm + R(f_k)(S_gal + S_cosmo)   # on the CHUNK's own
                                                         # Fourier bins
    L_b       = cholesky(C_b + eps_b)             # reused by the block's chunks
for c in 0..n_seg-1:                              # chunks
    z_c = L_{b(c)} eps_c,  eps_c ~ CN(0, I) on the chunk Fourier grid
    z_c += sum_g delta_z(f; tau_g, beta_g, dv_g, mosa_g)
    S_c = coarse_grain(z_c z_c^H)                 # exact partition, (n_cg, 3, 3)
```

Three things about this that are load-bearing rather than incidental:

* **The covariance is built on the FINE grid, not the coarse grid.** Building
  it on the coarse bins and drawing on the Fourier bins is not a well-defined
  operation; making it one turns the simulated spectrum into a staircase,
  makes the reference likelihood exact by tautology, and turns the
  coarse-graining question into an unobservable modelling error against nature.
* **`C_bar` comes from the same `segment_sum` the simulator uses.** The
  reference evaluates `C_bar_j = (1/N_j) sum_{k in j} C(f_k)`, so the
  coarse-graining bias is identically zero BY CONSTRUCTION rather than by a
  tuned threshold. `block_C_bar_jax` is the single implementation both sides
  call, and the agreement rests on that being literally the same function
  (see `segment_checks.check_cbar_shared`).
* **Only ONE Cholesky per block, shared by its chunks**, so a sample costs
  `n_block` covariance builds on the chunk grid, not `n_seg`.
  `tests/test_simulate_segmented.py::TestThreeTimescales` asserts the sharing
  by identity, not by equality, so an accidental per-chunk rebuild is caught.

The per-block LEVEL is applied by adding `d_b` to *every* spline coefficient of
that component. backgrounds' spline is affine-equivariant in its coefficients
(the Akima slopes depend on differences, the value term shifts), so
`spline(f; c + d) == spline(f; c) + d` exactly, which is precisely the
`log S = log S_ref + spline(f; c) + d_b` model. Under the per-link analytic noise
model the level scales the linear amplitudes instead (`block_thetas_jax`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.metadata import ChannelSet, SegmentConfig, SimulationMetadata
from ..core.parameters import ParameterSchema, block_level_indices
from ..core.segment_grid import SegmentedFreqPartition
from .channels import is_single_channel
from .glitch import GlitchInjector, GlitchInputs


# Per-bin RELATIVE Cholesky regularisation, identical to `simulate.py`. An
# ABSOLUTE floor is unsafe for LISA TDI XYZ: C is rank-2 in the long-wavelength
# limit and the null eigenvalue at the bottom of the band is ~1e-51, below any
# plausible absolute floor on a float64 covariance. This is the simulator's
# numerical floor only, and is deliberately decoupled from `MatrixWhitening`'s
# own (much larger) regulariser, which acts on a different matrix at a
# different time.
SIM_CHOLESKY_REG_EPS: float = 1e-12
SIM_CHOLESKY_ABS_FLOOR: float = 1e-100


@dataclass
class SegmentedSimulatorContext:
    """Cold-path artefacts for the segmented draw. All arrays JAX-ready.

    `models` MUST have been built on the chunk's own Fourier grid, the same
    grid `partition.fine_freqs` describes. `build_segmented_simulator_context`
    checks that, because backgrounds' `SplineNoiseModel` pins its two edge
    knots to `log(freq[0])` / `log(freq[-1])` of whatever grid it was
    constructed on: a model built on the COARSE grid would silently place its
    top edge knot at `f_rep[-1]` instead of `fine[-1]`, a PSD mismatch at the
    top of the band between the simulator and anything else built that way.
    """

    models: Any                      # SimulatorModels on the chunk Fourier grid
    schema: ParameterSchema
    segments: SegmentConfig
    partition: SegmentedFreqPartition
    signal_response_ref: Any         # jax (n_fine, 3, 3) complex
    fine_freqs: Any                  # jax (n_fine,) float64
    cg_assignment_jax: Any           # jax (n_fine,) int32: segment_sum ids
    cg_counts_jax: Any               # jax (n_cg,) float64: the exact N_j
    block_of_segment: np.ndarray     # (n_seg,) int64
    oms_theta_idx: np.ndarray        # (n_oms,) int64: inst_oms_spline slots,
                                     #   or Model A's per-link OMS amplitudes
    tm_theta_idx: np.ndarray         # (n_tm,)  int64: inst_tm_spline slots,
                                     #   or Model A's per-link TM amplitudes
    d_oms_theta_idx: np.ndarray      # (n_block,) int64: d_oms_blk* slots
    d_tm_theta_idx: np.ndarray       # (n_block,) int64: d_tm_blk* slots
    t_chunk_seconds: float
    galaxy_alpha: float
    galaxy_fr2: float
    cosmo_f_ref: float
    channels: ChannelSet
    glitch_injector: GlitchInjector
    glitch_n_max: int

    ####################################################################
    ###  PER-LINK NOISE: how a block level acts on the noise params. ###
    ###    "spline_add" -> additive on the log-PSD spline knots      ###
    ###                    (the default)                             ###
    ###    "amp_scale"  -> multiplicative on Model A's LINEAR        ###
    ###                    amplitudes: a -> a * exp(d / 2), since    ###
    ###                    S ~ a^2 and d is a natural-log PSD shift  ###
    ###    "none"       -> no block levels (sigma_block_level = 0)   ###
    ####################################################################
    block_level_mode: str = "spline_add"

    # Fraction of RECORDS with no glitch in any chunk (`glitch.clean_fraction`).
    # 0.0 draws nothing extra, so the RNG stream is the same as without the
    # option. See `sample_segmented_glitch_inputs`.
    glitch_clean_fraction: float = 0.0

    # --- convenience views -----------------------------------------------

    @property
    def n_seg(self) -> int:
        return int(self.segments.n_seg)

    @property
    def n_block(self) -> int:
        return int(self.segments.n_block)

    @property
    def n_cg(self) -> int:
        return self.partition.n_cg

    @property
    def n_fine(self) -> int:
        return self.partition.n_fine

    @property
    def cg_freqs(self) -> np.ndarray:
        """Bin representative frequencies (arithmetic means). Diagnostics only."""
        return self.partition.f_rep

    @property
    def n_fine_per_cg(self) -> np.ndarray:
        """`N_j`, the complex-Wishart DOF per coarse bin PER CHUNK.

        Named to match `SimulatorContext.n_fine_per_cg` so the shared check /
        SNR wrappers see the same attribute regardless of context type. On this
        grid it is also the physical Welch DOF (the fine grid IS the chunk's
        Fourier grid), so the two conventions coincide, unlike on the flat
        path's geomspace grids, where they differ.
        """
        return self.partition.n_per_bin


# ---------------------------------------------------------------------------
# Cold path
# ---------------------------------------------------------------------------

def build_segmented_simulator_context(
    models: Any,
    metadata: SimulationMetadata,
) -> SegmentedSimulatorContext:
    """Cold-path context construction for the segmented draw. Call once per run."""
    import jax.numpy as jnp

    from .glitch import channel_basis_mat_for, make_injector, resolve_injector_cls
    from .noise import precompute_signal_response
    from .templates import resolve_t_arm_seconds

    metadata.validate_segments()
    if is_single_channel(metadata.channels):
        raise NotImplementedError(
            "The segmented draw is multi-channel (XYZ / AET) only; got "
            f"channels={metadata.channels!r}. The 22 scale-free channels of "
            "plan §6.1 are all 3x3 functionals."
        )
    ####################################################################
    ###  PER-LINK NOISE                                              ###
    ###  Spline noise is required, with one exception: Model A's     ###
    ###  per-link LINEAR amplitudes carry the per-block level        ###
    ###  multiplicatively (a -> a exp(d/2), S ~ a^2). The            ###
    ###  single-amplitude analytic schema is refused: there a        ###
    ###  per-block level would be indistinguishable from the         ###
    ###  amplitude itself.                                           ###
    ####################################################################
    from ..core.parameters import perlink_indices, perlink_kind

    _perlink_kind = perlink_kind(metadata.schema)
    if metadata.noise.kind != "spline" and _perlink_kind != "analytic":
        raise NotImplementedError(
            "The segmented draw needs spline noise: the per-block level is "
            "applied by shifting every spline coefficient of a component, which "
            f"has no analogue in noise.kind={metadata.noise.kind!r}. The one "
            "exception is the per-link analytic model (schema.per_link: "
            "analytic), whose 12 linear amplitudes carry the level instead."
        )

    partition = metadata.freq.hybrid_partition()
    model_freqs = np.asarray(models.freqs, dtype=np.float64)
    if model_freqs.shape != partition.fine_freqs.shape or not np.allclose(
        model_freqs, partition.fine_freqs, rtol=0.0, atol=1e-18
    ):
        raise ValueError(
            "Segmented simulator: `models` were built on a grid of "
            f"{model_freqs.shape[0]} bins spanning "
            f"[{model_freqs[0]:.6g}, {model_freqs[-1]:.6g}] Hz, but the chunk's "
            f"Fourier grid has {partition.n_fine} bins spanning "
            f"[{partition.fine_freqs[0]:.6g}, {partition.fine_freqs[-1]:.6g}] Hz. "
            "The spline's edge knots are pinned to the MODEL grid's band edges, "
            "so a mismatch silently changes the noise model. Build the models "
            "with `make_noise_signal_models(metadata, ...)`."
        )

    schema = metadata.schema
    seg = metadata.segments

    ####################################################################
    ###  PER-LINK NOISE                                              ###
    ###  The slots a block level is applied to depend on the noise    ###
    ###  schema: the shared spline knots (default), or Model A's 12   ###
    ###  per-link linear amplitudes. Resolved once, in the cold path. ###
    ####################################################################
    if _perlink_kind == "analytic":
        block_level_mode = "amp_scale"
        oms_idx = np.asarray(perlink_indices(schema, "oms"), dtype=np.int64)
        tm_idx = np.asarray(perlink_indices(schema, "tm"), dtype=np.int64)
    else:
        block_level_mode = "spline_add"
        oms_idx = np.asarray(schema.indices_of_group("inst_oms_spline"), dtype=np.int64)
        tm_idx = np.asarray(schema.indices_of_group("inst_tm_spline"), dtype=np.int64)

    d_oms_idx = np.asarray(block_level_indices(schema, "oms"), dtype=np.int64)
    d_tm_idx = np.asarray(block_level_indices(schema, "tm"), dtype=np.int64)
    if d_oms_idx.size == 0 and d_tm_idx.size == 0:
        # `segments.sigma_block_level: 0.0` -> every block shares one noise
        # level. `with_block_level_group` drops the group in that case, so an
        # absent group is the supported way to pin the levels, not an error.
        block_level_mode = "none"
    else:
        for name, idx in (("oms", d_oms_idx), ("tm", d_tm_idx)):
            if idx.shape[0] != seg.n_block:
                raise ValueError(
                    f"schema has {idx.shape[0]} per-block {name.upper()} level "
                    f"parameters but segments.n_block={seg.n_block}. Build the "
                    "schema with `with_block_level_group(..., n_block=n_block)`, "
                    "or set segments.sigma_block_level: 0.0 to drop them."
                )
    ####################################################################

    signal_response_ref, _ = precompute_signal_response(models)

    # Glitch injector: identical resolution to `simulate.build_simulator_context`,
    # but `t_obs` for the rate and the 1/sqrt(T) normalisation is T_CHUNK, so a
    # `rate_hz` of lambda/T_chunk gives lambda glitches PER CHUNK.
    rate_hz = metadata.glitch.resolved_rate_hz(metadata.freq.t_obs_seconds)
    family = metadata.glitch.family if rate_hz > 0.0 else None
    injector_cls = resolve_injector_cls(family)
    if (
        injector_cls is not None
        and injector_cls.requires_equal_arm_orbits
        and metadata.orbits.kind != "equal_arm"
    ):
        raise ValueError(
            f"Glitch family {family!r} requires orbits.kind='equal_arm'; got "
            f"{metadata.orbits.kind!r}. Use 'muratore_shapelet_general' for "
            "unequal arms and/or MOSAs other than 12."
        )
    tm_link_transfer_xyz = None
    if injector_cls is not None and injector_cls.needs_link_transfer:
        from .templates import compute_tm_link_transfer_xyz

        tm_link_transfer_xyz = compute_tm_link_transfer_xyz(models, metadata.tdi_gen)
    glitch_injector = make_injector(
        family=family,
        rate_hz=rate_hz,
        n_max=int(metadata.glitch.n_max),
        T_arm=resolve_t_arm_seconds(metadata.orbits),
        channel_basis_mat=channel_basis_mat_for(metadata.channels),
        params=dict(metadata.glitch.params),
        tm_link_transfer_xyz=tm_link_transfer_xyz,
    )

    return SegmentedSimulatorContext(
        models=models,
        schema=schema,
        segments=seg,
        partition=partition,
        signal_response_ref=jnp.asarray(signal_response_ref),
        fine_freqs=jnp.asarray(partition.fine_freqs),
        cg_assignment_jax=jnp.asarray(partition.assignment, dtype=jnp.int32),
        cg_counts_jax=jnp.asarray(partition.n_per_bin, dtype=jnp.float64),
        block_of_segment=seg.block_of_segment(),
        oms_theta_idx=oms_idx,
        tm_theta_idx=tm_idx,
        d_oms_theta_idx=d_oms_idx,
        d_tm_theta_idx=d_tm_idx,
        t_chunk_seconds=float(metadata.freq.t_obs_seconds),
        galaxy_alpha=float(metadata.galaxy.alpha),
        galaxy_fr2=float(metadata.galaxy.fr2),
        cosmo_f_ref=float(metadata.cosmo.f_ref),
        channels=metadata.channels,
        glitch_injector=glitch_injector,
        glitch_n_max=int(getattr(glitch_injector, "n_max", 0)),
        #### PER-LINK NOISE ####
        block_level_mode=block_level_mode,
        glitch_clean_fraction=float(getattr(metadata.glitch, "clean_fraction", 0.0) or 0.0),
    )


# ---------------------------------------------------------------------------
# theta -> per-block theta
# ---------------------------------------------------------------------------

def block_thetas_jax(theta: Any, ctx: SegmentedSimulatorContext) -> Any:
    """`(n_block, theta_dim)`: theta with each block's level added to its knots.

    `log S_comp(f, b) = log S_ref + spline(f; c_comp) + d_{b,comp}` is realised
    by adding `d_{b,comp}` to EVERY coefficient of component `comp`: exact,
    because the spline is affine-equivariant in its coefficients.

    The block-deviation slots themselves are left in place (they are inert for
    `compute_total_covariance`, which only reads the groups it knows), so the
    returned rows stay full theta vectors and no re-indexing is needed
    downstream.

    ####################################################################
    ###  PER-LINK NOISE                                              ###
    ###  Two additions, both driven by `ctx.block_level_mode`:       ###
    ###                                                              ###
    ###  "none":      `segments.sigma_block_level: 0.0` dropped the  ###
    ###               block-level group, so every block shares one   ###
    ###               level and theta is simply broadcast.           ###
    ###                                                              ###
    ###  "amp_scale": Model A carries the level on its 12 per-link   ###
    ###               LINEAR amplitudes instead of on spline knots.  ###
    ###               `d_b` is a natural-log PSD shift and S ~ a^2,  ###
    ###               so the equivalent operation is                 ###
    ###                   a -> a * exp(d_b / 2),                     ###
    ###               applied to all six links of that component.    ###
    ###                                                              ###
    ###  Per-link deviations do NOT appear here in either model. In  ###
    ###  Model B they are a separate schema group applied downstream ###
    ###  by `schema_to_bg_noise_thetas`; in Model A they ARE the     ###
    ###  amplitudes being scaled. Either way the two effects compose ###
    ###  additively in the log-PSD,                                  ###
    ###      log S_k(f, b) = log S_ref + spline(c) + d_b + e_k,      ###
    ###  without either mechanism knowing about the other.           ###
    ####################################################################
    """
    import jax.numpy as jnp

    theta = jnp.asarray(theta)

    #### PER-LINK NOISE: no block-level group -> every block identical ####
    if ctx.block_level_mode == "none":
        return jnp.broadcast_to(theta, (int(ctx.segments.n_block), theta.shape[-1]))

    d_oms = theta[jnp.asarray(ctx.d_oms_theta_idx)]        # (n_block,)
    d_tm = theta[jnp.asarray(ctx.d_tm_theta_idx)]          # (n_block,)
    oms_i = jnp.asarray(ctx.oms_theta_idx)
    tm_i = jnp.asarray(ctx.tm_theta_idx)

    #### PER-LINK NOISE: Model A carries the level multiplicatively ####
    if ctx.block_level_mode == "amp_scale":
        def one_block(d_o, d_t):
            th = theta.at[oms_i].multiply(jnp.exp(0.5 * d_o))
            return th.at[tm_i].multiply(jnp.exp(0.5 * d_t))
    else:
        def one_block(d_o, d_t):
            th = theta.at[oms_i].add(d_o)
            return th.at[tm_i].add(d_t)

    import jax

    return jax.vmap(one_block)(d_oms, d_tm)                # (n_block, theta_dim)


def block_covariances_jax(theta: Any, ctx: SegmentedSimulatorContext) -> Any:
    """`(n_block, n_fine, 3, 3)` complex: C_b on the chunk's own Fourier grid."""
    import jax

    from .noise import compute_total_covariance

    thetas_b = block_thetas_jax(theta, ctx)

    def one(th_b):
        return compute_total_covariance(
            ctx.models, th_b,
            ctx.signal_response_ref, None, ctx.schema,
            alpha=ctx.galaxy_alpha, fr2=ctx.galaxy_fr2, cosmo_f_ref=ctx.cosmo_f_ref,
            jax_mode=True,
        )

    return jax.vmap(one)(thetas_b)


def coarse_grain_C_jax(C_fine: Any, ctx: SegmentedSimulatorContext) -> Any:
    """Exact bin mean `(1/N_j) sum_{k in j} C(f_k)`; `(..., n_fine, ...) -> (n_cg, ...)`.

    One `segment_sum` over the exact partition, divided by the TRUE per-bin
    count. No `maximum(count, 1)` rescue: an empty bin is impossible on a
    validated partition, and the guard would hide a broken grid.
    """
    import jax
    import jax.numpy as jnp

    S_sum = jax.ops.segment_sum(
        C_fine, ctx.cg_assignment_jax, num_segments=ctx.n_cg,
    )
    counts = jnp.asarray(ctx.cg_counts_jax, dtype=S_sum.real.dtype)
    return S_sum / counts[:, None, None]


def block_C_bar_jax(theta: Any, ctx: SegmentedSimulatorContext) -> Any:
    """`(n_block, n_cg, 3, 3)`: the EXACT bin-mean covariance per noise block.

    This is the single implementation the simulator and the reference
    likelihood both call. Anything that recomputes it a different way
    reintroduces the coarse-graining bias that this design closes by
    construction. The agreement is STRUCTURAL (one implementation, one context
    object; `tests/test_wishart_segmented.py` checks the reference imports it),
    not bit-equality: on GPU the `segment_sum` inside is an atomic scatter-add,
    so even this function called twice on the same inputs differs at the ULP
    level (`segment_checks.check_cbar_shared`).
    """
    import jax

    C_b = block_covariances_jax(theta, ctx)                # (n_block, n_fine, 3, 3)
    return jax.vmap(lambda C: coarse_grain_C_jax(C, ctx))(C_b)


def effective_dof_ratio_jax(theta: Any, ctx: SegmentedSimulatorContext) -> Any:
    """`(n_block, n_cg)`: `Var[N_j tr(C_bar^-1 S_bar_j)] / (3 N_j)`, analytically.

    Exact `C_bar` makes the coarse bin's MEAN exact
    (`E[N_j tr(C_bar^-1 S_bar_j)] = 3 N_j` identically), but not its VARIANCE.
    Writing `z_k = L_k eps` with `eps ~ CN(0, I)`,

        Var = sum_{k in j} tr( (C_bar_j^-1 C(f_k))^2 )  >=  3 N_j

    with equality iff `C` is constant across the bin (Jensen). The excess is
    `<tr delta_k^2>` with `delta_k = C_bar^-1 C_k - I`, i.e. the within-bin
    SPREAD of the model, approximately `(dlnC/dlnf · w_j)^2 / 12` for a bin of
    fractional width `w_j`.

    This is NOT the mean-vs-representative difference between `C_bar` and
    `C(f_rep)`, which exact `C_bar` removes: the spread survives it. The ratio
    is largest in the top bins, driven by the TDI 2.0 zero at `1/(4 T_arm)`
    just above `f_max`, where `dlnC/dlnf` is steep.

    Consequences, and what is NOT affected:

    * the SIMULATOR stays exact: this is a statement about a bin's information
      content, not a bug in the draw;
    * SBC / TARP / L-C2ST compare the network against the SIMULATOR, so they are
      unaffected;
    * the REFERENCE Wishart likelihood assumes exactly `Wishart_{N_j}(C_bar_j)`,
      so it treats bin `j` as `ratio_j` times more informative than it is. The
      resulting mild overconfidence is localised on the top OMS knot: an SBC
      failure on a nuisance knot that looks like a network pathology, reached
      through the variance channel rather than the (closed) bias channel.

    Reported as a warn-level cold-path number against a declared budget rather
    than corrected, because correcting it (`N_j -> N_j / ratio_j`) would make
    the reference a moment-matched Wishart instead of the simulator's exact
    likelihood, giving up the property exact `C_bar` exists for.
    """
    import jax
    import jax.numpy as jnp

    C_b = block_covariances_jax(theta, ctx)                # (n_block, n_fine, 3, 3)
    C_bar = jax.vmap(lambda C: coarse_grain_C_jax(C, ctx))(C_b)

    def per_block(C_fine, Cbar):
        Cinv = jnp.linalg.inv(Cbar)                        # (n_cg, 3, 3)
        # Gather each fine bin's Cbar^-1 by its coarse-bin id, form A_k, and
        # sum tr(A_k^2) back into the bin.
        A = jnp.einsum(
            "fij,fjk->fik", Cinv[ctx.cg_assignment_jax], C_fine
        )                                                  # (n_fine, 3, 3)
        tr_a2 = jnp.real(jnp.einsum("fij,fji->f", A, A))    # (n_fine,)
        num = jax.ops.segment_sum(
            tr_a2, ctx.cg_assignment_jax, num_segments=ctx.n_cg,
        )
        return num / (3.0 * ctx.cg_counts_jax)

    return jax.vmap(per_block)(C_b, C_bar)


def _cholesky_regularised(C: Any) -> Any:
    """`cholesky(C + eps*I)` with the per-bin relative floor of `simulate.py`."""
    import jax.numpy as jnp

    trace = jnp.real(jnp.einsum("nii->n", C)) / 3.0
    eps = jnp.maximum(trace * SIM_CHOLESKY_REG_EPS, SIM_CHOLESKY_ABS_FLOOR)
    eye = jnp.eye(3, dtype=jnp.complex128)[None, :, :]
    return jnp.linalg.cholesky(C + eps[:, None, None] * eye)


# ---------------------------------------------------------------------------
# Hot path
# ---------------------------------------------------------------------------

def _single_sample_segmented_jax(
    key: Any,
    theta: Any,
    glitch_mask_i: Any,
    glitch_params_i: Any,
    ctx: SegmentedSimulatorContext,
    return_amplitudes: bool = False,
) -> Any:
    """One sample: `(n_seg, n_cg, 3, 3)` complex coarse sample covariances.

    `glitch_mask_i` is `(n_seg, n_max)` and `glitch_params_i` is
    `(n_seg, n_max, 4)`: the glitch population is drawn PER CHUNK, and each
    chunk's `tau` is measured from that chunk's own origin.

    With `return_amplitudes=True` returns `(S_bar, z)` with
    `z (n_seg, n_fine, 3)` the RAW (unwhitened) complex Fourier amplitudes, the
    input of the amplitude layout. `z` is what the coarse path forms `S_fine`
    from and then discards on the next line, so keeping it is free.

    **The order of operations is forced.** The pooled block must be
    BIT-IDENTICAL between the two layouts or the representation comparison is not
    a controlled experiment, and `whiten-then-pool != pool-then-whiten` when
    `L_ref` varies inside a coarse bin. Both are valid fixed maps; only one
    matches what the coarse path already does. So this function returns RAW `z`
    and RAW `S_bar`, and the packer whitens each with the whitener for ITS grid:
    the coarse whitener on `S_bar`, the fine whitener on `z`. Whitening here
    would silently break that identity (`tests/test_amplitude_layout_build.py`).
    """
    import jax
    import jax.numpy as jnp

    C_b = block_covariances_jax(theta, ctx)                 # (n_block, n_fine, 3, 3)
    L_b = jax.vmap(_cholesky_regularised)(C_b)              # (n_block, n_fine, 3, 3)

    # One key per chunk, derived by a single split so the map
    # (sample, chunk) -> key is injective.
    keys = jax.random.split(key, ctx.n_seg)                 # (n_seg, 2)
    block_ids = jnp.asarray(ctx.block_of_segment)           # (n_seg,)

    def one_chunk(k_c, b_c, mask_c, params_c):
        L = L_b[b_c]                                        # (n_fine, 3, 3): gathered,
                                                            # NOT rebuilt
        k_r, k_i = jax.random.split(k_c, 2)
        n_fine = L.shape[0]
        eps_r = jax.random.normal(k_r, shape=(3, n_fine)) * jnp.sqrt(0.5)
        eps_i = jax.random.normal(k_i, shape=(3, n_fine)) * jnp.sqrt(0.5)
        z = jnp.einsum("fij,jf->if", L, eps_r + 1j * eps_i)  # (3, n_fine)
        z = z + ctx.glitch_injector.delta_z_jax(
            ctx.fine_freqs, mask_c, params_c, ctx.t_chunk_seconds,
        )
        S_fine = jnp.einsum("if,jf->fij", z, jnp.conj(z))    # (n_fine, 3, 3)
        S_bar = coarse_grain_C_jax(S_fine, ctx)              # (n_cg, 3, 3)
        if return_amplitudes:
            return S_bar, jnp.swapaxes(z, 0, 1)              # (n_fine, 3)
        return S_bar

    return jax.vmap(one_chunk)(keys, block_ids, glitch_mask_i, glitch_params_i)


def default_segmented_glitch_inputs(
    n_samples: int, n_seg: int, n_max: int
) -> tuple[Any, Any]:
    """All-False glitch inputs of the segmented shape `(N, n_seg, n_max[, 4])`."""
    import jax.numpy as jnp

    n_max = max(int(n_max), 0)
    mask = jnp.zeros((int(n_samples), int(n_seg), n_max), dtype=jnp.bool_)
    params = jnp.zeros((int(n_samples), int(n_seg), n_max, 4), dtype=jnp.float64)
    return mask, params


def simulate_batch_segmented_jax(
    key: Any,
    thetas: np.ndarray | Any,
    ctx: SegmentedSimulatorContext,
    glitch_inputs: GlitchInputs | tuple[Any, Any] | None = None,
    return_amplitudes: bool = False,
) -> Any:
    """Batch segmented simulation -> `(N, n_seg, n_cg, 3, 3)` complex.

    `glitch_inputs` carries the SEGMENT axis: mask `(N, n_seg, n_max)`, params
    `(N, n_seg, n_max, 4)`. `None` means no glitches.

    With `return_amplitudes=True` returns `(S_bar, z)` where `z` is
    `(N, n_seg, n_fine, 3)` complex: the raw amplitudes. Note the size: at
    `N = 512` and 35 chunks of 834 bins that is 512 x 35 x 834 x 3 x 16 B =
    **717 MB** in complex128. It is cast to float16 (6 channels) by the packer,
    so the transfer is what costs, not the storage. The device-side packer
    (`pack_device.simulate_and_pack_segmented_jax`) removes that transfer
    entirely; this signature keeps the seam testable.
    """
    import jax
    import jax.numpy as jnp

    thetas = jnp.asarray(thetas, dtype=jnp.float64)
    N = thetas.shape[0]
    keys = jax.random.split(key, N)

    if glitch_inputs is None:
        mask_b, params_b = default_segmented_glitch_inputs(N, ctx.n_seg, ctx.glitch_n_max)
    else:
        if isinstance(glitch_inputs, GlitchInputs):
            m, p = glitch_inputs.mask, glitch_inputs.params
        else:
            m, p = glitch_inputs
        mask_b = jnp.asarray(m, dtype=jnp.bool_)
        params_b = jnp.asarray(p, dtype=jnp.float64)
        want = (N, ctx.n_seg, ctx.glitch_n_max)
        if tuple(mask_b.shape) != want:
            raise ValueError(
                f"segmented glitch mask has shape {tuple(mask_b.shape)}, expected "
                f"{want} (batch, n_seg, n_max). The segment axis is mandatory: "
                "glitches are drawn per CHUNK."
            )
        if tuple(params_b.shape) != want + (4,):
            raise ValueError(
                f"segmented glitch params have shape {tuple(params_b.shape)}, "
                f"expected {want + (4,)}."
            )

    return jax.vmap(
        lambda k, th, mi, pi: _single_sample_segmented_jax(
            k, th, mi, pi, ctx, return_amplitudes,
        )
    )(keys, thetas, mask_b, params_b)


def sample_segmented_glitch_inputs(
    ctx: SegmentedSimulatorContext,
    rng: np.random.Generator,
    n_samples: int,
    *,
    apply_clean_fraction: bool = True,
) -> GlitchInputs:
    """Host-side per-CHUNK glitch draw -> mask `(N, n_seg, n_max)`, params `(..., 4)`.

    Delegates to the injector's own `sample_params` over a flattened
    `(N * n_seg)` axis with `t_obs = T_chunk`, so the per-chunk count is
    `Poisson(rate_hz · T_chunk)` clipped at `n_max` and every per-glitch prior
    is exactly the one the unsegmented runs use. Reshaped to put the chunk axis
    back.

    The chunks of a sample are drawn INDEPENDENTLY: a glitch whose `tau` is
    negative began before its own chunk started and contributes only its tail
    there; it is NOT also injected into chunk `c-1`. The residual error from
    that idealisation is left to the independent time-domain model
    (`route_alpha`).

    `ctx.glitch_clean_fraction > 0` then makes a Bernoulli fraction
    of RECORDS glitch-free in every chunk, so a clean observation lies inside
    the training support (at 0.8 glitches per chunk, P(clean record) ~ 1e-12
    from the Poisson process alone). The Bernoulli is drawn AFTER the glitch
    parameters, from the same generator, and only when the fraction is
    positive: at 0.0 the stream is the same as without the option, and at a
    positive fraction the first call's per-glitch parameters still are. A
    clean record keeps its drawn parameters, masked out, so nothing downstream
    changes shape. `apply_clean_fraction=False` is for callers that condition
    the glitch count themselves (`designed_obs.draw_glitch_inputs_with_target_
    count`), where a forced count must not be overridden.
    """
    n_samples = int(n_samples)
    gi = ctx.glitch_injector.sample_params(
        rng, n_samples * ctx.n_seg, ctx.t_chunk_seconds,
    )
    n_max = int(gi.mask.shape[-1])
    mask = np.asarray(gi.mask).reshape(n_samples, ctx.n_seg, n_max)
    params = np.asarray(gi.params).reshape(n_samples, ctx.n_seg, n_max, 4)
    p_clean = float(getattr(ctx, "glitch_clean_fraction", 0.0) or 0.0)
    if apply_clean_fraction and p_clean > 0.0 and n_samples > 0:
        clean = rng.random(n_samples) < p_clean
        if clean.any():
            mask = mask.copy()
            mask[clean] = False
    return GlitchInputs(mask=mask, params=params)
