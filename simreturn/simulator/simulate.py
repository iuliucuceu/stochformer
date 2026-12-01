"""Hot-path batch simulator: complex-normal draw from C_total(f), then coarse-grain.

For each sample in a batch:

  1. Build C_total(nf_fine, 3, 3) from theta via `compute_total_covariance`.
  2. Cholesky L(nf_fine, 3, 3) such that L L† = C_total (plus a per-bin
     relative regulariser, see `_single_sample_periodogram_jax`).
  3. Draw standard complex-normal ε(3, nf_fine).
  4. Frequency-domain sample: z(3, nf_fine) = einsum('fij,jf->if', L, ε),
     plus the glitch and MBHB increments δz when present.
  5. Sample covariance per fine bin: S_sample(nf_fine, 3, 3) =
       outer(z[:, f], z[:, f].conj()).
  6. Coarse-grain: average S_sample over the fine bins assigned to each
     coarse bin (`ctx.cg_assignment`, see `fine_to_coarse_assignment`) to
     produce S_cg(n_cg, 3, 3).
  7. For single-channel modes ("X" / "A") return
     log10(max(Re S_cg[:, 0, 0], 1e-100)) as float32.
     For multi-channel modes ("XYZ" / "AET") return the full complex
     (n_cg, 3, 3).

Design notes
------------
- JAX-native hot path. `simulate_batch_jax(key, thetas, ctx)` vmaps the
  per-sample draw (callers may jit it). The backgrounds noise models are
  reached through `compute_total_covariance(ctx.models, ...)` inside the
  vmapped function; because their `compute_covariances` is interpax-backed
  JAX code, this traces cleanly.
- DC / Nyquist boundary corrections are skipped: the fine grid starts well
  above DC and ends well below Nyquist, so the effect is negligible.
- Output shape is (N, n_cg) float32 for single-channel modes and
  (N, n_cg, 3, 3) complex for multi-channel ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.metadata import ChannelSet, SimulationMetadata
from ..core.parameters import ParameterSchema
from .channels import channel_index, is_single_channel
from .coarse_grain import _cg_edges
from .glitch import GlitchInjector, GlitchInputs, NullInjector
from .noise import compute_total_covariance


@dataclass
class SimulatorContext:
    """Everything the hot path needs (all JAX-ready).

    Built once (cold path) by `build_simulator_context(...)` and captured by
    closure in the vmapped per-sample functions.

    `n_fine_per_cg` is the COUNT of our simulator's internal fine bins per
    coarse bin (implementation detail: it sets the variance of the
    Gaussian-draw averaging), and it is the DOF the downstream statistics
    (reference posterior, SNR, gaussianity check) consume as `k_seg`.
    `n_fine_per_cg_physical` is the **physical** Gamma / Wishart DOF,
    `round(Δf_cg,j / Δf_obs)` with T_obs from the metadata, used by
    diagnostics; the two coincide on `hybrid_fourier` grids.
    """

    models: Any                     # SimulatorModels (kept for compute_covariances)
    schema: ParameterSchema
    signal_response_ref: Any        # jax array (nf_fine, 3, 3) complex
    galaxy_psd_ref: Any             # jax array (nf_fine,)
    fine_freqs: Any                 # jax array (nf_fine,)
    cg_freqs: np.ndarray            # numpy array (n_cg,), fixed during a run
    cg_assignment: np.ndarray       # (nf_fine,) int64: which coarse bin each fine bin belongs to
    n_fine_per_cg: np.ndarray       # (n_cg,) int64, simulator-internal count (the DOF)
    n_fine_per_cg_physical: np.ndarray  # (n_cg,) int64, physical (Welch) DOF
    t_obs_seconds: float            # observation time; 1/T_obs = Δf_obs
    galaxy_alpha: float             # CR exponential-cutoff exponent, fixed per run
    galaxy_fr2: float               # CR tanh-taper width [Hz], fixed per run
    cosmo_f_ref: float              # cosmo power-law reference freq [Hz]; inert w/o a cosmo group
    channels: ChannelSet
    glitch_injector: GlitchInjector  # NullInjector when metadata.glitch.rate_hz == 0
    glitch_n_max: int               # 0 for NullInjector; ≥1 otherwise: size of the
                                    # per-sample (mask, params) slot axis. Carried on
                                    # the context so the offline/online writers know
                                    # what (mask, params) shape to allocate before
                                    # calling the host-side sampler.
    # MBHB transient. Unlike the glitch, the MBHB's delta_z is produced for a WHOLE
    # chunk BEFORE the noise vmap (phentax batches natively, the time-domain stage
    # needs its own sub-batching, and only the active samples should be paid
    # for), so the context carries the injector for the writer to call rather
    # than a per-sample callable. `None` by default; `build_simulator_context`
    # sets a `NullMBHBInjector` when the MBHB is off.
    mbhb_injector: Any = None
    mbhb_n_max: int = 0


def _assign_fine_to_cg(fine_freqs: np.ndarray, cg_freqs: np.ndarray) -> np.ndarray:
    """(nf_fine,) int array: for each fine freq, the coarse-bin index it falls into."""
    lo, hi = _cg_edges(cg_freqs)
    assign = np.full(fine_freqs.shape[0], -1, dtype=np.int64)
    for j in range(cg_freqs.shape[0]):
        if j == cg_freqs.shape[0] - 1:
            mask = (fine_freqs >= lo[j]) & (fine_freqs <= hi[j])
        else:
            mask = (fine_freqs >= lo[j]) & (fine_freqs < hi[j])
        assign[mask] = j
    # Any fine freq outside the coarse grid goes to the nearest edge bin.
    assign[assign < 0] = np.clip(
        np.searchsorted(cg_freqs, fine_freqs[assign < 0]) - 1,
        0, cg_freqs.shape[0] - 1,
    )
    return assign


def _counts(assign: np.ndarray, n_cg: int) -> np.ndarray:
    return np.bincount(assign, minlength=n_cg).astype(np.int64)


def fine_to_coarse_assignment(freq: Any, fine_freqs: np.ndarray) -> np.ndarray:
    """(nf_fine,) int64: THE simulator's fine -> coarse-bin map on grid `freq`.

    One definition for the simulator and for every likelihood that counts or
    re-bins its fine bins (`reference/wishart.py`, `reference/marginal_wishart.py`,
    `reference/bin_mean.py`, the direct-Wishart path), so the DOF a reference
    assigns a bin is the number of fine draws the simulator actually averaged
    into it.

    On `cg_scheme="hybrid_fourier"` that is the exact partition
    (`FreqGrid.hybrid_partition().assignment`). `_assign_fine_to_cg` does NOT
    reproduce it there: it cuts at geometric midpoints of `coarse_freqs()`, and on
    this scheme `coarse_freqs()` is `f_rep`, each bin's ARITHMETIC-mean frequency,
    not a centre whose midpoints are the edges, so some Fourier bins land one
    coarse bin off and those bins' DOF is off by one. On the `log` / `linear`
    schemes the midpoint rebuild IS the simulator's map.
    """
    fine_freqs = np.asarray(fine_freqs, dtype=np.float64)
    if freq.is_segmented_grid:
        part = freq.hybrid_partition()
        if fine_freqs.shape != part.fine_freqs.shape or not np.allclose(
            fine_freqs, part.fine_freqs, rtol=0.0, atol=1e-18
        ):
            raise RuntimeError(
                "hybrid_fourier: the fine grid is not the partition's Fourier grid "
                f"(got {fine_freqs.shape[0]} bins, partition has {part.n_fine}); "
                "build it with `FreqGrid.fine_freqs()`."
            )
        return part.assignment.astype(np.int64, copy=True)
    return _assign_fine_to_cg(fine_freqs, freq.coarse_freqs().astype(np.float64))


def build_simulator_context(
    models: Any,
    metadata: SimulationMetadata,
) -> SimulatorContext:
    """Cold-path context construction. Call once per run.

    Emits a loud warning if the simulator's actual fine-grid size is
    below the full physical Fourier bin count (`(f_max-f_min)·T_obs`; not
    checked on `hybrid_fourier`, whose fine grid is that count by
    construction). Undersampling is allowed (user convenience: fast CPU
    tests) but must never be silent. Also resolves the glitch and MBHB
    injectors.
    """
    import warnings
    import jax.numpy as jnp

    from .coarse_grain import derive_n_fine, physical_fine_bins_per_coarse_bin
    from .glitch import channel_basis_mat_for, make_injector, resolve_injector_cls
    from .noise import precompute_signal_response
    from .templates import resolve_t_arm_seconds

    signal_response_ref, galaxy_psd_ref = precompute_signal_response(models)

    cg_freqs = metadata.freq.coarse_freqs().astype(np.float64)

    if metadata.freq.is_segmented_grid:
        # `hybrid_fourier`: the fine grid IS the chunk's own Fourier grid and the
        # coarse grid is an EXACT partition of it, built and invariant-checked by
        # `core/segment_grid.py`. Reconstructing the assignment from
        # geometric-midpoint edges of `cg_freqs` (the `else` branch below) would
        # NOT reproduce that partition: `cg_freqs` here is `f_rep`, the arithmetic
        # mean of each bin's Fourier frequencies, so midpoint edges land in the
        # wrong place and the "every Fourier bin in exactly one coarse bin, no bin
        # empty" invariant is lost. Read the partition instead.
        #
        # On this scheme the count of fine bins per coarse bin IS the physical
        # Welch DOF, so the two DOF notions coincide by construction (that is the
        # whole point of the scheme), so the under-sampling guard below is
        # skipped.
        part = metadata.freq.hybrid_partition()
        fine_used = np.asarray(models.freqs, dtype=np.float64)
        if fine_used.shape[0] != part.n_fine or not np.allclose(
            fine_used, part.fine_freqs, rtol=0.0, atol=1e-18
        ):
            raise RuntimeError(
                "hybrid_fourier: models.freqs is not the partition's Fourier grid "
                f"(got {fine_used.shape[0]} bins, partition has {part.n_fine}). The "
                "noise models must be built on `FreqGrid.fine_freqs()`; see "
                "`templates.make_noise_signal_models`."
            )
        cg_assignment = fine_to_coarse_assignment(metadata.freq, fine_used)
        n_fine_per_cg = part.n_per_bin.astype(np.int64, copy=True)
        n_fine_per_cg_physical = n_fine_per_cg.copy()
        if int(n_fine_per_cg.sum()) != part.n_fine:
            raise RuntimeError(
                "hybrid_fourier: sum(N_j) != n_fine — the coarse grid is not a "
                "partition of the Fourier grid."
            )
    else:
        cg_assignment = fine_to_coarse_assignment(metadata.freq, np.asarray(models.freqs))
        n_fine_per_cg = _counts(cg_assignment, cg_freqs.shape[0])
        n_fine_per_cg_physical = physical_fine_bins_per_coarse_bin(
            cg_freqs, metadata.freq.t_obs_seconds
        )

    # Under-sampling guard: physics-consequential, never silent.
    n_fine_used = int(np.asarray(models.freqs).shape[0])
    n_fine_phys = derive_n_fine(cg_freqs, metadata.freq.t_obs_seconds)
    if not metadata.freq.is_segmented_grid and n_fine_used < n_fine_phys:
        pct = 100.0 * n_fine_used / max(n_fine_phys, 1)
        max_phys_Nj = int(n_fine_per_cg_physical.max())
        mean_count = int(n_fine_per_cg.mean())
        warnings.warn(
            "Simulator fine grid is BELOW the full physical Fourier count — "
            f"n_fine={n_fine_used:,} vs physical={n_fine_phys:,} "
            f"({pct:.1f}% of physical). Coarse-grained sample-covariance DOF per "
            f"bin ≈ {mean_count} (count of our fine bins) rather than the "
            f"Welch-theoretic maximum ≈ {max_phys_Nj} (physical N_j at f_max). "
            "Downstream likelihoods use ctx.n_fine_per_cg (the count) as DOF — "
            "intentional for geomspace layout. Unset FreqGrid.n_fine (None) to "
            "use the physical count.",
            stacklevel=2,
        )

    # Resolve glitch injector (glitches need a fine-grid draw: this path or
    # the segmented one, never the direct-Wishart draw). `make_injector`
    # returns a NullInjector cheaply when rate_hz == 0 or family is None, so a
    # glitch-free config pays nothing.
    rate_hz = metadata.glitch.resolved_rate_hz(metadata.freq.t_obs_seconds)
    family = metadata.glitch.family if rate_hz > 0.0 else None
    injector_cls = resolve_injector_cls(family)

    # The equal-arm requirement is a PER-FAMILY property, not a blanket rule.
    # `muratore_shapelet` needs it (hard-coded scalar-T closed form);
    # `muratore_shapelet_general` reads the general unequal-arm transfer and so
    # runs on keplerian orbits.
    if (
        injector_cls is not None
        and injector_cls.requires_equal_arm_orbits
        and metadata.orbits.kind != "equal_arm"
    ):
        raise ValueError(
            f"Glitch family {family!r} requires orbits.kind='equal_arm' (got "
            f"{metadata.orbits.kind!r}): its link-12 transfer assumes a single "
            "scalar arm light-travel time. For unequal (keplerian) arms and/or "
            "other MOSAs use family='muratore_shapelet_general', which reads "
            "the general backgrounds.tdi.compute_tdi_tf_tm matrix and reduces "
            "to this closed form exactly in the equal-arm limit."
        )

    # Families that consume the (6, 3, n_fine) TM single-link -> XYZ transfer
    # get it built here, on the same fine grid and at the same t0 as the noise
    # models (one geometry, one source of truth).
    tm_link_transfer_xyz = None
    if injector_cls is not None and injector_cls.needs_link_transfer:
        from .templates import compute_tm_link_transfer_xyz
        tm_link_transfer_xyz = compute_tm_link_transfer_xyz(models, metadata.tdi_gen)

    # MBHB injector. `build_mbhb_injector` returns a NullMBHBInjector cheaply when
    # the MBHB is disabled, so a run without one pays nothing.
    from .mbhb import build_mbhb_injector

    mbhb_injector = build_mbhb_injector(metadata, models)

    glitch_injector = make_injector(
        family=family,
        rate_hz=rate_hz,
        n_max=int(metadata.glitch.n_max),
        T_arm=resolve_t_arm_seconds(metadata.orbits),
        channel_basis_mat=channel_basis_mat_for(metadata.channels),
        params=dict(metadata.glitch.params),
        tm_link_transfer_xyz=tm_link_transfer_xyz,
    )

    return SimulatorContext(
        models=models,
        schema=metadata.schema,
        signal_response_ref=jnp.asarray(signal_response_ref),
        galaxy_psd_ref=jnp.asarray(galaxy_psd_ref),
        fine_freqs=jnp.asarray(models.freqs),
        cg_freqs=cg_freqs,
        cg_assignment=cg_assignment,
        n_fine_per_cg=n_fine_per_cg,
        n_fine_per_cg_physical=n_fine_per_cg_physical,
        t_obs_seconds=float(metadata.freq.t_obs_seconds),
        galaxy_alpha=float(metadata.galaxy.alpha),
        galaxy_fr2=float(metadata.galaxy.fr2),
        cosmo_f_ref=float(metadata.cosmo.f_ref),
        channels=metadata.channels,
        glitch_injector=glitch_injector,
        glitch_n_max=int(getattr(glitch_injector, "n_max", 0)),
        mbhb_injector=mbhb_injector,
        mbhb_n_max=int(metadata.mbhb.n_max if metadata.mbhb.enabled else 0),
    )


# ---------------------------------------------------------------------------
# Single-sample JAX primitives
# ---------------------------------------------------------------------------

def _single_sample_periodogram_jax(
    key: Any,
    theta: Any,
    glitch_mask_i: Any,
    glitch_params_i: Any,
    ctx: SimulatorContext,
    mbhb_dz_i: Any = None,
    perlink_latents_i: Any = None,
) -> Any:
    """Draw one realisation and return the 3x3 sample covariance (nf_fine, 3, 3).

    The deterministic glitch contribution ``δz = injector.delta_z_jax(...)``
    (and the MBHB increment, when passed) is added to the Cholesky-mapped CN
    draw ``z`` BEFORE forming the
    periodogram, so the resulting ``S_sample`` carries the full echo
    morphology (cross terms with the noise included).
    """
    import jax
    import jax.numpy as jnp

    C_fine = compute_total_covariance(
        ctx.models, theta,
        ctx.signal_response_ref, ctx.galaxy_psd_ref, ctx.schema,
        alpha=ctx.galaxy_alpha, fr2=ctx.galaxy_fr2, cosmo_f_ref=ctx.cosmo_f_ref,
        jax_mode=True, perlink_latents=perlink_latents_i,
    )                                                  # (nf, 3, 3) complex

    # Per-bin RELATIVE Cholesky regularization, matching simulate_direct_wishart.py.
    # An absolute floor (e.g. 1e-50 * I) is unsafe for LISA TDI XYZ: in the
    # long-wavelength limit C is rank-2 (X+Y+Z null), and the null eigenvalue at
    # the low end of the band falls BELOW any plausible absolute floor on float64
    # covariances. Injecting ~1e-50 there would fill the null direction with
    # artificial noise that survives whitening (the prewhitener uses
    # 1e-6*trace/3 reg, much stronger) and bias the OMS noise posterior to the
    # prior wall. The per-bin floor trace/3 * 1e-12 stays well below the true
    # null eigenvalue across the band.
    # See also the comment on simulate_direct_wishart.DEFAULT_REGULARIZATION_EPS.
    trace = jnp.real(jnp.einsum("nii->n", C_fine)) / 3.0
    eps_per_bin = jnp.maximum(trace * 1e-12, 1e-100)
    eps_diag = eps_per_bin[:, None, None] * jnp.eye(3, dtype=jnp.complex128)[None, :, :]
    L = jnp.linalg.cholesky(C_fine + eps_diag)         # (nf, 3, 3) complex lower-triangular

    # Complex-normal draw ε(3, nf): real & imag ~ N(0, 1/2).
    key_r, key_i = jax.random.split(key, 2)
    eps_r = jax.random.normal(key_r, shape=(3, L.shape[0])) * jnp.sqrt(0.5)
    eps_i = jax.random.normal(key_i, shape=(3, L.shape[0])) * jnp.sqrt(0.5)
    eps_c = eps_r + 1j * eps_i

    # Frequency-domain sample: z(3, nf) = einsum('fij,jf->if', L, ε).
    z = jnp.einsum("fij,jf->if", L, eps_c)             # (3, nf) complex

    # Additive glitch contribution. NullInjector returns zeros; ShapeletInjector
    # returns Σ_g mask_g · (channel_basis @ TF_link @ Δν̃) / √t_obs.
    delta_z = ctx.glitch_injector.delta_z_jax(
        ctx.fine_freqs, glitch_mask_i, glitch_params_i, ctx.t_obs_seconds,
    )
    z = z + delta_z

    # Additive MBHB contribution, precomputed for the whole chunk by
    # `mbhb.PhentaxMBHBInjector.delta_z_batch` and passed in per sample. Exact zeros
    # on inactive samples.
    #
    # NOTE the two increments use DIFFERENT Fourier normalisations, deliberately:
    # the glitch carries a documented 1/sqrt(2) offset folded into its `log_dv` prior
    # (kept so existing glitch datasets stay reproducible), while the MBHB uses the
    # true noise footing `sqrt(2/T)*dt*rfft`. `SimulationMetadata.validate_mbhb`
    # forbids enabling both in one run so the two can never be silently compared.
    if mbhb_dz_i is not None:
        z = z + mbhb_dz_i

    # Per-fine-bin sample covariance: S(f, i, j) = z[i,f] * conj(z[j,f]).
    S_sample = jnp.einsum("if,jf->fij", z, jnp.conj(z))  # (nf, 3, 3) complex
    return S_sample


def _single_sample_fine_data_jax(
    key: Any,
    theta: Any,
    glitch_mask_i: Any,
    glitch_params_i: Any,
    ctx: SimulatorContext,
    perlink_latents_i: Any = None,
) -> Any:
    """Return the fine-grid complex Fourier data z(3, nf) (noise+signal+glitch).

    The same `z` that `_single_sample_periodogram_jax` forms before the
    periodogram outer product, without the MBHB increment. Exposed (through
    `simulate_fine_data_jax`) for observation builders that keep the fine data
    `d_f = z`, which the L2 glitch-marginal likelihood
    (`reference/marginal_wishart.py`) needs for its Whittle sufficient
    statistics.
    """
    import jax
    import jax.numpy as jnp

    C_fine = compute_total_covariance(
        ctx.models, theta,
        ctx.signal_response_ref, ctx.galaxy_psd_ref, ctx.schema,
        alpha=ctx.galaxy_alpha, fr2=ctx.galaxy_fr2, cosmo_f_ref=ctx.cosmo_f_ref,
        jax_mode=True, perlink_latents=perlink_latents_i,
    )
    trace = jnp.real(jnp.einsum("nii->n", C_fine)) / 3.0
    eps_per_bin = jnp.maximum(trace * 1e-12, 1e-100)
    eps_diag = eps_per_bin[:, None, None] * jnp.eye(3, dtype=jnp.complex128)[None, :, :]
    L = jnp.linalg.cholesky(C_fine + eps_diag)
    key_r, key_i = jax.random.split(key, 2)
    eps_r = jax.random.normal(key_r, shape=(3, L.shape[0])) * jnp.sqrt(0.5)
    eps_i = jax.random.normal(key_i, shape=(3, L.shape[0])) * jnp.sqrt(0.5)
    eps_c = eps_r + 1j * eps_i
    z = jnp.einsum("fij,jf->if", L, eps_c)
    delta_z = ctx.glitch_injector.delta_z_jax(
        ctx.fine_freqs, glitch_mask_i, glitch_params_i, ctx.t_obs_seconds,
    )
    return z + delta_z


def simulate_fine_data_jax(
    key: Any,
    thetas: np.ndarray | Any,
    ctx: SimulatorContext,
    glitch_inputs: "GlitchInputs | tuple[Any, Any] | None" = None,
    perlink_latents: Any = None,
) -> Any:
    """Batch fine-grid complex data z(N, 3, nf). Multi-channel only (XYZ/AET).

    Mirrors `simulate_batch_jax` but returns the fine complex Fourier data
    rather than the coarse periodogram, for the L2 observations (which keep
    `d_f`).
    """
    import jax
    import jax.numpy as jnp

    thetas = jnp.asarray(thetas, dtype=jnp.float64)
    N = thetas.shape[0]
    keys = jax.random.split(key, N)
    if glitch_inputs is None:
        mask_b, params_b = _default_glitch_inputs_jax(N, ctx.glitch_n_max)
    elif isinstance(glitch_inputs, GlitchInputs):
        mask_b = jnp.asarray(glitch_inputs.mask, dtype=jnp.bool_)
        params_b = jnp.asarray(glitch_inputs.params, dtype=jnp.float64)
    else:
        m, p = glitch_inputs
        mask_b = jnp.asarray(m, dtype=jnp.bool_)
        params_b = jnp.asarray(p, dtype=jnp.float64)
    lat_b = resolve_perlink_latents(ctx, perlink_latents, N)
    if lat_b is None:
        return jax.vmap(
            lambda k, th, mi, pi: _single_sample_fine_data_jax(k, th, mi, pi, ctx)
        )(keys, thetas, mask_b, params_b)
    return jax.vmap(
        lambda k, th, mi, pi, la: _single_sample_fine_data_jax(k, th, mi, pi, ctx, la)
    )(keys, thetas, mask_b, params_b, lat_b)


def _coarse_grain_segment_jax(
    S_fine: Any,
    cg_assignment: np.ndarray,
    n_cg: int,
) -> Any:
    """Average S_fine (nf, 3, 3) into (n_cg, 3, 3) using segment_sum / counts."""
    import jax
    import jax.numpy as jnp

    counts = jnp.asarray(np.bincount(cg_assignment, minlength=n_cg), dtype=jnp.float32)
    counts = jnp.maximum(counts, 1)

    # segment_sum supports complex
    S_sum = jax.ops.segment_sum(S_fine, jnp.asarray(cg_assignment), num_segments=n_cg)
    return S_sum / counts[:, None, None]


def _single_sample_cg_jax(
    key: Any,
    theta: Any,
    glitch_mask_i: Any,
    glitch_params_i: Any,
    ctx: SimulatorContext,
    mbhb_dz_i: Any = None,
    perlink_latents_i: Any = None,
) -> Any:
    """End-to-end: one sample, return (n_cg, 3, 3) coarse sample covariance."""
    S_fine = _single_sample_periodogram_jax(
        key, theta, glitch_mask_i, glitch_params_i, ctx, mbhb_dz_i,
        perlink_latents_i,
    )
    return _coarse_grain_segment_jax(S_fine, ctx.cg_assignment, ctx.cg_freqs.shape[0])


# ---------------------------------------------------------------------------
# Batch entry point (vmapped, jitted)
# ---------------------------------------------------------------------------

def resolve_perlink_latents(
    ctx: "SimulatorContext", perlink_latents: Any, n_samples: int
) -> Any:
    """Validate the per-sample per-link latents for a batch, or refuse.

    An arm-grouped per-link schema (`per_link_tm_grouping: arm`) DRAWS three
    arm-antisymmetric TM contrasts that theta does not carry. The simulator is
    the one place that must never default them to zero by accident: doing so
    would quietly simulate an arm-symmetric instrument while the data are meant
    to carry the per-MOSA draw. So `None` RAISES here, and a caller that really
    wants them zero (a fiducial plot, a check at the prior centre, the hardcoded
    observations) says so with the literal string ``"zero"``.

    Returns None when the schema declares no latents (``"zero"`` is accepted
    there too; an array raises).
    """
    import jax.numpy as jnp

    from ..core.parameters import perlink_latent_names

    names = perlink_latent_names(ctx.schema)
    if not names:
        # `"zero"` asserts the arm-symmetric point, which is vacuously true when
        # the schema declares no latents: a diagnostic call site can pass it
        # unconditionally and stay correct under either schema. An ARRAY is
        # still refused, since that caller thinks it is injecting something.
        if perlink_latents is not None and not (
            isinstance(perlink_latents, str) and perlink_latents == "zero"
        ):
            raise ValueError(
                "perlink_latents was passed but this schema declares none "
                "(per_link_tm_grouping is 'link', or there is no per-link group)."
            )
        return None
    if perlink_latents is None:
        raise ValueError(
            "This schema marginalises "
            f"{list(names)}: the simulator needs their per-sample values. Draw "
            "them with `core.parameters.draw_perlink_latents(schema, rng, n)` "
            'and pass them, or pass the literal "zero" if this call really is '
            "meant to be at the arm-symmetric point (fiducial plots, checks, "
            "the hardcoded observations)."
        )
    if isinstance(perlink_latents, str):
        if perlink_latents != "zero":
            raise ValueError(
                f'perlink_latents must be an array or "zero"; got {perlink_latents!r}.'
            )
        return jnp.zeros((int(n_samples), len(names)), dtype=jnp.float64)
    arr = jnp.asarray(perlink_latents, dtype=jnp.float64)
    if arr.shape != (int(n_samples), len(names)):
        raise ValueError(
            f"perlink_latents must be ({n_samples}, {len(names)}); "
            f"got {tuple(arr.shape)}."
        )
    return arr


def _default_glitch_inputs_jax(n_samples: int, n_max: int) -> tuple[Any, Any]:
    """All-False glitch inputs of the right shape, used when callers don't pass any."""
    import jax.numpy as jnp
    n_max = max(int(n_max), 0)
    mask = jnp.zeros((n_samples, n_max), dtype=jnp.bool_)
    params = jnp.zeros((n_samples, n_max, 4), dtype=jnp.float64)
    return mask, params


def simulate_batch_jax(
    key: Any,
    thetas: np.ndarray | Any,
    ctx: SimulatorContext,
    glitch_inputs: GlitchInputs | tuple[Any, Any] | None = None,
    mbhb_delta_z: Any = None,
    perlink_latents: Any = None,
) -> Any:
    """Batch simulation.

    Args:
        key: JAX PRNG key seeding the noise draw.
        thetas: ``(N, theta_dim)`` parameter draws.
        ctx: SimulatorContext (carries the glitch injector).
        glitch_inputs: optional pre-sampled glitch metadata. When ``None``,
            an all-False mask of the right shape is used (no glitch). When
            present, accepts a ``GlitchInputs`` namedtuple or a raw
            ``(mask, params)`` tuple of JAX-compatible arrays.
        mbhb_delta_z: optional ``(N, 3, n_fine)`` complex MBHB Fourier increment,
            produced for the whole chunk by
            ``mbhb.PhentaxMBHBInjector.delta_z_batch``. ``None`` (the default)
            skips the MBHB term entirely.
        perlink_latents: per-sample latents of an arm-grouped per-link
            schema, an ``(N, n_latent)`` array or the literal ``"zero"``;
            see `resolve_perlink_latents`.

    Returns:
        - single-channel ("X" / "A"): (N, n_cg) float32 log10-periodogram
        - multi-channel ("XYZ" / "AET"): (N, n_cg, 3, 3) complex sample-cov
          (log10 Re-diag is the caller's job)
    """
    import jax
    import jax.numpy as jnp

    thetas = jnp.asarray(thetas, dtype=jnp.float64)
    N = thetas.shape[0]
    keys = jax.random.split(key, N)

    if glitch_inputs is None:
        mask_b, params_b = _default_glitch_inputs_jax(N, ctx.glitch_n_max)
    else:
        if isinstance(glitch_inputs, GlitchInputs):
            mask_b = jnp.asarray(glitch_inputs.mask, dtype=jnp.bool_)
            params_b = jnp.asarray(glitch_inputs.params, dtype=jnp.float64)
        else:
            m, p = glitch_inputs
            mask_b = jnp.asarray(m, dtype=jnp.bool_)
            params_b = jnp.asarray(p, dtype=jnp.float64)
        if mask_b.shape[0] != N:
            raise ValueError(
                f"glitch_inputs.mask leading axis {mask_b.shape[0]} != theta batch {N}"
            )

    lat_b = resolve_perlink_latents(ctx, perlink_latents, N)

    if mbhb_delta_z is None:
        if lat_b is None:
            S_cg_batch = jax.vmap(
                lambda k, th, mi, pi: _single_sample_cg_jax(k, th, mi, pi, ctx)
            )(keys, thetas, mask_b, params_b)
        else:
            S_cg_batch = jax.vmap(
                lambda k, th, mi, pi, la: _single_sample_cg_jax(
                    k, th, mi, pi, ctx, None, la)
            )(keys, thetas, mask_b, params_b, lat_b)
    else:
        dz_b = jnp.asarray(mbhb_delta_z)
        if dz_b.shape[0] != N:
            raise ValueError(
                f"mbhb_delta_z leading axis {dz_b.shape[0]} != theta batch {N}"
            )
        n_fine = ctx.cg_assignment.shape[0]
        if dz_b.shape[1:] != (3, n_fine):
            raise ValueError(
                f"mbhb_delta_z must be (N, 3, {n_fine}); got {tuple(dz_b.shape)}"
            )
        if lat_b is None:
            S_cg_batch = jax.vmap(
                lambda k, th, mi, pi, dz: _single_sample_cg_jax(k, th, mi, pi, ctx, dz)
            )(keys, thetas, mask_b, params_b, dz_b)
        else:
            S_cg_batch = jax.vmap(
                lambda k, th, mi, pi, dz, la: _single_sample_cg_jax(
                    k, th, mi, pi, ctx, dz, la)
            )(keys, thetas, mask_b, params_b, dz_b, lat_b)

    if is_single_channel(ctx.channels):
        idx = channel_index(ctx.channels)
        diag = jnp.real(S_cg_batch[:, :, idx, idx])
        diag = jnp.maximum(diag, 1e-100)
        x = jnp.log10(diag).astype(jnp.float32)
        return x
    return S_cg_batch


def simulate_batch_numpy(
    seeds: np.ndarray,
    thetas: np.ndarray,
    ctx: SimulatorContext,
    glitch_inputs: GlitchInputs | None = None,
    perlink_latents: Any = None,
) -> np.ndarray:
    """Numpy wrapper around `simulate_batch_jax` for callers that just want arrays.

    Only `seeds[0]` seeds the batch (one PRNG key, split per sample).
    """
    import jax

    key = jax.random.PRNGKey(int(seeds[0]) if len(seeds) else 0)
    out = simulate_batch_jax(key, thetas, ctx, glitch_inputs=glitch_inputs,
                             perlink_latents=perlink_latents)
    return np.asarray(out)
