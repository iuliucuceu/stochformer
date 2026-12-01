"""Reference (likelihood-based) posterior loglikelihood on the coarse bins.

The `build_reference_loglikelihood(metadata, orbits_root)` function returns a
JAX-jittable, vmappable callable

    loglik(theta, x_obs_raw) -> log L

of the complex Wishart of the coarse sample covariance, with the model covariance
of coarse bin j taken to be the BIN MEAN the simulator's data actually has,

    Cbar_j(theta) = N_j^-1 sum_{k in P_j} C(f_k; theta)

(`reference/bin_mean.py`: a per-bin discrete Gauss rule on the bin's own Fourier
points, gated at build against the brute-force fine sum in both relative and
whitened norms), not C at one representative frequency per bin on models built
on the coarse grid (which would also move the spline's top edge knot off the
simulator's).

Single-channel runs (`channels in {"X", "A"}`) get a Whittle/Gamma form
(Wishart with p=1) on the channel diagonal; multi-channel runs (`{"XYZ",
"AET"}`) get the full p=3 Wishart on the (n_cg, 3, 3) covariance. Both share
the same `Cbar`, only the final reduction differs.

The DOF passed to `wishart_loglikelihood` is the **count** of our simulator's
internal fine bins per coarse bin, `ctx.n_fine_per_cg`, counted with the
simulator's own map `simulate.fine_to_coarse_assignment` (the exact partition
on `hybrid_fourier`, the geometric-midpoint cut on `log`). This is the right
thing because:

  - Our simulator generates frequency-domain data by Cholesky-decomposing
    `C(f)` on its fine grid; each fine bin is an i.i.d. complex Gaussian draw
    by construction (no time-domain window). Averaging N such draws into one
    coarse bin produces exactly Wishart_N(C̄)/N, DOF is the count N.
  - This matches `backgrounds`' canonical k_seg in the unwindowed limit:
    `loadings.time_to_frequency(..., normalize_by_nenbw=False)` returns
    `k_seg = segment_sizes` (the raw count); the windowed `alphas` from
    `psd.FrequencyCovariance.compute_gamma_parameters` reduces to the
    count when window-induced inter-bin correlation is zero (ρ_j = 0).
  - The PSD-shape variation across a coarse bin does NOT reduce the DOF; it
    moves the mean of the within-bin sum, which is why the model is the bin
    mean `Cbar_j` and not C at one frequency. What remains approximate is only
    the SHAPE of the sampling distribution: a sum of rank-1 terms with slightly
    different scales is not exactly Wishart_N(Cbar), a second-order effect in
    the within-bin spread that leaves the score unbiased (E S_j = Cbar_j).
  - The Welch-theoretic `physical_fine_bins_per_coarse_bin = round(Δf_cg /
    Δf_obs)` is the right DOF for **real** time-domain LISA data analysed
    on a linear grid via Welch averaging. On `hybrid_fourier` the fine grid
    IS the record's Fourier grid and the count equals that DOF; on a geomspace
    fine grid (`log`) the count differs from the Welch DOF, and using the
    latter there would mismatch the actual DOF of the synthetic data and bias
    the posterior. (`simulator/snr.py` uses the same count.)

The returned closure is pure-jax: pass it through `jax.jit(jax.vmap(...))`
to get a (B, ndim) -> (B,) batch evaluator for eryn.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..core.metadata import SimulationMetadata
from ..core.parameters import ParameterSchema
from ..simulator.channels import channel_index, is_single_channel

_logger = logging.getLogger(__name__)


# The bin mean and C at one representative frequency differ most in the last
# bins below the TDI-2 null at 1/(4L) ~ 30 mHz, where C varies fastest within a
# bin.


@dataclass
class ReferenceLikelihoodBundle:
    """Cold-path build artefacts for the coarse-bin reference likelihood.

    `cov(theta)` is the bin-mean model covariance the likelihood uses
    (`reference/bin_mean.BinMeanCovariance`); `k_seg` the simulator's DOF per
    coarse bin. The `loglikelihood(theta, x_obs_raw)` callable is built by
    `build_reference_loglikelihood`; the bundle is exposed so tests, Laplace
    starts and diagnostics use the SAME covariance.
    """

    metadata: SimulationMetadata
    schema: ParameterSchema
    cov: Any                          # BinMeanCovariance: theta -> (n_cg, 3, 3)
    cg_freqs: np.ndarray              # (n_cg,) float64, f_rep (labels only)
    k_seg: np.ndarray                 # (n_cg,) int64, the simulator's N_j
    # Set only on the L1 explicit-glitch branch: glitch_snr_fn(theta) -> (n_cg,)
    # per-bin matched-filter SNR^2 (sum + sqrt = total glitch SNR). Reuses the
    # SAME C_full + M_cg construction as the likelihood, so the diagnostic SNR is
    # exactly what L1 responds to. None for the central (no-glitch) likelihood.
    glitch_snr_fn: Any = None
    # Which channel blocks the built likelihood actually reads, echoed
    # from `metadata.reference.blocks`. `None` = the full 3x3 (or a
    # single-channel run, where there is nothing to select). Recorded so a
    # reader of a chain can tell an A-only reference from a full-matrix one
    # without re-deriving it from the config.
    reference_blocks: Any = None

    @property
    def models(self):
        raise AttributeError(
            "ReferenceLikelihoodBundle no longer carries coarse-grid models (removed "
            "2026-09-28): C at the coarse frequencies is NOT the covariance of the "
            "simulator's coarse bins. Use bundle.cov(theta) for the bin mean.")

    @property
    def signal_response_ref(self):
        return self.models


def _resolve_glitch_mode(
    metadata: SimulationMetadata, likelihood: str | None, glitch_mode: str | None,
) -> str | None:
    """Map the config-facing `likelihood` selector onto the internal glitch_mode.

    Returns the effective `glitch_mode` for the builder below: `None` => central
    complex Wishart (the "background" model); a mode string ("exact"/"series"/
    "central_augmented") => the L1 non-central Wishart (`background_with_glitch`).

    Precedence: an explicit `likelihood` kwarg wins; else an explicit
    `glitch_mode` kwarg (the legacy API) wins; else the run's declared
    `metadata.reference.likelihood` is honoured (default "background"). So
    callers of the legacy API (glitch_mode=None => central; glitch_mode="exact"
    => L1) and metadata without a `reference` field keep their meaning.
    """
    from ..core.metadata import REFERENCE_LIKELIHOODS

    if likelihood is None and glitch_mode is None:
        ref = getattr(metadata, "reference", None)
        likelihood = getattr(ref, "likelihood", "background") if ref is not None else "background"
    if likelihood is None:
        return glitch_mode  # legacy: explicit glitch_mode drives it
    if likelihood == "background":
        return None
    if likelihood == "background_with_glitch":
        if "glitch" not in metadata.schema.groups:
            raise ValueError(
                "reference likelihood 'background_with_glitch' requires a 'glitch' schema "
                "group (the explicit glitch params must be in theta). Use 'background' for "
                "a glitch-free / glitch-marginalised-at-sim-time run."
            )
        if glitch_mode is not None:
            return glitch_mode  # explicit L1 sub-method override
        ref = getattr(metadata, "reference", None)
        return getattr(ref, "glitch_mode", "exact") if ref is not None else "exact"
    if likelihood == "background_with_glitch_marginalized":
        raise NotImplementedError(
            "reference likelihood 'background_with_glitch_marginalized' (L2) is built via "
            "reference.marginal_wishart.build_l2_marginal_loglikelihood (it needs the "
            "retained fine d_f + a fixed glitch fiducial x0); build_reference_loglikelihood "
            "handles only 'background' and 'background_with_glitch'."
        )
    raise ValueError(
        f"Unknown reference likelihood={likelihood!r}; valid: {REFERENCE_LIKELIHOODS}"
    )


def build_reference_loglikelihood(
    metadata: SimulationMetadata,
    orbits_root: str | Path,
    *,
    likelihood: str | None = None,
    glitch_mode: str | None = None,
    glitch_k_max: int = 64,
    glitch_n_beta: int = 256,
    glitch_mosa: int | None = None,
) -> tuple[Callable[[Any, Any], Any], ReferenceLikelihoodBundle]:
    """Build the coarse-grid reference loglikelihood closure.

    `likelihood` is the config-facing selector (see `core.metadata.ReferenceConfig`):
      - `"background"`             : central complex Wishart (SGWB + noise [+ cosmo]).
      - `"background_with_glitch"` : L1 non-central Wishart over the explicit glitch
                                     in θ (requires a `glitch` schema group + multi-channel).
      - `"background_with_glitch_marginalized"` : NOT built here (L2; raises and points
                                     to `reference.marginal_wishart`).
    When `likelihood` is None it falls back to `metadata.reference.likelihood`
    (default "background"), unless the legacy `glitch_mode` kwarg is given.

    `glitch_mode` is the L1 numerical sub-method (legacy API, still honoured):
    DEFAULT None ⇒ the central Wishart (glitch-free). When set AND the schema
    carries a `glitch` group AND the run is multi-channel, the closure becomes
    the non-central complex Wishart over θ including the glitch's `log_dv` and
    `log_beta`
    (`reference/noncentral_wishart.py`):
      - `"exact"`              : exact ₀F̃₁ overlap (the gold standard).
      - `"series"`             : rank-2 Schur series (low-SNR validation).
      - `"central_augmented"`  : moment-matched C̃ = C + M/N fallback (cheaper).
    `glitch_k_max` / `glitch_n_beta` tune the exact series truncation and the
    cold β-grid resolution of the non-centrality interpolation, respectively.

    `glitch_mosa` names the MOSA the obs glitch sat on (L1 only). It is only
    consulted for a run whose simulator could have used several: with
    `glitch.family="muratore_shapelet"` (or a `mosa_set` of one) it is inferred,
    so every existing caller is unaffected. For a
    `glitch.family="muratore_shapelet_general"` run with several MOSAs in play,
    pass the injected value (obs sidecar `glitch_params[0, 3]`, helper
    `reference.glitch_link.glitch_mosa_from_obs`): the likelihood is conditional
    on the location exactly as it is already conditional on the injected τ.
    `glitch.n_max > 1` is refused (see `reference/glitch_link.py`).

    Parameters
    ----------
    metadata: full SimulationMetadata (schema, freq grid, channels, noise
        kind, galaxy params, T_obs).
    orbits_root: directory containing `orbits.h5` (used by backgrounds to
        evaluate the TDI response).

    Returns
    -------
    (loglikelihood, bundle): the JAX-jittable closure
        `theta, x_obs_raw -> log L`, plus the cold-path bundle.

    `x_obs_raw` semantics depend on `metadata.channels`:
      - single-channel ("X" / "A"): `(n_cg,)` float, the simulator's
        log10 single-channel periodogram (i.e. `obs<i>.npz["x_raw"]`).
        The closure converts to linear (`P = 10**x_raw`) before applying
        Wishart-with-p=1 on the selected channel diagonal.
      - multi-channel ("XYZ" / "AET"): `(n_cg, 3, 3)` complex, full
        coarse-grain sample covariance, as `simulate_batch_jax` returns
        for multi-channel modes. Wishart on the full p=3 block.
    """
    # Config-facing `likelihood` -> internal glitch_mode (None => central).
    glitch_mode = _resolve_glitch_mode(metadata, likelihood, glitch_mode)

    import jax.numpy as jnp

    from .bin_mean import build_bin_mean_covariance
    from ..simulator.simulate import _counts, fine_to_coarse_assignment
    from dataclasses import replace as _dc_replace

    cg_freqs = metadata.freq.coarse_freqs().astype(np.float64)
    # THE model covariance: the bin mean of the simulator's fine-grid C, on models
    # whose spline knots are the simulator's (see reference/bin_mean.py).
    cov = build_bin_mean_covariance(metadata, orbits_root)

    # DOF = count of simulator fine bins per coarse bin, see module
    # docstring. It must come from the simulator's OWN fine -> coarse map
    # (`simulate.fine_to_coarse_assignment`), so `bundle.k_seg ==
    # ctx.n_fine_per_cg` bit-for-bit and the eryn loglik agrees with the
    # simformer training data on the same DOF per bin. A map rebuilt from the
    # geometric-midpoint edges of `cg_freqs` (`simulate._assign_fine_to_cg`) is
    # the simulator's on `log` grids but NOT on `hybrid_fourier`, where it puts
    # some high-frequency bins' DOF off by one. The L1 non-centrality below bins
    # the glitch with the same map.
    #
    # We need the simulator's resolved fine grid; metadata.freq.n_fine may
    # be None (lazy-resolved from T_obs by `make_noise_signal_models`).
    if metadata.freq.n_fine is None and not metadata.freq.is_segmented_grid:
        from ..simulator.coarse_grain import derive_n_fine
        n_fine_eff = derive_n_fine(cg_freqs, metadata.freq.t_obs_seconds)
        freq_resolved = _dc_replace(metadata.freq, n_fine=n_fine_eff)
    else:
        freq_resolved = metadata.freq
    fine_freqs = freq_resolved.fine_freqs().astype(np.float64)
    cg_assignment = fine_to_coarse_assignment(freq_resolved, fine_freqs)
    k_seg = _counts(cg_assignment, cg_freqs.shape[0])
    if not np.array_equal(k_seg, cov.n_per_bin):
        raise RuntimeError("bin-mean covariance and the DOF were built on different maps")

    bundle = ReferenceLikelihoodBundle(
        metadata=metadata,
        schema=metadata.schema,
        cov=cov,
        cg_freqs=cg_freqs,
        k_seg=k_seg,
    )

    schema = metadata.schema
    k_seg_jax = jnp.asarray(k_seg, dtype=jnp.float64)

    # ---- L1 explicit-glitch (non-central Wishart) branch (opt-in) ----------
    if glitch_mode is not None and "glitch" in schema.groups:
        if is_single_channel(metadata.channels):
            raise NotImplementedError(
                "L1 explicit-glitch likelihood is multi-channel (XYZ/AET) only; "
                f"got channels={metadata.channels!r}."
            )
        if glitch_mode not in ("exact", "series", "central_augmented"):
            raise ValueError(
                "glitch_mode must be 'exact' (rank-1 Bessel ₀F₁, production), "
                "'series' (rank-2 Schur ₀F̃₁, low-SNR validation), or "
                f"'central_augmented' (C̃=C+M/N fallback); got {glitch_mode!r}"
            )
        from .glitch_link import resolve_glitch_tf_xyz
        from .noncentral_wishart import (
            build_glitch_noncentrality,
            central_augmented_loglikelihood,
            glitch_matched_filter_snr_per_bin,
            noncentral_wishart_loglikelihood,
        )
        from ..simulator.glitch import channel_basis_mat_for
        from ..simulator.templates import resolve_t_arm_seconds

        # Which MOSA's transfer builds M_cg. `None` => the legacy link-12
        # equal-arm closed form (bit-identical to the chains already on disk);
        # otherwise the (3, n_fine) column of the general unequal-arm transfer,
        # so a `muratore_shapelet_general` run (one glitch, any MOSA, keplerian
        # arms) gets a matching likelihood. Refuses n_max > 1 and ambiguous
        # locations. See reference/glitch_link.py.
        tf_xyz, resolved_mosa, tf_provenance = resolve_glitch_tf_xyz(
            metadata, cov.models, fine_freqs, mosa_id=glitch_mosa,
        )
        _logger.info(
            "L1 glitch non-centrality transfer: %s (family=%r, mode=%r)",
            tf_provenance, getattr(metadata.glitch, "family", None), glitch_mode,
        )

        idx_log_dv = schema.index_of("log_dv")
        idx_log_beta = schema.index_of("log_beta")
        spec_beta = schema.specs[idx_log_beta]
        m_cg_fn, _lbg, _pg = build_glitch_noncentrality(
            fine_freqs, cg_assignment, cg_freqs.shape[0],
            T_arm=(resolve_t_arm_seconds(metadata.orbits) if tf_xyz is None else None),
            tf_xyz=tf_xyz,
            channel_basis_mat=channel_basis_mat_for(metadata.channels),
            t_obs=float(metadata.freq.t_obs_seconds),
            beta_low=10.0 ** float(spec_beta.low),
            beta_high=10.0 ** float(spec_beta.high),
            n_beta=int(glitch_n_beta),
        )
        _method = "bessel" if glitch_mode == "exact" else "series"
        _kmax = int(glitch_k_max)

        def loglikelihood(theta: Any, x_obs_raw: Any) -> Any:
            """L1 non-central Wishart loglik (glitch `log_dv`, `log_beta` in θ)."""
            C_full = cov(theta)                              # (n_cg, 3, 3) complex
            M_cg = m_cg_fn(theta[idx_log_dv], theta[idx_log_beta])  # (n_cg, 3, 3)
            A = k_seg_jax[:, None, None] * x_obs_raw         # A_cg = N_cg · S_hat
            if glitch_mode == "central_augmented":
                return central_augmented_loglikelihood(C_full, A, k_seg_jax, M_cg)
            return noncentral_wishart_loglikelihood(
                C_full, A, k_seg_jax, M_cg, method=_method, k_max=_kmax,
            )

        def glitch_snr_fn(theta: Any) -> Any:
            """theta (with the glitch group) -> (n_cg,) per-bin glitch
            matched-filter SNR^2.

            Reuses the SAME C_full + M_cg the likelihood builds, so
            `sqrt(sum(glitch_snr_fn(theta)))` is the exact SNR the L1 penalty
            `-tr(C^{-1} M)` measures. Diagnostic-only (obs-ensemble readout).
            """
            C_full = cov(theta)
            M_cg = m_cg_fn(theta[idx_log_dv], theta[idx_log_beta])
            return glitch_matched_filter_snr_per_bin(C_full, M_cg)

        bundle.glitch_snr_fn = glitch_snr_fn
        return loglikelihood, bundle

    if is_single_channel(metadata.channels):
        ch_idx = int(channel_index(metadata.channels))

        def loglikelihood(theta: Any, x_obs_raw: Any) -> Any:
            """Whittle/Gamma loglikelihood on coarse grid (single-channel).

            x_obs_raw is `(n_cg,)` log10 periodogram (simulator output for
            single-channel modes). Converted to linear here. Equivalent to
            Wishart with p=1 on the (n_cg, 1, 1) sample covariance matrix.
            """
            C_full = cov(theta)                              # (n_cg, 3, 3) complex
            S = jnp.maximum(jnp.real(C_full[:, ch_idx, ch_idx]), 1e-100)
            P_obs = jnp.power(10.0, jnp.asarray(x_obs_raw, dtype=jnp.float64))
            return jnp.sum(k_seg_jax * (-jnp.log(S) - P_obs / S))
    else:
        from backgrounds.analysis import wishart_loglikelihood

        # `reference.blocks` restricts the likelihood to a subset of the
        # 3 channels, as a list of index blocks. One complex central Wishart of
        # dimension p = len(block) per block, log-liks SUMMED. See
        # `core/metadata.ReferenceConfig`.
        #
        #   None / ((0,1,2),) -> the full 3x3 via backgrounds
        #   ((0,),)           -> p=1 on A = the Whittle-gamma likelihood
        #   ((0,),(1,),(2,))  -> the deliberately MISSPECIFIED diagonal analysis
        #                        (the three AET autos are NOT independent)
        #
        # The SAME index list slices both C(theta) and the observation, so they
        # cannot desync, which is the reason this is one code path and not a
        # per-rung likelihood.
        blocks = getattr(metadata.reference, "blocks", None)
        _full = ((0, 1, 2),)
        use_blocks = blocks is not None and tuple(blocks) != _full
        bundle.reference_blocks = None if blocks is None else tuple(blocks)

        if not use_blocks:
            def loglikelihood(theta: Any, x_obs_raw: Any) -> Any:
                """Full multi-channel Wishart loglikelihood on coarse grid.

                x_obs_raw is `(n_cg, 3, 3)` complex sample covariance (the
                simulator's multi-channel output, before any log10 transform).
                """
                C_full = cov(theta)                          # (n_cg, 3, 3) complex
                return wishart_loglikelihood(C_full, x_obs_raw, k_seg_jax)
        else:
            _blocks = tuple(tuple(int(i) for i in b) for b in blocks)
            _idx = tuple(jnp.asarray(b, dtype=jnp.int32) for b in _blocks)
            _logger.info(
                "reference likelihood restricted to channel blocks %s "
                "(p = %s per block) out of the stored 3x3",
                _blocks, [len(b) for b in _blocks],
            )

            def loglikelihood(theta: Any, x_obs_raw: Any) -> Any:
                """Central complex Wishart on a SUBSET of the channel matrix.

                Same convention as `backgrounds.analysis.wishart_loglikelihood`,
                `-sum_j k_j (tr(C^-1 S) + log det C)`, applied per block and
                summed. At p = 1 that reduces exactly to the single-channel
                Whittle/gamma form `sum_j k_j (-log C - S/C)` above, which is why
                the A rung needs no separate likelihood.
                """
                C_full = cov(theta)                          # (n_cg, 3, 3) complex
                S_full = jnp.asarray(x_obs_raw)
                total = jnp.asarray(0.0, dtype=jnp.float64)
                for ii, blk in zip(_idx, _blocks):
                    Cb = C_full[:, ii, :][:, :, ii]          # (n_cg, p, p)
                    Sb = S_full[:, ii, :][:, :, ii]
                    if len(blk) == 1:
                        # Scalar form, kept separate so it is EXACTLY the p=1
                        # branch and not a 1x1 solve/slogdet with its own floor.
                        c = jnp.maximum(jnp.real(Cb[:, 0, 0]), 1e-100)
                        s = jnp.real(Sb[:, 0, 0])
                        total = total + jnp.sum(k_seg_jax * (-jnp.log(c) - s / c))
                    else:
                        total = total + wishart_loglikelihood(Cb, Sb, k_seg_jax)
                return total

    return loglikelihood, bundle


def build_force_loglikelihood(
    metadata: SimulationMetadata,
    orbits_root: str | Path,
    x_obs_raw: np.ndarray,
) -> Callable[[Any], Any]:
    """PAUSED (2026-11-06): the guidance force for inference.guided_flow
    (likelihood-correction thread); last used by run29 and runs 43/44 (2026-07);
    known issues: none recorded; resume: with inference/guided_flow.py. See
    DEPRECATED.md.

    HESSIAN-SAFE twin of the central Wishart loglik, for GUIDANCE FORCES.

    The production closure's second derivative overflows f64: LISA PSD entries
    are O(1e-40), so det(C) ~ 1e-120 and the cofactor inverse's SECOND
    derivative carries 1/det^3 ~ 1e360 -> inf -> NaN (the first derivative, at
    1/det^2 ~ 1e240, still fits, which is why gradient checks pass). This twin
    rescales per bin by a THETA-INDEPENDENT scale s_f (mean auto-power of the
    OBSERVED sample covariance): tr(C^-1 A) is invariant and log det shifts by
    a theta-independent constant, so the GRADIENT FIELD is identical to the
    production likelihood's (up to rounding) while every derivative order stays
    in range.

    Use ONLY as `target_logpdf` for `inference.guided_flow` (the constant
    offset makes the VALUE unsuitable for evidences); IS weights must keep the
    exact `build_reference_loglikelihood` closure. Multi-channel only; the
    observation is baked in: the returned closure is `theta -> logL + const`.
    """
    import jax.numpy as jnp

    from backgrounds.utils import multiple_dot, sym_matrix_inv

    if is_single_channel(metadata.channels):
        raise NotImplementedError("force loglik twin is multi-channel (XYZ/AET) only.")
    _, bundle = build_reference_loglikelihood(metadata, orbits_root, likelihood="background")
    k_seg_jax = jnp.asarray(bundle.k_seg, dtype=jnp.float64)
    cov = bundle.cov

    x_j = jnp.asarray(x_obs_raw)
    s = jnp.maximum(jnp.mean(jnp.real(jnp.einsum("fii->fi", x_j)), axis=1), 1e-300)
    A_s = x_j / s[:, None, None]

    def loglik_force(theta: Any) -> Any:
        C = cov(theta)
        C_s = C / s[:, None, None]
        inv, det = sym_matrix_inv(C_s)
        eps = multiple_dot(inv, A_s)
        return -jnp.real(jnp.sum(
            k_seg_jax * (jnp.trace(eps, axis1=1, axis2=2) + jnp.log(det))
        ))

    return loglik_force
