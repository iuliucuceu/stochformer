"""JAX hot-path helpers for evaluating noise + signal covariances per sample.

The actual backgrounds noise models (spline or analytic) and the
`GeneralSignalModel` live in `SimulatorModels` (templates.py). They are
JAX-friendly thanks to interpax, and `compute_covariances(theta)` can be
called inside jit/vmap.

Here we centralise:

- `split_theta(schema, theta)`: break a full theta vector into (galactic,
  oms, tm) groups using the ParameterSchema index groups.
- `schema_to_bg_noise_thetas(schema, theta)`: convert the schema's noise
  parameters to backgrounds theta (including the per-link forms).
- `compute_total_covariance(models, theta, signal_response_ref,
  galaxy_psd_ref, schema)`: evaluate C_total(f, 3, 3) for one sample.
  Grid-agnostic: uses whatever frequency grid `models.freqs` was constructed
  against (fine for the simulator hot path, coarse for the reference-posterior
  likelihood). Cold-path callers can invoke this directly; hot-path vmaps it
  over a batch axis.

`signal_response_ref` and `galaxy_psd_ref` are cold-path precomputes
(`precompute_signal_response` below) that let us reuse `GeneralSignalModel`'s
TDI response with our own 3-parameter Cornish-Robson evaluation (backgrounds'
Galaxy exposes only a 1-parameter amplitude).
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from ..core.parameters import ParameterSchema
from .cosmo import DEFAULT_F_REF as DEFAULT_COSMO_F_REF
from .galaxy import DEFAULT_ALPHA, DEFAULT_FR2, galactic_psd_from_theta_jax


_AMP_FLOOR: float = 1e-3
"""Lower clip on linear noise amplitude before the log10 conversion to
backgrounds theta. Stochastic's `[0, 25]` / `[0, 6]` priors include
`amp = 0` (PSD = 0, log10 → −∞); we clip to `1e-3 × fiducial` so the
downstream Cholesky sees a finite-but-tiny PSD. Lost prior mass below the
clip is `1e-3 / 25 ≈ 4e-5` for OMS and `1e-3 / 6 ≈ 2e-4` for TM —
negligible, and the model can't physically distinguish those amplitudes
from each other anyway."""


def _linear_amp_to_bg_theta(amp_linear: Any, fiducial: float, jax_mode: bool) -> Any:
    """Convert schema's linear amplitude to backgrounds' log10 multiplier.

    Math: backgrounds' analytic compute_covariances does
    `PSD = 10**theta_bg × asd² × ...`, with our `asd = LISA spec` (i.e.
    fiducial linear amp). To produce stochastic's `PSD ∝ a_linear² × ...`
    we set `theta_bg = 2 * log10(a_linear / fiducial)`. At `a_linear =
    fiducial` (default reference) `theta_bg = 0`, so the reference PSD is
    LISA spec.

    `amp_linear` is clipped from below to `_AMP_FLOOR` to avoid
    `log10(0) = -∞`.
    """
    if jax_mode:
        import jax.numpy as jnp
        a = jnp.maximum(amp_linear, _AMP_FLOOR)
        return 2.0 * jnp.log10(a / fiducial)
    a = np.maximum(np.asarray(amp_linear), _AMP_FLOOR)
    return 2.0 * np.log10(a / fiducial)


def schema_to_bg_noise_thetas(
    schema: ParameterSchema,
    theta: np.ndarray | Any,
    *,
    jax_mode: bool = True,
    perlink_latents: np.ndarray | Any | None = None,
) -> Tuple[Any, Any, Any]:
    """Split theta and convert each noise sub-vector to backgrounds theta.

    Returns `(theta_gal, theta_oms_bg, theta_tm_bg)`:

      - `theta_gal` is unchanged (consumed by our own JAX Cornish-Robson,
        not backgrounds).
      - For spline mode, `theta_*_bg` is the spline coefficient vector
        passed to backgrounds untouched (backgrounds Spline interprets
        them directly as log-deviations on `ref_psd_func`).
      - For analytic mode, `theta_*_bg = 2 * log10(a_linear / fiducial)`,
        the linear-amplitude → log10-multiplier conversion above.

    All callers that hand a noise theta to `models.noise_*.compute_covariances`
    should route through this helper so the linear-amplitude convention
    stays consistent across the hot path, the SNR helper, and the
    Wishart reference posterior.
    """
    ####################################################################
    ###  PER-LINK NOISE                                              ###
    ###  Two extra shapes are produced here, and only here:          ###
    ###    Model A  theta_*_bg -> (6,)              per-link log10   ###
    ###    Model B  theta_*_bg -> (6, n_coeffs)     per-link knots   ###
    ###  backgrounds dispatches on exactly these shapes.             ###
    ####################################################################
    from ..core.parameters import has_perlink_group

    if has_perlink_group(schema):
        return _schema_to_bg_noise_thetas_perlink(
            schema, theta, jax_mode=jax_mode, perlink_latents=perlink_latents,
        )
    if perlink_latents is not None:
        raise ValueError(
            "perlink_latents was passed but the schema has no per-link group."
        )
    ####################################################################

    from .templates import LISA_OMS_FIDUCIAL_LINEAR, LISA_TM_FIDUCIAL_LINEAR

    theta_gal, theta_oms, theta_tm = split_theta(schema, theta)

    if "inst_oms_analytic" in schema.groups:
        theta_oms_bg = _linear_amp_to_bg_theta(
            theta_oms, LISA_OMS_FIDUCIAL_LINEAR, jax_mode=jax_mode,
        )
    else:
        theta_oms_bg = theta_oms

    if "inst_tm_analytic" in schema.groups:
        theta_tm_bg = _linear_amp_to_bg_theta(
            theta_tm, LISA_TM_FIDUCIAL_LINEAR, jax_mode=jax_mode,
        )
    else:
        theta_tm_bg = theta_tm

    return theta_gal, theta_oms_bg, theta_tm_bg


########################################################################
########################################################################
###  PER-LINK NOISE                                                  ###
########################################################################
########################################################################

def perlink_link_offsets(
    schema: ParameterSchema,
    theta: np.ndarray | Any,
    component: str,
    perlink_latents: np.ndarray | Any | None,
    *,
    jax_mode: bool = True,
) -> Any:
    """`(..., 6)` per-link log-level offsets for one component of MODEL B.

    The one place the gauge and the TM arm restriction are applied, so the
    simulator, the reference likelihood, the SNR helpers and the checks cannot
    disagree about them:

        ungauged   e = theta_block                          (six offsets)
        gauged     e = B_theta @ theta_block                (five contrasts)
        arm TM     e = B_theta @ theta_block + B_lat @ d    (two + three latent)

    `perlink_latents` is `(..., 3)`. **`None` means the latent contrasts are
    ZERO**, which is deliberate and is the model the classical reference uses:
    the arm-antisymmetric directions are pinned rather than marginalised, a
    small approximation to the reference posterior. The SIMULATOR must never
    rely on that default,
    and `simulate.py` raises rather than let it through silently.
    """
    from ..core.parameters import (
        PERLINK_MOSAS, perlink_indices, perlink_latent_names,
        perlink_link_offsets_matrix,
    )

    xp = _xp(jax_mode)
    idx = list(perlink_indices(schema, component))
    if not idx:
        raise KeyError(f"Schema has no per-link {component.upper()} group.")
    block = theta[..., idx]
    B_theta, B_lat = perlink_link_offsets_matrix(schema, component)
    if B_lat is None and B_theta.shape[0] == B_theta.shape[1] == len(PERLINK_MOSAS):
        return block                                   # ungauged: already the offsets
    e = block @ xp.asarray(B_theta.T)
    if B_lat is not None:
        n_lat = B_lat.shape[1]
        if perlink_latents is None:
            zeros = xp.zeros(block.shape[:-1] + (n_lat,), dtype=block.dtype)
            lat = zeros
        else:
            lat = perlink_latents
            if lat.shape[-1] != n_lat:
                raise ValueError(
                    f"perlink_latents has trailing dimension {lat.shape[-1]}, "
                    f"expected {n_lat} ({list(perlink_latent_names(schema))})."
                )
        e = e + lat @ xp.asarray(B_lat.T)
    return e


def perlink_shared_and_weights(
    schema: ParameterSchema,
    theta: np.ndarray | Any,
    *,
    jax_mode: bool = True,
    perlink_latents: np.ndarray | Any | None = None,
) -> Tuple[Any, Tuple[Any, Any], Tuple[Any, Any]]:
    """`(theta_gal, (theta_shared_oms, w_oms), (theta_shared_tm, w_tm))`.

    The SEPARABLE form of the two per-link models, and the one the hot path
    uses. Both models factor as `S_k(f) = w_k * S(f; theta_shared)` with `w_k`
    independent of frequency:

      MODEL A  `S_k(f) = (a_k / a_fid)^2 * S_ref(f)`
               -> `theta_shared = 0` (backgrounds' log10 multiplier at the
                  fiducial), `w_k = (a_k / a_fid)^2`.

      MODEL B  `log S_k(f) = log S_ref(f) + spline(f; c) + e_k`
               -> `theta_shared = c` (the shared knots), `w_k = exp(e_k)`,
                  exact because the spline is affine-equivariant in its
                  coefficients.

    Why not just build the per-link theta and use the general contraction:
    memory. The general path carries a `(..., nf, 6)` per-link PSD and an
    `(..., nf, 9)` contraction result that the equal-link path never pays. The
    saving shows under `jax.jit`; in eager dispatch both paths peak at the same
    memory.

    Do not size a chunk from `compiled.memory_analysis()` at a small batch:
    neither the per-link ratio nor the per-sample scale carries over to a
    production-size batch.

    `_schema_to_bg_noise_thetas_perlink` below builds the explicit per-link
    theta; it is the general fallback and the equivalence reference.
    """
    from ..core.parameters import PERLINK_MOSAS, perlink_indices, perlink_kind
    from .templates import LISA_OMS_FIDUCIAL_LINEAR, LISA_TM_FIDUCIAL_LINEAR

    assert_perlink_mosa_order()
    xp = _xp(jax_mode)

    gal = schema.indices_of_group("galactic")
    if not gal:
        raise KeyError("Schema has no 'galactic' group — expected 3 Cornish-Robson params.")
    theta_gal = theta[..., list(gal)]

    kind = perlink_kind(schema)
    fiducials = {"oms": LISA_OMS_FIDUCIAL_LINEAR, "tm": LISA_TM_FIDUCIAL_LINEAR}

    out = []
    for comp in ("oms", "tm"):
        idx = list(perlink_indices(schema, comp))
        if kind == "analytic":
            if len(idx) != len(PERLINK_MOSAS):
                raise KeyError(
                    f"Schema has {len(idx)} per-link {comp.upper()} parameters, "
                    f"expected {len(PERLINK_MOSAS)} (one per MOSA)."
                )
            # S_k = 10**(2 log10(a_k / fid)) * S_ref = (a_k / fid)^2 * S_ref.
            # Same _AMP_FLOOR clip as the single-amplitude conversion.
            a = xp.maximum(theta[..., idx], _AMP_FLOOR)
            out.append((0.0, (a / fiducials[comp]) ** 2))
        else:
            per_link = perlink_link_offsets(
                schema, theta, comp, perlink_latents, jax_mode=jax_mode
            )
            knots_idx = list(schema.indices_of_group(f"inst_{comp}_spline"))
            if not knots_idx:
                raise KeyError(
                    f"Per-link kind 'spline_offsets' needs the shared "
                    f"'inst_{comp}_spline' knots, which this schema lacks."
                )
            out.append((theta[..., knots_idx], xp.exp(per_link)))

    return theta_gal, out[0], out[1]


def _xp(jax_mode: bool):
    if jax_mode:
        import jax.numpy as jnp
        return jnp
    return np


def _schema_to_bg_noise_thetas_perlink(
    schema: ParameterSchema,
    theta: np.ndarray | Any,
    *,
    jax_mode: bool = True,
    perlink_latents: np.ndarray | Any | None = None,
) -> Tuple[Any, Any, Any]:
    """`schema_to_bg_noise_thetas` for the two per-link schemas.

    MODEL A (`perlink_kind == "analytic"`). The schema carries six linear
    amplitudes per component and NO `inst_*_analytic` group. Each is converted
    with the same `2 log10(a / fiducial)` rule as the single-amplitude model,
    giving a `(6,)` backgrounds theta.

    MODEL B (`perlink_kind == "spline_offsets"`). The schema carries the shared
    spline knots plus six log-level offsets per component, and

        log S_k(f) = log S_ref(f) + spline(f; c) + e_k

    is realised as `theta_bg = c[None, :] + e[:, None]`, a `(6, n_coeffs)`
    array. Exact, because the spline is affine-equivariant in its coefficients:
    adding a constant to every knot shifts the curve by that constant. This is
    the same identity `simulate_segmented.block_thetas_jax` uses for the
    per-block levels, so the two compose additively without either knowing
    about the other.

    Link ordering is `PERLINK_MOSAS`, checked against backgrounds here rather
    than assumed, because `backgrounds.noise.MOSAS` is the same six labels in a
    different order and a silent permutation of two links is otherwise
    invisible.
    """
    from ..core.parameters import PERLINK_MOSAS, perlink_indices, perlink_kind
    from .templates import LISA_OMS_FIDUCIAL_LINEAR, LISA_TM_FIDUCIAL_LINEAR

    assert_perlink_mosa_order()

    gal = schema.indices_of_group("galactic")
    if not gal:
        raise KeyError("Schema has no 'galactic' group — expected 3 Cornish-Robson params.")
    theta_gal = theta[..., list(gal)]

    kind = perlink_kind(schema)
    fiducials = {"oms": LISA_OMS_FIDUCIAL_LINEAR, "tm": LISA_TM_FIDUCIAL_LINEAR}

    out = []
    for comp in ("oms", "tm"):
        idx = list(perlink_indices(schema, comp))
        if kind == "analytic":
            if len(idx) != len(PERLINK_MOSAS):
                raise KeyError(
                    f"Schema has {len(idx)} per-link {comp.upper()} parameters, "
                    f"expected {len(PERLINK_MOSAS)} (one per MOSA). Build it with "
                    "`with_perlink_group`."
                )
            out.append(
                _linear_amp_to_bg_theta(theta[..., idx], fiducials[comp], jax_mode=jax_mode)
            )
            continue

        per_link = perlink_link_offsets(
            schema, theta, comp, perlink_latents, jax_mode=jax_mode
        )                                               # (..., 6)

        # Model B: shared knots + per-link offsets.
        knots_idx = list(schema.indices_of_group(f"inst_{comp}_spline"))
        if not knots_idx:
            raise KeyError(
                f"Per-link kind 'spline_offsets' needs the shared "
                f"'inst_{comp}_spline' knots, which this schema does not have."
            )
        coeffs = theta[..., knots_idx]                  # (n_coeffs,)
        if jax_mode:
            import jax.numpy as jnp
            out.append(jnp.asarray(coeffs)[..., None, :] + jnp.asarray(per_link)[..., :, None])
        else:
            out.append(np.asarray(coeffs)[..., None, :] + np.asarray(per_link)[..., :, None])

    return theta_gal, out[0], out[1]


def assert_perlink_mosa_order() -> None:
    """Fail loudly if our link ordering has drifted from backgrounds'.

    `PERLINK_MOSAS` must equal `backgrounds.tdi.mosa_order`, the COLUMN order
    of the TDI transfer matrices, so that per-link index k lines up with link
    k. `backgrounds.noise.MOSAS` is the same six labels with the last two
    swapped and must never be used for this. Mirrors
    `glitch_general_link.assert_mosa_order`.
    """
    from backgrounds import tdi as bg_tdi

    from ..core.parameters import PERLINK_MOSAS

    bg_order = tuple(str(m) for m in bg_tdi.mosa_order)
    if bg_order != tuple(PERLINK_MOSAS):
        raise RuntimeError(
            "backgrounds.tdi.mosa_order has changed under the per-link noise "
            f"model: expected {tuple(PERLINK_MOSAS)}, got {bg_order}. Per-link "
            "amplitudes are ordered by it and would be silently permuted."
        )


########################################################################
###  END PER-LINK NOISE                                              ###
########################################################################


def split_theta(
    schema: ParameterSchema,
    theta: np.ndarray | Any,
) -> Tuple[Any, Any, Any]:
    """Return (theta_galactic, theta_oms, theta_tm) views from a full theta.

    Works on a 1D numpy/jax array (single sample) or a 2D array with leading
    batch axis. Looks up the noise groups by suffix so it works whether the
    schema was built with `noise_kind="spline"` (by default 5 OMS + 5 TM
    coefficients in groups `inst_oms_spline` / `inst_tm_spline`) or with
    `"analytic"` (1 OMS + 1 TM linear amplitude in groups `inst_oms_analytic` /
    `inst_tm_analytic`). The downstream
    `models.noise_oms.compute_covariances(theta_oms)` honours both shapes
    (after `schema_to_bg_noise_thetas` converts the analytic amplitudes)
    because backgrounds' Spline / Analytic noise models share the
    `GeneralNoiseModel` interface.
    """
    gal = schema.indices_of_group("galactic")
    if not gal:
        raise KeyError("Schema has no 'galactic' group — expected 3 Cornish-Robson params.")

    oms = (
        schema.indices_of_group("inst_oms_spline")
        or schema.indices_of_group("inst_oms_analytic")
    )
    tm = (
        schema.indices_of_group("inst_tm_spline")
        or schema.indices_of_group("inst_tm_analytic")
    )
    if not oms:
        raise KeyError(
            "Schema has no 'inst_oms_spline' or 'inst_oms_analytic' group — "
            "OMS instrumental-noise parameters must live in one of the two."
        )
    if not tm:
        raise KeyError(
            "Schema has no 'inst_tm_spline' or 'inst_tm_analytic' group — "
            "TM instrumental-noise parameters must live in one of the two."
        )

    gal_arr = theta[..., list(gal)]
    oms_arr = theta[..., list(oms)]
    tm_arr = theta[..., list(tm)]
    return gal_arr, oms_arr, tm_arr


def compute_total_covariance(
    models: Any,
    theta: np.ndarray | Any,
    signal_response_ref: np.ndarray | Any,
    galaxy_psd_ref: np.ndarray | Any,  # noqa: ARG001  (kept for API stability)
    schema: ParameterSchema,
    alpha: float = DEFAULT_ALPHA,
    fr2: float = DEFAULT_FR2,
    cosmo_f_ref: float = DEFAULT_COSMO_F_REF,
    jax_mode: bool = True,
    perlink_latents: np.ndarray | Any | None = None,
) -> Any:
    """Return C_total(nf, 3, 3) for a single theta on `models.freqs`.

    `perlink_latents` carries the per-link coordinates an arm-grouped per-link
    schema draws but does not infer (`core.parameters.perlink_latent_names`).
    The default `None` means ZERO, i.e. the arm-antisymmetric TM directions
    pinned rather than marginalised, which is exactly the model the classical
    reference is meant to use; the simulator passes them explicitly.

    This is the single covariance assembler shared by BOTH the simulator hot
    path (fine grid) and the reference Wishart likelihood (coarse grid), so the
    two can never drift apart. It is an additive registry of **covariance
    contributions** keyed by schema group:

      C_oms(f, 3, 3)    = models.noise_oms.compute_covariances(theta_oms)   [always]
      C_tm(f, 3, 3)     = models.noise_tm.compute_covariances(theta_tm)     [always]
      C_galaxy(f, 3, 3) = signal_response_ref · S_gal(f, theta_gal; α, fr2)  [group 'galactic']
      C_cosmo(f, 3, 3)  = signal_response_ref · S_cosmo(f, theta_cosmo; f_ref) [group 'cosmo', OPT-IN]
      C_total           = C_oms + C_tm + C_galaxy [+ C_cosmo]

    The cosmo term is added ONLY when the schema carries a `cosmo` group. The
    cosmo background is isotropic, so it reuses the galaxy's precomputed
    `signal_response_ref` (`g_mat`, the pure TDI response per unit strain PSD;
    see `precompute_signal_response`).

    NOTE: the glitch is NOT a covariance contribution. It enters as a
    deterministic MEAN (the simulator adds its δz, like the MBHB's, before the
    periodogram) and, in the reference likelihood, as the non-centrality matrix
    `M_cg` of a non-central Wishart (see `reference/noncentral_wishart.py`).
    C_total is therefore the same with or without glitches.

    `alpha`, `fr2` are the run's fixed galaxy shape (`metadata.galaxy`; the
    backgrounds Galaxy built in `templates.make_noise_signal_models` carries the
    same values). `cosmo_f_ref` is the fixed reference frequency of the cosmo
    power law (CosmoConfig.f_ref); it is unused unless a `cosmo` group is
    present.

    With `jax_mode=False` the galaxy and cosmo terms are evaluated in numpy for
    cold-path use (reference-posterior MCMC, debugging, etc.); that branch takes
    a single 1-D theta.
    """
    ####################################################################
    ###  PER-LINK NOISE                                              ###
    ###  Separable fast path: both per-link models factor as         ###
    ###  `S_k(f) = w_k S(f)`, so the contraction can write straight  ###
    ###  into the (nf, 3, 3) output instead of carrying a per-link   ###
    ###  PSD and a same-size intermediate. Equivalent to the general ###
    ###  path (pinned by backgrounds' tests/test_noises.py). The     ###
    ###  memory saving shows under jit, not in eager dispatch.       ###
    ####################################################################
    from ..core.parameters import has_perlink_group

    if has_perlink_group(schema):
        theta_gal, (ts_oms, w_oms), (ts_tm, w_tm) = perlink_shared_and_weights(
            schema, theta, jax_mode=jax_mode, perlink_latents=perlink_latents,
        )
        C_oms = models.noise_oms.compute_covariances_separable(ts_oms, w_oms)
        C_tm = models.noise_tm.compute_covariances_separable(ts_tm, w_tm)
    else:
        theta_gal, theta_oms_bg, theta_tm_bg = schema_to_bg_noise_thetas(
            schema, theta, jax_mode=jax_mode, perlink_latents=perlink_latents,
        )
        C_oms = models.noise_oms.compute_covariances(theta_oms_bg)
        C_tm = models.noise_tm.compute_covariances(theta_tm_bg)
    ####################################################################

    has_cosmo = "cosmo" in schema.groups
    cosmo_idx = list(schema.indices_of_group("cosmo")) if has_cosmo else []

    if jax_mode:
        import jax.numpy as jnp
        freqs = jnp.asarray(models.freqs)
        S_gal = galactic_psd_from_theta_jax(freqs, theta_gal, alpha=alpha, fr2=fr2)
        C = C_oms + C_tm + signal_response_ref * S_gal[:, None, None]
        if has_cosmo:
            from .cosmo import cosmo_psd_from_theta_jax
            theta_cosmo = theta[..., cosmo_idx]
            S_cosmo = cosmo_psd_from_theta_jax(freqs, theta_cosmo, f_ref=cosmo_f_ref)
            C = C + signal_response_ref * S_cosmo[:, None, None]
        return C

    # Numpy cold path
    from .galaxy import cornish_robson_psd_numpy
    freqs = np.asarray(models.freqs)
    log_A, log_fr1, log_frk = float(theta_gal[0]), float(theta_gal[1]), float(theta_gal[2])
    S_gal = cornish_robson_psd_numpy(
        freqs,
        10.0 ** log_A, 10.0 ** log_fr1, 10.0 ** log_frk,
        alpha=alpha, fr2=fr2,
    )
    C = np.asarray(C_oms) + np.asarray(C_tm) + np.asarray(signal_response_ref) * S_gal[:, None, None]
    if has_cosmo:
        from .cosmo import cosmo_psd_numpy
        theta_np = np.asarray(theta)
        log10_omega_c = float(theta_np[..., cosmo_idx[0]])
        n_t_c = float(theta_np[..., cosmo_idx[1]])
        S_cosmo = cosmo_psd_numpy(freqs, log10_omega_c, n_t_c, f_ref=cosmo_f_ref)
        C = C + np.asarray(signal_response_ref) * S_cosmo[:, None, None]
    return C


def precompute_signal_response(
    models: Any,
) -> Tuple[Any, Any]:
    """Cold-path precompute of the isotropic TDI response, reused by all signals.

    Returns (signal_response_ref, galaxy_psd_ref), both numpy arrays:
        signal_response_ref : (nf, 3, 3) complex, `R(f) = g_mat`, the pure
                              per-strain-PSD isotropic TDI response (θ-independent)
        galaxy_psd_ref      : (nf,), galaxy.psd(f) (vestigial;
                              `compute_total_covariance` recomputes the galaxy PSD)

    `nf == models.freqs.shape[0]`: fine grid for the simulator hot path,
    coarse grid for the reference-posterior likelihood. Grid-agnostic.

    R is the backgrounds `GeneralSignalModel.g_mat` (the `compute_tdi_kernel`
    response matrix), so for ANY isotropic strain PSD `S(f)` the TDI covariance
    is `C = g_mat · S(f)`, exactly what both the galaxy and the cosmo
    contribution need (see `compute_total_covariance`, `simulator/cosmo.py`).

    Why `g_mat` and not the ratio `R = C_galaxy(θ=0)/galaxy.psd`: `galaxy.psd`
    UNDERFLOWS to 0.0 in float64 at high f (the tanh+exp galaxy cutoff), so
    there `C_galaxy(0) = g_mat·0 = 0` and `R = 0/floor = 0`, which zeroes the
    response (hence any non-galaxy signal, e.g. cosmo) above ~1.6e-2 Hz.
    `g_mat` is well-conditioned across the band (no underflow) and equals the
    ratio wherever galaxy.psd > 0. The ratio survives only as the fallback
    below (no `g_mat`, or an unexpected shape), artefact included.
    """
    galaxy = getattr(models.signal_model, "_simreturn_galaxy", None)
    if galaxy is None:
        from backgrounds import signal as bgs
        galaxy = bgs.Galaxy()
    galaxy_psd_ref = np.asarray(galaxy.psd(np.asarray(models.freqs)), dtype=np.float64)

    g_mat = getattr(models.signal_model, "g_mat", None)
    if g_mat is not None:
        R = np.asarray(g_mat)
        if R.ndim == 3 and R.shape[-2:] == (3, 3):
            return R.astype(np.complex128), galaxy_psd_ref

    # Fallback (no g_mat / unexpected shape, e.g. time-resolved): the ratio
    # with the divide-by-zero floor (it carries the high-f cutoff artefact).
    C_ref = np.asarray(models.signal_model.compute_covariances(0.0))  # (nf, 3, 3) complex
    safe = np.maximum(galaxy_psd_ref, 1e-100)
    return (C_ref / safe[:, None, None]).astype(np.complex128), galaxy_psd_ref
