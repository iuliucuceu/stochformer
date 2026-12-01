"""Per-coarse-bin expected SNR helpers (cold path; for viz + diagnostics).

For the ctx-based simulator: SNR²_j = N_j · (S_signal(f_j) / S_tot(f_j))² with N_j =
`ctx.n_fine_per_cg`, the simulator's count of fine bins per coarse bin.

Two flavours:

- `compute_expected_snr(theta, ctx)`: theory only. Builds C_signal from
  the Cornish-Robson galaxy PSD times the precomputed TDI response; builds
  C_noise from the backgrounds noise models (spline or analytic) at
  theta_noise; returns per-coarse-bin SNR contributions and total.

- `simulate_expected_snr_per_bin(theta, ctx, rng)`: the same, plus one
  realisation drawn through the simulator hot path, to visualise the
  fluctuation around the PSD.

The MBHB transient SNR helpers below follow their own convention block.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _coarse_grain_cov(C_fine: np.ndarray, ctx: Any) -> np.ndarray:
    """Coarse-grain a (nf_fine, 3, 3) covariance onto ctx.cg_freqs.

    Mean over the fine bins in each coarse bin (`coarse_grain_linear`).
    """
    from .coarse_grain import coarse_grain_linear

    fine_freqs = np.asarray(ctx.fine_freqs)
    out = np.zeros((ctx.cg_freqs.shape[0], 3, 3), dtype=np.complex128)
    C_fine_np = np.asarray(C_fine)
    for i in range(3):
        for j in range(3):
            out[:, i, j] = coarse_grain_linear(
                fine_freqs, C_fine_np[:, i, j], ctx.cg_freqs
            )
    return out


def _compute_noise_signal_covariances(theta: np.ndarray, ctx: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return (C_noise_fine, C_signal_fine) shape (nf_fine, 3, 3) each.

    Noise: the context's backgrounds OMS + TM models (spline or analytic).
    Signal: the numpy Cornish-Robson PSD with ctx.galaxy_alpha /
    ctx.galaxy_fr2 times the precomputed TDI response.
    """
    from .galaxy import cornish_robson_psd_numpy
    from .noise import schema_to_bg_noise_thetas

    # Numpy cold path: apply the same linear→log10 conversion the hot
    # path uses, so SNR scales correctly for analytic-mode amplitudes.
    theta_gal, theta_oms_bg, theta_tm_bg = schema_to_bg_noise_thetas(
        ctx.schema, theta, jax_mode=False,
    )

    C_oms = np.asarray(ctx.models.noise_oms.compute_covariances(theta_oms_bg))
    C_tm = np.asarray(ctx.models.noise_tm.compute_covariances(theta_tm_bg))
    C_noise_fine = C_oms + C_tm

    log_A, log_fr1, log_frk = (
        float(theta_gal[0]), float(theta_gal[1]), float(theta_gal[2]),
    )
    S_gal_fine = cornish_robson_psd_numpy(
        np.asarray(ctx.fine_freqs),
        10.0 ** log_A, 10.0 ** log_fr1, 10.0 ** log_frk,
        alpha=ctx.galaxy_alpha, fr2=ctx.galaxy_fr2,
    )
    R_signal = np.asarray(ctx.signal_response_ref)  # (nf_fine, 3, 3)
    C_signal_fine = R_signal * S_gal_fine[:, None, None]
    return C_noise_fine, C_signal_fine


def _compute_C_signal_C_noise_cg(theta: np.ndarray, ctx: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return `(C_noise_cg, C_signal_cg)` complex (n_cg, 3, 3) for either ctx type.

    For a `SimulatorContext` (fine grid): evaluate the fine-grid backgrounds
    models, then coarse-grain (`coarse_grain_linear`).
    For a `DirectWishartContext`: evaluate the coarse-grid models directly
    (no fine grid).
    """
    if hasattr(ctx, "cg_models") and hasattr(ctx, "cg_signal_response_ref"):
        # DirectWishartContext path: coarse-grid eval, no fine grid involved.
        from .galaxy import cornish_robson_psd_numpy
        from .noise import schema_to_bg_noise_thetas

        theta_gal, theta_oms_bg, theta_tm_bg = schema_to_bg_noise_thetas(
            ctx.schema, theta, jax_mode=False,
        )
        C_oms = np.asarray(ctx.cg_models.noise_oms.compute_covariances(theta_oms_bg))
        C_tm = np.asarray(ctx.cg_models.noise_tm.compute_covariances(theta_tm_bg))
        C_noise_cg = C_oms + C_tm
        log_A, log_fr1, log_frk = (
            float(theta_gal[0]), float(theta_gal[1]), float(theta_gal[2]),
        )
        S_gal_cg = cornish_robson_psd_numpy(
            np.asarray(ctx.cg_freqs),
            10.0 ** log_A, 10.0 ** log_fr1, 10.0 ** log_frk,
            alpha=ctx.galaxy_alpha, fr2=ctx.galaxy_fr2,
        )
        R_signal_cg = np.asarray(ctx.cg_signal_response_ref)
        C_signal_cg = R_signal_cg * S_gal_cg[:, None, None]
        return C_noise_cg, C_signal_cg

    # SimulatorContext path (fine grid → coarse-grain).
    C_noise_fine, C_signal_fine = _compute_noise_signal_covariances(theta, ctx)
    return _coarse_grain_cov(C_noise_fine, ctx), _coarse_grain_cov(C_signal_fine, ctx)


def compute_expected_snr(
    theta: np.ndarray,
    ctx: Any,
    channel_idx: int = 0,
) -> dict:
    """Per-coarse-bin expected SNR contributions + total.

    SNR²_j = N_j · (C_signal[j, channel, channel] / C_total[j, channel, channel])²

    Works for either context type via `_compute_C_signal_C_noise_cg`. The DOF
    `N_j` is `ctx.n_fine_per_cg` (the simulator's count of fine bins per coarse
    bin) on both paths, the same convention as `reference/wishart.py` and the
    direct-Wishart simulator.

    Returns:
        {
          "snr":          float,                 # sqrt of the sum
          "snr_per_bin":  (n_cg,) float32,       # squared per-bin contributions
          "freqs":        (n_cg,) float32,       # coarse-bin centre freqs
          "C_signal_cg":  (n_cg, 3, 3) complex,  # coarse-grained signal covariance
          "C_noise_cg":   (n_cg, 3, 3) complex,  # coarse-grained noise covariance
          "channel_idx":  int,                   # which channel was used
        }
    """
    theta = np.asarray(theta)
    C_noise_cg, C_signal_cg = _compute_C_signal_C_noise_cg(theta, ctx)

    s = np.real(C_signal_cg[:, channel_idx, channel_idx])
    t = s + np.real(C_noise_cg[:, channel_idx, channel_idx])
    t = np.maximum(t, 1e-100)
    N_j = np.asarray(ctx.n_fine_per_cg, dtype=np.float64)
    snr_sq_per_bin = N_j * (s / t) ** 2
    snr = float(np.sqrt(np.sum(snr_sq_per_bin)))
    return {
        "snr": snr,
        "snr_per_bin": snr_sq_per_bin.astype(np.float32),
        "freqs": ctx.cg_freqs.astype(np.float32),
        "C_signal_cg": C_signal_cg,
        "C_noise_cg": C_noise_cg,
        "channel_idx": int(channel_idx),
    }


def simulate_expected_snr_per_bin(
    theta: np.ndarray,
    ctx: Any,
    rng: Any | None = None,
    channel_idx: int = 0,
) -> dict:
    """Combine the theory SNR with a single realisation from the simulator.

    Returns the `compute_expected_snr(...)` dict plus:
        "x_realisation": the simulator's output for one draw, as float32: the
            (n_cg,) log10 coarse periodogram of a single-channel context
            (`channel_idx` does not select it). Needs a fine-grid
            `SimulatorContext`.
    """
    from .simulate import simulate_batch_jax

    if rng is None:
        import jax
        rng = jax.random.PRNGKey(0)

    result = compute_expected_snr(theta, ctx, channel_idx=channel_idx)

    theta2d = np.asarray(theta, dtype=np.float32)[None, :]
    # "zero": one realisation at a stated theta; the marginalised per-link
    # coordinates are held at the arm-symmetric point (explicit by design).
    x = np.asarray(
        simulate_batch_jax(rng, theta2d, ctx, perlink_latents="zero")
    )[0]  # (n_cg,) for single-channel
    result["x_realisation"] = x.astype(np.float32)
    return result


# ---------------------------------------------------------------------------
# MBHB transient SNR (cold path; diagnostics + the SNR-targeted amplitude draw)
# ---------------------------------------------------------------------------
#
# THE CONVENTION, stated once and enforced by `tests/test_snr_convention.py`.
#
# For a deterministic transient in noise with one-sided PSD `S`, the standard
# optimal (matched-filter) SNR is
#
#       SNR^2 = 4 int_0^inf |h~(f)|^2 / S(f) df                              (1)
#
# Our `delta_z` sits on the periodogram footing `delta_z = sqrt(2/T) dt rfft(h)`,
# the same footing as the noise draw (`E[z z^H] = C`, see
# `mbhb_response.delta_z_from_links`), on which (1) becomes
#
#       SNR^2 = 2 * sum_f delta_z^H C^-1 delta_z  =  2 * A                   (2)
#
# **The factor 2 is not optional.** `A` on its own is the likelihood's quadratic
# form (it is what a Whittle/Wishart log-likelihood gains from the transient),
# and it equals `SNR^2 / 2`, i.e. `sqrt(A)` is sqrt(2) BELOW the SNR everyone
# quotes. The one-line check that settles it: the matched filter statistic
# `X = Re sum_f delta_z* z / S` has `E[X] = A` and `Var[X] = A/2`, so its
# deflection (the actual number of sigma) is `sqrt(2A)`;
# `test_deflection_is_sqrt_two_a` checks it on simulated noise.
#
# `C` MUST be the TOTAL covariance of everything stochastic in the record
# (instrument noise + galactic foreground + SGWB), evaluated at the sample's OWN
# theta. Never the instrument noise alone (the foreground dominates it near
# 1 mHz) and never a fiducial theta (at fixed MBHB parameters the SNR changes by
# more than an order of magnitude across the prior). Use
# `total_covariance_fine(theta, ctx)` below, which is exactly that sum.


def mbhb_quadratic_form(
    delta_z: np.ndarray,
    C_fine: np.ndarray,
) -> np.ndarray:
    """`A = sum_f delta_z^H C^-1 delta_z`, per sample, on the FINE grid.

    This is the LIKELIHOOD's quadratic form, i.e. `SNR^2 / 2` (see the module
    convention block). Exposed separately because the reference likelihood and the
    chi-square excess diagnostics want `A` itself, and because naming it makes the
    factor-of-2 relationship explicit at every call site.

    No DOF factor enters: every fine bin is one independent Fourier bin on the
    `hybrid_fourier` grid, so the sum over fine bins IS the sum over the record's
    Fourier modes.

    Args:
        delta_z: `(N, 3, n_fine)` or `(3, n_fine)` complex Fourier increment.
        C_fine: `(n_fine, 3, 3)` complex TOTAL covariance at the sample's own theta.

    Returns:
        `(N,)` real, non-negative.
    """
    dz = np.asarray(delta_z)
    if dz.ndim == 2:
        dz = dz[None, ...]
    C = np.asarray(C_fine)
    if C.shape[0] != dz.shape[-1]:
        raise ValueError(
            f"C_fine has {C.shape[0]} bins but delta_z has {dz.shape[-1]}"
        )
    Cinv = np.linalg.inv(C)
    return np.maximum(
        np.einsum("nif,fij,njf->n", np.conj(dz), Cinv, dz).real, 0.0
    )


def mbhb_matched_filter_snr_fine(
    delta_z: np.ndarray,
    C_fine: np.ndarray,
) -> np.ndarray:
    """Standard optimal matched-filter SNR of an injected MBHB, per sample.

    `SNR = sqrt(2 * A)` with `A = mbhb_quadratic_form(...)`, which is the
    `sqrt(4 int |h~|^2/S df)` everyone quotes. See the module convention block for
    the derivation and for why `C_fine` must be the total stochastic covariance at
    the sample's own theta.

    Args:
        delta_z: `(N, 3, n_fine)` or `(3, n_fine)` complex Fourier increment.
        C_fine: `(n_fine, 3, 3)` complex TOTAL covariance at the sample's own theta.

    Returns:
        `(N,)` (or scalar-shaped `(1,)`) real SNR.
    """
    return np.sqrt(2.0 * mbhb_quadratic_form(delta_z, C_fine))


def mbhb_snr_per_coarse_bin(
    delta_z: np.ndarray,
    C_fine: np.ndarray,
    cg_assignment: np.ndarray,
    n_cg: int,
) -> np.ndarray:
    """`(n_cg,)` SNR^2 contribution per coarse bin, for the SNR plot.

    Shows WHERE in the band the transient lives, which is the quantity that decides
    whether it overlaps the coarse bins that constrain the galactic foreground and
    the cosmological background. Carries the SAME factor 2 as
    `mbhb_matched_filter_snr_fine` (module convention block), so summing the
    returned array and taking the square root reproduces it exactly.
    """
    dz = np.asarray(delta_z)
    if dz.ndim == 3:
        if dz.shape[0] != 1:
            raise ValueError("pass a single sample's delta_z (3, n_fine)")
        dz = dz[0]
    Cinv = np.linalg.inv(np.asarray(C_fine))
    per_bin = np.einsum("if,fij,jf->f", np.conj(dz), Cinv, dz).real
    return 2.0 * np.bincount(
        np.asarray(cg_assignment), weights=per_bin, minlength=int(n_cg)
    )[:int(n_cg)]


def total_covariance_fine(theta: np.ndarray, ctx: Any) -> np.ndarray:
    """`(n_fine, 3, 3)` total covariance on the context's fine grid at `theta`.

    Thin wrapper so the MBHB diagnostics do not each re-derive the
    `compute_total_covariance` call. Per-link latents stay at zero
    (`perlink_latents` is not passed).
    """
    from .noise import compute_total_covariance

    return np.asarray(
        compute_total_covariance(
            ctx.models, np.asarray(theta, dtype=np.float64),
            ctx.signal_response_ref, ctx.galaxy_psd_ref, ctx.schema,
            alpha=ctx.galaxy_alpha, fr2=ctx.galaxy_fr2,
            cosmo_f_ref=ctx.cosmo_f_ref, jax_mode=False,
        )
    )
