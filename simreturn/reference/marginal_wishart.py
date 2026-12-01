"""L2: glitch-marginal reference likelihood (Laplace / single Gauss-Newton).

The analytic glitch-MARGINAL likelihood over `y = (θ_galaxy, θ_noise)` (the
schema without its glitch group), obtained by integrating the unlogged
Whittle (complex-Gaussian) likelihood over the 2 glitch amplitude params
`x = (log_dv, log_beta)` with a flat prior, under a single Gauss-Newton (Laplace)
linearisation of the glitch waveform `g_f(x)` around a FIXED fiducial `x_0`.

Math. With `J_{f,i} = ∂_i g_f(x_0)`, `ρ_f = d_f − g_f(x_0)` and `Δx = x − x_0`:

    χ²(x,y) ≈ χ²_0(y) − 2 b(y)·Δx + Δxᵀ Γ(y) Δx
    χ²_0 = Σ_f ρ_f† C_f⁻¹ ρ_f ,  b_i = Re Σ_f J_{f,i}† C_f⁻¹ ρ_f ,  Γ_ij = Re Σ_f J_{f,i}† C_f⁻¹ J_{f,j}
    χ²_min(y) = χ²_0(y) − bᵀ Γ⁻¹ b
    ln L_marg(y) = −Σ_f ln det(π C_f(y)) − χ²_min(y) − ½ ln det Γ(y) + (p/2) ln π

(complex circular Gaussian data, so the data-fit terms carry coefficient 1 and
only the Laplace volume `ln det Γ` carries the ½).

Coarse-graining saving grace (no fine-grid MCMC): with `x_0` FIXED, `ρ_f`/`J_f`
are y-INDEPENDENT, so we precompute COLD the coarse 3×3 sufficient stats

    R_cg   = Σ_{f∈cg} ρ_f ρ_f†      (n_cg,3,3)
    P_cg,i = Σ_{f∈cg} J_{f,i} ρ_f†  (p,n_cg,3,3)
    Q_cg,ij= Σ_{f∈cg} J_{f,i} J_{f,j}† (p,p,n_cg,3,3)

and approximate `C_f(y) ≈ Cbar_j(y)`, the bin mean of the simulator's C over the
fine bins of coarse bin j (`reference/bin_mean.py`, the same model the central
Wishart uses, via `simulator/noise.compute_total_covariance`). Per-y cost is then
a handful of coarse traces + a p×p solve; the fine grid is touched ONCE (cold).
The y-dependent part of `ln L_marg` is therefore the central Wishart on the
residual sample covariance `R_cg/N_cg` PLUS the small `(+bᵀΓ⁻¹b − ½ ln det Γ)`
correction.

`p = 2` glitch params (log_dv, log_beta); `τ` is FIXED at `x_0` (it is dropped
from inference but the fine residual carries its phase, so it must be pinned to
the obs's true τ).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np

from ..core.metadata import SimulationMetadata
from ..core.parameters import ParameterSchema, ParameterSpec

_logger = logging.getLogger(__name__)


@dataclass
class L2MarginalBundle:
    """Cold-path artefacts for the L2 glitch-marginal likelihood."""

    metadata: SimulationMetadata
    y_schema: ParameterSchema           # galaxy + noise (glitch marginalised out)
    cov: Any                            # BinMeanCovariance: y -> Cbar (n_cg,3,3)
    cg_freqs: np.ndarray
    k_seg: np.ndarray                   # (n_cg,) DOF
    R_cg: np.ndarray                    # (n_cg,3,3)
    P_cg: np.ndarray                    # (p,n_cg,3,3)
    Q_cg: np.ndarray                    # (p,p,n_cg,3,3)
    x0: tuple[float, float, float]      # (tau0, log_dv0, log_beta0)


def y_schema_without_glitch(schema: ParameterSchema) -> ParameterSchema:
    """Drop the `glitch` group from a schema -> the marginal y-schema."""
    specs = tuple(s for s in schema.specs if s.group != "glitch")
    return ParameterSchema(specs=specs)


def _glitch_waveform_and_jacobian(fine_freqs, T_arm, channel_basis_mat, t_obs, x0,
                                  tf_xyz=None):
    """g_f(x_0) and J_{f,i} = ∂_i g_f(x_0) on the fine grid (3, n_fine), p=2.

    x = (log_dv, log_beta) (β = 10**log_beta). τ fixed at x_0.
      J_0 = ∂g/∂log_dv  = g            (g ∝ e^{log_dv})
      J_1 = ∂g/∂log_beta = g · ln10·(1 − 2βω/(−i+βω))

    `tf_xyz` optionally supplies the `(3, n_fine)` XYZ single-link transfer of the
    glitch's MOSA (from `reference.glitch_link.resolve_glitch_tf_xyz`), for runs
    using `glitch.family="muratore_shapelet_general"`. When `None`, `T_arm` builds
    the legacy link-12 equal-arm closed form. The Gauss-Newton structure is
    unaffected: `T(f)` multiplies both `g` and `J`, so `p` stays 2 and only the
    transfer changes.
    """
    from ..simulator.glitch import shapelet_ft_jax, tdi2_link12_xyz_jax
    import jax.numpy as jnp

    tau0, log_dv0, log_beta0 = x0
    beta0 = 10.0 ** float(log_beta0)
    omega = 2.0 * np.pi * np.asarray(fine_freqs)

    dnu = np.asarray(shapelet_ft_jax(jnp.asarray(fine_freqs), float(tau0),
                                     float(log_dv0), float(beta0)))   # (n_fine,)
    if tf_xyz is not None:
        tf = np.asarray(tf_xyz, dtype=np.complex128)
        if tf.shape != (3, np.asarray(fine_freqs).shape[0]):
            raise ValueError(
                f"tf_xyz must be (3, n_fine)=(3, {np.asarray(fine_freqs).shape[0]}); "
                f"got {tf.shape}"
            )
    else:
        tf = np.asarray(tdi2_link12_xyz_jax(jnp.asarray(fine_freqs), float(T_arm)))  # (3,n_fine)
    B = np.asarray(channel_basis_mat, dtype=np.complex128)
    g = (B @ tf) * dnu[None, :] / np.sqrt(float(t_obs))               # (3, n_fine)

    # log_beta derivative scalar c(f) = ln10·(1 − 2βω/(−i+βω))
    c = np.log(10.0) * (1.0 - 2.0 * beta0 * omega / (-1j + beta0 * omega))
    J0 = g
    J1 = g * c[None, :]
    return g, np.stack([J0, J1], axis=0)   # g (3,nf), J (p,3,nf)


def _bin_outer(assign, n_cg, a, b):
    """Σ_{f∈cg} a[:,f] b[:,f]† -> (n_cg,3,3) complex via add.at."""
    out = np.zeros((n_cg, 3, 3), dtype=np.complex128)
    contrib = np.einsum("if,jf->fij", a, np.conjugate(b))   # (n_fine,3,3)
    np.add.at(out, assign, contrib)
    return out


class _L2Grid(NamedTuple):
    """Return type of `_l2_grid_setup`.

    A NamedTuple rather than a bare tuple so adding a field cannot silently
    break positional unpacking at the call sites. Access by name.
    """

    cg_freqs: np.ndarray
    cov: Any                            # BinMeanCovariance
    fine_freqs: np.ndarray
    assign: np.ndarray
    k_seg: np.ndarray
    T_arm: float
    channel_basis_mat: np.ndarray
    t_obs: float
    tf_xyz: np.ndarray | None


def _l2_grid_setup(
    metadata: SimulationMetadata,
    orbits_root: str | Path,
    *,
    mosa_id: int | None = None,
) -> "_L2Grid":
    """Shared cold setup for the L2 builders: bin-mean covariance + fine grid + cg map.

    Returns an `_L2Grid`. Factored so `build_l2_marginal_loglikelihood` and
    `global_glitch_ml_fit` build the EXACT same grid AND the exact same glitch
    transfer (no drift).

    `tf_xyz` is `None` for the legacy link-12 equal-arm family (then `T_arm`
    drives the closed form) and the `(3, n_fine)`
    column of the general unequal-arm transfer for
    `glitch.family="muratore_shapelet_general"`. `mosa_id` selects the location;
    see `reference/glitch_link.resolve_glitch_tf_xyz`.
    """
    from ..simulator.templates import resolve_t_arm_seconds
    from ..simulator.simulate import _counts, fine_to_coarse_assignment
    from ..simulator.glitch import channel_basis_mat_for
    from .bin_mean import build_bin_mean_covariance
    from .glitch_link import resolve_glitch_tf_xyz
    from dataclasses import replace as _dc_replace

    cg_freqs = metadata.freq.coarse_freqs().astype(np.float64)
    cov = build_bin_mean_covariance(metadata, orbits_root)
    if metadata.freq.n_fine is None and not metadata.freq.is_segmented_grid:
        from ..simulator.coarse_grain import derive_n_fine
        n_fine_eff = derive_n_fine(cg_freqs, metadata.freq.t_obs_seconds)
        freq_resolved = _dc_replace(metadata.freq, n_fine=n_fine_eff)
    else:
        freq_resolved = metadata.freq
    fine_freqs = freq_resolved.fine_freqs().astype(np.float64)
    # The simulator's own map (the exact partition on hybrid_fourier). L2 re-bins
    # the retained d_fine with it, so its binning matches the stored coarse data
    # and the central / L1 references.
    assign = fine_to_coarse_assignment(freq_resolved, fine_freqs)
    k_seg = _counts(assign, cg_freqs.shape[0])
    if not np.array_equal(k_seg, cov.n_per_bin):
        raise RuntimeError("bin-mean covariance and the L2 binning were built on different maps")
    tf_xyz, resolved_mosa, provenance = resolve_glitch_tf_xyz(
        metadata, cov.models, fine_freqs, mosa_id=mosa_id,
    )
    _logger.info(
        "L2 glitch transfer: %s (family=%r, mosa=%d)",
        provenance, getattr(metadata.glitch, "family", None), resolved_mosa,
    )
    return _L2Grid(
        cg_freqs=cg_freqs, cov=cov, fine_freqs=fine_freqs,
        assign=assign, k_seg=k_seg,
        T_arm=resolve_t_arm_seconds(metadata.orbits),
        channel_basis_mat=channel_basis_mat_for(metadata.channels),
        t_obs=float(metadata.freq.t_obs_seconds),
        tf_xyz=tf_xyz,
    )


def global_glitch_ml_fit(
    metadata: SimulationMetadata,
    orbits_root: str | Path,
    d_fine: np.ndarray,
    y0: np.ndarray | None = None,
    *,
    n_tau_grid: int = 512,
    n_tau_refine: int = 512,
    n_beta_grid: int = 32,
    n_beta_refine: int = 24,
    x_init: tuple[float, float, float] | None = None,
    glitch_mosa: int | None = None,
) -> tuple[float, float, float]:
    """One-time, DATA-DRIVEN global glitch ML fit at a fixed reference background.

    Returns `x0 = (tau, log_dv, log_beta)` that maximises the glitch fine-Whittle
    likelihood at the reference background `y0`, via a matched-filter tau scan
    (the shapelet's tau enters only as the phase `exp(-i*omega*tau)`, so the scan
    is a non-uniform DFT of the whitened cross-spectrum `d^dagger C^{-1} g0`)
    followed by Gauss-Newton refinement of `(log_dv, log_beta)`.

    This is the L2 expansion point: a global ML fit, NOT the truth, so the
    Laplace marginal is an INDEPENDENT cross-check rather than a truth-peeking
    one. It uses only the obs data `d_fine`; `y0` is a fixed REFERENCE
    background (defaults to the y-schema prior midpoint), never the obs's true
    background.

    The glitch waveform/Jacobian are the SAME `_glitch_waveform_and_jacobian` the
    L2 likelihood linearises, so the fit is consistent with what L2 expands.

    Reliability: robust across the reasonably-localised regime at ANY
    amplitude: long-beta glitches (log_beta >~ 2.5, any log_dv including the
    loudest) recover closely, including the loud corner where a naive log-space
    Gauss-Newton diverges (the closed-form amplitude below avoids it).
    SHORT-beta (broadband, log_beta <~ 1.5) glitches are intrinsically harder to
    localise in tau and the fit can be biased or rail; for such an obs pass the
    truth as `x0` instead. A
    dual-railed fit (both log_dv AND log_beta at prior bounds) logs a WARNING,
    never a silent bad x0.
    """
    from backgrounds.utils import sym_matrix_inv
    import jax.numpy as jnp

    schema = metadata.schema
    y_schema = y_schema_without_glitch(schema)
    grid = _l2_grid_setup(metadata, orbits_root, mosa_id=glitch_mosa)
    cg_freqs, cov = grid.cg_freqs, grid.cov
    fine_freqs, assign = grid.fine_freqs, grid.assign
    T_arm, B, t_obs, tf_xyz = grid.T_arm, grid.channel_basis_mat, grid.t_obs, grid.tf_xyz
    n_cg = cg_freqs.shape[0]
    d_fine = np.asarray(d_fine)

    # Reference background y0 (y-schema: no glitch group). Default: prior midpoint.
    if y0 is None:
        lo, hi = y_schema.prior_low_high()
        y0_y = 0.5 * (np.asarray(lo, np.float64) + np.asarray(hi, np.float64))
    else:
        y0 = np.asarray(y0, np.float64)
        if y0.shape[0] == y_schema.theta_dim:
            y0_y = y0
        else:  # full theta (glitch group included) -> gather y-schema columns by name
            y0_y = np.array([y0[schema.index_of(n)] for n in y_schema.names], np.float64)

    C_cg = np.asarray(cov(jnp.asarray(y0_y), schema=y_schema))
    Cinv_cg = np.asarray(sym_matrix_inv(jnp.asarray(C_cg))[0])     # (n_cg,3,3)
    Cinv_fine = Cinv_cg[assign]                                    # (n_fine,3,3)

    idx_ldv, idx_lb = schema.index_of("log_dv"), schema.index_of("log_beta")
    spec_ldv, spec_lb = schema.specs[idx_ldv], schema.specs[idx_lb]
    if x_init is None:
        ldv0 = 0.5 * (float(spec_ldv.low) + float(spec_ldv.high))
        lb0 = 0.5 * (float(spec_lb.low) + float(spec_lb.high))
    else:
        _, ldv0, lb0 = x_init

    omega = 2.0 * np.pi * fine_freqs
    dd = float(np.real(np.einsum("if,fij,jf->", np.conjugate(d_fine), Cinv_fine, d_fine)))

    # Numpy g0(lb) = template at (tau=0, log_dv=0): the TDI transfer tf_chan = B @
    # T_xyz is beta-independent (precompute once, one jax call); the shapelet
    # at (tau=0,log_dv=0) is a closed form. This keeps the per-beta loop pure numpy
    # (no jax dispatch, no unused Jacobian); it matches _glitch_waveform_and_jacobian's
    # g at (0,0,lb) exactly. Full g(tau,log_dv) = e^{log_dv} e^{-i*omega*tau} g0.
    # `tf_xyz` comes from the SAME resolver `_glitch_waveform_and_jacobian` uses, so
    # the ML fit and the L2 expansion cannot disagree about the glitch's MOSA.
    from ..simulator.glitch import tdi2_link12_xyz_jax
    from ..simulator.templates import C_LIGHT_M_PER_S
    _T_xyz = (
        np.asarray(tdi2_link12_xyz_jax(jnp.asarray(fine_freqs), T_arm))
        if tf_xyz is None else np.asarray(tf_xyz, dtype=np.complex128)
    )
    tf_chan = np.asarray(B) @ _T_xyz                               # (3,n_fine)
    _inv_sqrt_tobs = 1.0 / np.sqrt(float(t_obs))

    def _g0(lb: float) -> np.ndarray:
        beta = 10.0 ** float(lb)
        dnu0 = -2.0 * beta / (1j * C_LIGHT_M_PER_S * omega) / (-1j + beta * omega) ** 2
        return tf_chan * dnu0[None, :] * _inv_sqrt_tobs        # (3, n_fine) complex

    # Precompute the tau phase matrices ONCE (beta-independent), so the per-beta
    # matched filter is a matmul, not a fresh complex-exp of size (n_tau, n_fine).
    # Coarse grid is absolute tau; refine grid is RELATIVE offsets about a peak
    # (so exp(-i*omega*(tau_peak+delta)) = e^{-i*omega*tau_peak} * Ph_delta).
    tau_grid = np.linspace(0.0, t_obs, int(n_tau_grid))
    Ph_coarse = np.exp(-1j * np.outer(tau_grid, omega))            # (n_tau_grid, n_fine)
    dt = t_obs / int(n_tau_grid)
    delta_grid = np.linspace(-dt, dt, int(n_tau_refine))
    Ph_delta = np.exp(-1j * np.outer(delta_grid, omega))          # (n_tau_refine, n_fine)

    def _fit_at_beta(lb: float) -> tuple[float, float, float]:
        """Matched-filter tau + CLOSED-FORM ML amplitude + residual chi2 at beta lb.

        Returns (chi2, tau, log_dv). Exploits g(tau,log_dv) = e^{log_dv} e^{-i*omega*tau}
        g_unit0(lb):
          - tau enters only as phase, so overlap(tau)=Re sum_f z_f e^{-i*omega*tau}
            (z_f = d_f^H C^-1 g_unit0) is the matched filter (a matmul against the
            precomputed phase); its PEAK VALUE is num = Re<g_unit(tau*), d>_C, free;
          - amplitude is linear in A=e^{log_dv}: A* = num/den, den=<g_unit0,g_unit0>_C
            (tau-independent), so log_dv* = log A* (NO log-space Gauss-Newton, which
            diverges for loud glitches); chi2_min = dd - 2 A num + A^2 den.
        One waveform eval + two einsums + two matmuls per beta; no per-tau residual.
        """
        g0 = _g0(lb)
        z = np.einsum("if,fij,jf->f", np.conjugate(d_fine), Cinv_fine, g0)        # (n_fine,)
        den = float(np.real(np.einsum("if,fij,jf->", np.conjugate(g0), Cinv_fine, g0)))
        ov = (Ph_coarse @ z).real
        i = int(np.argmax(ov)); tau = float(tau_grid[i])
        zr = z * np.exp(-1j * omega * tau)                        # shift phase to the peak
        ov2 = (Ph_delta @ zr).real
        j = int(np.argmax(ov2))
        tau = float(np.clip(tau + delta_grid[j], 0.0, t_obs)); num = float(ov2[j])
        if den <= 0.0 or num <= 0.0:
            return np.inf, tau, float(ldv0)        # no positive amplitude at this tau/beta
        ldv = float(np.clip(np.log(num / den), spec_ldv.low, spec_ldv.high))
        a = float(np.exp(ldv))                      # clipped amplitude
        chi2 = dd - 2.0 * a * num + a * a * den
        return chi2, tau, ldv

    def _scan_beta(lbs: np.ndarray):
        """Global min over a beta set: each beta gets its OWN matched-filter tau +
        closed-form amplitude. Returns (chi2, tau, log_dv, log_beta).

        Scanning tau PER beta (not re-using one) avoids the (tau,beta) local minimum:
        a prior-mid-beta template biases the tau peak for short-beta (broadband)
        glitches, pulling beta the wrong way. Trying every beta's own matched filter
        is globally robust across the prior (loud/faint, short/long beta).
        """
        best = (np.inf, 0.0, float(ldv0), float(lbs[0]))
        for lb in lbs:
            chi2, tau, ldv = _fit_at_beta(float(lb))
            if chi2 < best[0]:
                best = (chi2, tau, ldv, float(lb))
        return best

    # 1) GLOBAL coarse scan over the whole beta prior.
    grid = np.linspace(float(spec_lb.low), float(spec_lb.high), int(n_beta_grid))
    _, tau_star, ldv, lb = _scan_beta(grid)
    # 2) LOCAL refine: a finer beta grid around the coarse min.
    dlb = (float(spec_lb.high) - float(spec_lb.low)) / int(n_beta_grid)
    fine = np.linspace(max(float(spec_lb.low), lb - 2.0 * dlb),
                       min(float(spec_lb.high), lb + 2.0 * dlb), int(n_beta_refine))
    _, tau_star, ldv, lb = _scan_beta(fine)

    # Reliability guard: a glitch that is both very faint AND very broadband
    # (short beta) gives a matched-filter tau peak that is ambiguous against the
    # noise, and the fit can rail BOTH log_dv and log_beta to the prior bounds.
    # A real edge-truth rails only ONE param, so dual-railing is a strong "fit
    # failed" signal. Warn loudly (never silently return a bad x0); the caller can
    # pass the truth as `x0` for such an obs instead.
    tol = 1e-6
    ldv_railed = abs(ldv - float(spec_ldv.low)) < tol or abs(ldv - float(spec_ldv.high)) < tol
    lb_railed = abs(lb - float(spec_lb.low)) < tol or abs(lb - float(spec_lb.high)) < tol
    if ldv_railed and lb_railed:
        logging.getLogger(__name__).warning(
            "global_glitch_ml_fit: log_dv AND log_beta both railed to prior bounds "
            "(log_dv=%.2f, log_beta=%.2f, tau=%.3e) -- the glitch is likely too "
            "faint/broadband for a reliable matched-filter x0; consider passing the "
            "truth as `x0` to build_l2_marginal_loglikelihood.",
            ldv, lb, tau_star)
    return (tau_star, ldv, lb)


def build_l2_marginal_loglikelihood(
    metadata: SimulationMetadata,
    orbits_root: str | Path,
    *,
    x0: tuple[float, float, float],
    d_fine: np.ndarray,
    glitch_mosa: int | None = None,
) -> tuple[Callable[[Any, Any], Any], L2MarginalBundle]:
    """Build the L2 glitch-marginal loglik over y=(θ_galaxy, θ_noise).

    `x0 = (tau0, log_dv0, log_beta0)` is the FIXED glitch fiducial (global ML fit
    or truth); `d_fine` is the obs's fine complex Fourier data `(3, n_fine)`
    (retained in the obs bundle for L2). The returned closure
    `loglik(y, _ignored)` is JAX-jittable/vmappable for eryn (the data is baked
    into the cold sufficient stats; the second arg is ignored).

    `glitch_mosa` names the MOSA the obs glitch sat on. Inferred for a run whose
    `glitch.params.mosa_set` has one entry (so every existing caller is
    unaffected); required when the run could have used several. Pass the injected
    value from the obs sidecar (`reference.glitch_link.glitch_mosa_from_obs`). The
    marginalisation itself is unchanged: `p = 2` over (log_dv, log_beta), with the
    location conditioned on just as `τ` already is. `glitch.n_max > 1` is refused.
    """
    import jax.numpy as jnp

    grid = _l2_grid_setup(metadata, orbits_root, mosa_id=glitch_mosa)
    cg_freqs, cov, fine_freqs = grid.cg_freqs, grid.cov, grid.fine_freqs
    assign, k_seg = grid.assign, grid.k_seg
    _T_arm, _B, _t_obs, _tf_xyz = (
        grid.T_arm, grid.channel_basis_mat, grid.t_obs, grid.tf_xyz)

    d_fine = np.asarray(d_fine)
    if d_fine.shape != (3, fine_freqs.shape[0]):
        raise ValueError(
            f"d_fine must be (3, n_fine)=({3},{fine_freqs.shape[0]}); got {d_fine.shape}"
        )

    g, J = _glitch_waveform_and_jacobian(fine_freqs, _T_arm, _B, _t_obs, x0,
                                         tf_xyz=_tf_xyz)
    rho = d_fine - g                                  # (3, n_fine)
    p = J.shape[0]
    n_cg = cg_freqs.shape[0]
    R_cg = _bin_outer(assign, n_cg, rho, rho)         # (n_cg,3,3)
    P_cg = np.stack([_bin_outer(assign, n_cg, J[i], rho) for i in range(p)], axis=0)  # (p,n_cg,3,3)
    Q_cg = np.stack([
        np.stack([_bin_outer(assign, n_cg, J[i], J[j]) for j in range(p)], axis=0)
        for i in range(p)
    ], axis=0)                                        # (p,p,n_cg,3,3)

    y_schema = y_schema_without_glitch(metadata.schema)
    bundle = L2MarginalBundle(
        metadata=metadata, y_schema=y_schema, cov=cov, cg_freqs=cg_freqs,
        k_seg=k_seg, R_cg=R_cg, P_cg=P_cg, Q_cg=Q_cg, x0=tuple(float(v) for v in x0),
    )

    k_seg_j = jnp.asarray(k_seg, dtype=jnp.float64)
    R_j = jnp.asarray(R_cg)
    P_j = jnp.asarray(P_cg)
    Q_j = jnp.asarray(Q_cg)

    def loglikelihood(y: Any, _x_obs_ignored: Any = None) -> Any:
        from backgrounds.utils import sym_matrix_inv

        C = cov(y, schema=y_schema)                    # (n_cg,3,3) bin mean
        Cinv, det = sym_matrix_inv(C)

        chi2_0 = jnp.real(jnp.einsum("nij,nji->", Cinv, R_j))
        # b_i = Re Σ_cg tr(Cinv P_i)
        b = jnp.real(jnp.einsum("nij,pnji->p", Cinv, P_j))        # (p,)
        # Γ_ij = Re Σ_cg tr(Cinv Q_ij)
        Gamma = jnp.real(jnp.einsum("nij,pqnji->pq", Cinv, Q_j))  # (p,p)
        # χ²_min = χ²_0 − bᵀ Γ⁻¹ b ; ln det Γ
        Ginv = jnp.linalg.inv(Gamma)
        chi2_min = chi2_0 - b @ (Ginv @ b)
        logdet_Gamma = jnp.linalg.slogdet(Gamma)[1]
        logdet_term = jnp.sum(k_seg_j * jnp.log(jnp.real(det)))
        # ln L_marg = −Σ N_cg ln det C − χ²_min − 1/2 ln det Γ  (+ y-indep const)
        # The data-fit coefficient 1 matches the central Wishart / L1 convention;
        # only the Laplace volume ln det Γ carries the 1/2 (applying −1/2 to the
        # data-fit terms too would make the target ~sqrt(2) too broad).
        return -(logdet_term + chi2_min) - 0.5 * logdet_Gamma

    return loglikelihood, bundle


def build_l2_force_loglikelihood(bundle: L2MarginalBundle) -> Callable[[Any], Any]:
    """PAUSED (2026-11-06): the L2 guidance force for inference.guided_flow
    (likelihood-correction thread); last used by run29 (2026-07); known issues: none
    recorded; resume: with inference/guided_flow.py. See DEPRECATED.md.

    HESSIAN-SAFE rescaled twin of the L2 marginal loglik, for GUIDANCE FORCES.

    Same pattern (and same reason) as `wishart.build_force_loglikelihood`: the
    1e-40-scale covariance overflows the cofactor inverse's SECOND derivative
    (1/det^3 ~ 1e360) in f64, so the guided PF-ODE odometer NaNs on the
    production closure. Rescale per bin by the theta-INDEPENDENT
    s_f = mean auto-power of R_cg / N_cg: every trace contraction
    (chi2_0, b, Gamma, hence chi2_min and ln det Gamma) is EXACTLY invariant
    once the cold stats are rescaled with C, and Sum N ln det C shifts by a
    theta-independent constant. Gradient field identical to the production L2;
    the value carries a constant offset: force-only, never for evidences. Closure
    is `y -> logL2 + const`.
    """
    import jax.numpy as jnp

    y_schema = bundle.y_schema
    k_seg_j = jnp.asarray(bundle.k_seg, dtype=jnp.float64)
    cov = bundle.cov

    R = np.asarray(bundle.R_cg)
    s = np.maximum(
        np.mean(np.real(np.einsum("nii->ni", R)), axis=1) / np.asarray(bundle.k_seg, float),
        1e-300,
    )                                                   # (n_cg,) theta-independent
    s3 = s[:, None, None]
    R_s = jnp.asarray(R / s3)
    P_s = jnp.asarray(np.asarray(bundle.P_cg) / s3)
    Q_s = jnp.asarray(np.asarray(bundle.Q_cg) / s3)
    s_j = jnp.asarray(s)

    def loglik_force(y: Any) -> Any:
        from backgrounds.utils import sym_matrix_inv

        C = cov(y, schema=y_schema)
        Cs_inv, det_s = sym_matrix_inv(C / s_j[:, None, None])
        chi2_0 = jnp.real(jnp.einsum("nij,nji->", Cs_inv, R_s))
        b = jnp.real(jnp.einsum("nij,pnji->p", Cs_inv, P_s))
        Gamma = jnp.real(jnp.einsum("nij,pqnji->pq", Cs_inv, Q_s))
        chi2_min = chi2_0 - b @ (jnp.linalg.inv(Gamma) @ b)
        logdet_Gamma = jnp.linalg.slogdet(Gamma)[1]
        logdet_term = jnp.sum(k_seg_j * jnp.log(jnp.real(det_s)))
        return -(logdet_term + chi2_min) - 0.5 * logdet_Gamma

    return loglik_force
