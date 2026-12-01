"""L1: exact non-central complex Wishart log-likelihood (glitch in θ).

The explicit-glitch reference and the simformer-explicit comparison share the
physics: per coarse bin `cg` (p=3 channels), the sufficient statistic
`A_cg = N_cg · S_hat_cg` is a NON-CENTRAL complex Wishart

    A_cg ~ CW_3( N_cg, C_cg(θ), M_cg(θ_g) )

with N_cg DOF (`ctx.n_fine_per_cg`), scale `C_cg(θ)` from
`simulator/noise.py::compute_total_covariance` (the covariance assembler the
simulator uses), and non-centrality matrix `M_cg(θ_g) = Σ_{f∈cg} δz(f) δz(f)†`
(the glitch mean's outer-product sum over the fine bins in the coarse bin: rank
≤ 2, because for a glitch on one MOSA one XYZ component of the transfer is
identically zero, `T_Z` for link 12).

Log-likelihood per bin (parameter-dependent parts; const(A) dropped):

    log L_cg = −N_cg·logdet C_cg − tr(C_cg⁻¹ A_cg)         (= existing central Wishart)
               − tr(C_cg⁻¹ M_cg)                            (glitch penalty = matched-filter SNR²)
               + log ₀F̃₁( N_cg ; C_cg⁻¹ M_cg C_cg⁻¹ A_cg ) (glitch–data overlap)

The matrix ₀F̃₁ depends only on the eigenvalues (λ₁, λ₂, 0) of its argument
`W = C⁻¹ M C⁻¹ A` (rank ≤ 2). For the COMPLEX case the zonal polynomials are
Schur functions, giving the EXACT, all-positive series

    ₀F̃₁(N; diag(λ₁,λ₂,0)) = Σ_{a≥b≥0} s_{(a,b)}(λ₁,λ₂) / [ H_{(a,b)} (N)_a (N−1)_b ]

(validated to Monte-Carlo error via the moment identity
`E_{A~central CW₃(N,C)}[₀F̃₁(N; C⁻¹MC⁻¹A)] = exp(tr(C⁻¹M))`; see
`tests/test_noncentral_wishart.py`). It is summed in log-space (logsumexp over
the static (a,b) grid), so it is stable for large SNR and jit/vmap-friendly.

A moment-matched CENTRAL-AUGMENTED fallback `C̃ = C + M/N` is also provided
(selectable): it reuses the central Wishart and is far cheaper, at the cost of
exactness (it matches E[A] = N·C + M but not the full ₀F̃₁ structure).
"""

from __future__ import annotations

from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# log-stable scalars
# ---------------------------------------------------------------------------

def _log1mexp(x: Any) -> Any:
    """log(1 - exp(x)) for x <= 0, numerically stable (Mächler 2012)."""
    import jax.numpy as jnp
    # For x in (-ln2, 0]: log(-expm1(x)); for x <= -ln2: log1p(-exp(x)).
    return jnp.where(
        x > -0.6931471805599453,
        jnp.log(-jnp.expm1(jnp.minimum(x, -1e-30))),
        jnp.log1p(-jnp.exp(x)),
    )


_HOST_SERIES_KMAX = 32        # STARTING truncation; grown until the omitted tail is verified negligible
_HOST_SERIES_KMAX_CAP = 100000  # ceiling (memory guard) when auto-sizing to the saddle
_HOST_SERIES_TAIL_LOG = -40.0   # last kept term <= e^-40 of the largest => tail < ~1e-17 of the sum


def _pure_callback_kwargs() -> dict:
    """pure_callback vectorisation kwarg, robust across jax versions.

    `vmap_method=` only exists from jax 0.4.34; the frozen simformer env (jax
    0.4.23) needs the older `vectorized=True`. Parse the version numerically
    (string compare breaks on 0.10 vs 0.4).
    """
    import jax
    try:
        ver = tuple(int(x) for x in jax.__version__.split(".")[:3])
    except Exception:  # pragma: no cover
        ver = (0, 0, 0)
    return {"vmap_method": "broadcast_all"} if ver >= (0, 4, 34) else {"vectorized": True}


def _host_log_0f1(N: Any, lam: Any) -> Any:
    """Host-side robust log ₀F₁(N; λ) for arrays (N integer DOF, λ ≥ 0).

    Two regimes, blended elementwise:
      - large λ (Bessel stable, z = 2√λ ≳ ν = N−1):
            ₀F₁(N; λ) = Γ(N) λ^{−(N−1)/2} I_{N−1}(2√λ)
        via `scipy.special.ive` (= I·e^{−z}), so log = logΓ(N) − (N−1)/2 logλ
        + log ive(ν, z) + z. Stable at any SNR.
      - small λ (where `ive(ν, z)` underflows to 0 at high order / small arg):
            log Σ_k λ^k / (k! (N)_k)
        a short log-space series (converges in a few terms because λ ≪ N there).

    Vectorised; the series is computed ONLY for the underflow elements.
    """
    from scipy.special import gammaln, ive

    N = np.asarray(N, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    shp = np.broadcast(N, lam).shape
    N = np.broadcast_to(N, shp).astype(np.float64)
    lam = np.broadcast_to(np.maximum(lam, 0.0), shp).astype(np.float64)

    z = 2.0 * np.sqrt(lam)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_bessel = (
            gammaln(N) - 0.5 * (N - 1.0) * np.log(np.where(lam > 0, lam, 1.0))
            + np.log(ive(N - 1.0, z)) + z
        )
    out = log_bessel
    bad = ~np.isfinite(out)
    if bad.any():
        Nb_v = N[bad]
        lb_v = lam[bad]
        # Auto-size the truncation to the series saddle k* ~ sqrt(N*lam): the
        # small-λ underflow rows need only a few terms, but a high-DOF (long
        # baseline) + large-λ (loud glitch) row needs many. Capped for memory.
        #
        # VERIFIED, not floored. Past the saddle the term ratio
        # λ/((k+1)(N+k)) is decreasing, so once it is below 1/2 at the last kept
        # term the omitted tail is < 2x that term. The truncation is doubled
        # until every row's last term is below e^-40 of its largest AND the ratio
        # there is below 1/2, i.e. the tail is < ~1e-17 of the sum: exact to
        # double precision. A fixed generous floor instead would spend most of
        # the L1 likelihood's time summing terms below 1e-300, since the
        # underflow rows typically need only a few terms.
        Nl = np.maximum(Nb_v * lb_v, 0.0)
        kmax = int(np.clip(
            np.ceil(np.sqrt(Nl.max()) + 10.0 * Nl.max() ** 0.25),
            _HOST_SERIES_KMAX, _HOST_SERIES_KMAX_CAP,
        ))
        Nb = Nb_v[:, None]
        lb = lb_v[:, None]
        # finite floor (not -inf) so k·loglam never forms 0·(-inf)=nan; these
        # λ≈0 rows are overwritten by the `lam < 1e-12 -> 0` guard below anyway.
        loglam = np.where(lb > 0, np.log(np.where(lb > 0, lb, 1.0)), -700.0)
        while True:
            k = np.arange(kmax + 1, dtype=np.float64)[None, :]
            log_terms = (
                k * loglam - gammaln(k + 1.0) - (gammaln(Nb + k) - gammaln(Nb))
            )
            m = np.max(log_terms, axis=1, keepdims=True)
            tail_small = (log_terms[:, -1] - m[:, 0]) < _HOST_SERIES_TAIL_LOG
            past_saddle = lb_v < 0.5 * (kmax + 1.0) * (Nb_v + kmax)
            if (tail_small & past_saddle).all() or kmax >= _HOST_SERIES_KMAX_CAP:
                break
            kmax = min(2 * kmax, _HOST_SERIES_KMAX_CAP)
        series = np.squeeze(m, 1) + np.log(np.sum(np.exp(log_terms - m), axis=1))
        out = out.copy()
        out[bad] = series
    out = np.where(lam < 1e-12, 0.0, out)
    return np.asarray(out, dtype=np.float64)


def log_0f1_bessel(N: Any, lam: Any) -> Any:
    """log ₀F₁(N; λ): exact, log-stable at ALL λ, via a host callback.

    O(1) per bin (modified-Bessel closed form for large λ, a short log-series
    where the Bessel underflows at small λ / high order). This is the
    production "exact" overlap for the L1 likelihood: per bin the glitch
    non-centrality `M_cg` is very nearly rank-1 (the transfer direction is
    nearly constant across a coarse bin a few percent wide), so the rank-1
    ₀F₁(N; λ_eff) with `λ_eff = tr(W)` IS the exact ₀F̃₁ up to that small
    rank-2 deficit (which only bites in the loud-SNR corner where the galaxy
    marginal already rails the prior). jit/vmap-friendly through
    `jax.pure_callback`.
    """
    import jax
    import jax.numpy as jnp

    N = jnp.asarray(N, dtype=jnp.float64)
    lam = jnp.asarray(lam, dtype=jnp.float64)
    shape = jnp.broadcast_shapes(jnp.shape(N), jnp.shape(lam))
    return jax.pure_callback(
        _host_log_0f1,
        jax.ShapeDtypeStruct(shape, jnp.float64),
        N, lam, **_pure_callback_kwargs(),
    )


def log_0f1_tilde_rank2(
    N: Any,
    lam1: Any,
    lam2: Any,
    *,
    k_max: int = 64,
) -> Any:
    """log ₀F̃₁(N; diag(λ₁, λ₂, 0)) for the p=3 complex non-central Wishart.

    EXACT complex (α=1) zonal series, summed in log-space over the static
    triangular partition grid {(a, b) : 0 ≤ b ≤ a ≤ k_max}. All terms are
    positive so the logsumexp is exact (no cancellation). λ₁, λ₂ are the two
    nonzero eigenvalues of `W = C⁻¹ M C⁻¹ A` (≥ 0). `N` is the per-bin DOF.

    Vectorised: `N`, `lam1`, `lam2` broadcast (e.g. shape `(n_cg,)`); the
    partition grid is summed over an internal axis. jit/vmap-friendly.
    """
    import jax.numpy as jnp

    N = jnp.asarray(N, dtype=jnp.float64)
    lam1 = jnp.asarray(lam1, dtype=jnp.float64)
    lam2 = jnp.asarray(lam2, dtype=jnp.float64)

    # Order so x >= y (s is symmetric); floor to avoid log(0).
    x = jnp.maximum(lam1, lam2)
    y = jnp.minimum(lam1, lam2)
    tiny = 1e-300
    x = jnp.maximum(x, tiny)
    y_floored = jnp.maximum(y, tiny)
    lx = jnp.log(x)
    ly = jnp.log(y_floored)

    # Static (a, b) grid with b <= a <= k_max.
    a_list, b_list = [], []
    for a in range(k_max + 1):
        for b in range(a + 1):
            a_list.append(a)
            b_list.append(b)
    a_arr = jnp.asarray(np.array(a_list), dtype=jnp.float64)  # (P,)
    b_arr = jnp.asarray(np.array(b_list), dtype=jnp.float64)

    # Broadcast: data axes (...,) x partition axis (P,).
    a_b = a_arr.reshape((1,) * lam1.ndim + (-1,))
    b_b = b_arr.reshape((1,) * lam1.ndim + (-1,))
    lx_b = lx[..., None]
    ly_b = ly[..., None]
    d = a_b - b_b  # a - b >= 0

    # log s_{(a,b)}(x, y), x >= y > 0:
    #   s = (x^{a+1} y^b - x^b y^{a+1}) / (x - y)
    #     = x^{a+1} y^b · (1 - (y/x)^{a+1-b}) / (x · (1 - y/x))
    #   log s = [(a+1)lx + b·ly] + log1mexp((a+1-b)(ly-lx)) - lx - log1mexp(ly-lx)
    log_num = (a_b + 1.0) * lx_b + b_b * ly_b
    dlog = ly_b - lx_b  # <= 0
    log_s_distinct = (
        log_num
        + _log1mexp((a_b + 1.0 - b_b) * dlog)
        - lx_b
        - _log1mexp(jnp.minimum(dlog, -1e-300))
    )
    # x ≈ y limit: s = (a - b + 1) x^{a+b}  ->  log s = log(a-b+1) + (a+b) lx
    log_s_equal = jnp.log(d + 1.0) + (a_b + b_b) * lx_b
    near_equal = (lx_b - ly_b) < 1e-8
    log_s = jnp.where(near_equal, log_s_equal, log_s_distinct)

    # log H_{(a,b)} = log[(a+1)! (a-b)! b! / (a+1-b)!]
    from jax.scipy.special import gammaln
    log_H = (
        gammaln(a_b + 2.0) + gammaln(d + 1.0) + gammaln(b_b + 1.0) - gammaln(d + 2.0)
    )
    # log (N)_a = lgamma(N+a) - lgamma(N);  log (N-1)_b = lgamma(N-1+b) - lgamma(N-1)
    Nb = N[..., None]
    log_poch_a = gammaln(Nb + a_b) - gammaln(Nb)
    log_poch_b = gammaln(Nb - 1.0 + b_b) - gammaln(Nb - 1.0)

    log_terms = log_s - log_H - log_poch_a - log_poch_b  # (..., P)
    from jax.scipy.special import logsumexp
    log_G = logsumexp(log_terms, axis=-1)

    # λ -> 0  ->  ₀F̃₁ -> 1  ->  log -> 0 (guard the all-zero-argument bins).
    return jnp.where(lam1 + lam2 < 1e-12, 0.0, log_G)


# ---------------------------------------------------------------------------
# eigenvalues of W = C^{-1} M C^{-1} A  (rank <= 2, real >= 0)
# ---------------------------------------------------------------------------

def _w_eigenvalues_rank2(Cinv: Any, M: Any, A: Any) -> tuple[Any, Any]:
    """Two largest real eigenvalues (λ₁ ≥ λ₂ ≥ 0) of W = Cinv M Cinv A, per bin.

    W = (Cinv M Cinv) A is a product of two Hermitian PSD matrices, so its
    eigenvalues are real ≥ 0. M has rank ≤ 2 (one zero XYZ transfer component)
    ⇒ at most two nonzero.
    Inputs are batched `(n_cg, 3, 3)`.
    """
    import jax.numpy as jnp

    W = jnp.einsum("nij,njk,nkl,nlm->nim", Cinv, M, Cinv, A)  # (n_cg, 3, 3)
    ev = jnp.linalg.eigvals(W)                                # complex (n_cg, 3)
    ev = jnp.sort(jnp.real(ev), axis=-1)[:, ::-1]             # descending real part
    lam1 = jnp.maximum(ev[:, 0], 0.0)
    lam2 = jnp.maximum(ev[:, 1], 0.0)
    return lam1, lam2


# ---------------------------------------------------------------------------
# glitch non-centrality matrix M_cg(θ_g)
# ---------------------------------------------------------------------------

def build_glitch_noncentrality(
    fine_freqs: np.ndarray,
    cg_assignment: np.ndarray,
    n_cg: int,
    *,
    T_arm: float | None = None,
    tf_xyz: np.ndarray | None = None,
    channel_basis_mat: np.ndarray,
    t_obs: float,
    beta_low: float,
    beta_high: float,
    n_beta: int = 256,
):
    """Build the per-eval glitch non-centrality `M_cg(log_dv, log_beta)`.

    `M_cg = (e^{2·log_dv} / t_obs) · Σ_{f∈cg} |g(f;β)|² (B T(f))(B T(f))†`, with

        |g(f;β)|² = 4 β² / ( c² ω² (1 + β² ω²)² ),   ω = 2πf
        T(f)      = single-link TM → XYZ TDI 2.0 transfer of the glitch's MOSA
        B         = channel-basis rotation (I for XYZ, aet_mat for AET)

    Supply the transfer in exactly one of two ways:

    * ``T_arm`` (legacy): the link-12 equal-arm closed form is built internally
      from that scalar arm light-travel time.
    * ``tf_xyz``: an explicit ``(3, n_fine)`` XYZ transfer, e.g. column `mosa_id`
      of ``templates.compute_tm_link_transfer_xyz_on_grid``. This is how a run
      using ``glitch.family="muratore_shapelet_general"`` (one glitch, but on any
      MOSA, and with unequal/keplerian arms) gets a matching likelihood. The math
      below is untouched: only which `T(f)` goes in changes.

    Rank note: whichever MOSA is used, exactly one XYZ component of `T` is
    identically zero, so `M_cg` stays rank <= 2 in the XYZ basis and the
    ``log_0f1_tilde_rank2`` / ``_w_eigenvalues_rank2`` path remains exact. That
    holds for unequal arms too (the zero is structural: the third Michelson does
    not use that arm). It would NOT hold for two simultaneous glitches on
    DIFFERENT arms, which is why this builder models exactly one glitch.

    The link transfer `T(f)T(f)†` is θ_g-INDEPENDENT, so we precompute COLD the
    β-grid of binned responses `P_cg(β_k) = Σ_{f∈cg} (4/(c²ω²)) β_k²/(1+β_k²ω²)²
    (BT)(BT)†` on the SAME fine grid + coarse assignment the simulator used (so
    the model M_cg is consistent with how the obs glitch was injected). Per eval
    we only linearly-interpolate `P_cg` over `log10 β` and scale by
    `e^{2·log_dv}/t_obs`: no fine grid touched in the loop (jit/vmap-friendly,
    no memory blowup).

    Returns `m_cg_fn(log_dv, log_beta) -> M_cg (n_cg, 3, 3) complex`, jittable.
    """
    import jax.numpy as jnp
    from ..simulator.templates import C_LIGHT_M_PER_S

    if (T_arm is None) == (tf_xyz is None):
        raise ValueError(
            "build_glitch_noncentrality needs exactly one of `T_arm` (link-12 "
            "equal-arm closed form) or `tf_xyz` ((3, n_fine) explicit XYZ "
            f"transfer); got T_arm={T_arm!r}, tf_xyz="
            f"{None if tf_xyz is None else np.shape(tf_xyz)}"
        )

    fine_freqs = np.asarray(fine_freqs, dtype=np.float64)
    omega = 2.0 * np.pi * fine_freqs
    B = np.asarray(channel_basis_mat, dtype=np.complex128)

    if tf_xyz is not None:
        T_xyz = np.asarray(tf_xyz, dtype=np.complex128)
        if T_xyz.shape != (3, fine_freqs.shape[0]):
            raise ValueError(
                f"tf_xyz must be (3, n_fine)=(3, {fine_freqs.shape[0]}); "
                f"got {T_xyz.shape}"
            )
    else:
        # Link-12 equal-arm closed form on the fine grid: (3, n_fine).
        two_pi_f_T = omega * float(T_arm)
        tfx = np.exp(-8j * two_pi_f_T) * (-1.0 + np.exp(4j * two_pi_f_T)) ** 2
        tfy = 8.0 * np.exp(-4j * two_pi_f_T) * np.sin(2.0 * two_pi_f_T) * np.sin(two_pi_f_T)
        tfz = np.zeros_like(tfx)
        T_xyz = np.stack([tfx, tfy, tfz], axis=0)             # (3, n_fine)

    T_chan = B @ T_xyz                                        # (3, n_fine)
    # G_f = (B T)(B T)†  -> (n_fine, 3, 3)
    G_f = np.einsum("if,jf->fij", T_chan, np.conjugate(T_chan))
    a_f = 4.0 / (C_LIGHT_M_PER_S ** 2 * omega ** 2)           # β-independent (n_fine,)

    # COLD β-grid precompute of the binned response P_cg(β_k).
    log_beta_grid = np.linspace(np.log10(beta_low), np.log10(beta_high), int(n_beta))
    beta_grid = 10.0 ** log_beta_grid
    P_grid = np.zeros((int(n_beta), int(n_cg), 3, 3), dtype=np.complex128)
    assign = np.asarray(cg_assignment, dtype=np.int64)
    for k, beta in enumerate(beta_grid):
        w = a_f * beta ** 2 / (1.0 + (beta * omega) ** 2) ** 2  # (n_fine,) |g|²
        wG = w[:, None, None] * G_f                              # (n_fine, 3, 3)
        np.add.at(P_grid[k], assign, wG)

    log_beta_grid_j = jnp.asarray(log_beta_grid)
    P_grid_j = jnp.asarray(P_grid)
    inv_t_obs = 1.0 / float(t_obs)
    n_beta_i = int(n_beta)

    def m_cg_fn(log_dv: Any, log_beta: Any) -> Any:
        """M_cg(log_dv, log_beta) -> (n_cg, 3, 3) complex. log_beta is log10 β."""
        lb = jnp.clip(log_beta, log_beta_grid_j[0], log_beta_grid_j[-1])
        # linear interpolation index along the (uniform) log-β grid
        pos = (lb - log_beta_grid_j[0]) / (log_beta_grid_j[-1] - log_beta_grid_j[0]) * (n_beta_i - 1)
        i0 = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, n_beta_i - 2)
        frac = pos - i0.astype(jnp.float64)
        P = (1.0 - frac) * P_grid_j[i0] + frac * P_grid_j[i0 + 1]   # (n_cg, 3, 3)
        scale = jnp.exp(2.0 * jnp.asarray(log_dv, dtype=jnp.float64)) * inv_t_obs
        return scale * P

    return m_cg_fn, log_beta_grid, P_grid


# ---------------------------------------------------------------------------
# glitch detectability (matched-filter SNR)
# ---------------------------------------------------------------------------

def glitch_matched_filter_snr_per_bin(C: Any, M: Any) -> Any:
    """Per-coarse-bin matched-filter SNR^2 of the glitch against the background.

    `snr2_cg = Re tr(C_cg^{-1} M_cg)`. Summed over bins this is EXACTLY the
    `-tr(C^{-1} M)` glitch-penalty term of `noncentral_wishart_loglikelihood`
    (same `sym_matrix_inv`, same einsum), so the SNR a diagnostic reports is the
    very quantity the L1 non-central Wishart responds to: there is no separate,
    possibly-inconsistent SNR formula. `M_cg` already carries the per-bin DOF
    (it is the fine-bin outer-product sum `Sigma_{f in cg} dz dz^dagger`), so no
    extra `N_cg` factor is applied here.

    Parameters
    ----------
    C : (n_cg, 3, 3) complex: total background covariance per coarse bin.
    M : (n_cg, 3, 3) complex: glitch non-centrality (from `build_glitch_noncentrality`).

    Returns
    -------
    (n_cg,) real array of per-bin SNR^2 contributions. `sqrt(sum(...))` = total SNR.
    """
    import jax.numpy as jnp
    from backgrounds.utils import sym_matrix_inv

    Cinv, _ = sym_matrix_inv(C)
    return jnp.real(jnp.einsum("nij,nji->n", Cinv, M))


# ---------------------------------------------------------------------------
# per-bin log-likelihood reductions
# ---------------------------------------------------------------------------

def noncentral_wishart_loglikelihood(
    C: Any,
    A: Any,
    dof: Any,
    M: Any,
    *,
    method: str = "bessel",
    k_max: int = 64,
) -> Any:
    """EXACT non-central complex Wishart log-likelihood (summed over bins).

    Parameters
    ----------
    C   : (n_cg, 3, 3) complex: model covariance per bin (scale matrix).
    A   : (n_cg, 3, 3) complex: A_cg = N_cg · S_hat_cg (unnormalised sample cov).
    dof : (n_cg,) float: N_cg per bin.
    M   : (n_cg, 3, 3) complex: glitch non-centrality matrix (Hermitian PSD, rank ≤ 2).
    method : `"bessel"` (default, production) uses the rank-1 ₀F₁(N; tr(W))
        modified-Bessel closed form: exact for rank-1 M (and M is very nearly
        rank-1 per bin), O(1) per bin, stable at all SNR. `"series"` uses the
        full rank-2 ₀F̃₁ Schur series on both eigenvalues (exact at small λ, but
        K~√(Nλ) terms, so only practical for low-SNR validation).

    Returns the real scalar Σ_cg log L_cg. Reduces EXACTLY to the central
    `wishart_loglikelihood(C, S_hat, dof)` when M = 0 (then ₀F̃₁ = 1, penalty = 0).
    """
    import jax.numpy as jnp
    from backgrounds.utils import sym_matrix_inv

    Cinv, det = sym_matrix_inv(C)                       # (n_cg,3,3), (n_cg,)
    dof = jnp.asarray(dof, dtype=jnp.float64)

    # Central term: -N logdet C - tr(C^{-1} A).
    tr_Cinv_A = jnp.real(jnp.einsum("nij,nji->n", Cinv, A))
    central = -(dof * jnp.log(jnp.real(det)) + tr_Cinv_A)

    # Glitch penalty: -tr(C^{-1} M).
    tr_Cinv_M = jnp.real(jnp.einsum("nij,nji->n", Cinv, M))
    penalty = -tr_Cinv_M

    # Glitch-data overlap: log 0F1tilde(N; W),  W = C^{-1} M C^{-1} A.
    if method == "bessel":
        # rank-1: λ_eff = tr(W) (= λ1 + λ2 ≈ λ1 since M is rank-1 per bin).
        lam_eff = jnp.real(jnp.einsum("nij,njk,nkl,nli->n", Cinv, M, Cinv, A))
        overlap = log_0f1_bessel(dof, jnp.maximum(lam_eff, 0.0))
    elif method == "series":
        lam1, lam2 = _w_eigenvalues_rank2(Cinv, M, A)
        overlap_series = log_0f1_tilde_rank2(dof, lam1, lam2, k_max=k_max)
        # DOF=1 bins: the rank-2 ₀F̃₁ series is SINGULAR ((N-1)_b = (0)_b = 0 for
        # b>=1, a degenerate p=3 Wishart at N<p). Route those bins through the
        # rank-1 Bessel overlap (finite, and accurate per the rank-1 note).
        overlap_bessel = log_0f1_bessel(dof, lam1 + lam2)
        overlap = jnp.where(dof <= 1.0 + 1e-9, overlap_bessel, overlap_series)
    else:
        raise ValueError(f"method must be 'bessel' or 'series', got {method!r}")

    return jnp.real(jnp.sum(central + penalty + overlap))


def central_augmented_loglikelihood(
    C: Any,
    A: Any,
    dof: Any,
    M: Any,
) -> Any:
    """Moment-matched CENTRAL-AUGMENTED fallback: central Wishart with C̃ = C + M/N.

    Matches E[A] = N·C + M (so the glitch power is folded into the scale) but
    NOT the full ₀F̃₁ overlap structure. Far cheaper than the exact form (no
    series), reuses `backgrounds.analysis.wishart_loglikelihood`. Selectable as
    a fast workhorse / cross-check; the exact form above is the gold standard.
    """
    import jax.numpy as jnp
    from backgrounds.analysis import wishart_loglikelihood

    dof = jnp.asarray(dof, dtype=jnp.float64)
    C_aug = C + M / dof[:, None, None]
    S_hat = A / dof[:, None, None]
    return wishart_loglikelihood(C_aug, S_hat, dof)
