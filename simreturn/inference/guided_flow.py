"""PAUSED (2026-11-06): likelihood correction by a guided probability-flow ODE with
exact reweighting (Route B); last used by run29 and runs 43/44 (2026-07); known
issues: the negative verdict on guidance is not settled; the Heun map was never
combined with guidance; resume: scripts/science_guided_is.py. See DEPRECATED.md.

Route B: guided probability-flow ODE sampler with EXACT discrete-map density.

Deterministic alternative to the production IS proposal (PF-ODE draws from
`sampling.py` plus the inverse-PF-ODE density of `log_prob.py`): integrate the
model's probability-flow ODE FORWARD (noise -> data), optionally bent by an
inference-time guidance force toward `likelihood x prior`, and read the
proposal density off the SAME pass by accumulating the exact log|det| of each
discrete step's Jacobian (d x d via jacfwd; d = theta_dim). The discrete
Euler/Heun map ITSELF is the proposal, so `log q~` is exact for the map
actually run: no solver-tolerance caveat and no separate inverse solve.

Design:

  field       u(z, t) = 1/2 g(t)^2 [ s_phi(z, t) + G(z, t) ] - f(t) z     (VESDE: f = 0)
  force       G(z, t) = lam(t) * [ grad_z log L(phys(m~)) + grad log p^pr_{t_ref}(m~)
                                   - s_phi(m~, t_ref) ]
              m  = z + sigma_k(t)^2 s_phi(z, t)   (Tweedie, alpha_t = 1)
              m~ = clamp_box(m)  (componentwise HARD clamp into the closed
              z-space prior box: waveform/PSD models fail outside the physical
              range, and autodiff through the piecewise-linear clamp correctly
              drops the normal force component at the wall)
  prior term  grad log p^pr_{t_ref} = the ANALYTIC noised-box-prior score
              (per-dim inverse-Mills pair at the SAME sigma as the score
              reference). This is the diffusion's own mollification of the box:
              s_phi(., t_ref) contains an annealed wall of width sigma_k(t_ref),
              and subtracting it WITHOUT the matching prior wall manufactures a
              spurious OUTWARD O(1/sigma_ref) push that evacuates the boundary
              layer (guided draws rail out of the box and every IS weight goes
              to zero). With the matched term the two walls cancel exactly for
              a perfect net; the residual then points along the network's wall
              ERROR (inward if it under-rails, outward if it leaks). No ad-hoc
              wall or padded clip.
  schedule    lam(t) = lambda0 / (1 + sigma_k(t)^2 / sigma_gate^2)
  pullback    "identity" (G = F; VESDE alpha=1 makes this the cheap surrogate
              exactly) or "tweedie_vjp" (G = J_m^T F, one VJP through the net)

  SCALE NOTE: the exact pullback J_m^T = (I +
  sigma_k^2 ds/dz)^T damps the force by ~ sigma_post^2 / (sigma_k^2 +
  sigma_post^2), where sigma_post ~ 1e-2 z-units for our sharp GW posteriors.
  The cheap G = F mode discards that damping, so the gate must supply it:
  sigma_gate must sit at the POSTERIOR scale (default 0.05), NOT at the data
  scale 1.0, or the mid-trajectory force is ~1e4 too strong and the map folds
  or explodes. sigma_gate is therefore a first-class sweep knob. As a hard
  backstop, the guidance VELOCITY is smoothly capped at `force_vmax` z-units
  per unit t (trust region): any (lambda0, sigma_gate) at worst saturates,
  never explodes; the density stays exact because the cap is part of the field.

  STABILITY BOUND for force_vmax: the cap bounds the velocity but NOT its
  gradient; a capped force that turns on the scale
  s = min(sigma_gate, sigma_post) has |dv/dz| ~ vmax/s, and the explicit map
  FOLDS once eta |dv/dz| > 2. Choose
      force_vmax < 2 * num_steps * min(sigma_gate, sigma_post) / T_span,
  i.e. ~4 for M=200 and sigma_post ~ 1e-2 (a cap far above it folds a large
  fraction of draws). Folds are always caught by the det-sign guard; this
  bound is how to avoid paying for invalidated runs.
  weights     the EXACT hard-box prior lives in the WEIGHTS only
              (refine.importance_reweight); proposal mass within
              O(sigma_k(t_ref)) outside the box gets w = 0: a small rejection
              fraction reported as `oob_frac`, and the mechanism that sharpens
              the sigma-smoothed rail into the exact edge on railing posteriors.
  odometer    per step k: J_k = jacfwd(step_k)(z)  (d x d), A += log|det J_k|,
              det-sign flips counted (a non-positive det = non-bijective step =
              the run is flagged; density formula assumes injectivity).
  density     log q~_z(theta_0) = log N(z_T; m_T, s_T^2) - A;
              log q~_phys = log q~_z - const affine log-Jacobian (reused from
              `log_prob._latent_to_physical_log_jacobian`).

`lambda0 = 0` on a sampler built without `target_logpdf` (what
`guided_sample_posterior` builds at `lambda0 = 0`) skips the force entirely and
is the plain "PF-ODE sampling + exact discrete density" baseline; a sampler
built WITH a target still evaluates the force at `lambda0 = 0` and scales it by
zero.

FM checkpoints: a checkpoint that resolves to `velocity_ode` takes a dedicated
branch: the trained velocity field IS the drift, integrated FORWARD in FM time
(T_min source -> T_max data) from the exact N(0, source_std^2) interpolant
source. With `sampler_map="heun"` the discrete map matches
`sampling._velocity_ode_sample` on its uniform grid term-for-term
(`test_fm_odometer_matches_production_heun_map`), and the same odometer then
yields the exact log q of the FM proposal. Guidance (lambda>0) is NOT
implemented for FM. A dual checkpoint follows its resolved sampler (the
velocity ODE takes this branch, the `score_sde` reuse the DSM one); only the
eps(t) SDE (`epsilon_interpolant`) is refused. The dispatch is on the resolved
sampler kind, not on `sde_name`, because FM checkpoints also stamp
`sde_name="vesde"`.

Correctness note: ANY force is admissible: the weights `w = L pi / q~` target
the exact posterior regardless. Guidance moves where samples land; the weights
define what they mean. Ill-posedness/misspecification therefore shows up in
eps (ESS fraction), `oob_frac`, log Z and the (still-railing, if railing)
weighted posterior: never hidden by the force.

Runs in the `simformer_guided` env (simformer clone + backgrounds installed) so
the exact likelihood gradient is available in-process; with `lambda0 = 0` the
plain simformer env suffices. Enable x64 BEFORE importing this module when the
target likelihood needs it (LISA PSDs underflow in f32); the network itself
stays float32 (the odometer casts its state down at the score boundary and back
up, see `_make_field`).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..core.contracts import ModelCheckpoint, PosteriorSamples
from .log_prob import (
    _latent_to_physical_log_jacobian,
    _params_are_normalized,
    _preprocess_and_cond,
    _theta_node_ids,
)

_DEFAULT_BATCH = 256


# ---------------------------------------------------------------------------
# Context: everything the integrator needs, built once per (ckpt, x_obs)
# ---------------------------------------------------------------------------

@dataclass
class _GuidedCtx:
    model: Any                 # DSM: scoresbibm AllConditionalScoreModel; FM: None
    node_id: Any               # (total,) jnp int
    cond: np.ndarray           # (total,) bool, data tokens True
    base_full: Any             # (total,) jnp, z-scored x_obs pinned on cond tokens
    theta_dim: int
    T_min: float
    T_max: float
    sigma_min: float
    sigma_max: float
    mean_end: Any              # (d,) base-marginal mean on free tokens
    std_end: Any               # (d,) base-marginal std on free tokens
    z_lo: Any                  # (d,) prior box low edge in latent (z) coords
    z_hi: Any                  # (d,) prior box high edge in latent coords
    kind: str = "score_sde"    # resolved sampler family: "score_sde" (DSM) | "velocity_ode" (FM)
    fm: Any = None             # FM: the production _FMSamplerCtx (None for DSM)


def _prior_box_latent(ckpt: ModelCheckpoint, theta_dim: int):
    """Prior box in latent coords (normalize_params: physical box -> [-1,1] -> zscore)."""
    import jax.numpy as jnp

    z = ckpt.z_score
    tid = _theta_node_ids(ckpt)
    mu = np.asarray(z.mean).reshape(-1)[tid]
    sd = np.asarray(z.std).reshape(-1)[tid]
    sd = np.maximum(sd, float(getattr(z, "min_std", 0.0) or 0.0))
    if _params_are_normalized(ckpt):
        lo_n, hi_n = -np.ones(theta_dim), np.ones(theta_dim)
    else:
        lo_n, hi_n = ckpt.simulation_metadata.schema.prior_low_high()
    return jnp.asarray((lo_n - mu) / sd), jnp.asarray((hi_n - mu) / sd)


def _build_ctx_fm(
    ckpt: ModelCheckpoint, x_obs_pp: np.ndarray, cond: np.ndarray,
    *, cache_data_embedding: bool,
) -> _GuidedCtx:
    """FM (fm_velocity / velocity-ODE) context.

    The trained VELOCITY FIELD is the ODE drift, integrated FORWARD in FM time
    (T_min = source/noise -> T_max = data) from the exact N(0, source_std^2)
    source: no g^2/score transform, no reverse grid, no Tweedie machinery.
    Reuses the production `_FMSamplerCtx` (z-scoring, pinned conditioned
    tokens, dual-tuple velocity extraction, exact data-embedder cache) so, with
    `sampler_map="heun"`, the odometer's discrete map is the production Heun map
    of `sampling._velocity_ode_sample` (uniform grid) restricted to the free
    theta block.
    """
    import jax.numpy as jnp

    from .log_prob import _full_node_id
    from .sampling import _FMSamplerCtx

    fm_ctx = _FMSamplerCtx(
        ckpt, np.asarray(_full_node_id(ckpt)), x_obs_pp, cond,
        cache_data_embedding=cache_data_embedding,
    )
    theta_dim = int(ckpt.simulation_metadata.schema.theta_dim)
    dmd = ckpt.diffusion_metadata
    z_lo, z_hi = _prior_box_latent(ckpt, theta_dim)
    return _GuidedCtx(
        model=None, node_id=fm_ctx.node_id_j, cond=np.asarray(cond, dtype=bool),
        base_full=fm_ctx.cond_full_z[0, :, 0].astype(jnp.float32),
        theta_dim=theta_dim,
        T_min=float(fm_ctx.T_min), T_max=float(fm_ctx.T_max),
        sigma_min=float(dmd.sigma_min if dmd.sigma_min is not None else 0.01),
        sigma_max=float(dmd.sigma_max if dmd.sigma_max is not None else 10.0),
        # FM base marginal at T_min: the exact interpolant source N(0, source_std^2)
        mean_end=jnp.zeros((theta_dim,)),
        std_end=float(fm_ctx.source_std) * jnp.ones((theta_dim,)),
        z_lo=z_lo, z_hi=z_hi,
        kind="velocity_ode", fm=fm_ctx,
    )


def _build_ctx(
    ckpt: ModelCheckpoint, x_obs: np.ndarray, *, cache_data_embedding: bool = True,
) -> _GuidedCtx:
    import jax.numpy as jnp

    from .sampling import _build_scoresbibm_model, _effective_sampler_kind

    # Dispatch on the checkpoint's resolved sampler family, not on `sde_name`:
    # FM checkpoints also stamp sde_name="vesde", so the vesde guard below cannot
    # tell them apart, and an FM velocity head fed through the 0.5*g^2*score
    # reverse field gives garbage draws AND a garbage density.
    kind = _effective_sampler_kind(ckpt)
    if kind not in ("score_sde", "velocity_ode"):
        raise NotImplementedError(
            "guided_flow supports DSM (score_sde) and fm_velocity (velocity_ode) "
            f"checkpoints; got resolved sampler kind {kind!r} (dual/eps(t)-SDE "
            "checkpoints have no odometer branch)."
        )

    x_obs_pp, cond = _preprocess_and_cond(ckpt, x_obs)

    if kind == "velocity_ode":
        return _build_ctx_fm(
            ckpt, x_obs_pp, cond, cache_data_embedding=cache_data_embedding,
        )

    dmd = ckpt.diffusion_metadata
    if str(dmd.sde_name).lower() != "vesde":
        raise NotImplementedError(
            f"guided_flow supports VESDE DSM checkpoints only; got sde_name={dmd.sde_name!r}."
        )
    # Exact data-embedder cache (default ON): every field evaluation
    # pins the data tokens to the SAME `base_full` values (only the free theta
    # entries vary), and the diffusion time enters the transformer layers, never
    # the embedder: so the embedder output (most of the forward FLOPs) is a
    # per-observation constant, for lambda=0 AND guided runs alike (the Route B
    # force acts on theta only). The theta-jacobian (the exact discrete-map
    # density) is untouched: cached tokens are constants w.r.t. the jacfwd
    # tangents. Falls back to the uncached path (with a warning) when the
    # embedder param subtree cannot be matched on a legacy checkpoint.
    cache_pp = x_obs_pp if cache_data_embedding else None
    try:
        model, node_id, T_min, T_max = _build_scoresbibm_model(
            ckpt, cache_x_obs_pp=cache_pp,
        )
    except ValueError as exc:
        if cache_pp is None:
            raise
        warnings.warn(
            f"guided_flow: data-embedder cache unavailable ({exc}); "
            "falling back to the uncached per-step embedder.",
            stacklevel=2,
        )
        model, node_id, T_min, T_max = _build_scoresbibm_model(ckpt)

    node_id_j = jnp.asarray(node_id)
    x_o = jnp.asarray(np.asarray(x_obs_pp).reshape(-1))
    x_o_z = model._z_score_if_needed(x_o, node_id_j, jnp.asarray(cond))

    total = int(node_id.shape[0])
    # f32: the network island runs in float32 (haiku params); the f64 odometer
    # state is cast down at the score boundary and back up on the way out
    base_full = jnp.zeros((total,), dtype=jnp.float32).at[jnp.asarray(cond)].set(
        x_o_z.astype(jnp.float32)
    )

    theta_dim = int(ckpt.simulation_metadata.schema.theta_dim)
    # Base marginal at T_max per free token: same per-node stats scoresbibm's
    # `_sample` uses (built from the same dummy-data sde init).
    mean_end = jnp.asarray(model.marginal_end_mean)[node_id_j][: theta_dim]
    std_end = jnp.asarray(model.marginal_end_std)[node_id_j][: theta_dim]

    z_lo, z_hi = _prior_box_latent(ckpt, theta_dim)

    return _GuidedCtx(
        model=model, node_id=node_id_j, cond=np.asarray(cond, dtype=bool),
        base_full=base_full, theta_dim=theta_dim,
        T_min=float(T_min), T_max=float(T_max),
        sigma_min=float(dmd.sigma_min if dmd.sigma_min is not None else 0.01),
        sigma_max=float(dmd.sigma_max if dmd.sigma_max is not None else 10.0),
        mean_end=mean_end, std_end=std_end, z_lo=z_lo, z_hi=z_hi,
        kind="score_sde", fm=None,
    )


def _latent_to_physical_fn(ckpt: ModelCheckpoint):
    """jnp-traceable latent z -> PHYSICAL theta (inverse of `_encode_theta_to_latent`)."""
    import jax.numpy as jnp

    schema = ckpt.simulation_metadata.schema
    z = ckpt.z_score
    tid = _theta_node_ids(ckpt)
    mu = jnp.asarray(np.asarray(z.mean).reshape(-1)[tid])
    sd_np = np.asarray(z.std).reshape(-1)[tid]
    sd = jnp.asarray(np.maximum(sd_np, float(getattr(z, "min_std", 0.0) or 0.0)))
    if _params_are_normalized(ckpt):
        low, high = schema.prior_low_high()
        low = jnp.asarray(np.asarray(low, dtype=np.float64))
        high = jnp.asarray(np.asarray(high, dtype=np.float64))

        def phys(z_theta):
            return (z_theta * sd + mu + 1.0) * 0.5 * (high - low) + low
    else:
        def phys(z_theta):
            return z_theta * sd + mu
    return phys


def _noised_box_prior_score(z, z_lo, z_hi, sigma):
    """Analytic score of the sigma-noised uniform-box prior, per dimension.

    p^pr_sigma(z_j) prop Phi((b_j - z_j)/sigma) - Phi((a_j - z_j)/sigma), so

      d/dz_j log p^pr = [phi((a_j-z_j)/sigma) - phi((b_j-z_j)/sigma)]
                        / (sigma * [Phi((b_j-z_j)/sigma) - Phi((a_j-z_j)/sigma)])

    Near an upper edge this is the inverse-Mills wall -phi(u)/(sigma Phi(-u)),
    u = (z_j - b_j)/sigma. Evaluated only at CLAMPED points (z in [a, b]), where
    the denominator is >= ~1/2 x interior mass: no underflow guards needed
    beyond a tiny floor.
    """
    import jax.numpy as jnp
    from jax.scipy.special import ndtr

    ua = (z_lo - z) / sigma
    ub = (z_hi - z) / sigma
    inv_sqrt2pi = 0.3989422804014327
    phi_a = inv_sqrt2pi * jnp.exp(-0.5 * ua ** 2)
    phi_b = inv_sqrt2pi * jnp.exp(-0.5 * ub ** 2)
    denom = jnp.maximum(ndtr(ub) - ndtr(ua), 1e-300)
    return (phi_a - phi_b) / (sigma * denom)


# ---------------------------------------------------------------------------
# Field assembly
# ---------------------------------------------------------------------------

def _make_field(
    ckpt: ModelCheckpoint,
    ctx: _GuidedCtx,
    target_logpdf: Callable[[Any], Any] | None,
    *,
    guided: bool,
    t_ref: float,
    pullback: str,
    residual: bool,
):
    """Return u(z_theta, t): the downhill (noise -> data) guided PF-ODE field.

    Step convention: `_scan_one` advances `z_next = z + (t - t_next) * u`. On
    the DSM grid (t DESCENDING T_max -> T_min) `t - t_next > 0`, so `u` is the
    velocity toward data per unit of DECREASING t. On the FM grid (t ASCENDING
    T_min -> T_max) `t - t_next < 0`, so the FM branch returns the NEGATED
    network velocity: the composed Heun step is then term-for-term the
    production `_velocity_ode_sample` update  z + dt/2 (v1 + v2(z + dt v1)).
    """
    import jax
    import jax.numpy as jnp

    model, cond = ctx.model, ctx.cond
    cond_j = jnp.asarray(cond)
    free_j = ~cond_j

    if ctx.kind == "velocity_ode":
        if guided or target_logpdf is not None:
            raise NotImplementedError(
                "guided_flow: guidance (lambda>0 / target_logpdf) is not "
                "implemented for FM checkpoints; build the sampler without "
                "target_logpdf and run lambda0=0 only."
            )
        fm = ctx.fm
        base_full = ctx.base_full  # (total,) f32, z-scored obs pinned, zeros on theta

        def u_fm(z_theta, t, cfg):  # noqa: ARG001 (cfg unused; uniform signature)
            # f32 network island inside the f64 odometer, exactly as the DSM
            # branch: cast in, cast out; jacfwd tangents pass through the casts.
            z32 = z_theta.astype(jnp.float32)
            X = base_full.at[free_j].set(z32).reshape(1, -1, 1)
            v = fm.velocity(jnp.reshape(t, ()).astype(jnp.float32), X)
            # NEGATED: see the step-convention note in the docstring.
            return -v[0, :, 0][free_j].astype(z_theta.dtype)

        return u_fm

    log_ratio = float(np.log(ctx.sigma_max / ctx.sigma_min))

    def kernel_var(t):
        # VESDE perturbation-kernel variance sigma_k(t)^2 (alpha_t = 1), in the
        # TRAINED convention: probjax VESDE.marginal_variance = sigma_min^2 r^{2t}
        # (Song form, sigma(0) = sigma_min), NOT the SDE-from-delta form
        # sigma_min^2 (r^{2t} - 1). Their relative difference is 1/(r^{2t} - 1),
        # appreciable only at small t; near t = 0 the delta form goes to zero,
        # so at t_ref = T_min it understates sigma_ref by a large factor, making
        # the noised-prior wall far too sharp at the box edges it exists to
        # match.
        return ctx.sigma_min ** 2 * jnp.exp(2.0 * log_ratio * t)

    def g2(t):
        # g(t)^2 = d sigma_k^2 / dt (VESDE diffusion squared).
        return 2.0 * log_ratio * ctx.sigma_min ** 2 * jnp.exp(2.0 * log_ratio * t)

    def score_theta(z_theta, t):
        # f32 network island inside the f64 odometer: cast in, cast out. The
        # jacfwd tangents pass through the casts (J at f32 precision, ample).
        z32 = z_theta.astype(jnp.float32)
        X = ctx.base_full.at[free_j].set(z32).reshape(1, -1, 1)
        t32 = jnp.atleast_1d(t).astype(jnp.float32)
        s = model.model_fn(model.params, t32, X, ctx.node_id, cond_j)
        return s.reshape(-1)[free_j].astype(z_theta.dtype)

    if not guided:
        def u_plain(z_theta, t, cfg):  # noqa: ARG001 (cfg unused; uniform signature)
            return 0.5 * g2(t) * score_theta(z_theta, t)
        return u_plain

    phys = _latent_to_physical_fn(ckpt)
    # The odometer takes SECOND derivatives of target_logpdf (jacfwd of this
    # grad): the target must be Hessian-safe in f64. The production Wishart
    # closure is NOT (1e-40-scale covariances overflow the cofactor inverse at
    # Hessian order): pass the rescaled force twin, e.g.
    # `reference.wishart.build_force_loglikelihood`.
    grad_target = jax.grad(lambda z_th: jnp.sum(target_logpdf(phys(z_th))))
    # trained-convention kernel std at the reference time (see kernel_var note):
    # sigma_ref(T_min) ~ sigma_min, the smoothing scale of the network's
    # own wall that the noised-prior term must match
    sigma_ref = float(ctx.sigma_min * np.exp(log_ratio * t_ref))

    def u_guided(z_theta, t, cfg):
        # cfg = (lambda0, sigma_gate, force_vmax): TRACED scalars, so one
        # compiled graph serves a whole (lambda0 x sigma_gate) sweep.
        lam, sg, vmax = cfg[0], cfg[1], cfg[2]
        s = score_theta(z_theta, t)

        def m_fn(z_th):
            return z_th + kernel_var(t) * score_theta(z_th, t)

        # HARD componentwise clamp into the closed z-space prior box: the
        # physics models fail outside the physical range, and autodiff through
        # the piecewise-linear clamp drops the normal force at the wall.
        m_c = jnp.clip(m_fn(z_theta), ctx.z_lo, ctx.z_hi)
        F = grad_target(m_c)
        if residual:
            # residual tilt h = L p^pr / q_phi: the analytic noised-box-prior
            # score at the SAME sigma as the score reference (the two annealed
            # walls cancel exactly for a perfect net; the leftover points along
            # the network's wall error), minus the model's own belief.
            # residual=False is the DPS-style h = L ablation (no prior/belief
            # terms): it double-counts the likelihood on a posterior model.
            F = F + _noised_box_prior_score(m_c, ctx.z_lo, ctx.z_hi, sigma_ref)
            F = F - score_theta(m_c, t_ref)
        if pullback == "tweedie_vjp":
            _, vjp = jax.vjp(m_fn, z_theta)
            (F,) = vjp(F)
        elif pullback != "identity":
            raise ValueError(f"pullback must be 'identity' or 'tweedie_vjp', got {pullback!r}")
        gate = 1.0 / (1.0 + kernel_var(t) / (sg ** 2))
        G = lam * gate * F
        # Trust region: smoothly cap the guidance VELOCITY norm at force_vmax
        # (z-units per unit t) so no (lambda0, sigma_gate) can explode the map.
        vG = 0.5 * g2(t) * G
        vG_norm = jnp.sqrt(jnp.sum(vG ** 2) + 1e-30)
        vG = vG / (1.0 + vG_norm / vmax)
        return 0.5 * g2(t) * s + vG

    return u_guided


# ---------------------------------------------------------------------------
# Integrator + exact discrete-map odometer
# ---------------------------------------------------------------------------

def _scan_one(u3, ts, sampler_map: str):
    """Build `one(z_T, cfg) -> (z_0, A, flips)`: the full discrete map for a
    single draw with the exact per-step log|det| accumulator and det-sign flip
    counter. `u3(z, t, cfg)` is the field; cfg is a traced (3,) vector."""
    import jax
    import jax.numpy as jnp

    def step_pair(z, t, t_next, cfg):
        eta = t - t_next
        if sampler_map == "euler":
            return z + eta * u3(z, t, cfg)
        if sampler_map == "heun":
            u1 = u3(z, t, cfg)
            zp = z + eta * u1
            return z + 0.5 * eta * (u1 + u3(zp, t_next, cfg))
        raise ValueError(f"sampler_map must be 'euler' or 'heun', got {sampler_map!r}")

    def one(z_T, cfg):
        def scan_body(carry, tpair):
            z, A, flips = carry
            t, t_next = tpair
            step = lambda zz: step_pair(zz, t, t_next, cfg)
            J = jax.jacfwd(step)(z)
            sign, logabsdet = jnp.linalg.slogdet(J)
            z_new = step(z)
            return (z_new, A + logabsdet, flips + (sign <= 0)), None

        A0 = jnp.zeros((), dtype=z_T.dtype)
        f0 = jnp.zeros((), dtype=jnp.int32)
        (z0, A, flips), _ = jax.lax.scan(scan_body, (z_T, A0, f0), (ts[:-1], ts[1:]))
        return z0, A, flips

    return one


def _integrate_chunk(u_fn, z_T_chunk, ts, *, sampler_map: str):
    """Test-facing utility: run one batch through the discrete map with a plain
    2-arg field `u_fn(z, t)`. Returns (z_0, A, flips)."""
    import jax
    import jax.numpy as jnp

    one = _scan_one(lambda z, t, cfg: u_fn(z, t), jnp.asarray(ts), sampler_map)
    cfg = jnp.zeros((3,), dtype=z_T_chunk.dtype)
    return jax.jit(jax.vmap(one, in_axes=(0, None)))(z_T_chunk, cfg)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class GuidedSampler:
    """Build-once guided PF-ODE sampler.

    Compiles the integrator ONCE per (field structure, sampler_map, num_steps,
    batch shape); `(lambda0, sigma_gate, force_vmax)` are TRACED scalars, so a
    whole sweep over them reuses the single compiled graph (the compile is
    long, so this matters).

    `target_logpdf(theta_phys) -> scalar` is the log LIKELIHOOD in PHYSICAL
    theta units, jax-differentiable; omit it for a plain (lambda0=0-only)
    sampler, which also skips the force evaluations entirely. Do NOT add prior
    terms to it: the box prior enters the force as the analytic noised prior
    score (matched to the score-reference sigma, `residual=True`) and the
    weights as the exact hard box (`refine.importance_reweight`'s
    `prior_log_prob`), so neither belongs in the target.
    """

    def __init__(
        self,
        ckpt: ModelCheckpoint,
        x_obs: np.ndarray,
        *,
        target_logpdf: Callable[[Any], Any] | None = None,
        t_ref: float | None = None,
        sampler_map: str = "euler",
        num_steps: int | None = None,
        pullback: str = "identity",
        residual: bool = True,
        batch_size: int | None = None,
        cache_data_embedding: bool = True,
    ) -> None:
        import jax
        import jax.numpy as jnp

        from .sampling import _resolve_sampler_runtime, inference_checkpoint

        # The production network: the parameter EMA when the run samples from
        # it, i.e. the same network every `sample_posterior` posterior comes
        # from.
        ckpt = inference_checkpoint(ckpt)
        self.ckpt = ckpt
        self.ctx = _build_ctx(ckpt, x_obs, cache_data_embedding=cache_data_embedding)
        _, steps, _, _, _ = _resolve_sampler_runtime(ckpt, None, num_steps, None, None, {})
        self.steps = int(steps)
        self.sampler_map = sampler_map
        self.guided = target_logpdf is not None
        self.t_ref = float(self.ctx.T_min if t_ref is None else t_ref)
        self.pullback = pullback
        self.residual = bool(residual)
        self.batch_size = int(batch_size or _DEFAULT_BATCH)

        u3 = _make_field(
            ckpt, self.ctx, target_logpdf,
            guided=self.guided, t_ref=self.t_ref,
            pullback=pullback, residual=self.residual,
        )
        if self.ctx.kind == "velocity_ode":
            # FM forward time: exact N(0, source_std^2) source at T_min -> data
            # at T_max (the production `_velocity_ode_sample` grid).
            self._ts = jnp.linspace(self.ctx.T_min, self.ctx.T_max, self.steps + 1)
        else:
            self._ts = jnp.linspace(self.ctx.T_max, self.ctx.T_min, self.steps + 1)
        one = _scan_one(u3, self._ts, sampler_map)
        self._run_chunk = jax.jit(jax.vmap(one, in_axes=(0, None)))

    def run(
        self,
        n_samples: int,
        *,
        lambda0: float = 0.0,
        sigma_gate: float = 0.05,
        force_vmax: float | None = None,
        rng: Any = None,
        theta_true: np.ndarray | None = None,
    ) -> PosteriorSamples:
        """Draw `n_samples` WITH their exact proposal log-density.

        Returns a `PosteriorSamples` whose `log_q` is the exact density of the
        discrete map in physical units: feed `theta` + `log_q` straight into
        `refine.importance_reweight`. Extras carry the config + diagnostics
        (`det_flip_total` MUST be 0 for the density to be valid; `oob_frac` is
        the out-of-box fraction: an ill-posedness meter, not an error).
        """
        import jax
        import jax.numpy as jnp

        if lambda0 != 0.0 and not self.guided:
            raise ValueError("lambda0 != 0 on a sampler built without target_logpdf.")
        if rng is None:
            raise ValueError("Pass an explicit jax PRNG key as rng=.")

        t0 = time.time()
        ckpt, ctx = self.ckpt, self.ctx
        d = ctx.theta_dim
        if force_vmax is None:
            # half the folding bound 2 M min(sigma_gate, sigma_post) / T_span
            # (sigma_post ~ 1e-2 z-units heuristic; see module docstring)
            t_span = ctx.T_max - ctx.T_min
            force_vmax = self.steps * min(float(sigma_gate), 0.01) / t_span
        cfg = jnp.asarray([float(lambda0), float(sigma_gate), float(force_vmax)])

        # Base draw at the source end (DSM: VESDE marginal at T_max; FM: the
        # exact N(0, source_std^2) interpolant source at T_min) + its log-density.
        z_T = jax.random.normal(rng, (int(n_samples), d)) * ctx.std_end + ctx.mean_end
        log_q0 = jnp.sum(
            -0.5 * ((z_T - ctx.mean_end) / ctx.std_end) ** 2
            - jnp.log(ctx.std_end) - 0.5 * jnp.log(2.0 * jnp.pi),
            axis=1,
        )

        bs = min(self.batch_size, int(n_samples))
        z_T_np = np.asarray(z_T)
        z0_out = np.empty((int(n_samples), d), dtype=np.float64)
        A_out = np.empty(int(n_samples), dtype=np.float64)
        flips_out = np.empty(int(n_samples), dtype=np.int64)
        for start in range(0, int(n_samples), bs):
            chunk = z_T_np[start:start + bs]
            m = chunk.shape[0]
            if m < bs:  # pad to keep a single compiled shape
                chunk = np.concatenate([chunk, np.zeros((bs - m, d), chunk.dtype)], axis=0)
            z0_c, A_c, fl_c = self._run_chunk(jnp.asarray(chunk), cfg)
            z0_out[start:start + m] = np.asarray(z0_c)[:m]
            A_out[start:start + m] = np.asarray(A_c)[:m]
            flips_out[start:start + m] = np.asarray(fl_c)[:m]

        # Density of the forward map: log q~(z0) = log q0(z_T) - sum log|det J_k|.
        log_q_z = np.asarray(log_q0, dtype=np.float64) - A_out
        log_q_phys = log_q_z - _latent_to_physical_log_jacobian(ckpt)

        # latent -> physical, exactly like the respective production sampler path.
        if ctx.kind == "velocity_ode":
            fm = ctx.fm
            X = jnp.zeros((int(n_samples), fm.total, 1), jnp.float32)
            X = fm.pin(X.at[:, :d, 0].set(jnp.asarray(z0_out, jnp.float32)))
            theta_norm = fm.theta_from_X(X)
        else:
            theta_norm = np.asarray(ctx.model._un_z_score_if_needed(
                jnp.asarray(z0_out), ctx.node_id, jnp.asarray(ctx.cond)
            ))
        schema = ckpt.simulation_metadata.schema
        theta_phys = (
            schema.denormalize(theta_norm.astype(np.float32))
            if _params_are_normalized(ckpt) else theta_norm.astype(np.float32)
        )

        low, high = schema.prior_low_high()
        oob = np.any((theta_phys < low) | (theta_phys > high), axis=1)

        extras = {
            "sampling_method": (
                f"fm_exact_ode_{self.sampler_map}" if ctx.kind == "velocity_ode"
                else f"guided_pf_ode_{self.sampler_map}"
            ),
            "sampler_kind": ctx.kind,
            "num_steps": self.steps,
            "lambda0": float(lambda0),
            "sigma_gate": float(sigma_gate),
            "t_ref": self.t_ref,
            # trained-convention wall width; artifacts without this key were
            # made with the delta-form value (see `kernel_var`)
            "sigma_ref": float(ctx.sigma_min * np.exp(
                np.log(ctx.sigma_max / ctx.sigma_min) * self.t_ref)),
            "pullback": self.pullback,
            "force_vmax": float(force_vmax),
            "residual": self.residual,
            "batch_size": bs,
            "det_flip_total": int(flips_out.sum()),
            "det_flip_draws": int((flips_out > 0).sum()),
            "det_flip_draw_idx": [int(i) for i in np.nonzero(flips_out > 0)[0][:256]],
            "oob_frac": float(oob.mean()),
            "logq_method": "discrete-map-exact",
            "wallclock_s": time.time() - t0,
        }
        if extras["det_flip_total"] > 0:
            import logging
            logging.getLogger(__name__).warning(
                "guided_flow: %d det-sign flips across %d draws: the discrete map is "
                "non-injective at this step size; log_q is INVALID. Increase num_steps "
                "or reduce lambda0.", extras["det_flip_total"], extras["det_flip_draws"],
            )

        return PosteriorSamples(
            theta=theta_phys.astype(np.float32),
            schema=schema,
            source=f"simformer-guided-{self.sampler_map}",
            theta_true=None if theta_true is None else np.asarray(theta_true, np.float32),
            log_q=log_q_phys,
            extras=extras,
        )


def guided_sample_posterior(
    ckpt: ModelCheckpoint,
    x_obs: np.ndarray,
    n_samples: int,
    *,
    target_logpdf: Callable[[Any], Any] | None = None,
    lambda0: float = 0.0,
    sigma_gate: float = 0.05,
    t_ref: float | None = None,
    sampler_map: str = "euler",
    num_steps: int | None = None,
    pullback: str = "identity",
    force_vmax: float | None = None,
    residual: bool = True,
    batch_size: int | None = None,
    rng: Any = None,
    theta_true: np.ndarray | None = None,
    cache_data_embedding: bool = True,
) -> PosteriorSamples:
    """One-shot convenience wrapper around `GuidedSampler` (see its docstring).

    For sweeps over (lambda0, sigma_gate, force_vmax), build ONE GuidedSampler
    and call `.run` per config instead: this wrapper recompiles every call.
    """
    if lambda0 != 0.0 and target_logpdf is None:
        raise ValueError("lambda0 != 0 requires target_logpdf (the guidance force target).")
    sampler = GuidedSampler(
        ckpt, x_obs,
        target_logpdf=None if lambda0 == 0.0 else target_logpdf,
        t_ref=t_ref, sampler_map=sampler_map, num_steps=num_steps,
        pullback=pullback, residual=residual, batch_size=batch_size,
        cache_data_embedding=cache_data_embedding,
    )
    return sampler.run(
        n_samples, lambda0=lambda0, sigma_gate=sigma_gate,
        force_vmax=force_vmax, rng=rng, theta_true=theta_true,
    )
