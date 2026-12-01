"""Training-objective registry.

An :class:`Objective` bundles everything that distinguishes one training
objective (DSM, FM-velocity, dual-head) from the next:

  1. the probability **path** / SDE (``mean_fn`` / ``std_fn`` + time bounds),
  2. the per-``t`` loss **weighting** (DSM's ``weight_fn_kind`` dispatch),
  3. the network **head(s)** and their output scaling,
  4. the **loss** function (probjax's DSM loss, or its conditional flow and
     score matching loss for FM / dual).

``training/loop.py`` uses it as::

    objective = get_objective(cfg)
    path      = objective.build_path(sde_data, cfg)
    weight_fn = objective.build_weight_fn(path, cfg)
    ... build_score_network(output_scale_fn=objective.head_output_scale_fn(path, cfg),
                            head_spec=objective.head_spec(cfg)) ...
    loss_fn   = objective.make_loss_fn(apply_fn=..., path=path, weight_fn=weight_fn,
                                       node_id=node_id, cfg=cfg)

The registered objectives (``_OBJECTIVE_REGISTRY``):

  * ``"dsm"``: DELEGATES to the DSM/VESDE code (``model.sde.init_sde``,
    ``probjax.nn.loss_fn.denoising_score_matching_loss``, the single all-output
    score head); ``tests/test_objectives_seam_noop.py`` checks its loss and
    gradients bit-for-bit against a direct probjax DSM computation.
  * ``"fm_velocity"``: FM path functions, a velocity head, the velocity-ODE
    sampler.
  * ``"dual"``: velocity + score/denoiser heads; the two-term loss with optional
    per-term EMA balance; the epsilon(t) stochastic-interpolant SDE sampler as the
    class default, with the velocity-ODE and (dual + vp_equiv) the score-SDE reuse
    as selectable options.

The sampler adapter in ``inference/sampling.py`` reads each objective's
``sampler_kind`` class-attr default (overridable by ``SamplerConfig.kind``) and
is the ONLY place that flips ``t -> 1 - t`` when bridging an FM head to the
reverse-time VESDE score sampler. ``time_convention`` records the invariant: the
FM objectives declare ``"forward"`` (t=0 noise -> t=1 data) while DSM keeps the
reverse-time VESDE convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class PathBundle:
    """Resolved probability path + the artefacts the trainer needs from it.

    For DSM this wraps the tuple returned by :func:`model.sde.init_sde`:

      * ``sde`` / ``mean_fn`` / ``std_fn``: the VESDE (or VPSDE) and its marginal
        mean/stddev (``sde.marginal_mean`` / ``sde.marginal_stddev``).
      * ``base_weight_fn``: the SDE's own per-``t`` weight, BEFORE the
        ``weight_fn_kind`` dispatch (which :meth:`Objective.build_weight_fn`
        applies on top).
      * ``output_scale_fn``: the head output scaling baked into the score
        network (``scoresbibm``'s VESDE ``scale_min``/``T_min`` clamp).
      * ``diffusion_metadata``: stashed verbatim on the checkpoint so sampling
        can rebuild the exact schedule.
    """

    sde: Any
    T_min: float
    T_max: float
    mean_fn: Callable
    std_fn: Callable
    base_weight_fn: Callable
    output_scale_fn: Callable
    diffusion_metadata: Any
    # FM/dual paths carry their probability path here instead of an SDE; DSM
    # leaves both at their defaults.
    path_kind: str = "vp_equiv"
    fm_path: "FMPath | None" = None


@dataclass(frozen=True)
class FMPath:
    """A Gaussian probability path for FM/dual training (forward time: t=0 source/
    noise -> t=1 data).

    ``mean_fn`` / ``std_fn`` are 3-arg ``(x_source, x_target, t)`` as the probjax
    CFM loss expects (it autodiffs argnum 2 for the velocity target
    ``u_t = d_t mean + (d_t std) eps``). The scalar-``t`` helper ``std_of_t``
    (== ``gamma_of_t`` for the one-sided paths) feeds the raw-score head scaling
    and the samplers' ``s = -eta / gamma`` conversion.

    Conventions per path (source = standard Gaussian; one-sided paths ignore
    x_source so the source is the noise ``eps``):
      - vp_equiv : mean = x1, std = sigma_min (sigma_max/sigma_min)^(1-t)  (>= sigma_min, the VESDE schedule reversed in t)
      - ot       : mean = t x1 + (1-(1-sigma_min)t) x0, std = sigma_min (const); u_t = x1 - (1-sigma_min)x0 (bounded)
      - stochastic_interpolant : mean = t x1, std = max(1-t, gamma_min); u_t = x1 - eps; score s = -eta/(1-t)
      - trig     : mean = sin(pi t/2) x1, std = max(cos(pi t/2), gamma_min) (Albergo et al. 2023, Table 1)
    """

    path_kind: str
    mean_fn: Callable      # (x_source, x_target, t) -> mean
    std_fn: Callable       # (x_source, x_target, t) -> std
    std_of_t: Callable     # (t_scalar) -> conditional std (== gamma for one-sided)
    one_sided: bool        # True for vp_equiv/SI (source = eps, clean s = -eta/gamma); False for OT
    # Std of the MARGINAL source distribution p_0 (latent tokens at t=T_min), for
    # the velocity-ODE initial condition: vp_equiv -> sigma_max (VESDE noise);
    # SI -> 1 (eps); OT -> 1 (x0 ~ N(0,I)). NB this is the *marginal* source std,
    # which differs from std_of_t(0) for OT (whose conditional std is sigma_min).
    source_std: float = 1.0


class Objective:
    """Base interface for a training objective.

    Subclasses (:class:`DSMObjective`, :class:`FMVelocityObjective`,
    :class:`DualHeadObjective`) implement the four builders. Stateless by
    design: ``get_objective`` returns a fresh instance and all run-specific
    state is threaded via ``cfg`` / ``path``.
    """

    name: str = "base"
    # Diffusion time convention. "reverse" = DSM/VESDE (t=T_min clean ->
    # t=T_max noisy, reversed at sampling). "forward" = FM literature (t=0
    # source/noise -> t=1 data). Declarative: no code reads it.
    time_convention: str = "reverse"
    # Descriptor consumed by the sampler-adapter (inference/sampling.py): the
    # DEFAULT sampler family for this objective. An explicit SamplerConfig.kind
    # (or the legacy top-level sampler_kind) overrides it.
    sampler_kind: str = "score_sde"
    # True iff make_loss_fn returns (total_loss, (loss_velocity, loss_denoiser))
    # instead of a bare scalar, so the trainer logs the per-term breakdown and
    # (for dual_loss_balance="ema_norm") threads the per-term EMA scales. Only the
    # dual head sets this; DSM/FM-velocity keep the bare-scalar loss.
    produces_loss_breakdown: bool = False

    def build_path(self, sde_data: Any, cfg: Any) -> PathBundle:
        raise NotImplementedError

    def build_weight_fn(self, path: PathBundle, cfg: Any) -> Callable:
        raise NotImplementedError

    def head_output_scale_fn(self, path: PathBundle, cfg: Any) -> Callable:
        raise NotImplementedError

    def head_spec(self, cfg: Any) -> str:
        """Which output head(s) the score network exposes for this objective.

        Drives ``build_score_network(head_spec=...)`` AND is recorded on the
        checkpoint (``TokenMetadata.head_spec``) so inference rebuilds the same
        heads. Returns one of: "single_score", "velocity", "dual_denoiser",
        "dual_raw".
        """
        return "single_score"

    def velocity_target_fn(self, path: PathBundle) -> Callable | None:
        """Return ``u(x0, x1, t, eps) -> u_t`` (the analytic conditional velocity),
        or None for DSM. Used by the FM-aligned velocity-residual probe; computed
        by the SAME autodiff probjax's CFM loss uses, so the probe matches the
        training target.
        """
        return None

    def make_loss_fn(
        self, *, apply_fn: Callable, path: PathBundle, weight_fn: Callable,
        node_id: Any, cfg: Any,
    ) -> Callable:
        raise NotImplementedError


class DSMObjective(Objective):
    """Denoising score matching on a VESDE/VPSDE path.

    Every method delegates to ``model.sde.init_sde`` and probjax's
    ``denoising_score_matching_loss``.
    """

    name = "dsm"
    time_convention = "reverse"
    sampler_kind = "score_sde"

    def build_path(self, sde_data: Any, cfg: Any) -> PathBundle:
        from .sde import init_sde

        sde, T_min, T_max, base_weight_fn, output_scale_fn, diff_md = init_sde(
            sde_data,
            sde_name=cfg.sde_name,
            beta_min=cfg.beta_min, beta_max=cfg.beta_max,
            sigma_min=cfg.sigma_min, sigma_max=cfg.sigma_max,
            T_min=cfg.T_min, T_max=cfg.T_max,
            scale_min=cfg.scale_min,
        )
        return PathBundle(
            sde=sde,
            T_min=T_min, T_max=T_max,
            mean_fn=sde.marginal_mean,
            std_fn=sde.marginal_stddev,
            base_weight_fn=base_weight_fn,
            output_scale_fn=output_scale_fn,
            diffusion_metadata=diff_md,
        )

    def build_weight_fn(self, path: PathBundle, cfg: Any) -> Callable:
        """Apply the ``weight_fn_kind`` dispatch on top of the SDE weight.

        The un-wrapped ``base_weight_fn`` stays what scoresbibm's internal
        ``scale_fn`` uses (that depends only on sigma_min/sigma_max), so the wrap
        changes the loss weight and nothing else.

        For a score-prediction DSM with VESDE the raw per-``t`` loss scales like
        sigma^-2(t); the default weight g^2(t) = 2 sigma^2(t) ln(sigma_max/
        sigma_min) only partly compensates, so the alternative weightings cap or
        re-tilt the small-sigma mass. sigma(t) is computed analytically from
        cfg.sigma_min / cfg.sigma_max rather than ``sde.marginal_stddev`` (whose
        broadcast against p0.variance's data-shape would clash with the (B, 1)
        ``times`` tensor the DSM passes in).
        """
        import jax
        import jax.numpy as jnp

        sigma_min_cfg = float(cfg.sigma_min)
        sigma_max_cfg = float(cfg.sigma_max)

        def _vesde_sigma(t_flat):
            return sigma_min_cfg * (sigma_max_cfg / sigma_min_cfg) ** t_flat

        base_weight_fn = path.base_weight_fn
        # getattr defaults match TrainConfig so a config/shim lacking these fields
        # (e.g. an older training_config) resolves to the default weighting.
        kind = getattr(cfg, "weight_fn_kind", "default")

        if kind == "default":
            return base_weight_fn

        if kind == "min_snr_gamma":
            # Hang+ 2023 ("Efficient Diffusion Training via Min-SNR Weighting").
            # min-SNR-gamma multiplies the default weight by min(1, gamma *
            # sigma^2(t)) -- a no-op when sigma^2(t) > 1/gamma and a hard cap
            # when sigma^2 is small. gamma=5 (Hang+ choice). The cap starves the
            # low-sigma end of training signal.
            gamma = float(getattr(cfg, "min_snr_gamma", 5.0))
            base = base_weight_fn

            def _min_snr_weight_fn(t, _base=base, _vs=_vesde_sigma, _gamma=gamma):
                # base weight_fn returns shape (B, 1, 1) via init_sde's wrap; the
                # scalar-per-sample factor must share that shape.
                t_flat = jnp.reshape(t, (-1,))
                sigma_t = _vs(t_flat)  # shape (B,)
                # SNR(t) = 1/sigma^2(t); min(1, gamma * sigma^2) = min(gamma, SNR) / SNR.
                factor = jnp.minimum(1.0, _gamma * sigma_t * sigma_t).reshape(-1, 1, 1)
                return _base(t) * factor

            print(
                f"[loss] weight_fn_kind=min_snr_gamma gamma={gamma:g}; "
                f"wrapping default weight_fn with min(1, gamma*sigma^2(t)) cap "
                f"(sigma_min={sigma_min_cfg:g}, sigma_max={sigma_max_cfg:g}).",
                flush=True,
            )
            return _min_snr_weight_fn

        if kind == "edm":
            # EDM weighting (Karras+ 2022; arXiv:2512.20685 Eq.51) in the
            # score-loss form would be weight_fn(t) = sigma^2(t) + 1. The paper's
            # "equalizes loss across log-SNR" claim assumes EDM F-prediction
            # preconditioning (c_skip(sigma)*x_t + c_out(sigma)*F_hat) so the base
            # residual is bounded at every sigma. Our score head is c_out-only
            # (raw / (sigma*sqrt(D)), no c_skip), so the irreducible 1/sigma^2
            # residual is amplified by the EDM weight -> blows up at the Karras
            # log-normal low-sigma tail.
            # Until EDM F-preconditioning is wired up, this combination is unsafe;
            # use sigmoid weighting for high-dim (Kingma & Gao 2023; same review).
            raise RuntimeError(
                "weight_fn_kind='edm' requires EDM F-prediction preconditioning "
                "(c_skip(sigma)*x_t + c_out(sigma)*F_hat), which the simformer score "
                "head does not yet implement. Use weight_fn_kind='sigmoid' instead, "
                "or wire up EDM F-prediction first. See the diagnosis in "
                "logs/train_11329803.out + simreturn/model/objectives.py for context."
            )

        if kind == "sigmoid":
            # Kingma & Gao 2023 sigmoid weighting (arXiv:2512.20685 Eq.52). For VE
            # log SNR = -2 log sigma, so sigmoid(-lambda+2) = sigmoid(2 log sigma + 2).
            # Score-loss form multiplies by sigma^2(t).
            def _sigmoid_weight_fn(t, _vs=_vesde_sigma):
                t_flat = jnp.reshape(t, (-1,))
                sigma_t = _vs(t_flat)
                sig = jax.nn.sigmoid(2.0 * jnp.log(sigma_t) + 2.0)
                return (sigma_t * sigma_t * sig).reshape(-1, 1, 1)

            print(
                f"[loss] weight_fn_kind=sigmoid; weight_fn(t) = sigma^2(t)*sigmoid(2 log sigma + 2) "
                f"(sigma_min={sigma_min_cfg:g}, sigma_max={sigma_max_cfg:g}).",
                flush=True,
            )
            return _sigmoid_weight_fn

        raise ValueError(
            f"Unknown weight_fn_kind={kind!r}; "
            "known: 'default', 'min_snr_gamma', 'edm', 'sigmoid'."
        )

    def head_output_scale_fn(self, path: PathBundle, cfg: Any) -> Callable:
        """DSM exposes a single all-output score head scaled by the SDE clamp.

        This is exactly the ``output_scale_fn`` ``init_sde`` produced. (The FM /
        dual objectives scale per head instead: identity-scaled velocity and
        denoiser heads, ``1/std(t)`` for a raw score head; the
        ``score_parameterization`` flag selects raw vs denoiser there.)
        """
        return path.output_scale_fn

    def make_loss_fn(
        self, *, apply_fn: Callable, path: PathBundle, weight_fn: Callable,
        node_id: Any, cfg: Any,
    ) -> Callable:
        """Return the jittable ``_loss_fn(params, key, t, joint_data, cond)``.

        Probjax's ``denoising_score_matching_loss`` with the conditioned tokens
        pinned via ``loss_mask`` and the per-token score model passed
        ``(node_id, condition_mask)`` as its extra args.
        """
        import jax.numpy as jnp
        from probjax.nn.loss_fn import denoising_score_matching_loss

        sde = path.sde
        rebalance_loss = bool(getattr(cfg, "rebalance_loss", True))

        def _model_fn(p, times, xs_t, node_id_arg, cond_mask_arg):
            return apply_fn(p, times.reshape(-1), xs_t, node_id_arg, cond_mask_arg)

        def _loss_fn(params, key, t, joint_data, condition_mask):
            # probjax's DSM with rebalance_loss=True does `~loss_mask` which
            # requires a boolean array. The condition_mask we build upstream is
            # float32 for downstream numerical work (cond_embed scaling), so we
            # cast to bool here just for the loss-mask slot.
            loss_mask = condition_mask.astype(jnp.bool_)[..., None]
            return denoising_score_matching_loss(
                params, key, t.reshape(-1, 1), joint_data, loss_mask,
                node_id, condition_mask,
                model_fn=_model_fn,
                mean_fn=sde.marginal_mean, std_fn=sde.marginal_stddev,
                weight_fn=weight_fn,
                rebalance_loss=rebalance_loss,
            )

        return _loss_fn


# --- Flow-matching / dual-head paths + objectives --------------------------

def _resolve_gamma_min(cfg: Any) -> float:
    """Floor for the SI std (and a guard everywhere std -> 0). Reuses scale_min."""
    sm = getattr(cfg, "scale_min", None)
    return float(sm) if sm else 1e-5


def build_fm_path(cfg: Any) -> FMPath:
    """Construct the FM/dual probability path declared by ``cfg.path_kind``.

    All paths are written in the FM forward-time convention (t=0 source/noise ->
    t=1 data) with 3-arg ``(x_source, x_target, t)`` functions so probjax's CFM
    loss can autodiff the velocity target. The per-path formulas are listed on
    :class:`FMPath`.
    """
    import jax.numpy as jnp

    path_kind = getattr(cfg, "path_kind", "vp_equiv")
    sigma_min = float(cfg.sigma_min)
    sigma_max = float(cfg.sigma_max)
    ot_sigma_min = float(getattr(cfg, "ot_sigma_min", 1e-4))
    gamma_min = _resolve_gamma_min(cfg)

    if path_kind == "vp_equiv":
        ratio = sigma_max / sigma_min

        def mean_fn(x0, x1, t):
            return x1  # data-centred (VESDE marginal mean), x0 unused

        def std_fn(x0, x1, t):
            # sigma(1 - t): t=1 (data) -> sigma_min ; t=0 (noise) -> sigma_max. >= sigma_min always.
            return sigma_min * ratio ** (1.0 - t) * jnp.ones_like(x1)

        def std_of_t(t):
            return sigma_min * ratio ** (1.0 - jnp.asarray(t))

        return FMPath("vp_equiv", mean_fn, std_fn, std_of_t, one_sided=True, source_std=sigma_max)

    # DEPRECATED (2026-11-06): path_kind 'ot' (two-sided; objective 'dual' refuses it);
    # last used by run39; known issues: none recorded. See DEPRECATED.md.
    if path_kind == "ot":
        one_minus = 1.0 - ot_sigma_min

        def mean_fn(x0, x1, t):
            return t * x1 + (1.0 - one_minus * t) * x0

        def std_fn(x0, x1, t):
            return ot_sigma_min * jnp.ones_like(x1)

        def std_of_t(t):
            return ot_sigma_min * jnp.ones_like(jnp.asarray(t, dtype=jnp.float32))

        return FMPath("ot", mean_fn, std_fn, std_of_t, one_sided=False, source_std=1.0)

    if path_kind == "stochastic_interpolant":
        def mean_fn(x0, x1, t):
            return t * x1  # alpha(t) = t ; x0 unused (source is eps)

        def std_fn(x0, x1, t):
            return jnp.maximum(1.0 - t, gamma_min) * jnp.ones_like(x1)

        def std_of_t(t):
            return jnp.maximum(1.0 - jnp.asarray(t), gamma_min)

        return FMPath("stochastic_interpolant", mean_fn, std_fn, std_of_t, one_sided=True, source_std=1.0)

    if path_kind == "trig":
        # One-sided trigonometric ("GVP" / cosine) interpolant, Albergo+ 2303.08797
        # Table 1: x_t = sin(pi t / 2) x1 + cos(pi t / 2) eps. Variance preserving for
        # unit-variance data; u_t = (pi/2) (cos x1 - sin eps) is bounded on [0, 1].
        half_pi = 0.5 * jnp.pi

        def mean_fn(x0, x1, t):
            return jnp.sin(half_pi * t) * x1  # x0 unused (source is eps)

        def std_fn(x0, x1, t):
            return jnp.maximum(jnp.cos(half_pi * t), gamma_min) * jnp.ones_like(x1)

        def std_of_t(t):
            return jnp.maximum(jnp.cos(half_pi * jnp.asarray(t)), gamma_min)

        return FMPath("trig", mean_fn, std_fn, std_of_t, one_sided=True, source_std=1.0)

    raise ValueError(
        f"Unknown path_kind={path_kind!r}; known: 'vp_equiv', 'ot', "
        "'stochastic_interpolant', 'trig'."
    )


def one_sided_affine_coeffs(fm: "FMPath"):
    """Scalar-``t`` coefficient callables for a ONE-SIDED affine-Gaussian path
    ``x_t = m(t) x1 + gamma(t) eps`` (source = eps; ``mean_fn`` ignores ``x0``).

    Returns ``(m, m_dot, gamma, gamma_dot)``, each a function of a scalar ``t``:
      * ``m(t)``     = the ``x1`` coefficient of ``mean_fn`` (== ``mean_fn(0, 1, t)``),
      * ``gamma(t)`` = ``std_of_t(t)``,
      * derivatives ``m_dot`` / ``gamma_dot`` by autodiff in ``t``.

    These implement the marginal linear relations
      ``b = (m_dot/m) x_t + (gamma_dot - m_dot*gamma/m) eta``,   ``s = -eta/gamma``,
    consumed by the eps(t) sampler (the ``s = -eta/gamma`` recovery) and the
    velocity<->denoiser score self-consistency probe (the ``eta`` inversion
    ``eta = (b - (m_dot/m) x_t) / (gamma_dot - m_dot*gamma/m)``).

    Raises for a two-sided (OT) path: the relations assume ``x0 = eps``.
    """
    import jax
    import jax.numpy as jnp

    if not fm.one_sided:
        raise ValueError(
            "one_sided_affine_coeffs requires a one-sided path (source = eps); "
            f"got path_kind={fm.path_kind!r} (one_sided=False)."
        )
    mean_fn, std_of_t = fm.mean_fn, fm.std_of_t

    def m(t):
        z = jnp.zeros((), dtype=jnp.float32)
        one = jnp.ones((), dtype=jnp.float32)
        return jnp.reshape(mean_fn(z, one, jnp.asarray(t, jnp.float32)), ())

    def gamma(t):
        return jnp.reshape(std_of_t(jnp.asarray(t, jnp.float32)), ())

    m_dot = jax.grad(m)
    gamma_dot = jax.grad(gamma)
    return m, m_dot, gamma, gamma_dot


def minibatch_ot_assignment(src_latent, tgt_latent):
    """DEPRECATED (2026-11-06): `minibatch_ot: true`; last used by run37; known issues:
    the coupling is x-agnostic across a batch of distinct conditioning x, so it only
    reduces variance (unbiased at the optimum). See DEPRECATED.md.

    Exact minibatch-OT source->target row permutation (host-side, scipy).

    ``src_latent`` / ``tgt_latent`` are ``(B, d)`` latent-block arrays. Returns a
    numpy int ``(B,)`` permutation ``perm`` such that reordering the source rows by
    ``perm`` pairs ``source[perm[j]]`` with target ``j`` at the MINIMUM total
    squared-Euclidean cost (the OT-CFM / Multisample-FM coupling, Tong+ 2023 /
    Pooladian+ 2023). Because ``perm`` is a permutation, applying it to an i.i.d.
    source preserves that source's marginal -> the generative model is unchanged at
    the optimum; only path straightness (training variance) changes.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    s = np.asarray(src_latent, dtype=np.float64)
    t = np.asarray(tgt_latent, dtype=np.float64)
    cost = np.sum((s[:, None, :] - t[None, :, :]) ** 2, axis=-1)  # (B, B)
    _, col = linear_sum_assignment(cost)  # source row k -> target col[k]
    return np.argsort(col)                # perm: target j is paired with source perm[j]


class _FMObjectiveBase(Objective):
    """Shared machinery for the FM-velocity and dual-head objectives.

    Both train through probjax's ``conditional_flow_and_score_matching_loss`` on
    a Gaussian path built by :func:`build_fm_path`, in forward time (t=0 noise ->
    t=1 data), with UNIFORM weighting + UNIFORM t (bounded targets need no
    sigma-compensation, so no low-sigma region is starved of signal). The
    conditioned-token degenerate bridge is the probjax ``loss_mask``: the source
    is pinned to the data on conditioned tokens and their residual is zeroed.
    """

    time_convention = "forward"
    estimate_score = False  # subclass overrides (dual = True)

    def build_path(self, sde_data: Any, cfg: Any) -> PathBundle:
        from ..core.metadata import DiffusionMetadata

        fm = build_fm_path(cfg)
        # Carry the schedule numbers the sampler needs to reconstruct gamma(t)
        # (sde_name="vesde" only marks the field family; the sampler dispatches on
        # training_config["objective"]/["path_kind"], not on this).
        scale_min = _resolve_gamma_min(cfg)
        diff_md = DiffusionMetadata(
            sde_name="vesde",
            beta_min=float(cfg.beta_min), beta_max=float(cfg.beta_max),
            sigma_min=float(cfg.sigma_min), sigma_max=float(cfg.sigma_max),
            T_min=float(cfg.T_min), T_max=float(cfg.T_max),
            scale_min=scale_min,
        )
        return PathBundle(
            sde=None, T_min=float(cfg.T_min), T_max=float(cfg.T_max),
            mean_fn=fm.mean_fn, std_fn=fm.std_fn,
            base_weight_fn=None,
            output_scale_fn=self.head_output_scale_fn_for(fm, cfg),
            diffusion_metadata=diff_md,
            path_kind=fm.path_kind, fm_path=fm,
        )

    def build_weight_fn(self, path: PathBundle, cfg: Any) -> Callable | None:
        # UNIFORM weighting: probjax treats weight_fn=None as unit weight.
        return None

    @staticmethod
    def head_output_scale_fn_for(fm: FMPath, cfg: Any) -> Callable:
        """1/std(t) preconditioning for the raw-score head (only consumed by
        head_spec="dual_raw"; the velocity + denoiser heads are identity-scaled,
        so build_score_network ignores this for them). Mirrors the DSM
        1/sqrt(Var) clamp: the network's raw output then targets -eps (bounded),
        and the head divides by std to emit the divergent score."""
        import jax.numpy as jnp

        scale_min = _resolve_gamma_min(cfg)
        std_of_t = fm.std_of_t

        def _scale(t, out):
            std = jnp.maximum(std_of_t(t).reshape(-1, 1, 1), scale_min)
            return out / std

        return _scale

    def head_output_scale_fn(self, path: PathBundle, cfg: Any) -> Callable:
        return self.head_output_scale_fn_for(path.fm_path, cfg)

    def velocity_target_fn(self, path: PathBundle) -> Callable:
        import jax
        import jax.numpy as jnp

        fm = path.fm_path
        mean_fn, std_fn = fm.mean_fn, fm.std_fn
        std_grad = jax.grad(lambda a, b, tt: std_fn(a, b, tt).sum(), argnums=2)
        mean_grad = jax.grad(lambda a, b, tt: mean_fn(a, b, tt).sum(), argnums=2)

        def u(x0, x1, t, eps):
            tb = jnp.broadcast_to(t, x1.shape)
            return std_grad(x0, x1, tb) * eps + mean_grad(x0, x1, tb)

        return u

    def _resolve_score_param(self, cfg: Any) -> str:
        sp = str(getattr(cfg, "score_parameterization", "denoiser"))
        # DEPRECATED (2026-11-06): score_parameterization 'raw' (alias 'score') as a
        # configured dual score head; last used by no run; known issues: none recorded.
        # See DEPRECATED.md.
        if sp == "score":  # deprecated alias
            sp = "raw"
        if sp not in ("denoiser", "raw"):
            raise ValueError(
                f"score_parameterization must be 'denoiser' or 'raw' (or the alias "
                f"'score'); got {sp!r}."
            )
        return sp

    def make_loss_fn(
        self, *, apply_fn: Callable, path: PathBundle, weight_fn: Callable | None,
        node_id: Any, cfg: Any,
    ) -> Callable:
        import jax
        import jax.numpy as jnp
        from probjax.nn.loss_fn import conditional_flow_and_score_matching_loss as cfm

        fm = path.fm_path
        mean_fn, std_fn = fm.mean_fn, fm.std_fn
        rebalance_loss = bool(getattr(cfg, "rebalance_loss", True))
        estimate_score = bool(self.estimate_score)
        score_param = self._resolve_score_param(cfg) if estimate_score else "raw"
        # Dual two-term combination: total = L_velocity/sv + w * L_denoiser/ss,
        # where (sv, ss) are per-term scales supplied by the trainer. For
        # dual_loss_balance="static" the trainer passes (1, 1) -> the plain
        # combination `L_v + w*L_s`; for "ema_norm" it passes the per-term running
        # magnitudes (EMA). `w` = dual_score_weight.
        dual_w = float(getattr(cfg, "dual_score_weight", 1.0))
        # Weight on the VELOCITY term of the dual total. 1.0 (default) is the
        # combination above. 0.0 gives the denoiser-only arm:
        # the trunk and the den_* head train on L_denoiser alone and the vel_*
        # head receives no gradient, so such a run must be SAMPLED from the
        # denoiser head (inference/sampling.py, `velocity_source="denoiser"`).
        dual_vw = float(getattr(cfg, "dual_velocity_weight", 1.0))
        # Minibatch-OT / Multisample-FM coupling: when on, the trainer supplies a
        # per-batch OT-reordered source `coupling_noise`; the loss reuses it as BOTH
        # the source x0 AND the bridge eps so the coupling acts on whichever endpoint
        # the path flows from. When off (default), each is drawn independently.
        # Validated/gated in training/loop.py.
        use_coupling = bool(getattr(cfg, "minibatch_ot", False))

        def _model_fn(p, times, xs_t, node_id_arg, cond_mask_arg):
            # DSM/FM time->network is t.reshape(-1); for the dual head apply_fn
            # returns a (velocity, score/denoiser) tuple, which CFM unpacks.
            return apply_fn(p, times.reshape(-1), xs_t, node_id_arg, cond_mask_arg)

        def _terms(params, key, t, joint_data, condition_mask, coupling_noise=None):
            """The CFM call: scalar (FM-velocity) or (loss_v, loss_s) (dual)."""
            loss_mask = condition_mask.astype(jnp.bool_)[..., None]
            # Conditioned-token degenerate bridge: source pinned to data on
            # observed tokens (so OT's two-sided coupling does not move them);
            # the probjax loss_mask additionally pins x_t and zeroes the residual.
            src_key, eps_key = jax.random.split(key)
            if coupling_noise is None:
                noise = jax.random.normal(src_key, shape=joint_data.shape)
                bridge_eps = None  # cfm draws its own bridge eps from eps_key
            else:
                # The OT-reordered source doubles as the bridge noise (Multisample-FM):
                # the two-sided OT mean uses it as x0, the one-sided paths use it as eps.
                noise = coupling_noise
                bridge_eps = coupling_noise
            xs_source = jnp.where(loss_mask, joint_data, noise)
            times = t.reshape(-1, 1, 1)  # (B,1,1) for the 3-arg path broadcast
            return cfm(
                params, eps_key, times, xs_source, joint_data,
                _model_fn, mean_fn, std_fn,
                node_id, condition_mask,            # *args forwarded to model_fn
                loss_mask=loss_mask, weight_fn=weight_fn,
                rebalance_loss=rebalance_loss, axis=-2,
                score_parameterization=score_param, estimate_score=estimate_score,
                eps=bridge_eps,
            )

        if not estimate_score:
            # FM-velocity: bare scalar loss. 5-arg (no coupling) or 6-arg with the
            # OT-reordered source when minibatch_ot is on.
            if use_coupling:
                def _loss_fn(params, key, t, joint_data, condition_mask, coupling_noise):
                    return _terms(params, key, t, joint_data, condition_mask, coupling_noise)
            else:
                def _loss_fn(params, key, t, joint_data, condition_mask):
                    return _terms(params, key, t, joint_data, condition_mask)
            return _loss_fn

        # Dual head: returns (total, (loss_v, loss_s)). `scales` = (sv, ss) divides
        # each term before summing (stop-gradient: a fixed within-step normalisation).
        # +1 trailing `coupling_noise` arg when minibatch_ot is on.
        def _combine(loss_v, loss_s, scales):
            sv, ss = scales
            # Deliberate floor on the per-term scale (not reachable today: the
            # per-term losses are bounded away from 0 because theta tokens are
            # always latent, so the EMA never collapses; but guard div-by-zero
            # against a future all-conditioned batch / degenerate path).
            # 1e-12 << any real loss magnitude, so it is inert in practice AND
            # exact for the static (sv=ss=1.0) case.
            sv = jnp.maximum(jax.lax.stop_gradient(sv), 1e-12)
            ss = jnp.maximum(jax.lax.stop_gradient(ss), 1e-12)
            if dual_vw == 1.0:
                total = loss_v / sv + dual_w * (loss_s / ss)
            elif dual_vw == 0.0:
                # Leave the velocity term out of the graph entirely (not 0 * L_v, which
                # would turn an inf into a NaN gradient). L_v is still logged.
                total = dual_w * (loss_s / ss)
            else:
                total = dual_vw * (loss_v / sv) + dual_w * (loss_s / ss)
            return total, (loss_v, loss_s)

        if use_coupling:
            def _loss_fn(params, key, t, joint_data, condition_mask, scales, coupling_noise):
                loss_v, loss_s = _terms(params, key, t, joint_data, condition_mask, coupling_noise)
                return _combine(loss_v, loss_s, scales)
        else:
            def _loss_fn(params, key, t, joint_data, condition_mask, scales):
                loss_v, loss_s = _terms(params, key, t, joint_data, condition_mask)
                return _combine(loss_v, loss_s, scales)

        return _loss_fn


class FMVelocityObjective(_FMObjectiveBase):
    """Flow matching, velocity-only. The network is a single velocity head
    (identity-scaled, bounded target); sampled with a velocity-ODE."""

    name = "fm_velocity"
    sampler_kind = "velocity_ode"
    estimate_score = False

    def head_spec(self, cfg: Any) -> str:
        return "velocity"


class DualHeadObjective(_FMObjectiveBase):
    """Stochastic-interpolant dual head (velocity + score/denoiser).

    Default score head is the bounded denoiser (eps-prediction; recover the score
    s = -eta/gamma at sampling); the raw sigma-rescaled score head is selectable
    (``score_parameterization: raw``). The class-default sampler is the epsilon(t)
    stochastic-interpolant SDE (dX = [b + eps(t) s] dt + sqrt(2 eps) dW,
    eps(t) ~ gamma_t^2; eps=0 recovers the velocity-ODE). Two selectable
    alternatives via SamplerConfig.kind: "velocity_ode" (deterministic, any
    one-sided path) and "score_sde" (feed s=-eta/gamma to the scoresbibm VESDE
    sampler, valid ONLY for path_kind='vp_equiv'). Requires a one-sided path
    (vp_equiv / stochastic_interpolant): the clean s = -eta/gamma relation does not
    hold for OT's two-sided coupling.
    """

    name = "dual"
    # DEPRECATED (2026-11-06): this class default (the eps(t) SDE sampler); the live
    # dual runs set `sampler.kind: velocity_ode`; last used by run40; known issues: none
    # recorded. See DEPRECATED.md.
    sampler_kind = "epsilon_interpolant"  # eps=0 -> velocity_ode
    estimate_score = True
    produces_loss_breakdown = True

    def build_path(self, sde_data: Any, cfg: Any) -> PathBundle:
        path_kind = getattr(cfg, "path_kind", "vp_equiv")
        if path_kind == "ot":
            raise ValueError(
                "objective='dual' requires a one-sided path (path_kind in "
                "{'vp_equiv','stochastic_interpolant'}): the s = -eta/gamma score "
                "conversion does not hold for OT's two-sided coupling. Use "
                "objective='fm_velocity' for the OT-CFM arm."
            )
        return super().build_path(sde_data, cfg)

    def head_spec(self, cfg: Any) -> str:
        return "dual_denoiser" if self._resolve_score_param(cfg) == "denoiser" else "dual_raw"


def is_dsm_objective(cfg: Any) -> bool:
    """True iff the run trains the DSM objective (gates the FM-aligned probes,
    which DSM runs skip)."""
    return (getattr(cfg, "objective", None) or "dsm") == "dsm"


# --- Registry -------------------------------------------------------------
_OBJECTIVE_REGISTRY: dict[str, type[Objective]] = {
    "dsm": DSMObjective,
    "fm_velocity": FMVelocityObjective,
    "dual": DualHeadObjective,
}


def get_objective(cfg: Any) -> Objective:
    """Resolve ``cfg.objective`` to an :class:`Objective` instance.

    Defaults to ``"dsm"`` when the field is missing or empty, so configs without
    an ``objective`` key train with DSM.
    """
    name = (getattr(cfg, "objective", None) or "dsm")
    try:
        cls = _OBJECTIVE_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown objective={name!r}; registered: {sorted(_OBJECTIVE_REGISTRY)}."
        ) from exc
    return cls()
