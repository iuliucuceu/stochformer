"""Training configuration.

Three dataclasses here:

- `LoggingConfig`: train-side runtime visibility flags.
- `SamplerConfig`: everything inference-time sampling needs (sampler
  family, method, step count, repaint resampling_steps, batch size, extras,
  time grid). Serialised onto the checkpoint so `sample_posterior` and the
  in-training posterior-width monitor always use the same config by default.
- `TrainConfig`: the full training preset. Embeds a `SamplerConfig` and a
  `LoggingConfig`.

Plus `as_dict` (the checkpoint's `training_config` snapshot) and
`sampler_config_from_dict` (its inverse for the sampler block).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..data.gaps import GapAugmentConfig


SamplingMethod = Literal["sde", "ode", "repaint", "generalized_guidance"]

#: Time grids of the FM/dual velocity-ODE sampler (`SamplerConfig.time_grid`).
#: Defined here, not in `inference.time_grids`, so the config parser can validate
#: the key without importing the inference package.
TIME_GRID_KINDS: tuple[str, ...] = ("uniform", "lnsigma")


@dataclass
class LoggingConfig:
    """Train-side runtime visibility flags.

    The cheap ones are on by default (`gnorm` / `unorm` JSONL columns, the
    NaN/Inf guard, the boot summary, the jit timing; `loss_ema` is always
    logged); the heavier knobs (`replot_every`, `gpu_mem_every`) default to 0
    (off).
    """

    # Cheap, on by default
    grad_norm: bool = True
    update_norm: bool = True
    nan_inf_guard: bool = True
    boot_summary: bool = True
    print_jit_compile_time: bool = True

    # Periodic / opt-in
    replot_every: int = 0          # 0 disables; else re-plot figs/training_history.png every K steps
    gpu_mem_every: int = 0         # 0 disables; emit gpu_bytes_in_use every K steps


@dataclass
class SamplerConfig:
    """Sampler configuration (persisted on every ModelCheckpoint).

    Train-time-fixed model properties (objective / path / score-param) live on
    `TrainConfig`; the inference-varied *sampling knobs* all live here.

    - `kind`: the sampler FAMILY. ``None`` (default) -> use the objective's
      class-attr default (DSM: ``"score_sde"``; FM-velocity: ``"velocity_ode"``;
      dual: ``"epsilon_interpolant"``). An explicit value OVERRIDES that default:
        * ``"score_sde"``          : the scoresbibm VESDE reverse SDE/ODE (DSM, and
                                     the dual reuse on ``path_kind="vp_equiv"`` via
                                     ``s=-eta/gamma`` + a ``t -> 1-t`` flip).
        * ``"velocity_ode"``       : forward velocity-ODE (any FM/dual path).
        * ``"epsilon_interpolant"``: the stochastic-interpolant eps(t) SDE
                                     (dual only; one-sided path).
    - `method`: the scoresbibm reverse-dynamics flavour, consulted ONLY when the
      resolved kind is ``"score_sde"`` ("sde" reverse SDE, "ode" PF-ODE, "repaint",
      "generalized_guidance"). Inert for velocity_ode / epsilon_interpolant.
    - `num_steps`: integration step count (reverse-SDE / ODE / eps(t)-SDE alike).
    - `resampling_steps`: only matters for ``method="repaint"``.
    - `batch_size`: splits `sample_posterior`'s `num_samples` into chunks so
      memory stays bounded on large draws.
    - `extras`: free-form dict forwarded as kwargs to
      `AllConditionalScoreModel.sample` (e.g. `generalized_guidance`'s
      constraint_* fields). Inert for the FM/dual samplers.
    - `time_grid`: the time grid of the ``"velocity_ode"`` sampler AND of its
      density (`inference.log_prob`), which read the same key so the two can
      never disagree. ``"uniform"`` (default) is `linspace(T_min, T_max,
      num_steps + 1)`. ``"lnsigma"`` spaces the same number of steps uniformly
      in ``ln(sigma)``, ``sigma = gamma_t / m_t``, between the run's
      `sigma_max` and `sigma_min` (see `inference.time_grids`): the uniform
      grid's last step is coarse in ``sigma`` and broadens the narrowest
      posterior directions, which ``"lnsigma"`` resolves at the same step
      count. Inert for ``"score_sde"``, whose grid is already uniform in
      ``ln(sigma)``; refused for ``"epsilon_interpolant"``.

    eps(t) stochastic-interpolant knobs (consulted only when the resolved kind is
    ``"epsilon_interpolant"``): ``dX = [b + eps(t) s] dt + sqrt(2 eps(t)) dW``
    with ``s = -eta / gamma_t``:
    - `epsilon_level`: the eps(t) amplitude (the ODE<->SDE knob). ``0.0`` recovers
      the deterministic velocity-ODE; ``>0`` injects score-corrected noise.
    - `epsilon_taper`: ``"gamma2"`` (default) sets ``eps(t) = epsilon_level *
      gamma_t**2`` so the score term ``eps*s = -epsilon_level*gamma_t*eta`` and the
      diffusion ``sqrt(2 eps) ∝ gamma_t`` BOTH vanish as ``gamma_t -> 0`` at the
      data endpoint (concentrating stochasticity at high noise).
      ``"const"`` is the un-tapered ``eps(t) = epsilon_level`` (diagnostic only).
    - `stop_delta`: stop the forward integration at ``T_max - stop_delta`` rather
      than exactly ``T_max``. Default ``0.0`` (integrate fully; the gamma^2 taper +
      `gamma_min` clamp already neutralise the endpoint). A small positive value is
      an extra guard if a run shows endpoint instability.
    - `gamma_min`: floor on ``gamma_t`` in the ``s = -eta/gamma`` conversion.
      ``None`` (default) -> reuse the path's ``scale_min`` (the same floor the
      training std uses), so the sampler introduces NO new absolute floor.
    """

    method: SamplingMethod = "sde"
    num_steps: int = 200
    resampling_steps: int = 0
    batch_size: int = 256
    extras: dict[str, Any] = field(default_factory=dict)
    # --- sampler family (None -> objective default) ------------------------
    kind: str | None = None
    # --- eps(t) stochastic-interpolant knobs (kind="epsilon_interpolant") --
    epsilon_level: float = 1.0
    epsilon_taper: str = "gamma2"
    stop_delta: float = 0.0
    gamma_min: float | None = None
    # --- velocity-ODE time grid (kind="velocity_ode"; see the docstring) ----
    time_grid: str = "uniform"


@dataclass
class TrainConfig:
    # --- I/O ------------------------------------------------------------
    data_root: str | Path = "./runs/default"
    split_train: str = "train"
    split_val: str | None = None  # explicit pre-split val dir; None → see validation_fraction
    online_mode: bool = False
    save_dir: str | Path = "./runs/default/checkpoints"

    # --- train/val split (in-trainer; offline mode only) ---------------
    # When `split_val is None`, the offline trainer carves off the first
    # `max(1, int(validation_fraction * n_shards))` shards of `split_train`
    # as the held-out val set. 0.0 = no validation. `split_val` (above)
    # overrides this: point it at a pre-existing `shards/<split>/`
    # directory for explicit control.
    validation_fraction: float = 0.0

    # --- online streaming (online_mode=True only) ----------------------
    # The trainer consumes two deleted-on-read tmpfs streams written by a
    # concurrent producer (see simulator/online_producer.py): train shards and
    # (optionally) a never-repeating val stream. `online_stream_root` is the
    # node-local tmpfs root SHARED with the producer; the trainer reads
    # `<stream_root>/train` and `<stream_root>/val`. When None it defaults to
    # `<data_root>/stream`. Persistent sidecars (metadata / zscore_stats /
    # matrix_whitening / shards/test / reference/obs) are still read from
    # `data_root`. The reader knobs tune polling + the stalled-producer watchdog;
    # `online_setup_timeout` is how long the trainer waits for the producer's
    # `.online_setup_done` sentinel before giving up.
    online_stream_root: str | Path | None = None
    online_val_stream: bool = True
    online_watchdog_timeout: float = 600.0
    online_poll_interval: float = 0.1
    online_stable_for_seconds: float = 0.5
    online_setup_timeout: float = 3600.0
    online_telemetry: bool = True
    # Bounded replay (TRAIN stream only, val stays never-repeating).
    # `online_replay_k=1` (default) keeps the pure consume-and-delete online
    # behaviour; k>1 lets the trainer re-use each consumed shard up to k times
    # total when no fresh shard is ready (fresh-first), bounded by a byte-capped
    # reservoir with oldest-first eviction. Set k=1 for the memorization-
    # sensitive FM/dual runs; small k (2-3) is a DSM-safe way to cover the
    # producer/trainer throughput gap. See data/shards.py:OnlineTmpfsShardReader.
    online_replay_k: int = 1
    online_replay_reservoir_gb: float = 32.0
    # Per-pass cap on fresh-shard acquisition in the online reader: uncapped,
    # one pass can materialise a whole shard bank in host RAM. The val reader
    # is pinned to 1 in cli/train.py regardless (fetch-on-demand, no discarded
    # shards).
    online_max_acquire_shards: int = 8

    # --- optimization ---------------------------------------------------
    num_steps: int = 30_000
    batch_size: int = 256
    learning_rate: float = 3e-4
    min_learning_rate: float = 1e-5
    warmup_steps: int = 500
    use_cosine_lr: bool = True
    # Which LR schedule family: "cosine" (default), "constant", "wsd" or
    # "hold_anneal". "cosine" reads `use_cosine_lr` (False = constant LR) and
    # nothing else in this block.
    #
    # "wsd" = warmup -> CONSTANT -> (1-sqrt) cooldown, i.e. Hagele et al. 2024
    # (arXiv:2405.18392, NeurIPS spotlight). Its point is that the training length
    # need NOT be chosen in advance: you sit at the constant LR until a stopping
    # criterion fires, and only then spend the cooldown. That matters here because
    # a cosine confounds a plateau test (val falls BECAUSE the LR falls). The
    # Simformer paper's own schedule is in this family (constant for half, then
    # linear decay).
    #
    # Hagele et al.: constant LR + cooldown performs like a well-tuned cosine
    # without fixing the number of steps in advance; the (1-sqrt) cooldown
    # consistently beats linear decay; a short cooldown (< 20% of the steps)
    # reaches the cosine's final loss, and the benefit of a longer one plateaus
    # at ~20%.
    #
    # NOTE ON `learning_rate` UNDER "wsd": a cosine's TIME-AVERAGED LR is ~half its
    # peak, but a constant phase sits AT the peak the whole time. So carrying a
    # cosine-tuned peak over unchanged roughly DOUBLES the effective rate. The same
    # paper reports the cooldown optimum sits near half the cosine optimum.
    lr_schedule_kind: str = "cosine"
    # "wsd" only. Absolute step at which the cooldown begins. `None` means the
    # cooldown is triggered dynamically when BestTracker's stop criteria fire
    # (normally the val plateau, `val_plateau_patience`) and injected at runtime;
    # an int pins it statically (at or beyond `num_steps`: a pure constant-LR
    # run).
    cooldown_start_step: int | None = None
    # "wsd" only. Length of the cooldown. 0 => derive as max(30000, 0.15 * N_start),
    # which is >= 3 EMA time constants at `param_ema_decay` 0.9999: the shipped
    # model IS the EMA (`use_ema_for_sampling`), so a cooldown shorter than that
    # would leave the average dominated by pre-cooldown, high-LR weights and blur
    # away what the cooldown bought.
    cooldown_steps: int = 0
    # --- "hold_anneal" ---------------------------------------------------------
    # warmup -> HOLD at peak -> ANNEAL to the floor -> TAIL at the floor -> cap.
    #
    # Fixed at boot and set by hand per task, deliberately: the anneal itself buys
    # far more than the same compute spent at constant LR, while WHERE it starts
    # barely matters. Having the anneal is what pays; timing it precisely is not
    # worth an expensive search.
    #
    # `hold_steps = warmup_steps`, `anneal_steps = num_steps - warmup_steps` with
    # `anneal_shape: cosine` reproduces the "cosine" schedule.
    #
    #   hold_steps   : anneal begins HERE (absolute step; warmup is INSIDE it).
    #   anneal_steps : length of the decay, peak -> min_learning_rate.
    #   anneal_shape : "one_minus_sqrt" (Hagele et al.'s best cooldown form),
    #                  "cosine", or "linear".
    #   num_steps    : the hard cap. The tail runs at min_learning_rate from
    #                  `hold_steps + anneal_steps` until a stop fires or the cap.
    hold_steps: int = 0
    anneal_steps: int = 0
    anneal_shape: str = "one_minus_sqrt"

    # --- stopping ------------------------------------------------------------
    # Under "hold_anneal" THE SCHEDULE OWNS THE HORIZON: the run ends at
    # `num_steps`, and the only early exit is a val DIVERGENCE guard
    # (`during_training.ValDivergenceStop`), whose whole job is to notice that
    # the run has gone wrong, never to decide that it is finished. There is no
    # val patience rule, no tail rate test and no calibration gate. The other
    # schedules keep BestTracker's criteria (`val_error_ratio` /
    # `stop_early_count`, `val_plateau_patience`); under "wsd" the first firing
    # begins the cooldown instead of stopping.
    #
    # Why (details in `ValDivergenceStop`): (1) the val loss is nearly blind to
    # the late phase that narrows the posterior, so it cannot set the horizon;
    # (2) a calibration gate's firing step follows the schedule, and "stop when
    # the calibration test passes" makes the reported calibration test vacuous.
    #
    # The guard's threshold is expressed in units of the val series' OWN sd,
    # which is mandatory: the val level differs by more than an order of
    # magnitude between DSM and FM while the relative scatter does not, so an
    # absolute threshold means different things on the two arms. This is the
    # same defect class as an absolute `clip_max_norm` (see `grad_clip_kind`).
    #
    #   val_guard_k_sigma       : how many raw-val sd above its own best the
    #                             SMOOTHED val must sit to count as diverged.
    #   val_guard_patience      : consecutive such validations before stopping.
    #   val_guard_window        : validations used for the running sd (and for
    #                             the logged-only `val_rate_per_10k` fit).
    #   val_guard_min_rel_delta : optional RELATIVE floor under the sigma bar
    #                             (0.02 = 2% of |best|). 0.0 = pure sigma rule.
    #   val_guard_min_steps     : never fire before this absolute step.
    # The smoothing is `val_plateau_ema_decay`.
    #
    # The defaults are the cheapest corner of a range (k_sigma 2-4, patience
    # 20-100) over which replayed val curves give the same verdicts: no healthy
    # run stopped, every known FM/dual collapse caught. See
    # `during_training.ValDivergenceStop` for the caveat on long excursions.
    val_guard_k_sigma: float = 2.0
    val_guard_patience: int = 20
    val_guard_window: int = 40
    val_guard_min_rel_delta: float = 0.0
    val_guard_min_steps: int = 0
    # Which val column the guard reads. "ema" (default) = `val_loss`, i.e. the
    # weights that are validated and shipped (the EMA once `use_ema_for_sampling`
    # is on and past its warmup). "live" = `val_loss_raw`, the LIVE weights on the
    # SAME batches. Long runs can end with the EMA column above the live one
    # while the live column still falls, and that drift alone can stop a run. A
    # real divergence moves both columns, so "live" keeps the guard's purpose and
    # drops the artefact. Before the EMA warmup (or with EMA off) the two are the
    # same number.
    val_guard_column: str = "ema"

    # --- TARP: a LOGGED calibration read, never a trigger --------------------
    # Runs on an EXPLICIT step list rather than a cadence, because the useful
    # cadence is not uniform. Empty list = off. Reference-free, so it is the one
    # calibration read that works identically on the rungs with no usable
    # likelihood, which is why it is worth logging even though it decides
    # nothing. `tarp_tol` / `tarp_k_sigma` only shape the printed verdict string
    # and the `tarp_*` columns.
    #
    # `tarp_statistic` selects which statistic drives the verdict:
    #   "var"  -> per-parameter SBC rank variance, which has power against width
    #             errors at the default budget.
    #   "area" -> the legacy signed DRP coverage area, which has essentially no
    #             power on an informative posterior (see
    #             `training/tarp_probe.py`). Kept for older configs.
    # Both are computed and logged from the same draws either way.
    tarp_steps: list[int] = field(default_factory=list)
    tarp_n_trials: int = 64
    tarp_n_post: int = 64
    tarp_obs_chunk: int = 32
    tarp_tol: float = 0.10
    tarp_k_sigma: float = 1.0
    tarp_max_seconds: float = 0.0
    tarp_statistic: str = "var"

    # --- posterior_stop ("wsd" only) -----------------------------------------
    # Begin the cooldown when the POSTERIOR-vs-REFERENCE metric says the constant
    # phase is done, instead of when the val-loss plateau test fires: the plateau
    # test has little power and a wide spread in its firing step, while a TARGET
    # on the width ratio fires reliably. `posterior_stop_mode` is "off" (val-loss
    # plateau only), "target" or "rate"; see `training/reference_metric.py` for
    # why "target" and not "rate".
    #
    # Leave this "off": A REFERENCE NEVER STOPS TRAINING. A reference-stopped run
    # has its horizon set by the quality of the eryn chain it will later be
    # compared against, which makes the comparison partly circular and makes two
    # rungs incomparable when their references differ in quality; and the rungs
    # that most need a stopping rule are exactly the ones with no usable
    # reference (the segmented/glitch configs set `eryn.enabled: false`). "off"
    # still logs `post_width_ratio` as a free column, which is the useful half of
    # this metric.
    #
    # It is inert on `hold_anneal` regardless: the only action the tracker has is
    # `wsd.trigger(step)`, i.e. begin a WSD cooldown, and hold_anneal has no
    # cooldown to begin.
    # The metric is scored on the draws `probes.corner_snapshot` already makes, so
    # it costs no extra sampling, and it therefore uses that probe's cadence and
    # `n_samples`.
    posterior_stop_mode: str = "off"
    posterior_stop_target: float = 0.35
    posterior_stop_window: int = 8
    posterior_stop_min_rate: float = 0.015
    posterior_stop_patience: int = 2
    posterior_stop_min_steps: int = 100_000
    clip_max_norm: float = 1.0
    # Which gradient-clip transform `clip_max_norm` parameterises. See
    # `training/loop.py:_build_grad_clip` for the reasoning and the
    # recommendation.
    #   "global_norm" (DEFAULT) : optax.clip_by_global_norm, an ABSOLUTE
    #       threshold. Gradient norms track the loss level, which differs by more
    #       than an order of magnitude between DSM and FM, so one shared value
    #       can clip every DSM step and no FM step.
    #   "adaptive"              : optax.adaptive_grad_clip, the unit-wise
    #       ||g_unit||/||W_unit|| ratio clip. Dimensionless, so one number means
    #       the same thing on both arms; this is upstream Simformer's choice
    #       (adaptive_grad_clip(10.0) + adam).
    #   "none"                  : no clipping.
    grad_clip_kind: str = "global_norm"
    # Decoupled (AdamW) weight decay. The optimiser is always optax.adamw; 0.0
    # (default) means no decay. A small value (1e-4 .. 1e-2) is a standard
    # overfit control for the FM/dual collapse.
    weight_decay: float = 0.0
    seed: int = 0

    # --- parameter (Polyak) weight EMA (the FM/dual collapse guardrail) ----
    # A SLOW exponential moving average of the network WEIGHTS, maintained as a
    # side copy that never touches the optimizer trajectory. Sampling from the
    # EMA weights (use_ema_for_sampling) damps the late high-frequency
    # over-sharpening that drives the velocity field to memorise and the
    # deterministic-ODE pushforward to collapse to overconfidence.
    # This is DISTINCT from `dual_loss_ema_decay` (which averages the two dual LOSS
    # TERMS for gradient balancing, not the weights).
    #   - `param_ema_decay`: None (default) DISABLES the EMA entirely (no extra
    #     state, no behaviour change). A value (e.g. 0.9999) enables it.
    #   - `param_ema_warmup_steps`: until this ABSOLUTE step the EMA tracks the live
    #     weights exactly (decay forced to 0), so it does not lag the fast early
    #     descent. Then it switches to `param_ema_decay`.
    #   - `use_ema_for_sampling`: when True AND an EMA is present on the checkpoint,
    #     every `sample_posterior` call (in-training probes, monitor, post-training
    #     diagnostics, inference) draws from the EMA weights instead of the live ones.
    param_ema_decay: float | None = None
    param_ema_warmup_steps: int = 0
    use_ema_for_sampling: bool = False

    # --- architecture ---------------------------------------------------
    embedder_cls_name: str = "GlobalUNet1DEmbedder"
    embedder_kwargs: dict[str, Any] = field(default_factory=dict)
    token_dim: int = 128
    condition_token_dim: int = 16
    time_embedding_dim: int = 128
    num_heads: int = 4
    num_layers: int = 4
    attn_size: int = 32
    widening_factor: int = 4

    # --- SDE ------------------------------------------------------------
    sde_name: str = "vpsde"
    beta_min: float = 0.01
    beta_max: float = 10.0
    sigma_min: float = 0.01       # VESDE lower floor; propagates to sampling
    sigma_max: float = 10.0       # VESDE upper
    scale_min: float | None = None  # None → scoresbibm default (0 VPSDE, 1e-3 VESDE)
    T_min: float = 1e-5
    T_max: float = 1.0
    log_uniform_t: bool = False   # legacy field, see t_sampling_kind below

    # --- time-sampling distribution -------------------------------------
    # `t_sampling_kind` selects how `t` is drawn each training step
    # ("log_uniform" / "karras_lognormal" are DSM-only, "logit_normal" is
    # FM/dual-only; the trainer refuses the other pairings):
    #   - "uniform"          : t ∼ U[T_min, T_max].
    #   - "log_uniform"      : log t ∼ U[log T_min, log T_max].
    #   - "karras_lognormal" : log σ ∼ N(karras_p_mean, karras_p_std²),
    #                          truncated to [log σ_min, log σ_max], then
    #                          inverted to t via the VESDE relation
    #                          σ(t) = σ_min · (σ_max/σ_min)^t. Karras+ 2022
    #                          defaults (P_mean=-1.2, P_std=1.2) concentrate
    #                          mass at σ ≈ 0.3 where the score is most
    #                          informative. Recommended by arXiv:2512.20685
    #                          §5.2 for high-dim joint diffusion.
    # `log_uniform_t=True` is back-compat: when t_sampling_kind is left at
    # "uniform" but log_uniform_t=True, t_sampling_kind is upgraded to
    # "log_uniform", so configs that set only the legacy field keep their
    # meaning.
    t_sampling_kind: str = "uniform"
    karras_p_mean: float = -1.2
    karras_p_std: float = 1.2
    # `t_sampling_kind: logit_normal` (FM/dual only, forward time): t = T_min +
    # (T_max - T_min) sigmoid(mean + std * N(0,1)). On the linear path this is
    # log-SNR ~ N(2 mean, (2 std)^2); mean > 0 puts more samples at the data end.
    logit_normal_mean: float = 0.0
    logit_normal_std: float = 1.0

    # --- objective (`model/objectives.py`) -------------------------------
    # Fields routing training through `model/objectives.py`; the defaults give
    # DSM on the VESDE.
    #   - `objective`: registry key. "dsm" = denoising score matching (default).
    #                  "fm_velocity" = flow matching (velocity head). "dual" =
    #                  stochastic-interpolant dual head (velocity +
    #                  score/denoiser).
    #   - `path_kind`: probability path (FM/dual only). "vp_equiv" reproduces the
    #                  VESDE marginals reversed in t (clean A/B vs DSM);
    #                  "ot" (OT-CFM, bounded velocity); "stochastic_interpolant";
    #                  "trig" (one-sided trigonometric interpolant).
    #   - `score_parameterization`: dual-head score target. "denoiser"
    #                  (bounded epsilon-prediction, recover s=-eta/std at sampling;
    #                  the default) vs "raw" (sigma-rescaled marginal score,
    #                  divergent at the endpoint, kept as a baseline).
    #                  "score" is accepted as a deprecated alias for "raw".
    #                  Inert for objective="dsm" / "fm_velocity".
    #   - `sampler_kind`: legacy top-level alias for `sampler.kind`, kept so
    #                  older checkpoints / YAMLs that stored the sampler family
    #                  one level too high still resolve. New configs
    #                  set `sampler.kind` instead; resolution precedence at sampling
    #                  time is `sampler.kind` > legacy `sampler_kind` > objective
    #                  class-attr default (see inference/sampling.py).
    #   - `ot_sigma_min`: the bounded std of the OT-CFM path (path_kind="ot").
    #                  Kept separate from the VESDE `sigma_min` knob.
    #   - `dual_score_weight`: dual-head only. The static score/denoiser term
    #                  weight `w`. Under `dual_loss_balance="static"` the total is
    #                  `velocity_loss + w*score_loss`; under `"ema_norm"` it is the
    #                  EXTRA multiplier on the EMA-normalised score term
    #                  (`L_v/EMA_v + w*L_s/EMA_s`). 1.0 default.
    #   - `dual_loss_balance`: dual-head two-term balance. "ema_norm" (DEFAULT)
    #                  divides each of (L_velocity, L_denoiser) by its own running
    #                  magnitude (EMA) before summing, so the SHARED-TRUNK gradient
    #                  is balanced between the heads regardless of the raw target
    #                  scales (the velocity target carries the ln(r)*gamma(t)
    #                  amplification while the denoiser target is unit-scale eps).
    #                  "static" is the fixed-w combination `L_v + w*L_s` (use it to
    #                  RESUME a run trained under static). Inert for dsm/fm.
    #   - `dual_loss_ema_decay`: EMA decay for the per-term running magnitudes used
    #                  by dual_loss_balance="ema_norm". 0.99 default.
    objective: str = "dsm"
    path_kind: str = "vp_equiv"
    score_parameterization: str = "denoiser"
    sampler_kind: str | None = None
    ot_sigma_min: float = 1e-4
    dual_score_weight: float = 1.0
    # Weight on the VELOCITY term of the dual total.
    # 0.0 = denoiser-only arm: sample it with sampler.extras.velocity_source: denoiser.
    dual_velocity_weight: float = 1.0
    dual_loss_balance: str = "ema_norm"
    dual_loss_ema_decay: float = 0.99
    #   - `minibatch_ot`: FM/dual only. When True, couple the per-batch source to
    #     the targets by the exact optimal-transport assignment (Multisample flow
    #     matching / OT-CFM, Tong+ 2023, Pooladian+ 2023) on the LATENT token block,
    #     straightening the conditional paths. The reordered source is reused as the
    #     bridge noise so the coupling acts on whichever endpoint each path flows
    #     from (x0 for the two-sided OT path; the bridge eps for the one-sided
    #     vp_equiv/SI paths). Requires a DETERMINISTIC conditioning mode
    #     (posterior/likelihood/joint; the latent block must be common across the
    #     batch) and objective in {fm_velocity, dual}; raises otherwise. Solved
    #     host-side (scipy linear_sum_assignment) per step. Default False
    #     (independent coupling). NOTE for
    #     path_kind="vp_equiv": coupling correlates the diffusion noise with the
    #     data, so its source marginal is no longer the data-independent N(0,sigma_max^2)
    #     the velocity-ODE/eps(t) sampler inits from (a small high-dim bias) AND it
    #     breaks vp_equiv's defining identical-VESDE-marginals A/B property; prefer
    #     SI/OT for coupling (a boot warning is emitted for vp_equiv+minibatch_ot).
    minibatch_ot: bool = False

    # --- loss + attention + conditioning knobs -------------------------
    rebalance_loss: bool = True
    attention_mask_mode: str = "full"
    conditioning_mode: str = "posterior"
    conditioning_kwargs: dict[str, Any] = field(default_factory=dict)

    # --- loss weighting ------------------------------------------------
    # `weight_fn_kind` selects the per-t weighting applied to the DSM loss
    # (`model/objectives.py:DSMObjective.build_weight_fn`).
    # - "default"        : scoresbibm's per-SDE default (VESDE → g²(t); VPSDE → 1).
    # - "min_snr_gamma"  : Hang+ 2023 min-SNR-γ on top of the default. For a
    #                       SCORE-prediction loss with VESDE, this multiplies the
    #                       default g²(t) by `min(1, γ · σ²(t))` (it caps the
    #                       small-σ weight where the raw DSM loss blows up
    #                       like σ⁻², leaving large-σ untouched). γ is set
    #                       by `min_snr_gamma` (default 5, the Hang+ choice).
    #                       The cap starves the low-σ end of training signal.
    # - "edm"            : EDM weighting (Karras+ 2022, arXiv:2512.20685 Eq.51).
    #                       weight_fn(t) = σ²(t) + 1 in the score-loss form
    #                       (equivalent to (1+1/σ²)·σ² with σ_target=1). Designed
    #                       to equalize expected training loss across the full
    #                       log-SNR range. REFUSED (RuntimeError): it assumes EDM
    #                       F-prediction preconditioning, which the score head
    #                       does not implement.
    # - "sigmoid"        : Kingma & Gao 2023 sigmoid weighting
    #                       (arXiv:2512.20685 Eq.52). For VESDE this evaluates
    #                       to weight_fn(t) = σ²(t) · sigmoid(2·log σ(t) + 2).
    #                       Tilts toward low SNR; the review finds it slightly
    #                       better for high-dim tasks.
    weight_fn_kind: str = "default"
    min_snr_gamma: float = 5.0

    # --- data-token score heads -----------------------------------------
    # None = AUTO: emit the per-band data score heads only when they can ever
    # be trained, i.e. conditioning_mode != "posterior". Under posterior
    # conditioning every data token is pinned by the loss mask, the heads get
    # exactly zero gradient, and they are dead weight at init. The RESOLVED
    # bool is recorded in the checkpoint's training_config so inference/rebuild
    # thread it back (and refuse unpinned data-score use on gated checkpoints).
    # Set True to force the legacy always-emit behaviour.
    emit_data_score_heads: bool | None = None

    # --- preprocessing / normalization ---------------------------------
    # DEAD as behaviour, LIVE as provenance. The training loop reads only
    # `metadata.preprocessing.*` from the sim sidecar; these copies exist so the
    # checkpoint's `training_config` records what the run was preprocessed with.
    # The three flags therefore MUST default to the same values as
    # `core.metadata.PreprocessingConfig`, or a yaml that omits them records a
    # claim its own sidecar contradicts. `n_bootstrap` is live: the size of the
    # bootstrap batch that seeds the SDE's empirical p0.
    z_score_data: bool = True
    normalize_by_ref_psd: bool = True
    normalize_params: bool = True
    n_bootstrap: int = 2048

    # --- validation + early stopping ------------------------------------
    validation_every: int = 500
    val_n_batches: int = 10
    val_error_ratio: float = 1.1
    stop_early_count: int = 10
    save_best_checkpoint: bool = True
    # Plateau (patience) early-stop on the smoothed val-loss (not consulted on
    # "hold_anneal"; on "wsd" it begins the cooldown). The ratio criterion above
    # only catches overfitting (offline reuse); ONLINE training (no reuse,
    # val ~ train) needs a "stopped improving" signal instead. 0 disables
    # (default). See during_training.BestTracker.
    val_plateau_patience: int = 0
    val_plateau_min_delta: float = 0.0
    val_plateau_ema_decay: float = 0.9
    # Select checkpoint_best on the EMA-smoothed val-loss (val_plateau_ema_decay)
    # instead of the raw per-validation mean. The raw mean is noisy against the
    # late-run improvement rate, so a raw minimum is a lucky validation draw, not
    # a better model. Default False.
    best_select_on_ema: bool = False

    # --- the validation ESTIMATOR ---------------------------------------
    # Three independent sources of noise sit in the val loss: fresh (theta, x),
    # a random `t` per sample, and a random `eps`. (The conditioning mask is a
    # fourth in principle but is already deterministic under posterior
    # conditioning: every data token pinned, no theta token.) With the defaults
    # none of them is held fixed across validations, so consecutive val readings
    # are completely unpaired and Var(val_N - val_M) = 2 SEM^2, which swamps the
    # slow late-run drift a trend or plateau test reads.
    #
    #   `val_t_grid`: "random" (default) or "stratified". The latter
    #       replaces the iid t draw in `eval_loss` with a FIXED grid at the
    #       (i+0.5)/B quantiles of the SAME t distribution. Same expectation,
    #       same [T_min, T_max], same number of forward passes (so it costs
    #       nothing), but the t values are identical at every validation, so the
    #       between-t variance cancels from the difference. NOT "one noise
    #       level": the grid sweeps the full range exactly as the random draw did.
    #   `val_strat_column`: log `val_loss_strat`, the stratified-t loss on the
    #       SAME batches with the SAME eps. Paired, so sd(val_loss) against
    #       sd(val_loss_strat) over a run measures what switching `val_t_grid`
    #       would buy, in situ. One extra forward pass per val batch. Inert once
    #       `val_t_grid` is already "stratified".
    #   `val_anchor_n`: samples for the DETERMINISTIC anchor monitor (0 = off).
    #       A fixed held-out set with fixed t, eps and masks, so
    #       `val_loss_anchor` has zero estimation noise. See the long note in
    #       `training/loop.py` for why this does not conflict with online
    #       training and what it costs.
    #   `val_anchor_split`: which `shards/<split>/` supplies it. "test" is the
    #       natural choice: it already exists, it is already shared between the
    #       arms of a pair, and it needs no new simulation. Note it is the same
    #       split the TARP / mini-SBC probes read.
    #   `val_decision_source`: "online" (default) or "anchor": which series
    #       feeds `checkpoint_best` and `ValDivergenceStop`. Leave it "online"
    #       until a run's anchor trace has been compared against its online one;
    #       `row["val_loss"]` stays the online value either way, so the history
    #       column keeps meaning the same thing across runs.
    val_t_grid: str = "random"
    val_strat_column: bool = True
    val_anchor_n: int = 0
    val_anchor_split: str = "test"
    val_decision_source: str = "online"

    # --- posterior-width monitoring during training --------------------
    # `posterior_check_obs_idx` is a *fiducial seed index* (looked up under
    # `<data_root>/reference/obs{i}.npz`, written by the sim writer's
    # `test_shards.enabled` block), not a "shard sample index". Falls back to
    # the first sample of `<data_root>/shards/test/`; an index with neither is
    # skipped, and with none resolved the monitor disables itself with a
    # boot-time log line.
    posterior_check_every: int = 0           # 0 disables
    posterior_check_n_samples: int = 50
    # A tuple, so one run can watch several observations at once, typically:
    #   * a REPRESENTATIVE observation, which is what the trace should describe
    #     (one carrying the features, e.g. glitches and nonstationary block
    #     levels, that every training sample has; a clean observation can be
    #     nearly blind to what the nonstationarity adds);
    #   * a CLEAN observation, which has an exact analytic target and keeps
    #     traces comparable across runs.
    # A bare int (or a 1-tuple) emits UNPREFIXED column names, as older runs,
    # plots and `calib_metric` readers expect; with two or more indices the
    # columns gain an `obs{i}_` prefix.
    posterior_check_obs_idx: tuple[int, ...] | int = 0

    # --- resume from checkpoint ----------------------------------------
    resume_from: str | None = None
    resume_optimizer: bool = True

    # --- sampler config (persisted on ckpt; used by inference + monitor)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)

    # --- gap augmentation (segmented layouts only) ------------------------
    # Per-segment dropout with the contiguous, block-boundary-biased model of
    # `data/gaps.py`. DEFAULT OFF: gaps confound every other diagnostic, so a
    # segmented setup is validated gap-free before gaps are turned on. The
    # trainer refuses `enabled: true` on a non-segmented layout.
    gaps: GapAugmentConfig = field(default_factory=GapAugmentConfig)

    # --- logging / checkpoints -----------------------------------------
    log_every: int = 100
    checkpoint_every: int = 2000
    keep_checkpoints: int = 5

    # --- calibration-based checkpoint capture --------------------------
    # For FM/dual the val-loss minimum lands at the overfit ONSET, not the
    # calibration sweet-spot, so `checkpoint_best.pkl` (val-selected) is the
    # wrong artifact. When `calib_tracker` is on, a SEPARATE `checkpoint_calib.pkl`
    # is saved whenever the in-training calibration metric improves (read off the
    # mini-SBC/TARP probe row, so it only updates when that probe runs; set its
    # cadence via `probes.mini_tarp.every` / `mini_sbc.every`).
    #   - `calib_metric`: "tarp" = minimise (|tarp_excess_50|+|tarp_excess_90|)/2
    #     (multivariate coverage closest to nominal); "tarp90" = |tarp_excess_90|;
    #     "sbc" = 1 - mean(sbc_ks_*) where sbc_ks_<p> is the KS-uniformity P-VALUE
    #     (higher = better), so it is minimised at best rank-calibration. All come
    #     from the SAME mini probe sweep, so the choice costs nothing extra.
    #   - `calib_min_step`: ignore the metric before this step (guards against
    #     selecting a barely-trained near-prior-wide point).
    calib_tracker: bool = False
    calib_metric: str = "tarp"
    calib_min_step: int = 0

    # --- runtime visibility ---------------------------------------------
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # --- in-training probes --------------------------------------------
    # Holds a `simreturn.training.probes.ProbesConfig`. Imported lazily
    # to avoid a circular import (probes.py → during_training.py → config.py).
    probes: Any = None

    # --- end-of-training diagnostics -----------------------------------
    # Holds a `simreturn.cli.diagnostics.DiagnosticsConfig`. Same lazy
    # pattern: populated by the CLI after parsing.
    diagnostics: Any = None


def as_dict(cfg: TrainConfig) -> dict:
    from dataclasses import asdict
    d = asdict(cfg)
    d["data_root"] = str(d["data_root"])
    d["save_dir"] = str(d["save_dir"])
    return d


def sampler_config_from_dict(d: dict | None) -> SamplerConfig:
    """Rebuild a SamplerConfig from its `as_dict` representation.

    Absent fields (`kind`, the eps(t) knobs, `time_grid`) take the
    SamplerConfig defaults, so an older checkpoint's stored sampler block
    rebuilds as it was used (kind=None -> objective default; time_grid ->
    "uniform").
    """
    if d is None:
        return SamplerConfig()
    gm = d.get("gamma_min")
    # Absent on older checkpoints and YAMLs -> "uniform", the grid they were
    # sampled on. Validated here so a typo fails at parse time, not at the
    # first in-training probe.
    tg = str(d.get("time_grid") or "uniform")
    if tg not in TIME_GRID_KINDS:
        raise ValueError(
            f"sampler.time_grid must be one of {TIME_GRID_KINDS}; got {tg!r}.")
    return SamplerConfig(
        method=d.get("method", "sde"),
        num_steps=int(d.get("num_steps", 200)),
        resampling_steps=int(d.get("resampling_steps", 0)),
        batch_size=int(d.get("batch_size", 256)),
        extras=dict(d.get("extras", {})),
        kind=d.get("kind"),
        epsilon_level=float(d.get("epsilon_level", 1.0)),
        epsilon_taper=str(d.get("epsilon_taper", "gamma2")),
        stop_delta=float(d.get("stop_delta", 0.0)),
        gamma_min=None if gm is None else float(gm),
        time_grid=tg,
    )
