"""During-training helpers: best-loss tracking, validation, posterior monitor.

What the trainer calls periodically:

- `BestTracker`: keeps the running minimum (val_loss preferred, falls back to
  train_loss), decides when to save `checkpoint_best.pkl`, and holds the
  ratio / plateau stop criteria of the schedules other than "hold_anneal".
- `CalibTracker`: the best-calibrated step, for `checkpoint_calib.pkl`.
- `ValDivergenceStop`: the val divergence guard, the only early stop under
  "hold_anneal".
- `validation_step(params, val_reader, loss_fn, ...)`: averages the trainer's
  loss over `n_batches` draws from a held-out ShardReader, without gradient
  updates.
- `posterior_width_check(ckpt_for_monitor, obs_x, n_samples, ...)`: draws
  `n_samples` posterior samples for one reference observation and returns a
  `{"post_std_<param>": float, ...}` dict for the history JSONL. Uses the
  **same SamplerConfig** as production inference, so σ_min et al. propagate.
- `prune_checkpoints`: keeps the newest `checkpoint_step*.pkl` files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np


# ---------------------------------------------------------------------------
# Best-loss tracker
# ---------------------------------------------------------------------------

@dataclass
class BestTracker:
    """Minimum-loss bookkeeping + early-stop counter.

    When validation is enabled, `update(step, train_loss, val_loss)`
    tracks `min_val_loss`. When val is disabled, it tracks `min_train_loss`
    as a proxy. Returns `True` from `.is_new_best(...)` whenever the
    tracked quantity strictly improves.

    `val_error_ratio` triggers the early-stop tick when `val_loss /
    train_loss > val_error_ratio`, a proxy for overfitting.
    `stop_early_count` fires once too many consecutive ticks accumulate.
    """

    val_error_ratio: float = 1.1
    stop_early_count: int = 10

    # Plateau (patience) early-stop on a SMOOTHED val-loss. The ratio criterion
    # above detects OVERFITTING (val >> train) and is the right signal for OFFLINE
    # training (a finite shard pool reused many times). It CANNOT fire in ONLINE
    # training, where every (theta, x) is freshly simulated and never reused, so
    # val ~ train throughout. The plateau criterion instead stops when the
    # smoothed val-loss has stopped improving ("can't improve anymore"), the
    # right convergence signal for the online / no-reuse regime. Disabled by
    # default (`val_plateau_patience=0`).
    #   val_plateau_patience  : consecutive VALIDATION checks with no improvement
    #     before stopping (0 disables). Be generous so a still-improving run is
    #     not cut short.
    #   val_plateau_min_delta : minimum RELATIVE improvement of the smoothed
    #     val-loss that resets the patience counter (e.g. 0.001 = 0.1%).
    #   val_plateau_ema_decay : EMA smoothing of the noisy val-loss before the
    #     plateau test (0 = raw val-loss).
    val_plateau_patience: int = 0
    val_plateau_min_delta: float = 0.0
    val_plateau_ema_decay: float = 0.9

    # Selection options (both default OFF):
    #   val_expected    : the run HAS a val stream. Log-only steps (which carry
    #     val_loss=None because log_every < validation_every) must then never
    #     promote a train-loss minimum to "new best", or they would overwrite
    #     checkpoint_best with a train-selected model.
    #   select_on_ema   : select the best checkpoint on the SMOOTHED
    #     (val_plateau_ema_decay) val-loss instead of the raw per-validation
    #     draw. The raw val mean is noisy against the late-run improvement rate,
    #     so a raw minimum is a lucky draw.
    val_expected: bool = False
    select_on_ema: bool = False

    min_val_loss: float = float("inf")
    min_train_loss: float = float("inf")
    best_step: int = -1
    ticks_over_ratio: int = 0

    # Plateau state (only advanced on steps where a val-loss is supplied).
    val_ema: float = float("inf")
    plateau_best: float = float("inf")
    plateau_best_step: int = -1
    plateau_wait: int = 0
    last_stop_reason: str = ""

    def update(
        self,
        step: int,
        train_loss: float | None = None,
        val_loss: float | None = None,
    ) -> bool:
        """Feed a loss datapoint; return True if this was a new best."""
        new_best = False

        # Smoothed val-loss: advanced once per validation (val_loss is only
        # non-None on validation steps), shared by the plateau stop and, when
        # `select_on_ema`, by best-checkpoint selection.
        if val_loss is not None and (self.val_plateau_patience > 0 or self.select_on_ema):
            d = float(self.val_plateau_ema_decay)
            vl = float(val_loss)
            self.val_ema = vl if self.val_ema == float("inf") else d * self.val_ema + (1.0 - d) * vl
            if self.val_plateau_patience > 0:
                if self.val_ema < self.plateau_best * (1.0 - float(self.val_plateau_min_delta)):
                    self.plateau_best = self.val_ema
                    self.plateau_best_step = int(step)
                    self.plateau_wait = 0
                else:
                    self.plateau_wait += 1

        if val_loss is not None:
            selected = self.val_ema if self.select_on_ema else float(val_loss)
            if selected < self.min_val_loss:
                self.min_val_loss = float(selected)
                self.best_step = int(step)
                new_best = True
        elif (not self.val_expected) and train_loss is not None and train_loss < self.min_train_loss:
            # Train-loss proxy: ONLY for runs without any validation. When the
            # run has a val stream (`val_expected`), a log-only step must not
            # produce a "new best" (see the field docstring).
            self.min_train_loss = float(train_loss)
            self.best_step = int(step)
            new_best = True
        if train_loss is not None and train_loss < self.min_train_loss:
            self.min_train_loss = float(train_loss)

        # Early-stop tick: only counted when both val and train are available.
        if val_loss is not None and train_loss is not None and train_loss > 0:
            ratio = val_loss / train_loss
            if ratio > self.val_error_ratio:
                self.ticks_over_ratio += 1
            else:
                self.ticks_over_ratio = 0

        return new_best

    # --- resume support ------------------------------------------------------
    # Rebuilt from its defaults on a requeue, the tracker would reset
    # `min_val_loss` to +inf and re-select `checkpoint_best.pkl` from scratch
    # inside each job segment: a worse model could overwrite the globally best
    # one (whose step checkpoint may already be pruned), and the `best_loss`
    # column in `training_history.jsonl` would be non-monotone across resumes.
    # `state_dict`/`load_state_dict` are persisted next to the checkpoint (a
    # `.trackers.json` sidecar, same pattern as `.optstate.pkl`).
    _STATE_FIELDS = (
        "min_val_loss", "min_train_loss", "best_step", "ticks_over_ratio",
        "val_ema", "plateau_best", "plateau_best_step", "plateau_wait",
    )

    def state_dict(self) -> dict:
        return {k: getattr(self, k) for k in self._STATE_FIELDS}

    def load_state_dict(self, d: dict) -> None:
        for k in self._STATE_FIELDS:
            if k in d and d[k] is not None:
                setattr(self, k, type(getattr(self, k))(d[k]))

    def should_stop(self) -> bool:
        if self.ticks_over_ratio > self.stop_early_count:
            self.last_stop_reason = (
                f"val/train ratio > {self.val_error_ratio} for "
                f"{self.ticks_over_ratio} consecutive checks (overfit)"
            )
            return True
        if self.val_plateau_patience > 0 and self.plateau_wait >= self.val_plateau_patience:
            self.last_stop_reason = (
                f"val-loss plateau: smoothed val-loss improved < "
                f"{self.val_plateau_min_delta:.2%} for {self.plateau_wait} consecutive "
                f"validations (best={self.plateau_best:.5g} at step {self.plateau_best_step})"
            )
            return True
        return False


@dataclass
class CalibTracker:
    """Running-best of an in-training CALIBRATION metric (lower = better).

    Unlike `BestTracker` (which selects on val-loss, the overfit-onset for FM/dual),
    this selects the checkpoint where the model is best CALIBRATED, read off the
    mini-SBC/TARP probe columns of the logged `row` dict. It only advances on steps
    where that probe actually ran (the columns are present), so its cadence follows
    `probes.mini_tarp.every` / `mini_sbc.every`.

    All metrics are framed as a BADNESS (smaller = better calibrated) so the tracker
    minimises uniformly:
      - "tarp"   : 0.5*(|tarp_excess_50| + |tarp_excess_90|)  (coverage closest to nominal)
      - "tarp90" : |tarp_excess_90|
      - "sbc"    : 1 - mean(sbc_ks_*)  where sbc_ks_<p> is the KS-uniformity P-VALUE
                   (probes.py: kstest(...).pvalue, HIGHER = better calibrated), so
                   1 - mean(p) is a badness that is minimised at best calibration.
    `min_step` ignores the metric before that step (avoid the near-prior-wide start).
    """

    metric: str = "tarp"
    min_step: int = 0
    best_value: float = float("inf")
    best_step: int = -1

    def _score(self, row: dict) -> float | None:
        """Badness (smaller = better calibrated); None when the columns are absent."""
        if self.metric in ("tarp", "tarp90"):
            t90 = row.get("tarp_excess_90")
            if self.metric == "tarp90":
                return abs(float(t90)) if t90 is not None else None
            t50 = row.get("tarp_excess_50")
            if t50 is None or t90 is None:
                return None
            return 0.5 * (abs(float(t50)) + abs(float(t90)))
        if self.metric == "sbc":
            # sbc_ks_<p> is the KS p-value (higher = better); badness = 1 - mean(p).
            ps = [v for k, v in row.items() if k.startswith("sbc_ks_") and v is not None]
            return float(1.0 - np.mean(ps)) if ps else None
        return None

    def update(self, step: int, row: dict) -> bool:
        """Feed a logged row; return True if this is a new best-calibrated step."""
        if step < self.min_step:
            return False
        s = self._score(row)
        if s is None or not np.isfinite(s):
            return False
        # `<=` (latest wins on ties), not `<`: the mini-TARP metric is quantised
        # to 1/n_trials (1/64 by default), so exact ties are COMMON, and
        # first-wins can park checkpoint_calib on an early, undertrained step.
        # On a tie prefer the later, longer-trained step.
        if s <= self.best_value:
            self.best_value = float(s)
            self.best_step = int(step)
            return True
        return False

    # Resume support, as for `BestTracker` (see its note).
    def state_dict(self) -> dict:
        return {"best_value": self.best_value, "best_step": self.best_step}

    def load_state_dict(self, d: dict) -> None:
        if d.get("best_value") is not None:
            self.best_value = float(d["best_value"])
        if d.get("best_step") is not None:
            self.best_step = int(d["best_step"])


# ---------------------------------------------------------------------------
# Validation loss (no gradient)
# ---------------------------------------------------------------------------

def validation_step(
    params: Any,
    val_reader: Any,
    loss_fn: Callable[..., Any],
    *,
    batch_size: int,
    n_batches: int,
    rng: Any,
    build_batch: Callable[[dict, Any], tuple[Any, Any]],
    return_per_batch: bool = False,
    aux_params: Any = None,
    aux_loss_fn: Callable[..., Any] | None = None,
) -> float | tuple[float, list[float]]:
    """Average the trainer's loss over `n_batches` held-out batches.

    `loss_fn(params, key, joint_jax, cond_jax) -> scalar` is the trainer's
    already-closed-over objective loss (the training step's loss without
    gradient; the static two-term total for the dual head).
    `build_batch(batch_dict, cond_rng) -> (joint_jax, cond_jax)` is a thin
    wrapper the caller provides to reuse the training loop's batch assembly
    (the shards are already preprocessed and z-scored); each
    val batch gets a fresh `cond_rng` so the conditioning-mask
    distribution is sampled (not collapsed to one mask) when computing
    the average loss.

    When `return_per_batch=True`, also returns the per-batch loss list so the
    trainer can compute std + 5/95 percentile CI columns.

    `aux_params` evaluates a SECOND parameter set on the SAME batches with the
    SAME keys, and its mean is attached as the attribute
    `validation_step.last_aux_mean`. It exists so the trainer can log the live
    weights alongside the EMA weights it validates on, paired and at zero extra
    val-stream consumption: on an online run the val stream is produced on
    demand and competes with the train stream, so a second independent pass
    would cost simulations, not just compute.

    `aux_loss_fn` is the same idea one axis over: a SECOND loss function on the
    same batches, the same params and the same keys, its mean attached as
    `validation_step.last_alt_mean`. The trainer uses it for the stratified-t
    companion column, so the two t-schemes are compared PAIRED on identical data
    and identical noise (an unpaired comparison would carry exactly the noise
    being measured).
    """
    import jax

    losses: list[float] = []
    aux_losses: list[float] = []
    alt_losses: list[float] = []
    it = val_reader.iter_batches(batch_size=batch_size)
    for _ in range(int(n_batches)):
        try:
            batch = next(it)
        except StopIteration:
            break
        rng, cond_key, eval_key = jax.random.split(rng, 3)
        joint_jax, cond_jax = build_batch(batch, cond_key)
        losses.append(float(loss_fn(params, eval_key, joint_jax, cond_jax)))
        if aux_params is not None:
            aux_losses.append(float(loss_fn(aux_params, eval_key, joint_jax, cond_jax)))
        if aux_loss_fn is not None:
            alt_losses.append(float(aux_loss_fn(params, eval_key, joint_jax, cond_jax)))
    validation_step.last_aux_mean = (
        float(np.mean(aux_losses)) if aux_losses else None
    )
    validation_step.last_alt_mean = (
        float(np.mean(alt_losses)) if alt_losses else None
    )
    mean = float(np.mean(losses)) if losses else float("nan")
    if return_per_batch:
        return mean, losses
    return mean


# ---------------------------------------------------------------------------
# Posterior width monitoring
# ---------------------------------------------------------------------------

def posterior_width_check(
    ckpt_for_monitor: Any,
    obs_x: np.ndarray,
    n_samples: int,
    *,
    sampling_method: str | None = None,
    num_steps: int | None = None,
    rng: Any = None,
    theta_true: np.ndarray | None = None,
) -> dict[str, float]:
    """Draw `n_samples` posterior samples and return per-param widths + residuals.

    `ckpt_for_monitor` is a `ModelCheckpoint`-compatible object: the
    trainer builds it fresh each time from the current params + the
    stored training config so the sampler uses the SAME σ_min / SDE /
    method that the final inference will use.

    `sampling_method` / `num_steps` override the ckpt's stored SamplerConfig
    for a one-off check (useful when monitoring needs to be much faster
    than production sampling).

    If `theta_true` is provided (the reference obs bundle stores it beside
    `x_raw`), additionally return `post_mean_resid_<param>` per parameter,
    `post_mean - theta_true`. It reveals "the posterior is shrinking but onto
    the wrong place" early, which width-only monitoring misses. On the
    segmented schema the block-level scalars of `block_level_scalars` are
    added too.
    """
    from ..inference.sampling import sample_posterior

    ps = sample_posterior(
        ckpt_for_monitor, x_obs=obs_x, n_samples=n_samples,
        sampling_method=sampling_method, num_steps=num_steps, rng=rng,
    )
    schema = ckpt_for_monitor.simulation_metadata.schema
    stds = ps.theta.std(axis=0)
    out = {f"post_std_{name}": float(stds[i]) for i, name in enumerate(schema.names)}
    # Block-level scalars of the segmented schema; an empty dict on every
    # other schema, so those monitor rows gain no column.
    out.update(block_level_scalars(schema, ps.theta))
    if theta_true is not None:
        means = ps.theta.mean(axis=0)
        truth = np.asarray(theta_true, dtype=np.float32).reshape(-1)
        out.update({
            f"post_mean_resid_{name}": float(means[i] - truth[i])
            for i, name in enumerate(schema.names)
        })
    return out


# ---------------------------------------------------------------------------
# Checkpoint thinning
# ---------------------------------------------------------------------------

def prune_checkpoints(save_dir: str | Path, keep: int) -> None:
    """Delete all but the `keep` most recent `checkpoint_step*.pkl` files.

    Only `checkpoint_step*.pkl` files are touched: `checkpoint_latest.pkl`,
    `checkpoint_best.pkl`, `checkpoint_calib.pkl` and `checkpoint_final.pkl`
    are preserved.
    """
    save_dir = Path(save_dir)
    step_ckpts = sorted(save_dir.glob("checkpoint_step*.pkl"))
    if len(step_ckpts) <= keep:
        return
    for p in step_ckpts[:-keep]:
        try:
            p.unlink()
        except FileNotFoundError:
            pass


# ---------------------------------------------------------------------------
# Block-level scalars of the segmented schema
# ---------------------------------------------------------------------------

def block_level_scalars(schema: Any, theta_samples: np.ndarray) -> dict[str, float]:
    """Block-level scalars from posterior samples. `{}` if not segmented.

    They come free from the samples the monitor already draws, and they are
    the earliest warning that the OMS / TM block levels are unconstrained.
    Per block kind (`oms`, `tm`):

    - `post_std_d_<kind>_mean`: the mean MARGINAL sd of the block deviations
      `d_b`. `mean(d)` is degenerate with the global spline level, so it is
      prior-limited and every marginal `sigma(d_b)` inherits that floor: a
      healthy network sits at it and cannot go below it.
    - `post_std_d_<kind>_contrast`: the mean sd of the CONTRAST
      `d_b - mean(d)`, the ridge-free combination, which is what actually
      measures whether the network learned the block structure.

    The marginal and the contrast are different numbers: reading a marginal
    against a contrast prediction makes a network that is exactly at the
    Fisher bound look an order of magnitude too broad, which is why both are
    emitted rather than one.

    **The ridge direction** is `(+1 on every spline coefficient, -1 on every
    block deviation)`, normalised: raising the whole spline by `eps` while
    lowering every block level by `eps` leaves the model prediction unchanged,
    so this is the flat direction the block parametrisation introduces.

    `post_std_ridge` is reported in the units of that UNIT vector, and
    `post_std_ridge_over_prior` beside it: other normalisations of the same
    direction give other numbers, so the dimensionless ratio is what compares
    safely across conventions. The ratio is the quantity to watch: 1.0 means
    the ridge is completely unconstrained.
    """
    names = list(schema.names)
    i_oms = [i for i, n in enumerate(names) if n.startswith("d_oms_blk")]
    i_tm = [i for i, n in enumerate(names) if n.startswith("d_tm_blk")]
    if not i_oms and not i_tm:
        return {}
    th = np.asarray(theta_samples, dtype=np.float64)
    out: dict[str, float] = {}
    for tag, idx in (("oms", i_oms), ("tm", i_tm)):
        if not idx:
            continue
        out[f"post_std_d_{tag}_mean"] = float(th[:, idx].std(axis=0).mean())
        # the CONTRAST: each deviation minus the mean over blocks, which is the
        # ridge-free combination
        d = th[:, idx]
        out[f"post_std_d_{tag}_contrast"] = float(
            (d - d.mean(axis=1, keepdims=True)).std(axis=0).mean()
        )

    i_c = [i for i, n in enumerate(names) if n.startswith(("c_oms_", "c_tm_"))]
    i_d = i_oms + i_tm
    if i_c and i_d:
        u = np.zeros(len(names))
        u[i_c] = 1.0
        u[i_d] = -1.0
        u /= np.linalg.norm(u)
        sd = float((th @ u).std())
        out["post_std_ridge"] = sd
        prior_sd = _prior_std_along(schema, u)
        if prior_sd > 0:
            out["post_std_ridge_over_prior"] = sd / prior_sd
    return out


_PRIOR_RIDGE_CACHE: dict[tuple, float] = {}


def _prior_std_along(schema: Any, u: np.ndarray, n: int = 8192) -> float:
    """Prior sd along `u`, by sampling. Cached per (schema names, direction).

    Sampled rather than derived because the prior is a MIXTURE of kinds (the
    spline coefficients are uniform, the block levels are truncated Gaussian)
    and a closed form would have to be kept in step with `core/priors.py` by
    hand. 8192 draws give the sd to ~1%, which is far inside the precision this
    diagnostic is read at.
    """
    key = (tuple(schema.names), u.tobytes())
    if key in _PRIOR_RIDGE_CACHE:
        return _PRIOR_RIDGE_CACHE[key]
    from ..core.priors import sample_prior

    draws = np.asarray(
        sample_prior(schema, n, np.random.default_rng(0x21D6E)),
        dtype=np.float64,
    )
    val = float((draws @ u).std())
    _PRIOR_RIDGE_CACHE[key] = val
    return val



@dataclass
class ValDivergenceStop:
    """The val-based stop of "hold_anneal": a divergence GUARD, not a horizon.

    (The other schedules use `BestTracker`'s ratio / plateau criteria instead.)
    What it does: fire when the smoothed validation loss has sat significantly
    ABOVE its own best for `patience` consecutive validations. What it does NOT
    do: decide when the run is done. The schedule decides that: `hold_steps`,
    `anneal_steps` and the cap.

    WHY THE VAL LOSS MAY NOT SET THE HORIZON
    ----------------------------------------
    Late in training the excess posterior width against the reference keeps
    shrinking substantially while the val loss barely moves against its own
    noise. This is not only a noise problem, and it is not fixable by validating
    harder. Near the optimum the loss is quadratic in the iterate's offset while
    the posterior over-dispersion is linear in it, and the residual breadth IS
    that offset, which the anneal removes. A training loss can barely see that;
    even a noiseless val loss would be a weak horizon signal in the anneal.

    So the val loss is used for what it is actually good at: noticing that the
    run has gone wrong.

    THE FORM, AND WHY IT IS THIS ONE
    --------------------------------
    Taken from sbi 0.26.1's score/flow-matching trainer
    (`sbi/inference/trainers/vfpe/base_vf_inference.py::_converged`), which
    overrides the plain NPE patience rule for exactly the reason that applies
    here, in its own words: "Diffusion or flow matching objectives are inherently
    more stochastic than MLE for e.g. NPE because they additionally add noise by
    construction." Its answer is to count an epoch as bad only when the loss is
    more than 2 standard deviations above the best, and to RESET the counter
    otherwise.

    That form is scale-free, which is mandatory here: the val LEVEL differs by
    more than an order of magnitude between DSM and FM while the RELATIVE
    scatter does not. A threshold in nats therefore means wildly different
    things on the two arms, while a threshold in units of the series' own sd
    means the same thing on both.

    Details where this differs from sbi's version, deliberately:

      * the LEVEL compared against `best` is the EMA-smoothed val, not the raw
        draw, and `best` tracks the EMA too. sbi compares a raw epoch mean to a
        raw best while computing its sd on the EMA'd series, which mixes the two
        scales. Using the EMA on both sides makes the guard harder to fire, which
        is what a guard should be.
      * the sd is measured on the RAW val series, never the EMA. The EMA is the
        same noise correlated down by its own decay, so an EMA sd understates the
        scale the excess has to be judged against and would make the guard fire
        early.
      * `min_rel_delta` adds an optional RELATIVE floor under the sigma bar, for
        the case where the val series is so quiet that 2 sd is a physically
        meaningless excess. 0.0 (default) is the pure sigma rule.

    CALIBRATED BY REPLAYING recorded val curves, both healthy runs that must NOT
    be stopped and known FM/dual collapses: every combination of `k_sigma` in
    {2, 3, 4} and `patience` in {20, 40, 60, 100} stops no healthy run and catches
    every collapse. Insensitivity over that whole grid is the point: a guard
    whose verdict moved with its knobs would just be a differently-shaped noise
    detector. The shipped defaults are the cheapest corner of it.

    Caveat: a run whose val degrades and stays up for longer than `patience`
    validations, then recovers to a new minimum, is stopped although it would
    have come back. That is the accepted cost of a 20-validation patience, and
    it is bounded: the artifact is `checkpoint_best`, which is selected on val
    independently of any of this. Raise `patience` if a task is known to make
    long excursions.

    A RATE IS LOGGED AND DECIDES NOTHING. `rate_per_10k` fits the trailing
    window and is written to the history as `val_rate_per_10k`. That trace is
    what any future stopping rule would have to be calibrated on, so it is worth
    keeping; it is not consulted by `should_stop`.

    Fields:
      k_sigma       : how many raw-val sd above `best` counts as "worse".
      patience      : consecutive bad validations before firing.
      window        : validations used for the running sd AND for `rate_per_10k`
                      (in VALIDATIONS, not steps).
      min_rel_delta : relative floor on the excess, e.g. 0.02 = 2% of |best|.
      ema_decay     : smoothing of the val series.
      min_steps     : never fire before this absolute step.
    """

    k_sigma: float = 2.0
    patience: int = 20
    window: int = 40
    min_rel_delta: float = 0.0
    ema_decay: float = 0.9
    min_steps: int = 0

    val_ema: float = float("inf")
    best: float = float("inf")
    best_step: int = -1
    bad_count: int = 0
    hist_steps: list = field(default_factory=list)
    hist_vals: list = field(default_factory=list)   # the EMA series
    hist_raw: list = field(default_factory=list)    # the raw draws; the sd lives here
    reason: str = ""

    # Minimum raw draws before the sd is trusted at all. Below this the guard
    # abstains (it does not count a bad validation), because an sd from 3 points
    # is a number, not a scale.
    _MIN_FOR_SIGMA = 8

    def update(self, step: int, val_loss: float | None) -> None:
        if val_loss is None or not np.isfinite(val_loss):
            return
        v = float(val_loss)
        d = float(self.ema_decay)
        self.val_ema = v if self.val_ema == float("inf") else d * self.val_ema + (1 - d) * v
        self.hist_steps.append(int(step))
        self.hist_raw.append(v)
        self.hist_vals.append(self.val_ema)

        if self.val_ema < self.best:
            self.best = self.val_ema
            self.best_step = int(step)
            self.bad_count = 0
            return

        thr = self.excess_threshold()
        if thr is None:                       # not enough raw draws yet: abstain
            return
        if (self.val_ema - self.best) > thr:
            self.bad_count += 1
        else:
            self.bad_count = 0

    def sigma(self) -> float | None:
        """Noise scale of the RAW val series over the trailing `window`.

        From SUCCESSIVE DIFFERENCES, not the sample sd, and that choice is
        load-bearing rather than stylistic. A plain trailing sd is inflated by
        the very level shift the guard exists to detect: once a jump enters the
        window the window straddles two levels, the sd grows to ~half the jump,
        and `k_sigma * sd` outruns the excess. Concretely, at `window = 40` and
        `patience = 20`, a val series that doubles is caught by the plain sd only
        while fewer than a handful of post-jump points are in the window, and
        then stops being caught: the detector switches itself off exactly when
        it should fire. (sbi's `_converged` has the same structure and the same
        weakness; it survives there because its patience is half its window.)

        The median absolute successive difference does not have that failure: a
        single step change contributes ONE large difference out of `window - 1`,
        so the median is unmoved. For an iid Gaussian series `diff ~ N(0, 2 s^2)`
        gives `median|diff| = sqrt(2) * 0.6745 * s`, hence the 1.0483 factor.

        Assumes the val series is white, which holds when every validation
        draws fresh online data (the per-validation scatter about trend is then
        uncorrelated from one validation to the next). A serially correlated
        val series would make this UNDER-estimate the scale, i.e. fire the guard
        sooner.

        Slow drift is also absorbed: a drift of `d` per validation shifts every
        difference by `d`, which is negligible against the noise as long as the
        run is not improving by ~1 sd per validation, and if it is, the guard is
        the last thing anyone needs.
        """
        raw = np.asarray([x for x in self.hist_raw[-int(self.window):]
                          if np.isfinite(x)], dtype=float)
        if raw.size < self._MIN_FOR_SIGMA:
            return None
        d = np.abs(np.diff(raw))
        if d.size == 0:
            return None
        return float(1.0483 * np.median(d))

    def excess_threshold(self) -> float | None:
        """How far above `best` the smoothed val must sit to count as diverged."""
        sd = self.sigma()
        if sd is None:
            return None
        floor = float(self.min_rel_delta) * abs(float(self.best)) if np.isfinite(self.best) else 0.0
        return max(float(self.k_sigma) * sd, floor)

    def rate_per_10k(self) -> float | None:
        """LOGGED ONLY. Fitted d(val_ema)/d(10k steps) over the trailing window."""
        if len(self.hist_steps) < 5:
            return None
        n = min(int(self.window), len(self.hist_steps))
        if n < 5:
            return None
        x = np.asarray(self.hist_steps[-n:], dtype=float) / 1e4
        y = np.asarray(self.hist_vals[-n:], dtype=float)
        if np.ptp(x) <= 0:
            return None
        return float(np.polyfit(x, y, 1)[0])

    def should_stop(self, step: int) -> bool:
        self.reason = ""
        if int(step) < int(self.min_steps):
            return False
        if self.bad_count < int(self.patience):
            return False
        sd = self.sigma()
        thr = self.excess_threshold()
        self.reason = (
            f"val DIVERGENCE guard: smoothed val {self.val_ema:.5g} has sat more "
            f"than {thr:.4g} above its best {self.best:.5g} (step {self.best_step}) "
            f"for {self.bad_count} consecutive validations "
            f"[bar = max({self.k_sigma:g} x raw sd {sd:.4g}, "
            f"{self.min_rel_delta:.2%} of |best|)]"
        )
        return True

    # --- resume -------------------------------------------------------------
    _STATE = ("val_ema", "best", "best_step", "bad_count")

    def state_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self._STATE}
        d["hist_steps"] = list(self.hist_steps)
        d["hist_vals"] = list(self.hist_vals)
        d["hist_raw"] = list(self.hist_raw)
        return d

    def load_state_dict(self, d: dict) -> None:
        """Restore, IGNORING every key this class does not honour.

        Specifically `tarp_stop` / `tarp_reason` / `tarp_stat`, which sidecars
        of the retired TARP stop carry, latched True. `_STATE` is a closed
        allowlist rather than a loop over `d`, so those keys cannot resurrect a
        stop that no longer exists: a resumed run reads them as absent, which is
        the only correct interpretation of a latch belonging to a criterion that
        has been deleted.
        """
        if not d:
            return
        for k in self._STATE:
            if k in d and d[k] is not None:
                setattr(self, k, type(getattr(self, k))(d[k]))
        self.hist_steps = [int(x) for x in d.get("hist_steps", [])]
        self.hist_vals = [float(x) for x in d.get("hist_vals", [])]
        # Left-pad with NaN when resuming a tracker whose raw series is shorter
        # than its step series (older trackers have no `hist_raw`), so the two
        # stay index-aligned as the resumed run appends.
        raw = [float(x) for x in d.get("hist_raw", [])]
        pad = max(0, len(self.hist_steps) - len(raw))
        self.hist_raw = [float("nan")] * pad + raw
