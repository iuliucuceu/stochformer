"""Exact diffusion posterior log-density q(theta|x) via the probability-flow ODE.

This is the canonical NPE importance-sampling proposal (Dax et al. 2210.05686,
"Neural Importance Sampling for Rapid and Reliable GW Inference"): the IS proposal
is the network's OWN density, evaluated exactly, NOT a Gaussian-KDE over its draws.
For a diffusion model that density is the probability-flow-ODE log-density (a
continuous change-of-variables / continuous normalising flow).

It reuses the simformer repo's machinery (import only) rather than
reimplementing an ODE integrator or a trace estimator:

  * DSM (sampler kind "score_sde"): scoresbibm's
    `AllConditionalScoreModel.log_prob` already builds the conditional CNF
    (`q = TransformedDistribution(N(marginal_end_per_node), odeint generative map)`
    over the LATENT theta subspace with the data tokens pinned) and returns
    `q.log_prob(val)`: exactly q(theta|x) in the network's z-scored space, with an
    EXACT jacfwd+trace log-det (probjax `_inv_logdet_odeint`) over the theta-dim
    subspace only. We build the same model used for sampling
    (`sampling._build_scoresbibm_model`) and call `.log_prob`.

  * FM / dual (sampler kind "velocity_ode" / "epsilon_interpolant"): scoresbibm has
    no score model for these, so we mirror `_init_cns` with the velocity
    probability-flow ODE (reusing `_FMSamplerCtx.velocity` from `sampling.py` and the
    same probjax `TransformedDistribution`/`odeint` primitives), behind the same
    dispatch. IS on the PF-ODE density works for FM as it does for DSM.

    The FM density integrates on the SAME time grid the sampler draws on
    (`sampling._resolve_time_grid`, i.e. `sampler.time_grid` or a `time_grid=`
    keyword), but not with the same integrator: probjax `odeint` (rk4) here, Heun
    in the sampler. On "lnsigma" both are converged and the density describes the
    drawn width. On "uniform" (the default) they are NOT the same map for
    posterior directions narrower than ~0.01 network units, and IS with such
    weights keeps the sampler's broadening instead of removing it (both pinned in
    `tests/test_fm_time_grid.py`). `log_prob_posterior` warns.

The returned log q is converted from the network's z-scored LATENT space to PHYSICAL
theta units (the units `core.priors` and the reference likelihoods consume) by
subtracting the CONSTANT log-Jacobian of the z-score (+ prior-bound denormalise)
transform on the theta tokens. That constant cancels in self-normalised IS but is
retained for absolute comparability, matching `refine.kde_log_density(normalize=True)`.

Runs in the simformer env (needs the model + probjax). Callers store the
per-sample log q on `PosteriorSamples.log_q`, which the backgrounds-env
`cli.refine` reads from disk as the IS proposal density.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.contracts import ModelCheckpoint


# ---------------------------------------------------------------------------
# z-scored-latent <-> physical-theta bookkeeping (reuses ZScore + schema)
# ---------------------------------------------------------------------------

def _full_node_id(ckpt: ModelCheckpoint) -> np.ndarray:
    """The full (theta || data) token node-id vector, as the samplers build it.

    Delegates to `inference.sampling.resolve_node_id`, which is layout-aware:
    the segmented layouts share the per-channel z-score nodes across segments
    and bins, so `make_node_id`'s one-node-per-band convention would index
    channel statistics by segment number here.
    """
    from .sampling import resolve_node_id

    return resolve_node_id(ckpt)


def _theta_node_ids(ckpt: ModelCheckpoint) -> np.ndarray:
    """Node ids of the theta tokens (the first `theta_dim` entries).

    Mirrors `_FMSamplerCtx.theta_from_X`, which un-z-scores the theta block with
    `node_id[:theta_dim]`. For parameters these are 0..theta_dim-1.
    """
    return _full_node_id(ckpt)[: int(ckpt.simulation_metadata.schema.theta_dim)]


def _params_are_normalized(ckpt: ModelCheckpoint) -> bool:
    """Were theta prior-normalised to [-1, 1] before z-scoring at train time?

    True when `preprocessing.normalize_params` is set, or when the metadata has
    no `preprocessing` block. `_run_sampler` denormalises its output only in the
    first case, so the two agree whenever the block exists; the z-scored latent
    space is then the normalised-theta space exactly when this is True.
    """
    pp = getattr(ckpt.simulation_metadata, "preprocessing", None)
    return pp is None or bool(getattr(pp, "normalize_params", False))


def _encode_theta_to_latent(ckpt: ModelCheckpoint, theta_physical: np.ndarray) -> np.ndarray:
    """PHYSICAL theta (N, d) -> z-scored LATENT theta tokens (N, d).

    physical --(schema.normalize if params normalised)--> normalised
             --(ZScore.__call__)--> z-scored latent (the space q is defined in).
    Reuses `ParameterSchema.normalize` + the picklable `ckpt.z_score` (a `ZScore`).
    """
    schema = ckpt.simulation_metadata.schema
    th = np.atleast_2d(np.asarray(theta_physical, dtype=np.float64))
    if _params_are_normalized(ckpt):
        th = schema.normalize(th)
    return np.asarray(ckpt.z_score(th, _theta_node_ids(ckpt)), dtype=np.float64)


def _latent_to_physical_log_jacobian(ckpt: ModelCheckpoint) -> float:
    """Constant `log|d theta_phys / d theta_z|` summed over the theta tokens.

    theta_z --(* std + mean)--> theta_norm --(denormalise)--> theta_phys.
      d theta_norm / d theta_z   = std_j
      d theta_phys / d theta_norm = (high_j - low_j) / 2   (only if params normalised)
    so `log q_phys = log q_z - sum_j[ log std_j (+ log((high-low)/2)) ]`.
    """
    schema = ckpt.simulation_metadata.schema
    theta_dim = int(schema.theta_dim)
    z = ckpt.z_score
    std = np.asarray(z.std).reshape(-1)[_theta_node_ids(ckpt)]
    std = np.maximum(std, float(getattr(z, "min_std", 0.0) or 0.0))
    log_jac = float(np.sum(np.log(std)))
    if _params_are_normalized(ckpt):
        low, high = schema.prior_low_high()
        log_jac += float(np.sum(np.log(0.5 * (high - low))))
    return log_jac


# ---------------------------------------------------------------------------
# x_obs preprocessing + conditioning mask (reuses the sampler's own helpers)
# ---------------------------------------------------------------------------

def _preprocess_and_cond(ckpt: ModelCheckpoint, x_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Un-z-scored network-ready data block + (theta=free, data=conditioned) mask.

    `matrix9_xyz`: the preprocessing of `_sample_posterior_xyz`
    (`_preprocess_x_obs_xyz`). Every other layout takes the single-channel
    preprocessing of `_sample_posterior_x_channel` (ref-PSD subtraction,
    `n_data = n_cg`), so the segmented layouts are not supported here. The
    model z-scores `x_obs_pp` internally.
    """
    from ..data.preprocess import PreprocessConfig, apply_preprocessing
    from .sampling import _data_dim_from_layout, _preprocess_x_obs_xyz

    schema = ckpt.simulation_metadata.schema
    theta_dim = int(schema.theta_dim)
    layout = getattr(ckpt, "data_layout", "periodogram_1ch")

    if layout == "matrix9_xyz":
        x_obs_pp = _preprocess_x_obs_xyz(x_obs, ckpt)
        n_data = _data_dim_from_layout(ckpt)
    else:
        md = ckpt.simulation_metadata
        pp_cfg = getattr(md, "preprocessing", None)
        ref = ckpt.ref_log_psd
        x_obs_pp = np.asarray(x_obs, dtype=np.float32)
        if ref is not None and (pp_cfg is None or pp_cfg.normalize_by_ref_psd):
            x_obs_pp = apply_preprocessing(
                x_obs_pp, PreprocessConfig(ref_log_psd=np.asarray(ref, dtype=np.float32))
            )
        n_data = int(ckpt.simulation_metadata.freq.n_cg)

    cond = np.concatenate([np.zeros(theta_dim, dtype=bool), np.ones(n_data, dtype=bool)])
    return np.asarray(x_obs_pp), cond


# ---------------------------------------------------------------------------
# Per-objective z-space density CALLABLES (built once; then evaluated in batches)
# ---------------------------------------------------------------------------

def _dsm_latent_log_q_fn(ckpt: ModelCheckpoint, x_obs_pp: np.ndarray, cond: np.ndarray, *, steps: int,
                         cache_data_embedding: bool = False):
    """Build a `log q_z(val_chunk) -> (chunk,)` callable for the DSM (score_sde) path.

    Reuses scoresbibm's `AllConditionalScoreModel.log_prob` (the conditional CNF over
    the theta subspace). The model is built ONCE; the returned closure is evaluated on
    one batch of draws at a time (see `_chunked_log_q`) so the inverse-ODE + jacfwd
    don't vmap over all draws at once (that is the OOM on the XYZ embedder).

    `cache_data_embedding` computes the data-embedder output once and reuses it at
    every ODE step (exact here: `_init_cns`'s drift rebuilds the data entries from
    the z-scored x_obs at every evaluation, so the embedder input is a constant of
    the CNF, in the value AND in the theta-subspace jacfwd trace).
    """
    import jax
    import jax.numpy as jnp

    from .sampling import _build_scoresbibm_model

    model, node_id, _, _ = _build_scoresbibm_model(
        ckpt, cache_x_obs_pp=x_obs_pp if cache_data_embedding else None,
    )
    x_o = jnp.asarray(np.asarray(x_obs_pp).reshape(-1))
    node_id_j = jnp.asarray(node_id)
    cond_b = np.asarray(cond, dtype=bool)

    # jit over the batch ONLY (everything else is a closure constant). Without this,
    # scoresbibm's log_prob goes through eval_jaxpr, which bakes the draw VALUES into
    # the XLA module -> a fresh (multi-minute) inverse-ODE compile for EVERY batch.
    # Under jit the inputs are abstract, so the (one) compile is reused across batches.
    @jax.jit
    def _jit_log_q(val_chunk):
        return model.log_prob(
            val_chunk, x_o, node_id=node_id_j, condition_mask=cond_b, num_steps=int(steps),
        )

    def log_q_fn(val_chunk: np.ndarray) -> np.ndarray:
        return np.asarray(_jit_log_q(jnp.asarray(val_chunk, dtype=jnp.float32)))

    return log_q_fn


def _fm_latent_log_q_fn(ckpt: ModelCheckpoint, x_obs_pp: np.ndarray, cond: np.ndarray, *, steps: int,
                        cache_data_embedding: bool = False, time_grid: str = "uniform"):
    """Build a `log q_z(val_chunk) -> (chunk,)` callable for the FM/dual path.

    Mirrors `AllConditionalScoreModel._init_cns`: a `TransformedDistribution` whose base
    is the sampler's source Gaussian N(0, source_std^2) over the theta tokens
    (`_FMSamplerCtx.source_std`) and whose transform is the velocity probability-flow
    ODE source->data (T_min -> T_max). The inverse + exact log-det come for free from
    probjax's `odeint` primitive (the same `_inv_logdet_odeint` DSM uses). Conditioned
    (data) tokens are pinned to the z-scored x_obs; the drift acts on the latent
    subspace only, so the trace Jacobian is theta-dim. Built ONCE; evaluated per batch.

    `time_grid` must be the grid the draws were made on; it is built by the
    sampler's own `_fm_time_grid`.
    """
    import jax.numpy as jnp
    from probjax.distributions.continuous import Normal
    from probjax.distributions.independent import Independent
    from probjax.distributions.transformed_distribution import TransformedDistribution
    from probjax.utils.odeint import odeint

    from .sampling import _FMSamplerCtx, _fm_time_grid

    theta_dim = int(ckpt.simulation_metadata.schema.theta_dim)
    node_id = np.asarray(_full_node_id(ckpt))
    ctx = _FMSamplerCtx(ckpt, node_id, x_obs_pp, cond,
                        cache_data_embedding=cache_data_embedding)

    cond_mask = np.asarray(cond, dtype=bool)          # static (drives jit indexing)
    base_full = ctx.cond_full_z[0, :, 0]              # (total,) z-scored, data pinned
    ts = _fm_time_grid(ckpt, ctx, int(steps), time_grid)

    def drift_cond(t, x_theta):
        # place latent theta into the full token vector, data tokens pinned
        X = base_full.at[~cond_mask].set(x_theta).reshape(1, ctx.total, 1)
        v = ctx.velocity(jnp.reshape(t, ()), X)       # zeroed on conditioned tokens
        return v[0, :, 0][~cond_mask]

    def f(x_T):
        return odeint(drift_cond, x_T, ts)[-1]

    q0 = Independent(
        Normal(jnp.zeros((theta_dim,)), ctx.source_std * jnp.ones((theta_dim,))), 1
    )
    q = TransformedDistribution(q0, f)

    # jit over the batch (same rationale as the DSM path: avoid a per-batch recompile
    # of the inverse velocity-ODE because eval_jaxpr would otherwise bake in the values).
    import jax
    _jit_log_q = jax.jit(q.log_prob)

    def log_q_fn(val_chunk: np.ndarray) -> np.ndarray:
        return np.asarray(_jit_log_q(jnp.asarray(val_chunk, dtype=jnp.float32)))

    return log_q_fn


def _chunked_log_q(log_q_fn, val_z: np.ndarray, batch_size: int | None) -> np.ndarray:
    """Evaluate `log_q_fn` over `val_z` (N, d) in fixed-size batches.

    The per-draw cost is heavy (an inverse probability-flow ODE with an exact jacfwd
    trace through the embedder at every step); vmapping it over all N draws at once
    OOMs the XYZ attention. We therefore chunk the draws. The LAST short chunk is
    PADDED up to `batch_size` so every call sees the SAME shape -> the (expensive,
    minutes-long on XYZ) XLA/triton compile happens once, not twice.
    """
    val_z = np.asarray(val_z)
    n = val_z.shape[0]
    bs = n if not batch_size else min(int(batch_size), n)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, bs):
        chunk = val_z[start:start + bs]
        m = chunk.shape[0]
        if m < bs:  # pad the remainder to keep a single compiled shape
            chunk = np.concatenate([chunk, np.zeros((bs - m, val_z.shape[1]), val_z.dtype)], axis=0)
        out[start:start + m] = np.asarray(log_q_fn(chunk))[:m]
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Default draws-per-batch for the log-density pass. The inverse PF-ODE carries an
# exact jacfwd trace through the embedder at every step, so its peak memory is ~theta_dim
# x the sampler's, and the full XYZ batch (thousands of draws) OOMs the attention. 128
# keeps a single XYZ checkpoint comfortably in GPU memory; raise it on small (X-channel)
# models or lower it if a wider net still OOMs.
_DEFAULT_LOGQ_BATCH = 128


def log_prob_posterior(
    ckpt: ModelCheckpoint,
    theta: np.ndarray,
    x_obs: np.ndarray,
    *,
    num_steps: int | None = None,
    batch_size: int | None = None,
    cache_data_embedding: bool | None = None,
    time_grid: str | None = None,
    rng: Any = None,  # noqa: ARG001 (accepted for engine-interface symmetry; density is deterministic)
) -> np.ndarray:
    """Exact proposal log-density log q(theta_i | x_obs) for posterior draws.

    `theta`: (N, theta_dim) PHYSICAL-unit posterior draws (e.g. `PosteriorSamples.theta`
    from `sample_posterior`). `x_obs`: the same raw observation handed to
    `sample_posterior` (`(n_cg, 3, 3)` complex / `(9, n_cg)` for XYZ; `(n_cg,)` raw
    log10 periodogram for the X-channel). Returns `(N,)` log q in physical-theta units,
    ready for `refine.importance_reweight(..., log_q=...)`.

    Dispatches on the checkpoint's resolved sampler family (DSM -> scoresbibm's own
    conditional CNF; FM/dual -> the velocity-ODE CNF). `num_steps`
    defaults to the checkpoint's sampler step count (more steps = more accurate
    log-det). `batch_size` caps how many draws are evaluated at once (the inverse-ODE +
    jacfwd is memory-heavy; the full batch OOMs the XYZ attention); defaults to
    `_DEFAULT_LOGQ_BATCH`; pass a larger value on small models or `0`/`len(theta)` to
    run all at once.

    `cache_data_embedding` (opt-in, exact) computes the data-embedder output once
    per x_obs and reuses it at every ODE step: the CNF pins the data entries to
    the z-scored x_obs at every drift evaluation, so the embedder input is a
    constant of the run (value and jacfwd trace alike). `None` (default) reads
    `SamplerConfig.extras["cache_data_embedding"]` from the checkpoint (the same
    flag `sample_posterior` consumes), which defaults to False.

    The density is evaluated on the SAME weights `sample_posterior` draws from
    (`sampling.inference_checkpoint`: the parameter EMA when the run set
    `use_ema_for_sampling`).

    `time_grid` (FM/dual only; inert for DSM) is the velocity-ODE grid the draws
    were made on: pass the proposal's own `extras["time_grid"]`. `None` (default)
    resolves exactly as `sample_posterior` does, from the checkpoint's
    `sampler.time_grid`, so the two-call pattern `sample_posterior` then
    `log_prob_posterior` on one checkpoint is always on one grid. On "uniform"
    the density and the draws are still different maps for tight posteriors (see
    the module docstring) and a warning is logged once per process.
    """
    from .sampling import (
        _effective_sampler_kind, _resolve_sampler_runtime, _resolve_time_grid, _warn_once,
        inference_checkpoint,
    )

    ckpt = inference_checkpoint(ckpt)
    theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    x_obs_pp, cond = _preprocess_and_cond(ckpt, x_obs)
    _, steps, _, _, sampler_extras = _resolve_sampler_runtime(ckpt, None, num_steps, None, None, {})
    if cache_data_embedding is None:
        cache_data_embedding = bool(sampler_extras.get("cache_data_embedding", False))
    val_z = _encode_theta_to_latent(ckpt, theta)

    if _effective_sampler_kind(ckpt) == "score_sde":
        log_q_fn = _dsm_latent_log_q_fn(
            ckpt, x_obs_pp, cond, steps=int(steps),
            cache_data_embedding=bool(cache_data_embedding),
        )
    else:
        # FM/dual: the velocity-ODE density (see module docstring).
        # `sampler.extras` is merged the way `sample_posterior` merges it, so a
        # grid set there resolves identically for the draws and for the density.
        tg = _resolve_time_grid(
            ckpt, time_grid if time_grid is not None else sampler_extras.get("time_grid"))
        if tg == "uniform":
            _warn_once(
                "fm_uniform_time_grid_logq",
                "FM proposal density on the UNIFORM time grid: log q is integrated "
                "with rk4 while the draws come from Heun, and on this grid the two "
                "maps differ for posterior directions narrower than ~0.01 network "
                "units (log q error sd 0.43 nats on tight run62 trials, 0.09 at the "
                "median). Importance weights then keep the sampler's broadening. "
                "Draw AND evaluate with time_grid='lnsigma'. Logged once per process.",
            )
        log_q_fn = _fm_latent_log_q_fn(
            ckpt, x_obs_pp, cond, steps=int(steps),
            cache_data_embedding=bool(cache_data_embedding), time_grid=tg,
        )

    bs = _DEFAULT_LOGQ_BATCH if batch_size is None else (batch_size or None)
    log_q_z = _chunked_log_q(log_q_fn, val_z, bs)
    return log_q_z - _latent_to_physical_log_jacobian(ckpt)
