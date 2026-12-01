"""Posterior sampling on top of a trained ModelCheckpoint.

`sample_posterior(ckpt, x_obs, n_samples, ...)` resolves the objective's sampler
FAMILY via `_effective_sampler_kind` (SamplerConfig.kind > legacy top-level
sampler_kind > the objective's class-attr default) and dispatches:

  * DSM -> the scoresbibm `AllConditionalScoreModel` reverse SDE / PF-ODE on the
    score (a thin layer: rebuild `(init_fn, apply_fn)` + sde from the checkpoint,
    wire z-score closures over the checkpoint's `ZScore` statistics, run
    `model.sample`).
  * FM-velocity -> `_velocity_ode_sample` (forward Heun integration of the
    velocity head; bypasses `AllConditionalScoreModel`).
  * dual -> `_epsilon_interpolant_sample` (the eps(t) stochastic-interpolant SDE,
    its DEFAULT), or the velocity-ODE, or the dual+vp_equiv score-SDE reuse (feed
    s = -eta/gamma to `AllConditionalScoreModel` via a t -> 1-t adapter).

All paths return a `PosteriorSamples` instance (contract-schema), denormalised
identically; `extras["sampling_method"]` records the method actually used (the
scoresbibm method, e.g. "sde", on the score-SDE family; "velocity_ode" or
"epsilon_interpolant" otherwise).

The velocity-ODE's TIME GRID is `SamplerConfig.time_grid` ("uniform", the
default, or "lnsigma"); see `inference.time_grids` for what the uniform grid
costs on tight posteriors. `extras["time_grid"]` records it on every
velocity-ODE draw.
"""

from __future__ import annotations

import logging
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..core.contracts import ModelCheckpoint, PosteriorSamples
from ..data.preprocess import PreprocessConfig, apply_preprocessing
from ..model.score_network import make_node_id
from ..training.checkpoint import rebuild_apply_fn

_logger = logging.getLogger(__name__)

#: Keys of the warnings already emitted by `_warn_once` in this process.
_WARNED_ONCE: set[str] = set()


def _warn_once(key: str, msg: str) -> None:
    """Log `msg` at WARNING level the first time `key` is seen in this process.

    For hazards that are a property of the CONFIG, not of one call: the samplers
    run inside per-trial loops and in-training probes, where a warning per call
    would bury the log.
    """
    if key not in _WARNED_ONCE:
        _WARNED_ONCE.add(key)
        _logger.warning(msg)


def _resolve_xyz_channel_selection(ckpt: ModelCheckpoint) -> tuple[int, ...] | None:
    """Pull the embedder's `shard_channel_selection` from the checkpoint.

    Returns `None` for an embedder that reads all nine channels and a tuple of
    channel indices (e.g. `(0, 1, 2)` for an auto-only embedder) otherwise.
    The lookup goes through the embedder registry, so any future selectable
    embedder will work without further changes here.

    Raises only if the stored `embedder_cls_name` doesn't resolve, which
    means the trainer's checkpoint references an embedder class that's not
    importable in the inference env.
    """
    from ..embedding import get_embedder_cls

    name = ckpt.token_metadata.embedder_cls_name
    extra_kwargs = dict(ckpt.token_metadata.embedder_extra_kwargs or {})
    embedder_cls = get_embedder_cls(name)
    return embedder_cls.shard_channel_selection(**extra_kwargs)


#: The segmented layouts. A set rather than a string test, so a new layout is
#: never silently routed to the single-channel branch. Same members as
#: `core.contracts.SEGMENTED_LAYOUTS` (a tuple there).
SEGMENTED_LAYOUTS: frozenset = frozenset({"matrix9_xyz_seg", "amplitude6_xyz_seg"})


def _data_dim_from_layout(ckpt: ModelCheckpoint) -> int:
    """Return n_data (size of the joint data block) for every layout.

    `periodogram_1ch` (single channel X / A): n_data = n_cg.
    `matrix9_xyz` (XYZ direct-Wishart, full 9 channels): n_data = 9 · n_cg.
    `matrix9_xyz` + auto-only embedder: n_data = 3 · n_cg.
    Segmented layouts: `data.segment_layout.segmented_data_dim`.

    The auto-only branch is detected via the embedder's
    `shard_channel_selection` classmethod, the same hook the trainer uses to
    slice the 9-channel shard.
    """
    n_cg = int(ckpt.simulation_metadata.freq.n_cg)
    layout = getattr(ckpt, "data_layout", "periodogram_1ch")
    if layout in SEGMENTED_LAYOUTS:
        # `n_seg` chunks x 22 pooled scale-free channels x n_cg, plus the fine
        # amplitude block on `amplitude6_xyz_seg`. The trainer builds
        # exactly this flat vector from a shard row, so the obs must too.
        from ..data.segment_layout import segmented_data_dim

        meta = ckpt.simulation_metadata
        return segmented_data_dim(
            n_seg=int(meta.segments.n_seg), n_cg=n_cg,
            n_fine=int(meta.freq.effective_n_fine()),
            with_amplitudes=(layout == "amplitude6_xyz_seg"),
        )
    if layout != "matrix9_xyz":
        return n_cg
    selection = _resolve_xyz_channel_selection(ckpt)
    n_input_channels = 9 if selection is None else len(selection)
    return n_input_channels * n_cg


def _data_score_heads_enabled(ckpt: ModelCheckpoint) -> bool:
    """Whether the checkpoint's network emits REAL data-token score heads.

    Posterior-only runs set training_config["emit_data_score_heads"]
    = False: every data token is conditioned during training, so the per-band
    heads receive zero gradient and the network skips creating them, emitting
    an exact-zeros data segment instead (see
    `model.score_network.build_score_network`). Legacy checkpoints lack the
    key -> True (heads present). Used to refuse, loudly, any sampling that
    would consume data-token scores unpinned (joint/likelihood conditioning).
    """
    tcfg = getattr(ckpt, "training_config", None) or {}
    return bool(tcfg.get("emit_data_score_heads", True))


def _cached_data_tokens(ckpt: ModelCheckpoint, x_z_flat: Any):
    """Embedder output for one ALREADY z-scored flat data block: (1, n_bands, token_dim).

    The exact-cache path (`cache_data_embedding`): built with
    `build_data_embedder_fn`, which reproduces the full network's data
    tokenisation byte-for-byte (same class, kwargs, Haiku scopes), so the
    checkpoint's trained embedder params load by name. Raises if the embedder
    subtree cannot be matched: the cache must be exact, so there is NO fallback
    (unlike the L-C2ST band-moment summary in `embedding_extract`).
    """
    from ..model.score_network import build_data_embedder_fn
    from .embedding_extract import _extract_embedder_params

    tm = ckpt.token_metadata
    n_cg = int(ckpt.simulation_metadata.freq.n_cg)
    init_fn, apply_fn = build_data_embedder_fn(
        n_cg, tm.embedder_cls_name, tm.embedder_extra_kwargs, tm.token_dim,
    )
    x = jnp.asarray(x_z_flat, dtype=jnp.float32).reshape(1, -1)
    skeleton = init_fn(jax.random.PRNGKey(0), x)
    emb_params = _extract_embedder_params(skeleton, ckpt.params)
    if emb_params is None:
        raise ValueError(
            "cache_data_embedding: could not match the embedder param subtree "
            "in this checkpoint (see preceding log warnings); refusing to cache "
            "because the cached path must be exact. Re-run with "
            "cache_data_embedding=False."
        )
    return apply_fn(emb_params, x)


def _check_cache_data_embedding(ckpt: ModelCheckpoint, cache_data_embedding: bool, method: str) -> None:
    """`cache_data_embedding` is exact ONLY while the data tokens stay pinned at
    every network call: the plain reverse-SDE / PF-ODE ("sde"/"ode") and the
    FM/dual samplers (which pin conditioned tokens and zero their drift). The
    repaint / guidance methods perturb or free conditioned tokens per step, so
    a cached embedding would be stale: refuse loudly rather than approximate.
    """
    if not cache_data_embedding:
        return
    if _effective_sampler_kind(ckpt) == "score_sde" and method not in ("sde", "ode"):
        raise ValueError(
            "cache_data_embedding=True is only exact for sampling_method "
            f"'sde'/'ode' (got {method!r}): repaint/guidance re-noise or free "
            "the conditioned data tokens per step, so the data embedding is not "
            "constant. Disable the cache for this method."
        )


def _build_scoresbibm_model(ckpt: ModelCheckpoint, *, cache_x_obs_pp: np.ndarray | None = None):
    """Wrap the checkpoint in scoresbibm's AllConditionalScoreModel.

    `total_vars = theta_dim + n_data` with `n_data` from `_data_dim_from_layout`.
    The dummy `sde_data` shape only affects VESDE σ-init (not training), but it
    must match what `model_fn` will be called with at sampling time.

    `cache_x_obs_pp` (opt-in, `cache_data_embedding`): the preprocessed,
    NOT-yet-z-scored flat observation. When given, the data-embedder output is
    computed ONCE here and threaded into every network call via
    `precomputed_data_tokens`, skipping the embedder at every solver step.
    Exact because (a) scoresbibm pins conditioned entries to the z-scored
    x_obs at every step (drift AND diffusion are zeroed on them, and
    log_prob's `drift_cond` rebuilds them from x_o), and (b) the diffusion
    time enters the transformer layers only (probjax Transformer `context`),
    never the embedder. Valid only for fully data-conditioned masks + method
    "sde"/"ode" (checked by callers via `_check_cache_data_embedding`).
    """
    from scoresbibm.methods.models import AllConditionalScoreModel

    from ..model.sde import init_sde

    init_fn, apply_fn = rebuild_apply_fn(ckpt)
    schema = ckpt.simulation_metadata.schema
    n_cg = ckpt.simulation_metadata.freq.n_cg
    n_data = _data_dim_from_layout(ckpt)
    total_vars = schema.theta_dim + n_data

    data = jnp.zeros((2, total_vars, 1), dtype=jnp.float32)
    dmd = ckpt.diffusion_metadata
    sde, T_min, T_max, _, _, _ = init_sde(
        data,
        sde_name=dmd.sde_name,
        beta_min=dmd.beta_min,
        beta_max=dmd.beta_max,
        sigma_min=dmd.sigma_min if dmd.sigma_min is not None else 0.01,
        sigma_max=dmd.sigma_max if dmd.sigma_max is not None else 10.0,
        T_min=dmd.T_min,
        T_max=dmd.T_max,
        scale_min=getattr(dmd, "scale_min", None),
    )

    # z-score closures around the checkpoint's ZScore statistics. scoresbibm
    # passes `x_o` as 1D (n_tokens_conditioned,) and expects the same shape
    # back, so the mean/std we index with `node_id_subset` must stay 1D, not the
    # (n_nodes, 1) shape used on the simformer 3D hot path.
    #
    # Format contract: `z.mean` / `z.std` has length `theta_dim + n_data_bands`
    # where `n_data_bands` is the number of distinct z-score nodes for the data
    # block, and the ids come from `resolve_node_id`:
    #   - single-channel X: n_data_bands = 1 (single shared data-block stat);
    #     `make_node_id` emits band-shared ids >= theta_dim for multi-band
    #     embedders, and they all clamp to theta_dim here.
    #   - matrix9_xyz: the writer's six groups (3 autos + 3 cross pairs), ids
    #     theta_dim + 0..5, one per z-score entry; no clamping needed.
    #   - segmented: the packer's per-channel nodes, shared across segments.
    # Anything beyond the valid range is clamped to theta_dim, a safety net.
    z = ckpt.z_score
    mean_1d_j = jnp.asarray(np.asarray(z.mean).reshape(-1))
    std_1d_j = jnp.asarray(np.asarray(z.std).reshape(-1))
    theta_dim_local = int(schema.theta_dim)
    n_data_bands = int(mean_1d_j.shape[0]) - theta_dim_local
    if n_data_bands <= 0:
        raise RuntimeError(
            "Checkpoint z_score has stats of length "
            f"{int(mean_1d_j.shape[0])} which is not greater than theta_dim "
            f"({theta_dim_local}); cannot index any data-block nodes."
        )

    def _zscore_lookup_id(node_id_subset):
        max_valid = jnp.asarray(theta_dim_local + n_data_bands, dtype=node_id_subset.dtype)
        clamp_target = jnp.asarray(theta_dim_local, dtype=node_id_subset.dtype)
        return jnp.where(
            node_id_subset >= max_valid,
            clamp_target,
            node_id_subset,
        )

    def z_score_fn(x, node_id_subset):
        zid = _zscore_lookup_id(node_id_subset)
        return (x - mean_1d_j[zid]) / std_1d_j[zid]

    def un_z_score_fn(x, node_id_subset):
        zid = _zscore_lookup_id(node_id_subset)
        return x * std_1d_j[zid] + mean_1d_j[zid]

    z_score_params = {
        "mean_per_node_id": mean_1d_j,
        "std_per_node_id": std_1d_j,
        "z_score_fn": z_score_fn,
        "un_z_score_fn": un_z_score_fn,
    }

    sde_init_params = {
        "T_min": ckpt.diffusion_metadata.T_min,
        "T_max": ckpt.diffusion_metadata.T_max,
        "beta_min": ckpt.diffusion_metadata.beta_min,
        "beta_max": ckpt.diffusion_metadata.beta_max,
        "name": ckpt.diffusion_metadata.sde_name,
    }

    # LAYOUT-AWARE (see `resolve_node_id`): on the segmented layouts the 22
    # z-score nodes are shared across segments and bins, which is what the
    # packer fitted `zscore_stats.npz` with and what `training/loop.py` feeds the
    # model. `make_node_id`'s one-node-per-band convention would index CHANNEL
    # statistics by SEGMENT number here.
    node_id = resolve_node_id(ckpt)

    # Optional exact data-embedder cache: z-score the flat observation with the
    # SAME `z_score_fn` scoresbibm applies to `x_o` (posterior mask -> the data
    # node ids), so the cached tokens are built from bitwise the values the
    # per-step path would embed.
    cached_tokens = None
    if cache_x_obs_pp is not None:
        data_nid = jnp.asarray(node_id[theta_dim_local:])
        x_flat = jnp.asarray(np.asarray(cache_x_obs_pp).reshape(-1))
        cached_tokens = _cached_data_tokens(ckpt, z_score_fn(x_flat, data_nid))

    # model_fn signature: (params, t, x_t, node_id, condition_mask). Scoresbibm
    # may pass extra positional / keyword arguments in newer versions; we
    # absorb them but warn ONCE per sample_posterior call so silent API drift
    # doesn't go unnoticed (model_fn is called inside the SDE solver, so we
    # can't warn every call without log spam).
    _warned_unknown_kwargs: list[bool] = []

    # DEPRECATED (2026-11-06): dual + `sampler.kind: score_sde` reuse; last used by no
    # run; known issues: none recorded. See DEPRECATED.md.
    # Dual score-SDE REUSE: when the resolved sampler is "score_sde" on a dual
    # checkpoint (valid only for path_kind="vp_equiv", whose marginals coincide
    # with the VESDE), the network is an FM forward-time (velocity, denoiser/score)
    # head, NOT a VESDE score model. Wrap it into a score adapter so the untouched
    # scoresbibm reverse SDE/ODE (drift = sde.drift - g^2 s) can be reused: flip
    # the VESDE forward time t (scoresbibm already applied its T_max - t flip
    # before calling) to FM time t_fm = T_min + T_max - t, then convert the head
    # to the marginal score s = -eta/gamma(t_fm) (denoiser) or pass it through
    # (raw). gamma is floored at gamma_min (= the path scale_min) -> no new floor.
    _oc = _resolve_objective_config(ckpt)
    _dual_score_sde = (
        _oc["objective"] == "dual" and _effective_sampler_kind(ckpt) == "score_sde"
    )
    if _dual_score_sde:
        _, _afn, _fm, _t_lo, _t_hi = _build_fm_path_for_ckpt(ckpt)
        _score_param = _oc["score_parameterization"]
        _gmin = _resolve_sampler_gamma_min(ckpt, _resolve_sampler_config(ckpt))
        _std_of_t = _fm.std_of_t

        def model_fn(p, t, x_t, node_id_arg, cond_arg, *_args, **kw):
            t_fm = (_t_lo + _t_hi) - jnp.asarray(t).reshape(-1)   # VESDE-fwd -> FM-fwd
            v, head = apply_fn(p, t_fm, x_t, node_id_arg, cond_arg,
                               precomputed_data_tokens=cached_tokens)
            if _score_param == "denoiser":
                gamma = jnp.maximum(_std_of_t(t_fm), _gmin)      # (1,), trailing-broadcast
                return -head / gamma
            return head                                          # raw head emits the score
    else:
        def model_fn(p, t, x_t, node_id_arg, cond_arg, *_args, **kw):
            if kw and not _warned_unknown_kwargs:
                _logger.warning(
                    "model_fn received unexpected kwargs from scoresbibm: %s "
                    "(logged once per sample_posterior call)",
                    list(kw),
                )
                _warned_unknown_kwargs.append(True)
            return apply_fn(p, t.reshape(-1), x_t, node_id_arg, cond_arg,
                            precomputed_data_tokens=cached_tokens)

    model = AllConditionalScoreModel(
        params=ckpt.params,
        model_fn=model_fn,
        sde=sde,
        sde_init_params=sde_init_params,
        model_init_params={},   # we don't lean on scoresbibm's rehydration
        edge_mask_fn_params=None,
        z_score_params=z_score_params,
    )

    return model, node_id, T_min, T_max


def _resolve_sampler_config(ckpt: ModelCheckpoint):
    """Pull a SamplerConfig out of ckpt.training_config (dict) with defaults.

    Handles two legacy shapes in the stored training_config:
      - new schema: training_config["sampler"] = {...}
      - older / missing: no "sampler" block → SamplerConfig() defaults.
    """
    from ..training.config import sampler_config_from_dict

    tcfg = ckpt.training_config or {}
    return sampler_config_from_dict(tcfg.get("sampler"))


def _resolve_sampler_runtime(
    ckpt: ModelCheckpoint,
    sampling_method: str | None,
    num_steps: int | None,
    sampling_batch_size: int | None,
    resampling_steps: int | None,
    sampling_kwargs: dict,
) -> tuple[str, int, int, int, dict]:
    """Resolve sampler knobs from kwargs ⊕ stored config (explicit wins)."""
    sampler_cfg = _resolve_sampler_config(ckpt)
    method = sampling_method or sampler_cfg.method
    steps = int(num_steps) if num_steps is not None else sampler_cfg.num_steps
    batch_size = (
        int(sampling_batch_size) if sampling_batch_size is not None
        else sampler_cfg.batch_size
    )
    resampling = (
        int(resampling_steps) if resampling_steps is not None
        else sampler_cfg.resampling_steps
    )
    merged = dict(sampler_cfg.extras)
    merged.update(sampling_kwargs)
    # BOTH scoresbibm methods that take `resampling_steps` need it forwarded in
    # `merged`, because `model.sample` reads it out of `**kwargs`, not from a
    # named argument: without it repaint raises (it pops the key with no
    # default) and generalized guidance silently runs with models.py's default
    # of 0, while the simformer's tutorial uses 5 and the resampling loop is
    # most of the guided path's cost.
    if method in ("repaint", "generalized_guidance"):
        merged["resampling_steps"] = resampling
    return method, steps, batch_size, resampling, merged


def _preprocess_x_obs_xyz(x_obs: np.ndarray, ckpt: ModelCheckpoint) -> np.ndarray:
    """The `matrix9_xyz` preprocessing chain on a single observation.

    Accepts three input shapes (auto-detected by shape + dtype):

      - `(n_cg, 3, 3)` complex: raw coarse sample covariance (e.g. an
        obs file's `x_raw` key, or a fresh draw from the direct-Wishart
        simulator). Apply matrix prewhitening + 9-channel + band-order
        via `ckpt.matrix_whitening` (the scale-free coherence channels when
        the run's `cross_channel_repr` is "coherence"), then optionally slice
        to the embedder's channel selection. Z-scoring is NOT applied here:
        scoresbibm's `AllConditionalScoreModel` does that internally.

      - `(9, n_cg)` float: un-z-scored 9-channel banded form (e.g. a
        test-shard sample). Skip prewhitening (already done), slice to the
        selection if any, then flatten.

      - `(k, n_cg)` float: already sliced down to the embedder's k input
        channels (for callers that pre-sliced; rare). Pass through.

    Returns a `(k · n_cg,)` float32 row-major flattening matching the
    trainer's `_flatten_x` convention, where `k` is `len(selection)` (or 9
    when no selection is declared). Caller hands this to scoresbibm.

    All input formats reject NaN/Inf at the boundary so the contract
    failure mode is loud and obvious instead of a downstream sampler crash.
    """
    from ..data.whitening import to_band_order

    arr = np.asarray(x_obs)
    n_cg = int(ckpt.simulation_metadata.freq.n_cg)
    selection = _resolve_xyz_channel_selection(ckpt)
    k = 9 if selection is None else len(selection)

    if not np.all(np.isfinite(arr.real if np.iscomplexobj(arr) else arr)):
        raise ValueError(
            "sample_posterior (XYZ): x_obs contains NaN/Inf — refusing to feed "
            "non-finite data to the sampler."
        )

    def _apply_selection(u_banded_9: np.ndarray) -> np.ndarray:
        """Slice `(9, n_cg)` -> `(k, n_cg)` per the embedder's selection."""
        if selection is None:
            return u_banded_9
        return u_banded_9[list(selection), :]

    if np.iscomplexobj(arr) and arr.shape == (n_cg, 3, 3):
        whitening = getattr(ckpt, "matrix_whitening", None)
        if whitening is None:
            raise ValueError(
                "sample_posterior (XYZ, raw S_cg input): checkpoint has no "
                "`matrix_whitening` attached. Re-train against shards written "
                "by the run-22+ offline writer (which persists matrix_whitening.npz "
                "and threads it into ModelCheckpoint)."
            )
        # whiten -> 9-channel -> band-aligned -> selection. The cross-channel
        # parametrisation MUST match the one the shards were written with, or the
        # network is fed a different quantity than it was trained on; the shard
        # writer (`offline_writer._decompose_S_cg_to_9channel_banded`) dispatches on
        # the same field. `coherence` output is already band-ordered.
        # Two-level getattr on purpose: older checkpoints predate the field, and
        # test doubles carry a minimal metadata stub with no `preprocessing` at all.
        # Absent either way means the linear layout.
        repr_ = str(getattr(
            getattr(ckpt.simulation_metadata, "preprocessing", None),
            "cross_channel_repr", "linear",
        ))
        S_tilde = whitening.whiten(arr[None])               # (1, n_cg, 3, 3)
        if repr_ == "coherence":
            u_banded = np.asarray(whitening.to_scale_free_9channel(S_tilde))[0]
        else:
            u_natural = whitening.to_9channel(S_tilde)      # (1, 9, n_cg)
            u_banded = to_band_order(u_natural)[0]          # (9, n_cg)
        u_banded = _apply_selection(u_banded)               # (k, n_cg)
        return u_banded.reshape(-1).astype(np.float32, copy=False)

    if arr.dtype.kind == "f" and arr.shape == (9, n_cg):
        u_banded = _apply_selection(arr)                    # (k, n_cg)
        return u_banded.reshape(-1).astype(np.float32, copy=False)

    if arr.dtype.kind == "f" and arr.shape == (k, n_cg) and k != 9:
        return arr.reshape(-1).astype(np.float32, copy=False)

    raise ValueError(
        "sample_posterior (XYZ): unsupported x_obs shape/dtype — expected "
        f"complex (n_cg, 3, 3) = ({n_cg}, 3, 3) raw sample covariance OR "
        f"float (9, n_cg) = (9, {n_cg}) un-z-scored 9-channel banded "
        f"(post-slice to selection={selection!r}, k={k}); "
        f"got shape={arr.shape} dtype={arr.dtype}."
    )


def _sample_posterior_x_channel(
    ckpt: ModelCheckpoint,
    x_obs: np.ndarray,
    n_samples: int,
    *,
    sampling_method: str | None,
    num_steps: int | None,
    sampling_batch_size: int | None,
    resampling_steps: int | None,
    rng: Any,
    theta_true: np.ndarray | None,
    verbose: bool,
    sampling_kwargs: dict,
) -> PosteriorSamples:
    """The X / A single-channel path (`periodogram_1ch`).

    `x_obs`: `(n_cg,)` raw log10 periodogram in physical units (LISA range
    roughly [-45, -35]). The function applies `apply_preprocessing` (ref-PSD
    subtract via `ckpt.ref_log_psd`) before handing to scoresbibm.
    """
    # Contract check: raw log10 PSD range gate (rejects pre-processed shards
    # and z-scored residuals at the API boundary).
    x_obs_arr = np.asarray(x_obs, dtype=np.float64)
    x_min = float(np.min(x_obs_arr))
    x_max = float(np.max(x_obs_arr))
    if x_min < -50.0 or x_max > -25.0:
        raise ValueError(
            "sample_posterior (X-channel): x_obs values out of expected raw "
            f"log10(PSD) range [-50, -25] (got [{x_min:.3g}, {x_max:.3g}]). "
            "x_obs MUST be raw log10 periodogram, not a shard's preprocessed "
            "x (~[-3, 3]) or a z-scored residual (~[-5, 5])."
        )

    method, steps, batch_size, resampling, merged_kwargs = _resolve_sampler_runtime(
        ckpt, sampling_method, num_steps, sampling_batch_size, resampling_steps,
        sampling_kwargs,
    )
    # Popped BEFORE model.sample sees merged_kwargs (sdeint would choke on it).
    cache_embedding = bool(merged_kwargs.pop("cache_data_embedding", False))
    time_grid = _resolve_time_grid(ckpt, merged_kwargs.pop("time_grid", None))
    _check_cache_data_embedding(ckpt, cache_embedding, method)
    schema = ckpt.simulation_metadata.schema
    n_cg = ckpt.simulation_metadata.freq.n_cg

    md = ckpt.simulation_metadata
    pp_cfg = getattr(md, "preprocessing", None)
    ref = ckpt.ref_log_psd
    x_obs_pp = np.asarray(x_obs, dtype=np.float32)
    if ref is not None and (pp_cfg is None or pp_cfg.normalize_by_ref_psd):
        pp = PreprocessConfig(ref_log_psd=np.asarray(ref, dtype=np.float32))
        x_obs_pp = apply_preprocessing(x_obs_pp, pp)

    model, node_id, _, _ = _build_scoresbibm_model(
        ckpt, cache_x_obs_pp=x_obs_pp if cache_embedding else None,
    )
    cond = np.concatenate(
        [np.zeros(schema.theta_dim, dtype=bool), np.ones(n_cg, dtype=bool)]
    )
    return _run_sampler(
        ckpt, model, node_id, x_obs_pp, cond,
        n_samples=n_samples, batch_size=batch_size, steps=steps,
        method=method, resampling=resampling, merged_kwargs=merged_kwargs,
        rng=rng, verbose=verbose, x_obs_for_extras=x_obs, theta_true=theta_true,
        cache_data_embedding=cache_embedding, time_grid=time_grid,
    )


def _preprocess_x_obs_segmented(
    x_obs: np.ndarray, ckpt: ModelCheckpoint, *, is_zscored: bool | None = None,
) -> np.ndarray:
    """`x_obs` -> the flat float32 data block, for the segmented layouts.

    Accepts, and ONLY accepts, an obs that is already in the network's own
    representation:

      * `(n_seg, 22, n_cg)` float32 pooled block, or the amplitude layout's
        already-flattened `(n_data,)`;
      * `(n_data,)` flat.

    It deliberately does NOT accept the raw `(n_seg, n_cg, 3, 3)` complex
    covariance, unlike `_preprocess_x_obs_xyz`. Packing a segmented obs needs
    the whitener, the physics channel basis AND the run's z-score statistics
    applied in the exact order the device packer applies them; re-implementing
    that here would create a second packing path that can drift from
    `simulator/pack_device.py`. The obs writer therefore stores the packed `x`
    alongside the raw `x_raw`, and `x_raw` stays in the file for the reference
    likelihood, which wants the covariance and not the channels.

    **The z-score has to be UNDONE here.** The contract every other layout
    obeys is that `sample_posterior` receives an **un-z-scored** observation,
    because `scoresbibm`'s `AllConditionalScoreModel._sample` z-scores `x_o`
    itself (`models.py`, `_z_score_if_needed`). `_preprocess_x_obs_xyz`
    honours that: it whitens and decomposes but does not z-score. The
    segmented obs writer, however, stores the packed block WITH the z-score
    already applied (it is literally the array the network trains on), so
    passing it through unchanged would z-score it a SECOND time and put the
    input far outside the training distribution.

    `is_zscored` overrides the detection for callers that know (the current
    obs writer stores an explicit `x_zscored` flag); `None` falls back to
    `metadata.preprocessing.z_score_data`, which is what the writer keys on, so
    files without the flag are handled correctly.
    """
    x = np.asarray(x_obs)
    n_data = _data_dim_from_layout(ckpt)
    if np.iscomplexobj(x):
        raise TypeError(
            "segmented sample_posterior expects the PACKED obs (float32 "
            f"(n_seg, 22, n_cg) or flat ({n_data},)), not the raw complex "
            "covariance. obs<i>.npz stores it as `x`; `x_raw` is the "
            "reference-likelihood copy. See _preprocess_x_obs_segmented."
        )
    flat = x.reshape(-1).astype(np.float32)
    if flat.size != n_data:
        raise ValueError(
            f"segmented obs has {flat.size} values but the checkpoint's layout "
            f"{getattr(ckpt, 'data_layout', '?')} wants {n_data} "
            f"(n_seg x 22 x n_cg [+ n_seg x 6 x n_fine]); shape was {x.shape}"
        )
    if is_zscored is None:
        pp = getattr(ckpt.simulation_metadata, "preprocessing", None)
        is_zscored = bool(getattr(pp, "z_score_data", False))
    if is_zscored:
        flat = un_z_score_flat_data(flat, ckpt)
    return flat


def resolve_node_id(ckpt: ModelCheckpoint) -> np.ndarray:
    """The z-score node-id map for this checkpoint's layout.

    **Layout-aware, and it has to be.** `make_node_id` assigns one node per
    BAND, and on the segmented layouts a band is a whole CHUNK, while the
    packer's `zscore_stats.npz` carries one node per CHANNEL, shared across
    segments and bins. `training/loop.py` builds
    `data.segment_layout.segmented_node_id` for exactly this reason, and so
    does this function; a band map would index CHANNEL statistics by SEGMENT
    number.

    Consumers of this map: `_build_scoresbibm_model` (the z-score / un-z-score
    closures and the SDE marginal ends), `un_z_score_flat_data`,
    `inference/log_prob.py` and `inference/embedding_extract.py`. The network
    itself ignores `data_id`, so this map only affects the standardisation,
    but that is the whole of the observation the network conditions on.

    **`matrix9_xyz` takes the WRITER's grouping, not the embedder's bands.**
    The writer fits the data z-score on the six nodes of
    `whitening.WRITER_BAND_GROUPS` (three autos, then each cross channel's
    Re/Im pair sharing one node) whatever the embedder tokenises into, so
    `zscore_stats.npz` carries `theta_dim + 6` statistics. A map built from
    `token_metadata.band_ranges` is right only where those bands coincide with
    the groups (`n_tokens: 6`, and the auto-only embedders); with nine tokens
    it would standardise channels with another group's statistics. Training
    reads writer-z-scored shards and does not use this map.
    """
    md = ckpt.simulation_metadata
    schema = md.schema
    n_cg = int(md.freq.n_cg)
    layout = getattr(ckpt, "data_layout", "")
    if layout in SEGMENTED_LAYOUTS:
        from ..data.segment_layout import (
            segmented_amplitude_node_id,
            segmented_node_id,
        )

        n_seg = int(md.segments.n_seg)
        if layout == "amplitude6_xyz_seg":
            n_fine = int(md.freq.effective_n_fine())
            return np.asarray(
                segmented_amplitude_node_id(schema.theta_dim, n_seg, n_cg, n_fine)
            )
        return np.asarray(segmented_node_id(schema.theta_dim, n_seg, n_cg))
    if layout == "matrix9_xyz":
        return _writer_node_id_xyz(
            schema.theta_dim, n_cg, _resolve_xyz_channel_selection(ckpt)
        )
    band_ranges = [tuple(br) for br in (ckpt.token_metadata.band_ranges or [])]
    return np.asarray(make_node_id(schema, n_cg, band_ranges))


def _writer_node_id_xyz(
    theta_dim: int, n_cg: int, selection: tuple[int, ...] | None
) -> np.ndarray:
    """The writer's z-score node map for `matrix9_xyz`, over the channels read.

    Parameter ids `0 .. theta_dim-1`, then, for each consumed band-ordered
    channel `c` (all nine when `selection` is None), `n_cg` copies of
    `theta_dim + g(c)`, `g(c)` being the index of `c`'s group in
    `whitening.WRITER_BAND_GROUPS`. The flat data block is channel-major,
    `(k, n_cg)` row-major, the order `_preprocess_x_obs_xyz` and the trainer's
    `_flatten_x` produce.
    """
    from ..data.whitening import WRITER_BAND_GROUPS

    group_of = {int(c): g for g, grp in enumerate(WRITER_BAND_GROUPS) for c in grp}
    chans = range(9) if selection is None else selection
    ids = list(range(int(theta_dim)))
    for c in chans:
        ids.extend([int(theta_dim) + group_of[int(c)]] * int(n_cg))
    return np.asarray(ids, dtype=np.int32)


def un_z_score_flat_data(flat: np.ndarray, ckpt: ModelCheckpoint) -> np.ndarray:
    """Invert the packer's z-score on a flat data block: `x * std + mean`.

    The exact inverse of what `scoresbibm` will re-apply, indexed by the SAME
    `resolve_node_id` map, so the round trip is the identity to float32. Its
    caller is `_preprocess_x_obs_segmented`; one named function, so the
    inverse convention has a single copy.
    """
    z = getattr(ckpt, "z_score", None)
    if z is None:
        return np.asarray(flat, dtype=np.float32)
    theta_dim = int(ckpt.simulation_metadata.schema.theta_dim)
    mean = np.asarray(z.mean, dtype=np.float64).reshape(-1)
    std = np.asarray(z.std, dtype=np.float64).reshape(-1)
    nid = resolve_node_id(ckpt)[theta_dim:]
    if nid.size != np.asarray(flat).size:
        raise ValueError(
            f"node_id has {nid.size} data entries but the flat obs has "
            f"{np.asarray(flat).size}; cannot invert the z-score."
        )
    # Same clamp as `_build_scoresbibm_model._zscore_lookup_id`, so the inverse
    # uses the identical (mean, std) per value even for out-of-range ids.
    n_bands = int(mean.shape[0]) - theta_dim
    nid = np.where(nid >= theta_dim + n_bands, theta_dim, nid)
    out = np.asarray(flat, dtype=np.float64) * std[nid] + mean[nid]
    return out.astype(np.float32)


def _sample_posterior_xyz(
    ckpt: ModelCheckpoint,
    x_obs: np.ndarray,
    n_samples: int,
    *,
    sampling_method: str | None,
    num_steps: int | None,
    sampling_batch_size: int | None,
    resampling_steps: int | None,
    rng: Any,
    theta_true: np.ndarray | None,
    verbose: bool,
    sampling_kwargs: dict,
) -> PosteriorSamples:
    """The `matrix9_xyz` and segmented path.

    `x_obs` on `matrix9_xyz`: either `(n_cg, 3, 3)` complex raw sample
    covariance (the canonical input, matching obs<i>.npz['x_raw']) OR
    `(9, n_cg)` float32 un-z-scored 9-channel banded (matches a test shard's
    `x` row). On the segmented layouts: the packed obs
    (`_preprocess_x_obs_segmented`). Every form feeds scoresbibm the flat
    `(n_data,)` block the trainer used, with every data entry conditioned.
    """
    method, steps, batch_size, resampling, merged_kwargs = _resolve_sampler_runtime(
        ckpt, sampling_method, num_steps, sampling_batch_size, resampling_steps,
        sampling_kwargs,
    )
    # Popped BEFORE model.sample sees merged_kwargs (sdeint would choke on it).
    cache_embedding = bool(merged_kwargs.pop("cache_data_embedding", False))
    time_grid = _resolve_time_grid(ckpt, merged_kwargs.pop("time_grid", None))
    _check_cache_data_embedding(ckpt, cache_embedding, method)
    schema = ckpt.simulation_metadata.schema
    n_data = _data_dim_from_layout(ckpt)

    # Layout-aware preprocessing. XYZ: complex (n_cg, 3, 3) → whiten + 9-ch +
    # band; (9, n_cg) float32 → identity. Segmented: flatten the packed obs
    # and undo its z-score.
    # Output is flat (n_data,) float32 either way.
    if getattr(ckpt, "data_layout", "") in SEGMENTED_LAYOUTS:
        x_obs_flat = _preprocess_x_obs_segmented(x_obs, ckpt)
    else:
        x_obs_flat = _preprocess_x_obs_xyz(x_obs, ckpt)

    model, node_id, _, _ = _build_scoresbibm_model(
        ckpt, cache_x_obs_pp=x_obs_flat if cache_embedding else None,
    )
    cond = np.concatenate(
        [np.zeros(schema.theta_dim, dtype=bool), np.ones(n_data, dtype=bool)]
    )
    return _run_sampler(
        ckpt, model, node_id, x_obs_flat, cond,
        n_samples=n_samples, batch_size=batch_size, steps=steps,
        method=method, resampling=resampling, merged_kwargs=merged_kwargs,
        rng=rng, verbose=verbose, x_obs_for_extras=x_obs, theta_true=theta_true,
        cache_data_embedding=cache_embedding, time_grid=time_grid,
    )


def _resolve_objective_config(ckpt: ModelCheckpoint) -> dict:
    """Read the objective fields from the checkpoint's training_config.

    `sampler_kind` resolves the family with this precedence: explicit
    ``sampler.kind`` (new home) > legacy top-level ``sampler_kind`` >
    None (caller falls back to the objective's class-attr default). Legacy DSM
    checkpoints lack all of these -> defaults reproduce the DSM/score-SDE path.
    """
    tcfg = ckpt.training_config or {}
    sampler_block = tcfg.get("sampler") or {}
    return {
        "objective": (tcfg.get("objective") or "dsm"),
        "path_kind": tcfg.get("path_kind", "vp_equiv"),
        "score_parameterization": tcfg.get("score_parameterization", "denoiser"),
        # sampler.kind (canonical) wins over the legacy top-level sampler_kind.
        "sampler_kind": (sampler_block.get("kind") or tcfg.get("sampler_kind")),
    }


def _effective_sampler_kind(ckpt: ModelCheckpoint) -> str:
    """Resolve the sampler family for this checkpoint to one of
    {"score_sde", "velocity_ode", "epsilon_interpolant"}.

    - DSM  -> always "score_sde" (the untouched scoresbibm reverse SDE / PF-ODE).
    - FM/dual -> the explicit override (sampler.kind / legacy sampler_kind) if set,
      else the objective's class-attr default (FM-velocity: "velocity_ode";
      dual: "epsilon_interpolant"). Path/objective compatibility
      is validated here so an impossible combination fails loudly at sample time:
        * "velocity_ode"        : any FM/dual path (no path check).
        * "epsilon_interpolant" : dual only; a one-sided path (vp_equiv,
          stochastic_interpolant, trig).
        * "score_sde" (reuse)   : dual only; path_kind="vp_equiv" ONLY (the dual
          net's VESDE-equivalent marginals let the scoresbibm VESDE sampler be
          reused via s=-eta/gamma + a t->1-t flip).
    """
    oc = _resolve_objective_config(ckpt)
    obj = oc["objective"]
    sk = oc["sampler_kind"]
    if obj == "dsm":
        if sk not in (None, "score_sde"):
            raise ValueError(
                f"objective='dsm' only supports sampler kind 'score_sde'; got {sk!r}."
            )
        return "score_sde"

    # FM/dual: resolve None -> the objective's class-attr default.
    if sk is None:
        from ..model.objectives import get_objective
        from ..training.checkpoint import _cfg_shim_from_training_config
        cfg = _cfg_shim_from_training_config(ckpt.training_config or {})
        sk = get_objective(cfg).sampler_kind
    path_kind = oc["path_kind"]

    if sk == "velocity_ode":
        return "velocity_ode"
    if sk == "epsilon_interpolant":
        if obj != "dual":
            raise ValueError(
                "sampler_kind='epsilon_interpolant' requires objective='dual' "
                "(the eps(t) SDE needs the score/denoiser head); "
                f"got objective={obj!r}. Use 'velocity_ode' for fm_velocity."
            )
        if path_kind not in ("vp_equiv", "stochastic_interpolant", "trig"):
            raise ValueError(
                "sampler_kind='epsilon_interpolant' requires a one-sided path "
                "(vp_equiv / stochastic_interpolant; the s=-eta/gamma relation does "
                f"not hold for OT's two-sided coupling); got path_kind={path_kind!r}."
            )
        return "epsilon_interpolant"
    if sk == "score_sde":
        if obj != "dual":
            raise ValueError(
                "sampler_kind='score_sde' for an FM objective requires "
                f"objective='dual' (needs the score/denoiser head); got {obj!r}."
            )
        if path_kind != "vp_equiv":
            raise ValueError(
                "score_sde reuse is valid ONLY for path_kind='vp_equiv' (its "
                "VESDE-equivalent marginals match the scoresbibm VESDE sampler); "
                f"got path_kind={path_kind!r}. Use 'epsilon_interpolant' for SI."
            )
        return "score_sde"
    raise ValueError(
        f"Unknown sampler_kind={sk!r}; known: 'velocity_ode', "
        "'epsilon_interpolant' (dual), 'score_sde' (DSM, or dual+vp_equiv reuse)."
    )


def _build_fm_path_for_ckpt(ckpt: ModelCheckpoint):
    """Rebuild (objective, apply_fn, fm_path, T_min, T_max) for an FM/dual ckpt.

    Shared by the velocity-ODE, the eps(t) interpolant SDE, and the dual
    score-SDE adapter so they reconstruct the path identically.
    """
    from ..model.objectives import get_objective
    from ..training.checkpoint import _cfg_shim_from_training_config, rebuild_apply_fn

    schema = ckpt.simulation_metadata.schema
    theta_dim = int(schema.theta_dim)
    n_cg = int(ckpt.simulation_metadata.freq.n_cg)
    cfg = _cfg_shim_from_training_config(ckpt.training_config or {})
    objective = get_objective(cfg)
    _, apply_fn = rebuild_apply_fn(ckpt)
    path = objective.build_path(jnp.zeros((2, theta_dim + n_cg, 1), jnp.float32), cfg)
    fm = path.fm_path
    if fm is None:
        raise ValueError("FM/dual sampling requires an FM objective (fm_path is None).")
    return objective, apply_fn, fm, float(path.T_min), float(path.T_max)


def _resolve_sampler_gamma_min(ckpt: ModelCheckpoint, sampler_cfg) -> float:
    """gamma_min floor for the s=-eta/gamma conversion: explicit SamplerConfig knob,
    else the path's scale_min (the SAME floor the training std used, so the
    sampler introduces NO new absolute floor), else 1e-5 when the metadata has
    none."""
    gm = getattr(sampler_cfg, "gamma_min", None)
    if gm is not None:
        return float(gm)
    sm = getattr(ckpt.diffusion_metadata, "scale_min", None)
    return float(sm) if sm else 1e-5


class _FMSamplerCtx:
    """Z-score + conditioned-token machinery shared by the FM/dual samplers.

    Built once per `sample_posterior` call; operates in the network's z-scored
    joint space (latent theta tokens initialised from the marginal source
    N(0, source_std^2); conditioned data tokens pinned to the z-scored x_obs at
    every step with drift+diffusion zeroed). `theta_from_X` un-z-scores the theta
    block back to schema-NORMALISED space (the caller then denormalises).
    """

    def __init__(self, ckpt: ModelCheckpoint, node_id: np.ndarray,
                 x_obs_pp: np.ndarray, cond: np.ndarray,
                 cache_data_embedding: bool = False):
        objective, apply_fn, fm, T_min, T_max = _build_fm_path_for_ckpt(ckpt)
        self.apply_fn = apply_fn
        self.params = ckpt.params
        self.fm = fm
        self.T_min, self.T_max = T_min, T_max
        self.source_std = float(fm.source_std)
        self.theta_dim = int(ckpt.simulation_metadata.schema.theta_dim)

        # Which head drives dX/dt. "velocity" (default): the vel_* head.
        # "denoiser": the den_* head, converted through the one-sided marginal
        # relation
        #     b = (m'/m) x + (gamma' - m' gamma / m) eta      (objectives.one_sided_affine_coeffs)
        # Resolution: sampler.extras.velocity_source if set, else "denoiser" exactly
        # when a dual run trained with dual_velocity_weight == 0 (its vel_* head
        # never received a gradient), else "velocity".
        tcfg = ckpt.training_config or {}
        _extras = dict((tcfg.get("sampler") or {}).get("extras") or {})
        _src = _extras.get("velocity_source")
        if _src is None:
            _src = ("denoiser" if (str(tcfg.get("objective")) == "dual"
                                   and float(tcfg.get("dual_velocity_weight", 1.0)) == 0.0)
                    else "velocity")
        self.velocity_source = str(_src)
        self._affine = None
        if self.velocity_source == "denoiser":
            if (str(tcfg.get("objective")) != "dual"
                    or str(tcfg.get("score_parameterization", "denoiser")) != "denoiser"
                    or not fm.one_sided):
                raise ValueError(
                    "velocity_source='denoiser' needs objective='dual' with "
                    "score_parameterization='denoiser' on a one-sided path; got "
                    f"objective={tcfg.get('objective')!r}, "
                    f"score_parameterization={tcfg.get('score_parameterization')!r}, "
                    f"path_kind={fm.path_kind!r}.")
            from ..model.objectives import one_sided_affine_coeffs
            self._affine = one_sided_affine_coeffs(fm)
            m_fn, _, g_fn, _ = self._affine
            # b has a 1/m pole at the base of a proper interpolant (m -> 0), where a
            # denoiser error is amplified without bound. Start ON the path at
            # t_start instead, from the prior-predictive Gaussian N(0, m^2 + gamma^2)
            # (z-scored theta has unit scale). Costs a start shift of m/gamma
            # posterior sd per network unit of posterior mean (0.02 at the default).
            if float(m_fn(self.T_min)) < 1e-3:
                self.T_min = max(self.T_min, float(_extras.get("denoiser_t_start", 0.02)))
                self.source_std = float(np.sqrt(float(m_fn(self.T_min)) ** 2
                                                + float(g_fn(self.T_min)) ** 2))
        elif self.velocity_source != "velocity":
            raise ValueError(
                f"sampler.extras.velocity_source must be 'velocity' or 'denoiser'; "
                f"got {self.velocity_source!r}.")

        z = ckpt.z_score
        self.mean_1d = jnp.asarray(np.asarray(z.mean).reshape(-1))
        # Floor std at the writer's min_std contract (defensive; no-op for valid ckpts).
        self.std_1d = jnp.maximum(
            jnp.asarray(np.asarray(z.std).reshape(-1)), float(getattr(z, "min_std", 0.0)))
        self.node_id_j = jnp.asarray(node_id)
        self.total = int(self.node_id_j.shape[0])
        self._n_data_bands = int(self.mean_1d.shape[0]) - self.theta_dim

        cond_b = jnp.asarray(cond).astype(bool).reshape(self.total)
        data_nid = self.node_id_j[self.theta_dim:]
        x_obs_z = (
            (jnp.asarray(np.asarray(x_obs_pp).reshape(-1)) - self.mean_1d[self._zid(data_nid)])
            / self.std_1d[self._zid(data_nid)]
        )
        self.cond_full_z = jnp.concatenate(
            [jnp.zeros((self.theta_dim,), x_obs_z.dtype), x_obs_z]).reshape(1, self.total, 1)
        self.cond_mask_3d = cond_b.reshape(1, self.total, 1)
        self.inv_cond = (~cond_b).astype(jnp.float32).reshape(1, self.total, 1)
        self.cond_mask_2d_unit = cond_b.astype(jnp.float32).reshape(1, self.total)

        # Optional exact data-embedder cache (`cache_data_embedding`): the FM
        # samplers pin conditioned tokens to x_obs_z at EVERY step (`pin` +
        # the inv_cond drift/diffusion masks), and t enters the transformer
        # layers only, never the embedder, so the embedder output is constant
        # across steps. Computed from the SAME z-scored block the per-step
        # path would embed. Only valid for fully data-conditioned masks (the
        # posterior mode built by _sample_posterior_* / log_prob).
        self._cached_data_tokens = (
            _cached_data_tokens(ckpt, x_obs_z) if cache_data_embedding else None
        )

    def _zid(self, nid):
        max_valid = jnp.asarray(self.theta_dim + self._n_data_bands, nid.dtype)
        return jnp.where(nid >= max_valid, jnp.asarray(self.theta_dim, nid.dtype), nid)

    def network_out(self, t_scalar, X):
        """Raw apply_fn output at a scalar time t (FM forward convention)."""
        nB = X.shape[0]
        t_flat = jnp.full((nB,), t_scalar)
        cm = jnp.broadcast_to(self.cond_mask_2d_unit, (nB, self.total))
        return self.apply_fn(self.params, t_flat, X, self.node_id_j, cm,
                             precomputed_data_tokens=self._cached_data_tokens)

    def velocity(self, t_scalar, X):
        out = self.network_out(t_scalar, X)
        if self._affine is not None:
            # denoiser head -> velocity, b = (m'/m) x + (gamma' - m' gamma / m) eta
            m_fn, m_dot, g_fn, g_dot = self._affine
            r = m_dot(t_scalar) / m_fn(t_scalar)
            v = r * X + (g_dot(t_scalar) - r * g_fn(t_scalar)) * out[1]
        else:
            v = out[0] if isinstance(out, tuple) else out   # dual -> velocity head
        return v * self.inv_cond                         # only latent tokens move

    def theta_from_X(self, X) -> np.ndarray:
        theta_z = X[:, :self.theta_dim, 0]
        theta_nid = self.node_id_j[:self.theta_dim]
        theta_norm = theta_z * self.std_1d[self._zid(theta_nid)] + self.mean_1d[self._zid(theta_nid)]
        return np.asarray(theta_norm)

    def init_X(self, n: int, key: Any):
        z0 = jax.random.normal(key, (n, self.total, 1)) * self.source_std
        return jnp.where(self.cond_mask_3d, self.cond_full_z, z0)

    def pin(self, X):
        return jnp.where(self.cond_mask_3d, self.cond_full_z, X)


def _chunked(n_samples: int, batch_size: int, rng: Any, sample_batch) -> np.ndarray:
    """Split `n_samples` into `batch_size` chunks; concat the per-chunk theta."""
    out_chunks: list[np.ndarray] = []
    remaining, ci = int(n_samples), 0
    while remaining > 0:
        n_this = min(batch_size, remaining)
        out_chunks.append(sample_batch(n_this, jax.random.fold_in(rng, ci)))
        remaining -= n_this
        ci += 1
    return np.concatenate(out_chunks, axis=0)


def _resolve_time_grid(ckpt: ModelCheckpoint, explicit: Any = None) -> str:
    """The velocity-ODE time grid for this call: an explicit value (a
    `time_grid=` keyword, or the CLI flags that patch it onto the checkpoint's
    sampler block) wins, else the checkpoint's `sampler.time_grid`, else
    "uniform". One resolver for the sampler and for `log_prob`, so a proposal
    and its density cannot resolve to different grids.
    """
    from .time_grids import validate_time_grid

    if explicit is None:
        explicit = getattr(_resolve_sampler_config(ckpt), "time_grid", None)
    return validate_time_grid(explicit)


def _fm_time_grid(ckpt: ModelCheckpoint, ctx: Any, steps: int, time_grid: str = "uniform"):
    """`(steps + 1,)` time grid of the velocity-ODE, `ctx.T_min` -> `ctx.T_max`.

    "uniform" is returned before the checkpoint is read: the original
    `jnp.linspace` line, verbatim, so uniform draws stay bit-identical.
    """
    if time_grid == "uniform":
        return jnp.linspace(ctx.T_min, ctx.T_max, steps + 1)
    from .time_grids import fm_time_grid

    dmd = ckpt.diffusion_metadata
    return fm_time_grid(
        time_grid, T_min=ctx.T_min, T_max=ctx.T_max, steps=steps,
        path_kind=ctx.fm.path_kind,
        sigma_min=getattr(dmd, "sigma_min", None), sigma_max=getattr(dmd, "sigma_max", None),
    )


def _warn_uniform_fm_grid(steps: int) -> None:
    """The loud half of keeping "uniform" as the default (see `time_grids`)."""
    _warn_once(
        "fm_uniform_time_grid",
        "velocity-ODE sampling on the UNIFORM time grid (sampler.time_grid='uniform', "
        f"{int(steps)} steps): the last step spans sigma from {1.0 / max(int(steps), 1):.3g} "
        "to 0, so posterior directions narrower than ~0.01 network units come out too "
        "wide (3% at 0.01, 10% at 0.005, 26% at 0.003 with exact fields at 200 steps). "
        "Set `sampler.time_grid: lnsigma` (or pass time_grid='lnsigma' / "
        "--sampler-time-grid lnsigma) for the same cost. Logged once per process.",
    )


def _velocity_ode_sample(
    ckpt: ModelCheckpoint, node_id: np.ndarray, x_obs_pp: np.ndarray, cond: np.ndarray,
    *, n_samples: int, batch_size: int, steps: int, rng: Any,
    cache_data_embedding: bool = False, time_grid: str = "uniform",
) -> np.ndarray:
    """Universal FM/dual sampler: integrate dX/dt = v(t,X) from T_min (source/noise)
    to T_max (data) with conditioned tokens pinned. Deterministic fixed-step Heun
    (explicit trapezoid); FM forward time t: T_min -> T_max, NO t-flip (the flip is
    only for the score-SDE reuse). For the dual head this uses the velocity head
    (the eps=0 limit of the eps(t) family), or the denoiser head converted to a
    velocity when `_FMSamplerCtx.velocity_source` is "denoiser".

    `time_grid` picks the grid the `steps` Heun steps are taken on ("uniform",
    the default, or "lnsigma"); see `inference.time_grids`.
    """
    ctx = _FMSamplerCtx(ckpt, node_id, x_obs_pp, cond,
                        cache_data_embedding=cache_data_embedding)
    ts = _fm_time_grid(ckpt, ctx, steps, time_grid)

    def _sample_batch(n: int, key: Any) -> np.ndarray:
        X = ctx.init_X(n, key)

        def body(Xc, i):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            k1 = ctx.velocity(t0, Xc)
            k2 = ctx.velocity(t1, Xc + dt * k1)        # Heun (explicit trapezoid)
            return ctx.pin(Xc + 0.5 * dt * (k1 + k2)), None

        X, _ = jax.lax.scan(body, X, jnp.arange(steps))
        return ctx.theta_from_X(X)

    return _chunked(n_samples, batch_size, rng, _sample_batch)


def _velocity_ode_sample_batched(
    ckpt: ModelCheckpoint, node_id: np.ndarray, x_obs_list, cond: np.ndarray,
    *, n_samples: int, steps: int, rng: Any, obs_chunk: int,
    time_grid: str = "uniform",
) -> np.ndarray:
    """`_velocity_ode_sample` vmapped over OBSERVATIONS: (n_obs, n_samples, theta_dim).

    The batched entry point of the velocity-ODE family, so a TARP sweep pays one
    compile per `obs_chunk` block rather than one per trial.

    `_FMSamplerCtx` touches the observation in exactly one place: `cond_full_z`,
    the z-scored data block that `init_X` and `pin` write into the conditioned
    tokens. Everything else (apply_fn, params, the Heun grid, the z-score vectors,
    the masks) is observation-independent, so the vmap axis is a single array and
    the network weights are shared across the whole chunk.

    RNG matches the looped path: observation t of `x_obs_list` is keyed
    `fold_in(rng, t)` and draws its initial noise from `fold_in(key_t, 0)`, the
    key `_chunked` hands its first chunk. So a looped
    `sample_posterior(rng=key_t)` with `n_samples <= sampler.batch_size`
    integrates the SAME initial noise.

    They are NOT bit-identical, and it would be wrong to assert that they are:
    vmapped and unvmapped programs pick different kernels and reduction orders
    in float32, and the Heun steps amplify the last-bit difference. Test the
    posterior, not the bits.

    The win is the single compile, so batching pays only at many trials per
    call. On this path `obs_chunk` is a memory knob more than a speed one; the
    score path is also faster at wider blocks. Use 32 for both families.

    `cache_data_embedding` is not offered: that cache bakes ONE observation's
    embedding into the closure, which is precisely wrong when the observation is
    the vmapped axis (same constraint the score path documents).

    The dual `epsilon_interpolant` sampler is not batched: it is a stochastic
    path with its own noise bookkeeping. `sample_posterior_batched` raises for
    it, so callers loop `sample_posterior`.
    """
    ctx = _FMSamplerCtx(ckpt, node_id, np.asarray(x_obs_list[0]), cond,
                        cache_data_embedding=False)
    ts = _fm_time_grid(ckpt, ctx, steps, time_grid)
    theta_nid = ctx.node_id_j[:ctx.theta_dim]
    th_s = ctx.std_1d[ctx._zid(theta_nid)]
    th_m = ctx.mean_1d[ctx._zid(theta_nid)]

    # z-score every observation ONCE, outside the vmap.
    data_nid = ctx.node_id_j[ctx.theta_dim:]
    d_m = ctx.mean_1d[ctx._zid(data_nid)]
    d_s = ctx.std_1d[ctx._zid(data_nid)]
    x_flat = jnp.asarray(
        np.stack([np.asarray(x).reshape(-1) for x in x_obs_list]), dtype=jnp.float32)
    x_z_all = (x_flat - d_m) / d_s

    def _one(x_z, key):
        cond_full = jnp.concatenate(
            [jnp.zeros((ctx.theta_dim,), x_z.dtype), x_z]).reshape(1, ctx.total, 1)
        z0 = jax.random.normal(
            jax.random.fold_in(key, 0), (n_samples, ctx.total, 1)) * ctx.source_std
        X = jnp.where(ctx.cond_mask_3d, cond_full, z0)

        def body(Xc, i):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            k1 = ctx.velocity(t0, Xc)
            k2 = ctx.velocity(t1, Xc + dt * k1)        # Heun (explicit trapezoid)
            Xn = Xc + 0.5 * dt * (k1 + k2)
            return jnp.where(ctx.cond_mask_3d, cond_full, Xn), None

        X, _ = jax.lax.scan(body, X, jnp.arange(steps))
        return X[:, :ctx.theta_dim, 0] * th_s + th_m

    fn = jax.jit(jax.vmap(_one))
    n_obs = len(x_obs_list)
    out: list[np.ndarray] = []
    for start in range(0, n_obs, int(obs_chunk)):
        idx = np.arange(start, min(start + int(obs_chunk), n_obs))
        keys = jnp.stack([jax.random.fold_in(rng, int(t)) for t in idx])
        out.append(np.asarray(fn(x_z_all[idx[0]:idx[-1] + 1], keys)))
    return np.concatenate(out, axis=0)


def _epsilon_interpolant_sample(
    ckpt: ModelCheckpoint, node_id: np.ndarray, x_obs_pp: np.ndarray, cond: np.ndarray,
    *, n_samples: int, batch_size: int, steps: int, rng: Any,
    cache_data_embedding: bool = False,
) -> np.ndarray:
    """DEPRECATED (2026-11-06): the dual eps(t) SDE sampler (`sampler.kind:
    epsilon_interpolant`, the dual objective's class default); live dual runs set
    `velocity_ode`; last used by run40; known issues: not batched over observations.
    See DEPRECATED.md.

    Dual stochastic-interpolant eps(t) SDE sampler:

        dX = [ b(t,X) + eps(t) s(t,X) ] dt + sqrt(2 eps(t)) dW ,   t: T_min -> T_max

    in FM forward time, conditioned tokens pinned (drift AND diffusion zeroed).
    b = the velocity head; s = -eta/gamma_t (denoiser head) or the raw score head.
    eps(t) = epsilon_level * gamma_t^2 (taper="gamma2", default) so the score term
    eps*s = -epsilon_level*gamma_t*eta and the diffusion sqrt(2 eps) ∝ gamma_t both
    SHRINK with gamma_t toward the data endpoint (to O(gamma_min)≈0 for SI, where
    gamma->gamma_min, and to O(sigma_min) for vp_equiv, where gamma->sigma_min): a
    small, bounded noise floor, never the -eps/sigma blow-up. This concentrates
    stochasticity at high noise. eps=0 recovers the velocity-ODE (Euler).
    gamma_t is floored at gamma_min in the s=-eta/gamma conversion; integration may
    stop at T_max - stop_delta. Forward Euler-Maruyama (steps = num_steps).
    """
    oc = _resolve_objective_config(ckpt)
    if oc["objective"] != "dual":
        raise ValueError("epsilon-interpolant sampling requires objective='dual'.")
    score_param = oc["score_parameterization"]
    sampler_cfg = _resolve_sampler_config(ckpt)
    eps_level = float(getattr(sampler_cfg, "epsilon_level", 1.0))
    taper = str(getattr(sampler_cfg, "epsilon_taper", "gamma2"))
    stop_delta = float(getattr(sampler_cfg, "stop_delta", 0.0))
    gamma_min = _resolve_sampler_gamma_min(ckpt, sampler_cfg)

    ctx = _FMSamplerCtx(ckpt, node_id, x_obs_pp, cond,
                        cache_data_embedding=cache_data_embedding)
    std_of_t = ctx.fm.std_of_t
    t_end = ctx.T_max - max(stop_delta, 0.0)
    ts = jnp.linspace(ctx.T_min, t_end, steps + 1)

    def _gamma(t):
        return jnp.maximum(jnp.reshape(std_of_t(jnp.asarray(t, jnp.float32)), ()), gamma_min)

    def _eps_of_t(t):
        g = _gamma(t)
        return eps_level * (g * g) if taper == "gamma2" else jnp.asarray(eps_level, jnp.float32)

    def _score(t_scalar, X):
        """Marginal score s(t,X) on latent tokens (zeroed on conditioned tokens)."""
        out = ctx.network_out(t_scalar, X)
        v, head = out  # dual head -> (velocity, denoiser-or-raw-score)
        if score_param == "denoiser":
            s = -head / _gamma(t_scalar)          # eta -> score; gamma floored
        else:
            s = head                              # raw head already emits the score
        return v * ctx.inv_cond, s * ctx.inv_cond

    def _sample_batch(n: int, key: Any) -> np.ndarray:
        init_key, scan_key = jax.random.split(key)
        X = ctx.init_X(n, init_key)
        step_keys = jax.random.split(scan_key, steps)

        def body(Xc, inp):
            i, sk = inp
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            b, s = _score(t0, Xc)
            eps_t = _eps_of_t(t0)
            drift = b + eps_t * s                              # [b + eps(t) s]
            diff = jnp.sqrt(2.0 * eps_t)                       # sqrt(2 eps(t))
            noise = jax.random.normal(sk, Xc.shape) * ctx.inv_cond
            Xn = Xc + drift * dt + diff * jnp.sqrt(dt) * noise
            return ctx.pin(Xn), None

        X, _ = jax.lax.scan(body, X, (jnp.arange(steps), step_keys))
        return ctx.theta_from_X(X)

    return _chunked(n_samples, batch_size, rng, _sample_batch)


def _run_sampler(
    ckpt: ModelCheckpoint,
    model: Any,
    node_id: np.ndarray,
    x_obs_pp: np.ndarray,
    cond: np.ndarray,
    *,
    n_samples: int,
    batch_size: int,
    steps: int,
    method: str,
    resampling: int,
    merged_kwargs: dict,
    rng: Any,
    verbose: bool,
    x_obs_for_extras: np.ndarray,
    theta_true: np.ndarray | None,
    cache_data_embedding: bool = False,
    time_grid: str = "uniform",
) -> PosteriorSamples:
    """Common sampler driver: dispatch on the resolved sampler kind, then
    denormalize + pack.

    DSM -> the untouched scoresbibm score-SDE/ODE path (`model.sample`).
    FM-velocity -> the velocity-ODE. dual -> the eps(t) interpolant SDE (default),
    the velocity-ODE, or the score-SDE reuse (dual+vp_equiv, via `model.sample`
    with the score adapter wired in `_build_scoresbibm_model`). All return
    schema-NORMALISED theta which is then denormalised + packed identically.

    `cache_data_embedding` is informational for the score_sde branch (the cache
    was already baked into `model` by `_build_scoresbibm_model`) and drives the
    FM/dual samplers' `_FMSamplerCtx` cache; recorded in extras either way.

    `time_grid` is the velocity-ODE's time grid (`_resolve_time_grid`). It is
    inert for the score-SDE family (scoresbibm's own grid, uniform in ln(sigma)
    on the VESDE) and refused, unless "uniform", for the eps(t) SDE, which has
    no such grid.
    """
    schema = ckpt.simulation_metadata.schema
    sampler_kind = _effective_sampler_kind(ckpt)

    # Gated data-score heads (emit_data_score_heads=False, posterior-only runs):
    # the network emits ZEROS for data-token scores, which is correct ONLY while
    # every data token is pinned (conditioned). Any mask that leaves a data token
    # free (joint / likelihood conditioning) would silently integrate a wrong
    # score, so refuse loudly at the single point where the mask meets a sampler.
    if not _data_score_heads_enabled(ckpt):
        cond_arr = np.asarray(cond).astype(bool).reshape(-1)
        if not bool(cond_arr[int(schema.theta_dim):].all()):
            raise ValueError(
                "This checkpoint was trained with emit_data_score_heads=False "
                "(posterior-only conditioning): its network has no data-token "
                "score heads and emits zeros there, so sampling with "
                "unconditioned data tokens (joint / likelihood conditioning) is "
                "invalid. Re-train with emit_data_score_heads=True for "
                "non-posterior conditioning."
            )

    if sampler_kind == "velocity_ode":
        if time_grid == "uniform":
            _warn_uniform_fm_grid(steps)
        samples = _velocity_ode_sample(
            ckpt, node_id, x_obs_pp, cond,
            n_samples=n_samples, batch_size=batch_size, steps=steps, rng=rng,
            cache_data_embedding=cache_data_embedding, time_grid=time_grid,
        )
        method = "velocity_ode"
    elif sampler_kind == "epsilon_interpolant":
        if time_grid != "uniform":
            raise NotImplementedError(
                f"time_grid={time_grid!r} is implemented for the velocity-ODE "
                "sampler only; the eps(t) interpolant SDE integrates on uniform t."
            )
        samples = _epsilon_interpolant_sample(
            ckpt, node_id, x_obs_pp, cond,
            n_samples=n_samples, batch_size=batch_size, steps=steps, rng=rng,
            cache_data_embedding=cache_data_embedding,
        )
        method = "epsilon_interpolant"
    else:
        # score_sde: DSM (model_fn = raw score net, untouched) OR the dual+vp_equiv
        # reuse (model_fn is the score adapter wired in _build_scoresbibm_model).
        node_id_jax = jnp.asarray(node_id)
        model.node_id = node_id_jax
        x_o_jax = jnp.asarray(np.asarray(x_obs_pp).reshape(-1))
        cond_jax = jnp.asarray(cond)

        def _sample_batch(n: int, key: Any) -> np.ndarray:
            return np.asarray(
                model.sample(
                    num_samples=n,
                    x_o=x_o_jax,
                    node_id=node_id_jax,
                    condition_mask=cond_jax,
                    rng=key,
                    num_steps=steps,
                    sampling_method=method,
                    verbose=verbose,
                    **merged_kwargs,
                )
            )

        out_chunks: list[np.ndarray] = []
        remaining = int(n_samples)
        chunk_idx = 0
        while remaining > 0:
            n_this = min(batch_size, remaining)
            key_i = jax.random.fold_in(rng, chunk_idx)
            out_chunks.append(_sample_batch(n_this, key_i))
            remaining -= n_this
            chunk_idx += 1
        samples_arr = np.concatenate(out_chunks, axis=0)
        samples = samples_arr[:, : schema.theta_dim]

    md = ckpt.simulation_metadata
    if getattr(md, "preprocessing", None) is not None and md.preprocessing.normalize_params:
        samples = schema.denormalize(samples.astype(np.float32))

    # Pack `x_obs` for the PosteriorSamples extras. The contract field is
    # float32 (PosteriorSamples.x_obs); for XYZ raw S_cg (complex) we cannot
    # round-trip through float32 without losing the imaginary part, so we
    # store None there and stash the raw input under extras["x_obs_raw"].
    x_obs_arr = np.asarray(x_obs_for_extras)
    extras = {
        "sampling_method": method,
        "num_steps": int(steps),
        "batch_size": int(batch_size),
        "resampling_steps": int(resampling),
        "sampler_extras": dict(merged_kwargs),
        "cache_data_embedding": bool(cache_data_embedding),
    }
    if sampler_kind == "velocity_ode":
        # Provenance: a proposal's density must be evaluated on the grid that
        # drew it (`log_prob_posterior(..., time_grid=extras["time_grid"])`).
        extras["time_grid"] = str(time_grid)
    if np.iscomplexobj(x_obs_arr) or x_obs_arr.ndim != 1:
        x_obs_field = None
        extras["x_obs_raw_shape"] = list(x_obs_arr.shape)
        extras["x_obs_raw_dtype"] = str(x_obs_arr.dtype)
    else:
        x_obs_field = x_obs_arr.astype(np.float32, copy=False)

    return PosteriorSamples(
        theta=samples.astype(np.float32),
        schema=schema,
        source="simformer",
        x_obs=x_obs_field,
        theta_true=None if theta_true is None else np.asarray(theta_true, dtype=np.float32),
        extras=extras,
    )


def inference_checkpoint(ckpt: ModelCheckpoint) -> ModelCheckpoint:
    """The checkpoint whose `params` EVERY inference path must evaluate.

    When the run kept a parameter (Polyak) EMA and set `use_ema_for_sampling`,
    that is `params <- ema_params`; otherwise `ckpt` unchanged. Idempotent (a
    checkpoint already carrying its EMA weights maps to itself).

    One function for every entry point (`sample_posterior`,
    `sample_posterior_batched`, `log_prob.log_prob_posterior`, ...), so draws
    and their density always come from the same weights.
    """
    if (
        bool((getattr(ckpt, "training_config", None) or {}).get("use_ema_for_sampling", False))
        and getattr(ckpt, "ema_params", None) is not None
    ):
        from dataclasses import replace as _dc_replace
        return _dc_replace(ckpt, params=ckpt.ema_params)
    return ckpt


def sample_posterior(
    ckpt: ModelCheckpoint,
    x_obs: np.ndarray,
    n_samples: int,
    *,
    sampling_method: str | None = None,
    num_steps: int | None = None,
    sampling_batch_size: int | None = None,
    resampling_steps: int | None = None,
    rng: Any = None,
    theta_true: np.ndarray | None = None,
    verbose: bool = False,
    **sampling_kwargs: Any,
) -> PosteriorSamples:
    """Draw `n_samples` posterior samples for a single observation `x_obs`.

    Dispatches on `ckpt.data_layout`:

      - `periodogram_1ch` (single channel X / A): `x_obs` is `(n_cg,)` raw
        log10 periodogram. Internal preprocessing applies `ref_log_psd`
        subtract via `apply_preprocessing`; z-score is applied by scoresbibm.
      - `matrix9_xyz` (XYZ direct-Wishart): `x_obs` is either
        `(n_cg, 3, 3)` complex raw sample covariance OR `(9, n_cg)` float32
        un-z-scored 9-channel banded. The XYZ path applies matrix
        prewhitening + 9-channel decomposition + band-order via
        `ckpt.matrix_whitening`; z-score is applied by scoresbibm.
      - segmented layouts: `x_obs` is the packed obs (`(n_seg, 22, n_cg)` or
        flat), un-z-scored by `_preprocess_x_obs_segmented` when it was stored
        z-scored; scoresbibm re-applies the z-score.

    All sampler knobs default to the `SamplerConfig` stored on the checkpoint
    (`ckpt.training_config["sampler"]`); explicit kwargs override per-call.
    Extra scoresbibm-specific kwargs are forwarded through `**sampling_kwargs`
    (repaint's `resampling_steps`, generalized-guidance `constraint_*`, etc.).

    `cache_data_embedding=True` (opt-in, default False; pass as a kwarg here or
    persist it in `SamplerConfig.extras` so the in-training probes pick it up)
    computes the data-embedder output ONCE per x_obs and reuses it at every
    SDE/ODE step. This is numerically EXACT for posterior sampling with methods
    "sde"/"ode" and the FM/dual samplers (the data tokens are pinned to x_obs at
    every step and the diffusion time never enters the embedder); it is refused
    for repaint/guidance methods, which perturb the conditioned tokens.

    `time_grid="uniform" | "lnsigma"` (FM/dual velocity-ODE only) overrides the
    checkpoint's `sampler.time_grid` for this call. "uniform" is the default;
    it broadens posterior directions narrower than ~0.01 network units,
    "lnsigma" does not (`inference.time_grids`). The grid used is recorded in
    `extras["time_grid"]`.

    Backward compatibility: legacy checkpoints without an explicit
    `data_layout` field are treated as `periodogram_1ch` (the single-channel
    path).
    """
    if rng is None:
        rng = jax.random.PRNGKey(0)

    # Parameter (Polyak) weight EMA: when the run maintained a weight EMA and is
    # configured to sample from it, swap params <- ema_params for this call. Done
    # at the entry points (here and `sample_posterior_batched`) so it covers the
    # in-training probes / posterior monitor, the post-training diagnostics, and
    # production inference uniformly. `log_prob.log_prob_posterior` resolves
    # through the SAME function.
    ckpt = inference_checkpoint(ckpt)

    layout = getattr(ckpt, "data_layout", "periodogram_1ch")
    if layout in SEGMENTED_LAYOUTS:
        # Same body as the XYZ path: the only layout-specific piece is the
        # preprocessing (the obs writer stores the packed form, which
        # `_preprocess_x_obs_segmented` flattens and un-z-scores).
        return _sample_posterior_xyz(
            ckpt, x_obs, n_samples,
            sampling_method=sampling_method, num_steps=num_steps,
            sampling_batch_size=sampling_batch_size,
            resampling_steps=resampling_steps,
            rng=rng, theta_true=theta_true, verbose=verbose,
            sampling_kwargs=sampling_kwargs,
        )
    if layout == "matrix9_xyz":
        return _sample_posterior_xyz(
            ckpt, x_obs, n_samples,
            sampling_method=sampling_method, num_steps=num_steps,
            sampling_batch_size=sampling_batch_size,
            resampling_steps=resampling_steps,
            rng=rng, theta_true=theta_true, verbose=verbose,
            sampling_kwargs=sampling_kwargs,
        )
    return _sample_posterior_x_channel(
        ckpt, x_obs, n_samples,
        sampling_method=sampling_method, num_steps=num_steps,
        sampling_batch_size=sampling_batch_size,
        resampling_steps=resampling_steps,
        rng=rng, theta_true=theta_true, verbose=verbose,
        sampling_kwargs=sampling_kwargs,
    )


# ---------------------------------------------------------------------------
# Batched-over-observations sampling
# ---------------------------------------------------------------------------

def sample_posterior_batched(
    ckpt: ModelCheckpoint,
    x_obs_list,
    n_samples: int,
    *,
    sampling_method: str | None = None,
    num_steps: int | None = None,
    resampling_steps: int | None = None,
    obs_chunk: int = 16,
    rng: Any = None,
    verbose: bool = False,
    **sampling_kwargs: Any,
) -> np.ndarray:
    """Posterior draws for MANY observations, `(n_obs, n_samples, theta_dim)`.

    Why this exists. `sample_posterior` recompiles on every call (scoresbibm
    passes fresh drift/diffusion closures as `static_argnums`, so nothing
    caches between calls), so its cost is flat in `n_samples`. Anything that
    needs many observations with few draws each (TARP above all, whose power
    lives almost entirely in the number of TRIALS and is nearly flat in
    draws-per-trial) would pay one compile per observation in a loop.

    Score-SDE: `AllConditionalScoreModel.sample_batched` is already a
    `jax.vmap` over `x_o`, so each block of `obs_chunk` observations is one
    compile. Velocity-ODE: `_velocity_ode_sample_batched`, the same idea on
    the Heun path.

    Two constraints, both enforced here:
      * `cache_data_embedding` is FORCED OFF. That cache bakes ONE observation's
        embedding into the model, which is exactly wrong when the observation is
        the axis being vmapped.
      * only the score-SDE and velocity-ODE families are supported; the dual
        eps(t) SDE has no batched entry point and raises NotImplementedError
        rather than falling back to a silent loop, so a slow probe is never
        mistaken for a fast one.

    `obs_chunk` bounds the vmap width: the score path materialises a
    `num_steps x n_samples x (theta_dim + n_data)` trajectory PER observation, so
    memory grows linearly in it.
    """
    import jax

    if rng is None:
        rng = jax.random.PRNGKey(0)
    ckpt = inference_checkpoint(ckpt)

    kind = _effective_sampler_kind(ckpt)
    if kind not in ("score_sde", "velocity_ode"):
        raise NotImplementedError(
            f"sample_posterior_batched supports the score-SDE and velocity-ODE "
            f"families; this checkpoint resolves to {kind!r}. Loop "
            "`sample_posterior` instead (and expect one compile per call)."
        )

    method, steps, _bs, resampling, merged_kwargs = _resolve_sampler_runtime(
        ckpt, sampling_method, num_steps, None, resampling_steps, sampling_kwargs,
    )
    merged_kwargs.pop("cache_data_embedding", None)
    # Same resolver, same precedence, as the looped path (`time_grid=` keyword >
    # the checkpoint's sampler block); popped before the score branch forwards
    # `merged_kwargs` to scoresbibm.
    time_grid = _resolve_time_grid(ckpt, merged_kwargs.pop("time_grid", None))

    schema = ckpt.simulation_metadata.schema
    n_data = _data_dim_from_layout(ckpt)
    layout = getattr(ckpt, "data_layout", "periodogram_1ch")

    # `periodogram_1ch` needs the SAME ref-PSD subtraction as the looped path
    # (`_sample_posterior_x_channel`), built the same way: a `PreprocessConfig`
    # around the checkpoint's `ref_log_psd`.
    _md = ckpt.simulation_metadata
    _pp_cfg = getattr(_md, "preprocessing", None)
    _ref = ckpt.ref_log_psd
    _pp = (PreprocessConfig(ref_log_psd=np.asarray(_ref, dtype=np.float32))
           if _ref is not None and (_pp_cfg is None or _pp_cfg.normalize_by_ref_psd)
           else None)

    flats = []
    for x in x_obs_list:
        if layout in SEGMENTED_LAYOUTS:
            flats.append(np.asarray(_preprocess_x_obs_segmented(x, ckpt)).reshape(-1))
        elif layout == "periodogram_1ch":
            _x = np.asarray(x, dtype=np.float32)
            if _pp is not None:
                _x = apply_preprocessing(_x, _pp)
            flats.append(np.asarray(_x).reshape(-1))
        else:
            flats.append(np.asarray(_preprocess_x_obs_xyz(x, ckpt)).reshape(-1))
    x_all = np.stack(flats, axis=0).astype(np.float32)

    model, node_id, _, _ = _build_scoresbibm_model(ckpt, cache_x_obs_pp=None)
    node_id_jax = jnp.asarray(node_id)
    model.node_id = node_id_jax
    cond_jax = jnp.asarray(
        np.concatenate([np.zeros(schema.theta_dim, dtype=bool),
                        np.ones(n_data, dtype=bool)])
    )

    if kind == "velocity_ode":
        # FM: its own Heun path, vmapped over observations. Returns
        # schema-NORMALISED theta exactly as the score branch does, so the
        # denormalise below is shared.
        if time_grid == "uniform":
            _warn_uniform_fm_grid(steps)
        samples = _velocity_ode_sample_batched(
            ckpt, node_id, list(x_all), np.asarray(cond_jax),
            n_samples=int(n_samples), steps=steps, rng=rng,
            obs_chunk=int(obs_chunk), time_grid=time_grid,
        )
    else:
        out = []
        n_obs = x_all.shape[0]
        for start in range(0, n_obs, int(obs_chunk)):
            block = jnp.asarray(x_all[start:start + int(obs_chunk)])
            key = jax.random.fold_in(rng, start)
            s = model.sample_batched(
                num_samples=int(n_samples), x_o=block, node_id=node_id_jax,
                condition_mask=cond_jax, num_steps=steps, rng=key,
                sampling_method=method, verbose=verbose, **merged_kwargs,
            )
            out.append(np.asarray(s)[..., : schema.theta_dim])
        samples = np.concatenate(out, axis=0)

    md = ckpt.simulation_metadata
    if getattr(md, "preprocessing", None) is not None and md.preprocessing.normalize_params:
        flat = samples.reshape(-1, schema.theta_dim).astype(np.float32)
        samples = schema.denormalize(flat).reshape(samples.shape)
    return np.asarray(samples, dtype=np.float32)
