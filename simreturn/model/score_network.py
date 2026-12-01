"""Simformer score network factory.

Builds `(init_fn, apply_fn, model_init_params)` for the Haiku model used by
the scoresbibm `AllConditionalScoreModel`. The network is a token transformer
over (param tokens ⊕ data tokens), conditioned on diffusion time via a
Gaussian Fourier embedding and on per-token conditioning bits.

- Takes a `ParameterSchema` (theta_dim = schema.theta_dim). The schema's
  index groups are NOT used to partition parameter tokens (each scalar
  parameter is its own token), but the schema is carried through into the
  model metadata stored at checkpoint time so downstream code knows what
  each token means.

- The embedder is resolved by class or by registry name (see
  `resolve_embedder_cls`). Its classmethod `get_band_ranges` is called
  outside the `hk.transform` context to size the output projection heads.

- One data token per band (`len(band_ranges)` of them); if an embedder emits
  more tokens, the extra ones are not used.
"""

from __future__ import annotations

from typing import Any, Callable

import haiku as hk
import jax
import jax.numpy as jnp
from probjax.nn.helpers import GaussianFourierEmbedding
from probjax.nn.transformers import Transformer

from ..core.parameters import ParameterSchema
from ..embedding.base import get_embedder_cls


def _identity_scale_fn(t, x):
    return x


def resolve_embedder_cls(embedder_cls: type | str) -> type:
    if isinstance(embedder_cls, str):
        return get_embedder_cls(embedder_cls)
    return embedder_cls


def build_score_network(
    schema: ParameterSchema,
    n_cg: int,
    embedder_cls: type | str,
    embedder_kwargs: dict | None = None,
    token_dim: int = 128,
    condition_token_dim: int = 16,
    time_embedding_dim: int = 128,
    num_heads: int = 4,
    num_layers: int = 4,
    attn_size: int = 32,
    widening_factor: int = 4,
    output_scale_fn: Callable | None = None,
    attention_mask_mode: str = "full",
    head_spec: str | None = None,
    emit_data_score_heads: bool = True,
    theta_only_score_output: bool = False,
) -> tuple[Callable, Callable, dict]:
    """Return `(init_fn, apply_fn, model_init_params)` for the score network.

    `model_init_params` is a JSON-safe dict of the configuration used to build
    the network; stashed inside `ModelCheckpoint` so the exact same network
    can be rebuilt from a checkpoint without code changes.

    `attention_mask_mode` is passed to `conditioning.make_attention_mask`
    (`full`, `block_theta_data`, `band_local`, or the DAG-derived `derived` /
    `derived_min`). `"full"` (default) passes `mask=None` to the transformer.

    `emit_data_score_heads` gates the per-band data-token output heads
    (score_band_* / vel_band_* / den_band_*). With conditioning_mode
    "posterior" EVERY data token is conditioned in EVERY batch: the DSM loss
    pins conditioned tokens and zeroes their residual, so the data heads
    receive exactly zero gradient and never leave their initial values.
    Pass False to skip creating them; the forward output keeps the full
    (theta_dim + n_data) shape with an exact-zeros data segment, which is
    inert everywhere conditioned tokens are pinned/masked. Default True builds
    the heads, which is what checkpoints saved without this key need.

    The network itself never sees conditioning_mode, so the DEFAULT here
    cannot be resolved from it: the trainer must resolve
    (conditioning_mode == "posterior" -> False) at its `build_score_network`
    call site AND record the value in the training_config snapshot under
    "emit_data_score_heads" so `training/checkpoint.py:rebuild_apply_fn` can
    thread it back at inference time (inference reads the same key to refuse
    unpinned use of data scores, see `inference/sampling.py`).

    `theta_only_score_output` only acts when `emit_data_score_heads` is False:
    it drops the exact-zeros data segment (`sum(band_sizes)` wide) and returns a
    `(B, theta_dim, 1)` output. It is OFF by default because it CHANGES THE
    OUTPUT SHAPE (consumers that slice `[..., :theta_dim, :]` are unaffected;
    anything that assumes the full `theta_dim + n_data` length must be updated
    before this is switched on) and because it buys nothing (see the comment at
    the output heads). The condition mask needs no flag: the forward accepts a
    per-token mask directly and detects it by its length.
    """
    from .conditioning import make_attention_mask

    theta_dim = schema.theta_dim
    output_scale_fn = output_scale_fn or _identity_scale_fn
    embedder_cls = resolve_embedder_cls(embedder_cls)
    embedder_kwargs = dict(embedder_kwargs or {})
    embedder_kwargs.setdefault("n_cg", n_cg)
    embedder_kwargs["token_dim"] = token_dim

    band_ranges = embedder_cls.get_band_ranges(**embedder_kwargs)
    band_sizes = [e - s for s, e in band_ranges]
    band_starts = [s for s, _ in band_ranges]
    n_score_tokens = len(band_ranges)
    n_data_tokens = n_score_tokens  # one data token per band (no multi-view tokens)
    n_tokens = theta_dim + n_data_tokens

    # Attention mask is a constant w.r.t theta/data, so build outside the
    # hk.transform closure and close over it.
    attention_mask = make_attention_mask(
        attention_mask_mode, theta_dim, n_cg, band_ranges,
        # `schema` and `embedder_kwargs` are what the DAG-derived masks need;
        # the other factories ignore them.
        schema=schema, embedder_kwargs=embedder_kwargs,
    )

    def model(t, data, data_id, condition_mask, meta_data=None, edge_mask=None,  # noqa: ARG001
              precomputed_data_tokens=None):
        batch_size = data.shape[0]
        params = data[:, :theta_dim, 0]
        periodogram = data[:, theta_dim:, 0]

        if precomputed_data_tokens is None:
            embedder = embedder_cls(**embedder_kwargs)
            all_band_tokens = jax.vmap(embedder)(periodogram)
        else:
            # Data-embedder cache (inference-only fast path): the caller has
            # computed the embedder output ONCE for a data block that is pinned
            # constant across all solver steps (posterior sampling / log_prob:
            # conditioned tokens hold the z-scored x_obs at every step, and the
            # diffusion time enters the transformer layers only, never the
            # embedder). MUST be the embedder output for exactly the z-scored
            # data block in `data`, or the result is silently wrong; see
            # `inference.sampling`'s cache_data_embedding flag. Apply-time
            # only: at init this branch would skip the embedder's parameter
            # creation, so never init with precomputed tokens.
            tok = jnp.asarray(precomputed_data_tokens).reshape(-1, n_data_tokens, token_dim)
            all_band_tokens = jnp.broadcast_to(tok, (batch_size, n_data_tokens, token_dim))

        param_tokens = [
            hk.Linear(token_dim, name=f"param_embed_{i}")(params[:, i : i + 1])
            for i in range(theta_dim)
        ]
        data_tokens = [all_band_tokens[:, b, :] for b in range(n_data_tokens)]
        tokens = jnp.stack(param_tokens + data_tokens, axis=1)

        # Conditioning bits per token.
        #
        # Two mask forms are accepted, told apart by length: per-TOKEN
        # (`n_tokens` entries, the form the segmented layout passes) and
        # per-VALUE (`theta_dim + n_data_values` entries, also supported). The
        # per-value mask is as long as the data block, while the network reads
        # one entry per token; at the segmented layout that difference is large,
        # hence the per-token form. The two lengths coincide only if every band
        # holds a single value, and then the two forms agree.
        cond_2d = condition_mask.reshape(batch_size, -1)
        n_cond = cond_2d.shape[-1]
        if n_cond == n_tokens:
            cond_tokens = cond_2d
        else:
            n_data_values = band_ranges[-1][1] if band_ranges else 0
            if n_cond != theta_dim + n_data_values:
                raise ValueError(
                    f"condition_mask has {n_cond} entries per sample; expected "
                    f"either {n_tokens} (per-token, preferred) or "
                    f"{theta_dim + n_data_values} (per-value, legacy)."
                )
            cond_per_token = [cond_2d[:, i : i + 1] for i in range(theta_dim)]
            for b in range(n_data_tokens):
                cond_bin = theta_dim + band_starts[min(b, n_score_tokens - 1)]
                cond_per_token.append(cond_2d[:, cond_bin : cond_bin + 1])
            cond_tokens = jnp.concatenate(cond_per_token, axis=1)
        cond_embed = hk.get_parameter(
            "condition_token",
            shape=[1, 1, condition_token_dim],
            init=hk.initializers.RandomNormal(0.01),
        )
        cond_expanded = cond_tokens.reshape(batch_size, n_tokens, 1) * cond_embed
        tokens = jnp.concatenate(
            [tokens, jnp.broadcast_to(cond_expanded, (batch_size, n_tokens, condition_token_dim))],
            axis=-1,
        )

        time_emb = GaussianFourierEmbedding(time_embedding_dim)(t[..., None])
        h = Transformer(
            num_heads=num_heads,
            num_layers=num_layers,
            attn_size=attn_size,
            widening_factor=widening_factor,
            num_hidden_layers=1,
            act=jax.nn.gelu,
            skip_connection_attn=True,
            skip_connection_mlp=True,
        )(tokens, context=time_emb, mask=attention_mask)

        # --- Output head(s) ------------------------------------------------
        # `head_spec` selects which head(s) the network exposes. The DSM default
        # ("single_score"/None) keeps the original Haiku module names
        # (score_param_*/score_band_*) and the global output_scale_fn, so DSM
        # checkpoints load unchanged. FM/dual heads use DISTINCT names so a
        # checkpoint from one objective can never be silently loaded as another.
        # With `emit_data_score_heads=False` the per-band data heads are not
        # created (posterior-only gating, see the build docstring): the data
        # segment of the output is an exact-zeros block of the same length, so
        # the (theta_dim + n_data) output shape (and every downstream slice)
        # is unchanged. Zeros are inert: the DSM loss pins conditioned tokens
        # and zeroes their residual, and the samplers mask conditioned entries.
        #
        # `theta_only_score_output=True` drops the zeros block and returns
        # `(B, theta_dim, 1)`. It changes the output shape, so it is off by
        # default. It also buys nothing: XLA eliminates the constant block, and
        # turning it on would first need the DSM loss to stop comparing against
        # the full joint length (probjax's `denoising_score_matching_loss`), where
        # a shape mismatch would silently give a wrong loss. It stays implemented
        # and tested (`tests/test_score_network_memory.py`, by `jax.eval_shape`)
        # for an objective that materialises the block for real.
        def _data_head_block(prefix: str) -> list:
            if emit_data_score_heads:
                return [
                    hk.Linear(band_sizes[b], name=f"{prefix}_band_{b}")(h[:, theta_dim + b, :])
                    for b in range(n_score_tokens)
                ]
            if theta_only_score_output:
                return []
            return [jnp.zeros((batch_size, sum(band_sizes)), h.dtype)]

        def _emit_head(prefix: str, scale_fn: Callable | None):
            param_h = [
                hk.Linear(1, name=f"{prefix}_param_{i}")(h[:, i, :])
                for i in range(theta_dim)
            ]
            out = jnp.concatenate(param_h + _data_head_block(prefix), axis=-1)[..., None]
            return scale_fn(t, out) if scale_fn is not None else out

        if head_spec in (None, "single_score"):
            # DSM single score head (the original module names, see above).
            param_scores = [
                hk.Linear(1, name=f"score_param_{i}")(h[:, i, :]) for i in range(theta_dim)
            ]
            out = jnp.concatenate(param_scores + _data_head_block("score"), axis=-1)[..., None]
            return output_scale_fn(t, out)
        if head_spec == "velocity":
            # FM velocity head: identity-scaled (bounded target, no sigma-rescale).
            return _emit_head("vel", None)
        if head_spec == "dual_denoiser":
            # Dual: velocity (identity) + denoiser (identity, bounded eps-prediction).
            return _emit_head("vel", None), _emit_head("den", None)
        if head_spec == "dual_raw":
            # Dual: velocity (identity) + raw score (sigma-rescaled via output_scale_fn).
            return _emit_head("vel", None), _emit_head("score", output_scale_fn)
        raise ValueError(
            f"Unknown head_spec={head_spec!r}; known: None/'single_score', "
            "'velocity', 'dual_denoiser', 'dual_raw'."
        )

    init_fn, apply_fn = hk.without_apply_rng(hk.transform(model))

    model_init_params = dict(
        theta_dim=int(theta_dim),
        n_cg=int(n_cg),
        embedder_cls_name=embedder_cls.__name__,
        embedder_kwargs={k: v for k, v in embedder_kwargs.items() if k != "token_dim"},
        token_dim=int(token_dim),
        condition_token_dim=int(condition_token_dim),
        time_embedding_dim=int(time_embedding_dim),
        num_heads=int(num_heads),
        num_layers=int(num_layers),
        attn_size=int(attn_size),
        widening_factor=int(widening_factor),
        band_ranges=[list(br) for br in band_ranges],
        attention_mask_mode=str(attention_mask_mode),
        head_spec=head_spec,
        emit_data_score_heads=bool(emit_data_score_heads),
        theta_only_score_output=bool(theta_only_score_output),
    )
    return init_fn, apply_fn, model_init_params


def make_node_id(schema: ParameterSchema, n_cg: int, band_ranges: list[tuple[int, int]]) -> jnp.ndarray:
    """Simformer-convention node IDs: unique id per parameter, shared per band."""
    ids = list(range(schema.theta_dim))
    for b, (start, end) in enumerate(band_ranges):
        ids.extend([schema.theta_dim + b] * (end - start))
    return jnp.asarray(ids, dtype=jnp.int32)


def build_data_embedder_fn(
    n_cg: int,
    embedder_cls: type | str,
    embedder_kwargs: dict | None = None,
    token_dim: int = 128,
) -> tuple[Callable, Callable]:
    """Standalone `(init_fn, apply_fn)` for JUST the data embedder.

    Reproduces, byte-for-byte, the data-tokenisation path inside
    `build_score_network.model`: `jax.vmap(embedder_cls(**kwargs))` applied to
    the flat data block. Because the embedder is constructed exactly as in the
    full network (same class, same kwargs, same top-level Haiku scope), its
    parameter names match the checkpoint's embedder subtree, so a checkpoint's
    trained embedder params load directly into this transform (see
    `simreturn.inference.embedding_extract.data_embedding`).

    apply_fn signature: `apply_fn(embedder_params, periodogram)` where
    `periodogram` is `(B, n_data)` (the already-preprocessed + z-scored data
    block) and the output is `(B, n_bands, token_dim)` band tokens.

    This helper is embedder-agnostic: it resolves whatever class the
    checkpoint names via the registry and never hardcodes an embedder.
    """
    embedder_cls = resolve_embedder_cls(embedder_cls)
    embedder_kwargs = dict(embedder_kwargs or {})
    embedder_kwargs.setdefault("n_cg", n_cg)
    embedder_kwargs["token_dim"] = token_dim

    def embed(periodogram):
        embedder = embedder_cls(**embedder_kwargs)
        return jax.vmap(embedder)(periodogram)

    return hk.without_apply_rng(hk.transform(embed))
