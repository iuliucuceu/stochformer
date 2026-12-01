"""Condition-mask and attention-mask factories.

## Condition masks

Passed to the simformer's score network as `condition_mask` (shape
`(batch, n_tokens)`, 0/1 float): 0 = sample this variable, 1 = condition
on this variable. Modes:

- `posterior`        : 0 for θ, 1 for x.
- `likelihood`       : 1 for θ, 0 for x.
- `joint`            : 0 for everything (joint generative mode).
- `structured_random`: per sample in a batch, one of joint / posterior /
                       likelihood / two random Bernoulli drops (the
                       Simformer default, Gloeckler et al. 2024); prefer
                       this name when configuring a run.
- `all_conditional`  : alias of `structured_random`.
- `random`           : Bernoulli(α, β)-drawn mask (scoresbibm default
                       α=1, β=4). Useful if you want posterior-heavy
                       training without the structured mixture.

`make_condition_mask(mode, theta_dim, x_dim, **kwargs)` returns a
`fn(rng, batch) -> (batch, n_tokens)` callable. The `kwargs` are
forwarded to the underlying factory: for `structured_random` these are
`p_joint`, `p_posterior`, `p_likelihood`, `p_rnd1`, `p_rnd2`, `rnd1_prob`,
`rnd2_prob` (all floats in [0, 1]; the five `p_*` must sum to 1).

## Attention masks

Selected by string via `make_attention_mask(mode, theta_dim, n_cg,
band_ranges, schema=..., embedder_kwargs=...)`, which returns a
`(n_tokens, n_tokens)` float32 array ready to pass to
`probjax.nn.transformers.Transformer(...)(tokens, mask=mask)`, or `None`
for full attention. Modes:

- `full`              : every token attends to every other (default;
                        returns `None`).
- `block_theta_data`  : θ tokens attend within the θ block and to all
                        data tokens; data tokens attend among themselves
                        and to all θ. That covers every pair, so this is
                        full attention under a name.
- `band_local`        : each band token attends to the θ block and its own
                        band token. With one token per band, as
                        `build_score_network` builds, this is full attention
                        too; a placeholder for several tokens per band.
- `derived`, `derived_min`: the mask DERIVED from the simulator's DAG
                        (`model/dag.py`, `faithfull` / `min_faithfull`).
                        Segmented layouts only: needs `schema` and `n_seg` /
                        `n_block` in `embedder_kwargs`.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Condition masks: deterministic modes
# ---------------------------------------------------------------------------

def posterior_condition_mask(theta_dim: int, x_dim: int) -> Callable:
    """0 for θ, 1 for x: the default inference-time mode."""
    total = theta_dim + x_dim

    def fn(rng: Any, batch: int) -> jnp.ndarray:  # noqa: ARG001
        mask = jnp.concatenate([
            jnp.zeros((batch, theta_dim), dtype=jnp.float32),
            jnp.ones((batch, x_dim), dtype=jnp.float32),
        ], axis=-1)
        return mask.reshape(batch, total)

    return fn


def likelihood_condition_mask(theta_dim: int, x_dim: int) -> Callable:
    total = theta_dim + x_dim

    def fn(rng: Any, batch: int) -> jnp.ndarray:  # noqa: ARG001
        mask = jnp.concatenate([
            jnp.ones((batch, theta_dim), dtype=jnp.float32),
            jnp.zeros((batch, x_dim), dtype=jnp.float32),
        ], axis=-1)
        return mask.reshape(batch, total)

    return fn


def joint_condition_mask(theta_dim: int, x_dim: int) -> Callable:
    total = theta_dim + x_dim

    def fn(rng: Any, batch: int) -> jnp.ndarray:  # noqa: ARG001
        return jnp.zeros((batch, total), dtype=jnp.float32)

    return fn


# ---------------------------------------------------------------------------
# Condition masks: stochastic modes (delegate to scoresbibm upstream impls)
# ---------------------------------------------------------------------------

def _scoresbibm_wrapper(
    theta_dim: int,
    x_dim: int,
    name: str,
    **kwargs: Any,
) -> Callable:
    """Wrap scoresbibm's `get_condition_mask_fn` into our `fn(rng, batch) -> (B, N)`
    float32 signature. Upstream returns a bool (B, N) array; we cast."""
    from scoresbibm.utils.condition_masks import get_condition_mask_fn

    upstream = get_condition_mask_fn(name, **kwargs)

    def fn(rng: Any, batch: int) -> jnp.ndarray:
        out = upstream(rng, batch, theta_dim, x_dim)
        return out.astype(jnp.float32)

    return fn


def structured_random_mask(
    theta_dim: int,
    x_dim: int,
    *,
    p_joint: float = 0.2,
    p_posterior: float = 0.2,
    p_likelihood: float = 0.2,
    p_rnd1: float = 0.2,
    p_rnd2: float = 0.2,
    rnd1_prob: float = 0.3,
    rnd2_prob: float = 0.7,
) -> Callable:
    """5-mode structured random mask (the Simformer default, Gloeckler et al. 2024).

    Per-sample in the batch draws from:
        joint (p_joint) / posterior (p_posterior) / likelihood (p_likelihood)
        / Bernoulli(rnd1_prob) (p_rnd1) / Bernoulli(rnd2_prob) (p_rnd2)
    """
    return _scoresbibm_wrapper(
        theta_dim, x_dim,
        name="structured_random",
        p_joint=p_joint,
        p_posterior=p_posterior,
        p_likelihood=p_likelihood,
        p_rnd1=p_rnd1,
        p_rnd2=p_rnd2,
        rnd1_prob=rnd1_prob,
        rnd2_prob=rnd2_prob,
    )


def random_mask(
    theta_dim: int,
    x_dim: int,
    *,
    alpha: float = 1.0,
    beta: float = 4.0,
) -> Callable:
    """Bernoulli-with-Beta-hyperprior mask (scoresbibm `random`)."""
    return _scoresbibm_wrapper(theta_dim, x_dim, name="random", alpha=alpha, beta=beta)


MASK_FACTORIES: dict[str, Callable] = {
    "posterior":        posterior_condition_mask,
    "likelihood":       likelihood_condition_mask,
    "joint":            joint_condition_mask,
    "structured_random": structured_random_mask,
    "random":           random_mask,
    # "all_conditional" is an alias of structured_random, kept so older configs
    # keep working.
    "all_conditional":  structured_random_mask,
}


def make_condition_mask(
    mode: str,
    theta_dim: int,
    x_dim: int,
    **kwargs: Any,
) -> Callable:
    if mode not in MASK_FACTORIES:
        raise KeyError(f"Unknown conditioning mode {mode!r}; known: {list(MASK_FACTORIES)}")
    return MASK_FACTORIES[mode](theta_dim, x_dim, **kwargs)


# ---------------------------------------------------------------------------
# Attention masks
# ---------------------------------------------------------------------------

def full_attention_mask(n_tokens: int) -> jnp.ndarray:
    """All-ones (n_tokens, n_tokens): every token attends to every other."""
    return jnp.ones((n_tokens, n_tokens), dtype=jnp.float32)


def block_theta_data_attention_mask(theta_dim: int, n_data_tokens: int) -> jnp.ndarray:
    """θ block attends within itself AND to all data tokens; data tokens
    attend within themselves AND to all θ. Diagonal blocks plus full cross
    blocks cover every pair, so this is full attention (all-ones), kept as a
    named option so configs can request it explicitly.
    """
    total = theta_dim + n_data_tokens
    return jnp.ones((total, total), dtype=jnp.float32)


def band_local_attention_mask(
    theta_dim: int,
    band_ranges: Sequence[tuple[int, int]],
) -> jnp.ndarray:
    """Each band token attends only to (θ block + its own band token), and
    θ tokens attend to everything. With ONE token per band, as
    `build_score_network` builds, this is full attention on (θ + bands): a
    placeholder for embedders that emit several tokens per band, where the
    mask would genuinely restrict intra-band attention.
    """
    n_band_tokens = len(band_ranges)
    total = theta_dim + n_band_tokens
    return jnp.ones((total, total), dtype=jnp.float32)


def make_attention_mask(
    mode: str,
    theta_dim: int,
    n_cg: int,
    band_ranges: Sequence[tuple[int, int]] | None = None,
    *,
    schema: Any = None,
    embedder_kwargs: dict | None = None,
) -> jnp.ndarray | None:
    """Build an attention mask matrix for the given mode.

    Returns `None` for the `"full"` case so the caller can pass `mask=None`
    straight to `probjax.nn.transformers.Transformer(...)` (slightly
    faster than an all-ones mask matrix).

    `band_ranges` is the list of (start, end) pairs covering [0, n_cg);
    typically sourced from `embedder_cls.get_band_ranges(...)`. When not
    provided (e.g. for `"full"`), the builder falls back to a single-band
    layout.

    `schema` and `embedder_kwargs` are used only by `derived` / `derived_min`,
    the DAG-derived masks of `model/dag.py`: they need the parameter schema and
    `n_seg` / `n_block` in `embedder_kwargs`.
    """
    br: Sequence[tuple[int, int]] = band_ranges if band_ranges is not None else [(0, n_cg)]
    n_data_tokens = len(br)
    if mode == "full":
        return None  # ≡ full attention in probjax.nn.transformers.Transformer
    if mode == "block_theta_data":
        return block_theta_data_attention_mask(theta_dim, n_data_tokens)
    if mode == "band_local":
        return band_local_attention_mask(theta_dim, br)
    if mode in ("derived", "derived_min"):
        # The DAG-derived masks of `model/dag.py` (segmented layouts only).
        if schema is None:
            raise ValueError(
                f"attention_mask_mode={mode!r} needs the parameter schema to walk "
                "the simulator DAG; build_score_network passes it, so a caller "
                "that does not is using the low-level API"
            )
        ek = dict(embedder_kwargs or {})
        if "n_seg" not in ek or "n_block" not in ek:
            raise ValueError(
                f"attention_mask_mode={mode!r} is a SEGMENTED mask and needs "
                "`n_seg` / `n_block` in embedder_kwargs; got keys "
                f"{sorted(ek)}. Use `full` on a non-segmented run."
            )
        from ..core.metadata import SegmentConfig

        segs = SegmentConfig(n_seg=int(ek["n_seg"]), n_block=int(ek["n_block"]))
        return segmented_dag_attention_mask(
            schema, segs, "faithfull" if mode == "derived" else "min_faithfull",
        )
    raise KeyError(
        f"Unknown attention mask mode {mode!r}; known: "
        f"{sorted(set(ATTN_MASK_FACTORIES) | {'derived', 'derived_min'})}"
    )


def segmented_dag_attention_mask(
    schema: Any,
    segments: Any,
    mode: str = "faithfull",
) -> jnp.ndarray | None:
    """The attention mask DERIVED from the simulator's DAG (`model/dag.py`).

    Unlike the three factories above, which all return all-ones (full attention)
    and say so in their docstrings, this one genuinely restricts the attention
    graph: `d_b <-> x_c` iff `c in b`, and no `d_b <-> d_b'`
    (`dag.edge_mask_summary` reports the removal fraction).

    `mode="none"` returns `None`, which `probjax.nn.transformers.Transformer`
    treats as full attention, so the ablation switch is a real no-op.

    Returns a static `[T, T]` float32 array: in `conditioning_mode: posterior` the
    condition mask is identical for every sample, so the derived mask is a
    constant (see `model/dag.py`).
    """
    from .dag import derive_edge_mask

    mask = derive_edge_mask(schema, segments, mode)
    if mask is None:
        return None
    return jnp.asarray(mask, dtype=jnp.float32)


ATTN_MASK_FACTORIES: dict[str, Callable] = {
    "full":               lambda theta_dim, n_cg, band_ranges=None: None,
    "block_theta_data":   lambda theta_dim, n_cg, band_ranges=None:
                           block_theta_data_attention_mask(theta_dim,
                               len(band_ranges) if band_ranges is not None else 1),
    "band_local":         lambda theta_dim, n_cg, band_ranges=None:
                           band_local_attention_mask(theta_dim,
                               band_ranges if band_ranges is not None else [(0, n_cg)]),
}
