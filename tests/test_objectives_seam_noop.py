"""Regression guard: the objectives seam is a NO-OP for DSM.

Routing the existing DSM/VESDE path
through `model/objectives.py` must leave training loss + gradients
BIT-IDENTICAL to the pre-seam code on a fixed batch + rng. This file builds a
tiny score network once and compares, leaf-by-leaf:

  * loss + grads from `DSMObjective.make_loss_fn` (the seam) vs an inline
    replica of the pre-refactor `training/loop.py` `_loss_fn`, for each
    `weight_fn_kind` in {default, min_snr_gamma, sigmoid} (so the relocated
    weight-dispatch is exercised under autodiff too), and
  * `DSMObjective.build_path` outputs vs a direct `init_sde` call,

plus the registry contract (`get_objective`) and the EDM guard. Runs in the
simformer env (Haiku/JAX/probjax/scoresbibm). CPU-only.
"""

from __future__ import annotations

import dataclasses
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402


# --- shared tiny setup ----------------------------------------------------

def _base_cfg(**overrides):
    from simreturn.training.config import TrainConfig

    cfg = TrainConfig(
        sde_name="vesde",          # the VESDE path (it has the σ_min floor)
        sigma_min=1e-4, sigma_max=10.0,
        beta_min=0.01, beta_max=10.0,
        T_min=1e-5, T_max=1.0,
        scale_min=1e-4,
        embedder_cls_name="GlobalUNet1DEmbedder",
        embedder_kwargs={"channels": (8, 16, 32)},
        token_dim=32, condition_token_dim=16, time_embedding_dim=32,
        num_heads=2, num_layers=1, attn_size=8, widening_factor=2,
        rebalance_loss=True,
        conditioning_mode="posterior",
        weight_fn_kind="default",
    )
    return dataclasses.replace(cfg, **overrides)


def _build_network(cfg):
    """Return (objective, path, apply_fn, params, node_id, schema, n_cg, n_data)."""
    from simreturn.core import default_schema
    from simreturn.model.conditioning import make_condition_mask
    from simreturn.model.objectives import get_objective
    from simreturn.model.score_network import (
        build_score_network,
        make_node_id,
        resolve_embedder_cls,
    )

    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    n_cg = 32
    theta_dim = schema.theta_dim
    n_data = n_cg
    total_vars = theta_dim + n_data

    objective = get_objective(cfg)

    rng_np = np.random.default_rng(0)
    joint_boot = rng_np.standard_normal((64, total_vars)).astype(np.float32)
    sde_data = jnp.asarray(joint_boot, dtype=jnp.float32)[..., None]
    path = objective.build_path(sde_data, cfg)

    embedder_cls = resolve_embedder_cls(cfg.embedder_cls_name)
    band_ranges = embedder_cls.get_band_ranges(n_cg=n_cg, **cfg.embedder_kwargs)
    node_id = make_node_id(schema, n_cg, [tuple(br) for br in band_ranges])

    init_fn, apply_fn, _mip = build_score_network(
        schema=schema, n_cg=n_cg,
        embedder_cls=cfg.embedder_cls_name,
        embedder_kwargs=cfg.embedder_kwargs,
        token_dim=cfg.token_dim,
        condition_token_dim=cfg.condition_token_dim,
        time_embedding_dim=cfg.time_embedding_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        attn_size=cfg.attn_size,
        widening_factor=cfg.widening_factor,
        output_scale_fn=objective.head_output_scale_fn(path, cfg),
        attention_mask_mode=cfg.attention_mask_mode,
    )

    cond_fn = make_condition_mask(
        cfg.conditioning_mode, theta_dim, n_data, **cfg.conditioning_kwargs,
    )
    dummy_data = jnp.zeros((4, total_vars, 1), dtype=jnp.float32)
    dummy_t = jnp.ones((4,), dtype=jnp.float32) * 0.5
    dummy_mask = cond_fn(jax.random.PRNGKey(123), 4)
    params = init_fn(jax.random.PRNGKey(0), dummy_t, dummy_data, node_id, dummy_mask)
    return objective, path, apply_fn, params, cond_fn, schema, n_cg, n_data


def _fixed_batch(cfg, cond_fn, schema, n_cg, n_data, batch=16):
    from simreturn.core import sample_prior

    rng_np = np.random.default_rng(7)
    theta = sample_prior(schema, batch, rng_np).astype(np.float32)
    x = rng_np.standard_normal((batch, n_data)).astype(np.float32)
    joint = jnp.asarray(np.concatenate([theta, x], axis=-1)[..., None], dtype=jnp.float32)
    cond = cond_fn(jax.random.PRNGKey(99), batch)
    # t drawn in [T_min, T_max] like _sample_times' uniform default.
    t = jax.random.uniform(jax.random.PRNGKey(5), (batch,)) * (cfg.T_max - cfg.T_min) + cfg.T_min
    key = jax.random.PRNGKey(11)
    return key, t, joint, cond


def _inline_old_weight_fn(cfg, base_weight_fn):
    """Replica of the pre-refactor weight-dispatch block in training/loop.py."""
    sigma_min_cfg = float(cfg.sigma_min)
    sigma_max_cfg = float(cfg.sigma_max)

    def _vesde_sigma(t_flat):
        return sigma_min_cfg * (sigma_max_cfg / sigma_min_cfg) ** t_flat

    kind = cfg.weight_fn_kind
    if kind == "default":
        return base_weight_fn
    if kind == "min_snr_gamma":
        gamma = float(cfg.min_snr_gamma)

        def _min_snr_weight_fn(t, _base=base_weight_fn, _vs=_vesde_sigma, _gamma=gamma):
            t_flat = jnp.reshape(t, (-1,))
            sigma_t = _vs(t_flat)
            factor = jnp.minimum(1.0, _gamma * sigma_t * sigma_t).reshape(-1, 1, 1)
            return _base(t) * factor

        return _min_snr_weight_fn
    if kind == "sigmoid":
        def _sigmoid_weight_fn(t, _vs=_vesde_sigma):
            t_flat = jnp.reshape(t, (-1,))
            sigma_t = _vs(t_flat)
            sig = jax.nn.sigmoid(2.0 * jnp.log(sigma_t) + 2.0)
            return (sigma_t * sigma_t * sig).reshape(-1, 1, 1)

        return _sigmoid_weight_fn
    raise ValueError(kind)


def _inline_old_loss_fn(cfg, apply_fn, path, node_id, weight_fn):
    """Replica of the pre-refactor training/loop.py `_loss_fn` + `_model_fn`."""
    from probjax.nn.loss_fn import denoising_score_matching_loss

    sde = path.sde

    def _model_fn(p, times, xs_t, node_id_arg, cond_mask_arg):
        return apply_fn(p, times.reshape(-1), xs_t, node_id_arg, cond_mask_arg)

    def _loss_fn(params, key, t, joint_data, condition_mask):
        loss_mask = condition_mask.astype(jnp.bool_)[..., None]
        return denoising_score_matching_loss(
            params, key, t.reshape(-1, 1), joint_data, loss_mask,
            node_id, condition_mask,
            model_fn=_model_fn,
            mean_fn=sde.marginal_mean, std_fn=sde.marginal_stddev,
            weight_fn=weight_fn,
            rebalance_loss=cfg.rebalance_loss,
        )

    return _loss_fn


@pytest.mark.parametrize("weight_fn_kind", ["default", "min_snr_gamma", "sigmoid"])
def test_dsm_seam_loss_and_grads_bit_identical(weight_fn_kind):
    cfg = _base_cfg(weight_fn_kind=weight_fn_kind, min_snr_gamma=5.0)
    objective, path, apply_fn, params, cond_fn, schema, n_cg, n_data = _build_network(cfg)
    key, t, joint, cond = _fixed_batch(cfg, cond_fn, schema, n_cg, n_data)

    # Reference: inline replica of pre-refactor loop.py (same sde / apply_fn / params).
    old_weight = _inline_old_weight_fn(cfg, path.base_weight_fn)
    loss_old = _inline_old_loss_fn(cfg, apply_fn, path, _node_id(objective, path, cfg, schema, n_cg), old_weight)

    # NEW: the seam.
    new_weight = objective.build_weight_fn(path, cfg)
    loss_new = objective.make_loss_fn(
        apply_fn=apply_fn, path=path, weight_fn=new_weight,
        node_id=_node_id(objective, path, cfg, schema, n_cg), cfg=cfg,
    )

    l_old, g_old = jax.value_and_grad(loss_old)(params, key, t, joint, cond)
    l_new, g_new = jax.value_and_grad(loss_new)(params, key, t, joint, cond)

    # Bit-identical: same inputs, same ops, just relocated.
    assert np.asarray(l_old) == np.asarray(l_new), (
        f"loss differs for weight_fn_kind={weight_fn_kind}: {l_old} vs {l_new}"
    )
    leaves_old = jax.tree_util.tree_leaves(g_old)
    leaves_new = jax.tree_util.tree_leaves(g_new)
    assert len(leaves_old) == len(leaves_new) and len(leaves_old) > 0
    for a, b in zip(leaves_old, leaves_new):
        assert np.array_equal(np.asarray(a), np.asarray(b)), (
            f"grad leaf differs for weight_fn_kind={weight_fn_kind}"
        )


def _node_id(objective, path, cfg, schema, n_cg):
    from simreturn.model.score_network import make_node_id, resolve_embedder_cls

    embedder_cls = resolve_embedder_cls(cfg.embedder_cls_name)
    band_ranges = embedder_cls.get_band_ranges(n_cg=n_cg, **cfg.embedder_kwargs)
    return make_node_id(schema, n_cg, [tuple(br) for br in band_ranges])


def test_build_path_matches_direct_init_sde():
    """The seam's path is exactly what init_sde produced."""
    from simreturn.model.sde import init_sde

    cfg = _base_cfg()
    objective, path, *_ = _build_network(cfg)

    rng_np = np.random.default_rng(0)
    total_vars = 13 + 32  # default_schema theta_dim (13) + n_cg
    joint_boot = rng_np.standard_normal((64, total_vars)).astype(np.float32)
    sde_data = jnp.asarray(joint_boot, dtype=jnp.float32)[..., None]
    sde, T_min, T_max, weight_fn, scale_fn, diff_md = init_sde(
        sde_data, sde_name=cfg.sde_name,
        beta_min=cfg.beta_min, beta_max=cfg.beta_max,
        sigma_min=cfg.sigma_min, sigma_max=cfg.sigma_max,
        T_min=cfg.T_min, T_max=cfg.T_max, scale_min=cfg.scale_min,
    )
    assert path.T_min == T_min and path.T_max == T_max
    # mean/std/output_scale agree pointwise on a probe.
    t = jnp.array([[0.3]], dtype=jnp.float32)
    x = jnp.ones((1, total_vars, 1), dtype=jnp.float32)
    assert np.allclose(np.asarray(path.mean_fn(t, x)), np.asarray(sde.marginal_mean(t, x)), rtol=0, atol=0)
    assert np.allclose(np.asarray(path.std_fn(t, x)), np.asarray(sde.marginal_stddev(t, x)), rtol=0, atol=0)
    out_path = path.output_scale_fn(t.reshape(-1), x)
    out_direct = scale_fn(t.reshape(-1), x)
    assert np.array_equal(np.asarray(out_path), np.asarray(out_direct))
    # diffusion metadata round-trips the SDE knobs.
    assert diff_md.sde_name == path.diffusion_metadata.sde_name
    assert diff_md.scale_min == path.diffusion_metadata.scale_min


def test_registry_contract():
    from simreturn.model.objectives import (
        DSMObjective,
        DualHeadObjective,
        FMVelocityObjective,
        get_objective,
    )

    assert isinstance(get_objective(_base_cfg()), DSMObjective)
    # Missing / empty objective field defaults to dsm.

    class _Bare:
        pass

    assert isinstance(get_objective(_Bare()), DSMObjective)
    # fm_velocity + dual are registered.
    assert isinstance(get_objective(_base_cfg(objective="fm_velocity")), FMVelocityObjective)
    assert isinstance(get_objective(_base_cfg(objective="dual")), DualHeadObjective)
    with pytest.raises(ValueError, match="Unknown objective"):
        get_objective(_base_cfg(objective="not_a_real_objective"))


def test_edm_weight_guard_still_raises():
    cfg = _base_cfg(weight_fn_kind="edm")
    objective, path, *_ = _build_network(cfg)
    with pytest.raises(RuntimeError, match="EDM F-prediction"):
        objective.build_weight_fn(path, cfg)
