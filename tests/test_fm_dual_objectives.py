"""Training-side validation: FM/dual paths, heads, loss, bridge.

Theoretical + numerical checks for the flow-matching (FM-velocity) and dual-head
objectives, independent of sampling:
  - each path's mean/std endpoints + the analytic velocity target u_t,
  - the per-head network output contract (velocity single array; dual tuple;
    DSM single_score byte-identical Haiku names),
  - the FM/dual loss runs with finite loss + grads (denoiser + raw),
  - the conditioned-token degenerate bridge (full-conditioning -> zero loss),
  - dual requires a one-sided path (OT raises).

Runs in the simformer_gw_sgwb env. CPU-only.
"""

from __future__ import annotations

import dataclasses
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402


def _cfg(**ov):
    from simreturn.training.config import TrainConfig
    base = TrainConfig(
        sde_name="vesde", sigma_min=1e-4, sigma_max=10.0, scale_min=1e-5,
        T_min=1e-5, T_max=1.0,
        embedder_cls_name="GlobalUNet1DEmbedder",
        embedder_kwargs={"channels": (8, 16, 32)},
        token_dim=32, condition_token_dim=16, time_embedding_dim=32,
        num_heads=2, num_layers=1, attn_size=8, widening_factor=2,
        rebalance_loss=True, conditioning_mode="posterior",
        ot_sigma_min=1e-4,
    )
    return dataclasses.replace(base, **ov)


def _build(cfg):
    """Mirror loop.py: objective -> path -> network with head_spec."""
    from simreturn.core import default_schema, sample_prior
    from simreturn.model.conditioning import make_condition_mask
    from simreturn.model.objectives import get_objective
    from simreturn.model.score_network import build_score_network, make_node_id, resolve_embedder_cls

    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    n_cg = 32
    theta_dim, n_data = schema.theta_dim, n_cg
    total = theta_dim + n_data
    objective = get_objective(cfg)
    rng = np.random.default_rng(0)
    sde_data = jnp.asarray(rng.standard_normal((64, total)).astype(np.float32))[..., None]
    path = objective.build_path(sde_data, cfg)
    ecls = resolve_embedder_cls(cfg.embedder_cls_name)
    band_ranges = ecls.get_band_ranges(n_cg=n_cg, **cfg.embedder_kwargs)
    node_id = make_node_id(schema, n_cg, [tuple(b) for b in band_ranges])
    init_fn, apply_fn, mip = build_score_network(
        schema=schema, n_cg=n_cg, embedder_cls=cfg.embedder_cls_name,
        embedder_kwargs=cfg.embedder_kwargs, token_dim=cfg.token_dim,
        condition_token_dim=cfg.condition_token_dim, time_embedding_dim=cfg.time_embedding_dim,
        num_heads=cfg.num_heads, num_layers=cfg.num_layers, attn_size=cfg.attn_size,
        widening_factor=cfg.widening_factor,
        output_scale_fn=objective.head_output_scale_fn(path, cfg),
        attention_mask_mode=cfg.attention_mask_mode,
        head_spec=objective.head_spec(cfg),
    )
    cond_fn = make_condition_mask(cfg.conditioning_mode, theta_dim, n_data, **cfg.conditioning_kwargs)
    dummy = jnp.zeros((4, total, 1), jnp.float32)
    params = init_fn(jax.random.PRNGKey(0), jnp.ones((4,)) * 0.5, dummy, node_id, cond_fn(jax.random.PRNGKey(1), 4))
    return objective, path, apply_fn, params, node_id, cond_fn, schema, n_cg, total, mip


# --- paths + velocity target ----------------------------------------------

@pytest.mark.parametrize("path_kind", ["vp_equiv", "ot", "stochastic_interpolant"])
def test_path_endpoints_and_velocity_target(path_kind):
    from simreturn.model.objectives import build_fm_path, get_objective

    cfg = _cfg(objective="fm_velocity", path_kind=path_kind)
    fm = build_fm_path(cfg)
    B, N = 4, 6
    rng = np.random.default_rng(1)
    x0 = jnp.asarray(rng.standard_normal((B, N, 1)).astype(np.float32))
    x1 = jnp.asarray(rng.standard_normal((B, N, 1)).astype(np.float32))
    eps = jnp.asarray(rng.standard_normal((B, N, 1)).astype(np.float32))
    t = jnp.full((B, 1, 1), 0.5, jnp.float32)

    # objective.velocity_target_fn matches the closed-form u_t per path.
    obj = get_objective(cfg)
    path = obj.build_path(jnp.zeros((4, 45, 1)), cfg)  # path only needs fm_path
    u_fn = obj.velocity_target_fn(path)
    u = np.asarray(u_fn(x0, x1, t, eps))
    if path_kind == "ot":
        u_ref = np.asarray(x1 - (1.0 - 1e-4) * x0)
    elif path_kind == "stochastic_interpolant":
        u_ref = np.asarray(x1 - eps)  # 1-t=0.5 > gamma_min so d_t std = -1
    else:  # vp_equiv: u = -ln(r) * gamma(t) * eps, gamma = sigma_min r^(1-t)
        r = 10.0 / 1e-4
        gamma = 1e-4 * r ** (1.0 - 0.5)
        u_ref = np.asarray(-np.log(r) * gamma * eps)
    assert np.allclose(u, u_ref, rtol=1e-4, atol=1e-5), (path_kind, u[0, 0], u_ref[0, 0])

    # std_of_t endpoints / floor.
    assert float(fm.std_of_t(jnp.array(1.0))) <= (1e-4 if path_kind != "vp_equiv" else 1e-4 + 1e-9) + 1e-3 or path_kind == "vp_equiv"


# --- per-head output contract ---------------------------------------------

def test_head_output_contracts():
    from simreturn.model.objectives import get_objective

    # DSM single_score -> single array.
    _, _, apply_dsm, p_dsm, nid, cond_fn, _, _, total, mip_dsm = _build(_cfg(objective="dsm"))
    assert mip_dsm["head_spec"] in (None, "single_score")
    x = jnp.zeros((4, total, 1), jnp.float32)
    out = apply_dsm(p_dsm, jnp.ones((4,)) * 0.3, x, nid, cond_fn(jax.random.PRNGKey(2), 4))
    assert not isinstance(out, tuple) and out.shape == (4, total, 1)

    # FM velocity -> single array.
    _, _, apply_v, p_v, nid, cond_fn, _, _, total, mip_v = _build(_cfg(objective="fm_velocity", path_kind="ot"))
    assert mip_v["head_spec"] == "velocity"
    out_v = apply_v(p_v, jnp.ones((4,)) * 0.3, x, nid, cond_fn(jax.random.PRNGKey(2), 4))
    assert not isinstance(out_v, tuple) and out_v.shape == (4, total, 1)

    # Dual -> (velocity, denoiser) tuple.
    _, _, apply_d, p_d, nid, cond_fn, _, _, total, mip_d = _build(
        _cfg(objective="dual", path_kind="stochastic_interpolant", score_parameterization="denoiser"))
    assert mip_d["head_spec"] == "dual_denoiser"
    out_d = apply_d(p_d, jnp.ones((4,)) * 0.3, x, nid, cond_fn(jax.random.PRNGKey(2), 4))
    assert isinstance(out_d, tuple) and len(out_d) == 2
    assert out_d[0].shape == (4, total, 1) and out_d[1].shape == (4, total, 1)


def test_dsm_single_head_param_names_unchanged():
    """The DSM head must keep the score_param_*/score_band_* Haiku names (so
    existing DSM checkpoints reload); FM/dual must use DISTINCT names."""
    _, _, _, p_dsm, *_ = _build(_cfg(objective="dsm"))
    modnames = {kp[0].key for kp, _ in jax.tree_util.tree_flatten_with_path(p_dsm)[0]}
    assert any(m.startswith("score_param_") or m.startswith("score_band_") for m in modnames)
    assert not any(m.startswith("vel_") or m.startswith("den_") for m in modnames)

    _, _, _, p_v, *_ = _build(_cfg(objective="fm_velocity", path_kind="ot"))
    modnames_v = {kp[0].key for kp, _ in jax.tree_util.tree_flatten_with_path(p_v)[0]}
    assert any(m.startswith("vel_param_") or m.startswith("vel_band_") for m in modnames_v)
    assert not any(m.startswith("score_param_") for m in modnames_v)


# --- loss runs + finite + bridge ------------------------------------------

@pytest.mark.parametrize("obj,pk,sp", [
    ("fm_velocity", "ot", "denoiser"),
    ("fm_velocity", "stochastic_interpolant", "denoiser"),
    ("fm_velocity", "vp_equiv", "denoiser"),
    ("dual", "stochastic_interpolant", "denoiser"),
    ("dual", "stochastic_interpolant", "raw"),
    ("dual", "vp_equiv", "denoiser"),
])
def test_fm_dual_loss_finite_and_grads(obj, pk, sp):
    objective, path, apply_fn, params, node_id, cond_fn, schema, n_cg, total, _ = _build(
        _cfg(objective=obj, path_kind=pk, score_parameterization=sp))
    weight_fn = objective.build_weight_fn(path, _cfg(objective=obj, path_kind=pk, score_parameterization=sp))
    cfg = _cfg(objective=obj, path_kind=pk, score_parameterization=sp)
    loss_fn = objective.make_loss_fn(apply_fn=apply_fn, path=path, weight_fn=weight_fn, node_id=node_id, cfg=cfg)
    from simreturn.core import sample_prior
    rng = np.random.default_rng(3)
    theta = sample_prior(schema, 16, rng).astype(np.float32)
    x = rng.standard_normal((16, n_cg)).astype(np.float32)
    joint = jnp.asarray(np.concatenate([theta, x], -1)[..., None])
    cond = cond_fn(jax.random.PRNGKey(7), 16)
    t = jax.random.uniform(jax.random.PRNGKey(5), (16,)) * (cfg.T_max - cfg.T_min) + cfg.T_min
    if getattr(objective, "produces_loss_breakdown", False):
        # Dual: 6-arg loss_fn returning (total, (L_velocity, L_denoiser)). scales=
        # (1,1) -> the static total; check both per-term losses are finite too.
        one = jnp.asarray(1.0, jnp.float32)
        (loss, (loss_v, loss_s)), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params, jax.random.PRNGKey(9), t, joint, cond, (one, one))
        assert np.isfinite(float(loss_v)) and np.isfinite(float(loss_s)), (obj, pk, sp)
        # static total == L_v + w*L_s (w=dual_score_weight default 1.0).
        assert np.allclose(float(loss), float(loss_v) + float(loss_s), rtol=1e-5)
    else:
        loss, grads = jax.value_and_grad(loss_fn)(params, jax.random.PRNGKey(9), t, joint, cond)
    assert np.isfinite(float(loss)), (obj, pk, sp, float(loss))
    gnorm = float(jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree_util.tree_leaves(grads))))
    assert np.isfinite(gnorm) and gnorm > 0


def test_conditioned_token_bridge_full_conditioning_zero_loss():
    """When ALL tokens are conditioned, every residual is masked -> loss == 0."""
    cfg = _cfg(objective="fm_velocity", path_kind="stochastic_interpolant")
    objective, path, apply_fn, params, node_id, cond_fn, schema, n_cg, total, _ = _build(cfg)
    loss_fn = objective.make_loss_fn(apply_fn=apply_fn, path=path, weight_fn=None, node_id=node_id, cfg=cfg)
    joint = jnp.asarray(np.random.default_rng(4).standard_normal((8, total, 1)).astype(np.float32))
    cond_all = jnp.ones((8, total), jnp.float32)  # every token conditioned
    t = jnp.full((8,), 0.5, jnp.float32)
    loss = loss_fn(params, jax.random.PRNGKey(9), t, joint, cond_all)
    assert float(loss) == 0.0


def test_dual_requires_one_sided_path():
    from simreturn.model.objectives import get_objective
    cfg = _cfg(objective="dual", path_kind="ot")
    with pytest.raises(ValueError, match="one-sided path"):
        get_objective(cfg).build_path(jnp.zeros((4, 45, 1)), cfg)


# --- dual two-term balance + breakdown ------------------------------------

def test_dual_loss_balance_scales_and_breakdown():
    """Dual make_loss_fn returns (total, (L_v, L_s)); total = L_v/sv + w*L_s/ss.

    Covers the per-term running-magnitude normalisation: the
    per-term losses are scale-independent (same key -> same draw) while the TOTAL
    divides each by its supplied scale (static passes (1,1); ema_norm the EMAs),
    and dual_score_weight `w` is the extra multiplier on the score term."""
    from simreturn.core import sample_prior
    cfg = _cfg(objective="dual", path_kind="stochastic_interpolant",
               score_parameterization="denoiser", dual_score_weight=2.0)
    objective, path, apply_fn, params, node_id, cond_fn, schema, n_cg, total, _ = _build(cfg)
    assert objective.produces_loss_breakdown is True
    loss_fn = objective.make_loss_fn(apply_fn=apply_fn, path=path, weight_fn=None,
                                     node_id=node_id, cfg=cfg)
    rng = np.random.default_rng(11)
    theta = sample_prior(schema, 16, rng).astype(np.float32)
    x = rng.standard_normal((16, n_cg)).astype(np.float32)
    joint = jnp.asarray(np.concatenate([theta, x], -1)[..., None])
    cond = cond_fn(jax.random.PRNGKey(7), 16)
    t = jnp.full((16,), 0.4, jnp.float32)
    key = jax.random.PRNGKey(9)
    one = jnp.asarray(1.0, jnp.float32)
    tot1, (lv1, ls1) = loss_fn(params, key, t, joint, cond, (one, one))
    assert np.allclose(float(tot1), float(lv1) + 2.0 * float(ls1), rtol=1e-5)
    sv, ss = jnp.asarray(5.0, jnp.float32), jnp.asarray(0.5, jnp.float32)
    tot2, (lv2, ls2) = loss_fn(params, key, t, joint, cond, (sv, ss))
    assert np.allclose(float(lv2), float(lv1)) and np.allclose(float(ls2), float(ls1))
    assert np.allclose(float(tot2), float(lv1) / 5.0 + 2.0 * float(ls1) / 0.5, rtol=1e-5)


@pytest.mark.parametrize("path_kind", ["vp_equiv", "stochastic_interpolant"])
def test_one_sided_affine_coeffs(path_kind):
    """m, m_dot, gamma, gamma_dot match the analytic one-sided path coefficients
    (the basis of the eps(t) score recovery + the self-consistency inversion)."""
    from simreturn.model.objectives import build_fm_path, one_sided_affine_coeffs
    cfg = _cfg(objective="dual", path_kind=path_kind)
    fm = build_fm_path(cfg)
    m, mdot, g, gdot = one_sided_affine_coeffs(fm)
    t = 0.3
    if path_kind == "vp_equiv":
        r = 10.0 / 1e-4
        gamma = 1e-4 * r ** (1.0 - t)
        assert np.allclose(float(m(t)), 1.0) and np.allclose(float(mdot(t)), 0.0, atol=1e-5)
        assert np.allclose(float(g(t)), gamma, rtol=1e-5)
        assert np.allclose(float(gdot(t)), -np.log(r) * gamma, rtol=1e-4)
    else:  # SI: m=t, m_dot=1, gamma=1-t, gamma_dot=-1
        assert np.allclose(float(m(t)), t) and np.allclose(float(mdot(t)), 1.0, atol=1e-5)
        assert np.allclose(float(g(t)), 1.0 - t, rtol=1e-5)
        assert np.allclose(float(gdot(t)), -1.0, atol=1e-5)


def test_one_sided_affine_coeffs_rejects_two_sided():
    from simreturn.model.objectives import build_fm_path, one_sided_affine_coeffs
    fm = build_fm_path(_cfg(objective="fm_velocity", path_kind="ot"))
    with pytest.raises(ValueError, match="one-sided"):
        one_sided_affine_coeffs(fm)
