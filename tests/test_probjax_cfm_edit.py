"""Regression guard: the probjax CFM extensions are a no-op at their defaults.

`conditional_flow_and_score_matching_loss` gained loss_mask / weight_fn /
rebalance_loss / axis / score_parameterization (+ **kwargs). With all defaults
(loss_mask=None, weight_fn=None, rebalance_loss=False, axis=-1,
score_parameterization="raw") the result must be byte-identical to the original
formula (velocity: mean(sum((v-u)^2, -1)); raw score: mean(sum((s+eps/std)^2, -1))).
This file also exercises the new features (mask pinning + residual zeroing,
weight, rebalance, axis, the bounded denoiser target).

Runs in the simformer_gw_sgwb env (probjax from the fork). CPU-only.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from probjax.nn.loss_fn import conditional_flow_and_score_matching_loss as cfm  # noqa: E402


# --- tiny deterministic fixtures ------------------------------------------

B, N = 4, 6  # batch, tokens (feature dim = 1, the simreturn layout)


def _mean_fn(x0, x1, t):
    # OT-like interpolant: t=0 -> source, t=1 -> target. d_t mean = x1 - x0.
    return t * x1 + (1.0 - t) * x0


def _std_fn(x0, x1, t):
    # Constant std (d_t std = 0) so u_t = x1 - x0 analytically. Shape-matches x1.
    return 0.05 * jnp.ones_like(x1)


def _vel_model(p, t, x, *a, **k):
    return 0.3 * x + 0.1


def _dual_model(p, t, x, *a, **k):
    return (0.3 * x + 0.1, 0.2 * x - 0.05)


def _setup():
    key = jax.random.PRNGKey(0)
    kx0, kx1, kloss = jax.random.split(key, 3)
    x0 = jax.random.normal(kx0, (B, N, 1))
    x1 = jax.random.normal(kx1, (B, N, 1))
    times = jnp.linspace(0.1, 0.9, B).reshape(B, 1, 1)
    return kloss, times, x0, x1


def _draw_eps(key, x0):
    return jax.random.normal(key, shape=x0.shape)


# --- no-op: defaults reproduce the original formula -----------------------

def test_cfm_velocity_default_matches_original_formula():
    key, times, x0, x1 = _setup()
    loss = cfm(None, key, times, x0, x1, _vel_model, _mean_fn, _std_fn)
    # Reference: original lines (eps drawn from the same key/shape).
    eps = _draw_eps(key, x0)
    xs_t = _mean_fn(x0, x1, times) + _std_fn(x0, x1, times) * eps
    t = jnp.broadcast_to(times, x1.shape)
    sg = jax.grad(lambda a, b, tt: _std_fn(a, b, tt).sum(), argnums=2)
    mg = jax.grad(lambda a, b, tt: _mean_fn(a, b, tt).sum(), argnums=2)
    u_t = sg(x0, x1, t) * eps + mg(x0, x1, t)
    v_t = _vel_model(None, times, xs_t)
    ref = jnp.mean(jnp.sum((v_t - u_t) ** 2, axis=-1))
    assert np.asarray(loss) == np.asarray(ref)


def test_cfm_dual_raw_default_matches_original_formula():
    key, times, x0, x1 = _setup()
    loss, loss_score = cfm(None, key, times, x0, x1, _dual_model, _mean_fn, _std_fn, estimate_score=True)
    eps = _draw_eps(key, x0)
    xs_t = _mean_fn(x0, x1, times) + _std_fn(x0, x1, times) * eps
    t = jnp.broadcast_to(times, x1.shape)
    sg = jax.grad(lambda a, b, tt: _std_fn(a, b, tt).sum(), argnums=2)
    mg = jax.grad(lambda a, b, tt: _mean_fn(a, b, tt).sum(), argnums=2)
    u_t = sg(x0, x1, t) * eps + mg(x0, x1, t)
    v_t, s_t = _dual_model(None, times, xs_t)
    ref_v = jnp.mean(jnp.sum((v_t - u_t) ** 2, axis=-1))
    ref_s = jnp.mean(jnp.sum((s_t + 1.0 / _std_fn(x0, x1, times) * eps) ** 2, axis=-1))
    assert np.asarray(loss) == np.asarray(ref_v)
    assert np.asarray(loss_score) == np.asarray(ref_s)


# --- new features ---------------------------------------------------------

def test_cfm_denoiser_target_is_eps_and_differs_from_raw():
    key, times, x0, x1 = _setup()
    # s head returns 0 so the score loss isolates the target.
    zero_dual = lambda p, t, x, *a, **k: (0.3 * x, jnp.zeros_like(x))
    _, ls_den = cfm(None, key, times, x0, x1, zero_dual, _mean_fn, _std_fn,
                    estimate_score=True, score_parameterization="denoiser", axis=-2)
    _, ls_raw = cfm(None, key, times, x0, x1, zero_dual, _mean_fn, _std_fn,
                    estimate_score=True, score_parameterization="raw", axis=-2)
    eps = _draw_eps(key, x0)
    # denoiser: (0 - eps)^2 summed over tokens; raw: (0 + eps/std)^2.
    ref_den = jnp.mean(jnp.sum(eps ** 2, axis=-2, keepdims=True))
    assert np.allclose(np.asarray(ls_den), np.asarray(ref_den), rtol=1e-6)
    # std=0.05 < 1 so raw target eps/std is ~20x larger -> loss ~400x. Clearly differs.
    assert float(ls_raw) > 100.0 * float(ls_den)


def test_cfm_loss_mask_zeros_residual_and_pins_tokens():
    key, times, x0, x1 = _setup()
    mask = np.zeros((B, N, 1), dtype=bool)
    mask[:, :2, :] = True  # first 2 tokens conditioned
    mask_j = jnp.asarray(mask)
    loss_masked = cfm(None, key, times, x0, x1, _vel_model, _mean_fn, _std_fn,
                      loss_mask=mask_j, axis=-2)
    # Reference: same velocity residual but masked tokens contribute 0, AND xs_t
    # pinned to x1 on masked tokens (which only changes the model input there).
    eps = _draw_eps(key, x0)
    xs_t = _mean_fn(x0, x1, times) + _std_fn(x0, x1, times) * eps
    xs_t = jnp.where(mask_j, x1, xs_t)
    t = jnp.broadcast_to(times, x1.shape)
    sg = jax.grad(lambda a, b, tt: _std_fn(a, b, tt).sum(), argnums=2)
    mg = jax.grad(lambda a, b, tt: _mean_fn(a, b, tt).sum(), argnums=2)
    u_t = sg(x0, x1, t) * eps + mg(x0, x1, t)
    v_t = _vel_model(None, times, xs_t)
    resid = jnp.where(mask_j, 0.0, (v_t - u_t) ** 2)
    ref = jnp.mean(jnp.sum(resid, axis=-2, keepdims=True))
    assert np.allclose(np.asarray(loss_masked), np.asarray(ref), rtol=1e-6)


def test_cfm_weight_and_rebalance():
    key, times, x0, x1 = _setup()
    mask = np.zeros((B, N, 1), dtype=bool)
    mask[:, :2, :] = True
    mask_j = jnp.asarray(mask)
    wfn = lambda tt: 2.0 * jnp.ones((B, 1, 1))
    base = cfm(None, key, times, x0, x1, _vel_model, _mean_fn, _std_fn,
               loss_mask=mask_j, axis=-2)
    weighted = cfm(None, key, times, x0, x1, _vel_model, _mean_fn, _std_fn,
                   loss_mask=mask_j, weight_fn=wfn, axis=-2)
    assert np.allclose(np.asarray(weighted), 2.0 * np.asarray(base), rtol=1e-6)
    # rebalance divides each sample's summed loss by the count of unmasked tokens (N-2=4).
    rebal = cfm(None, key, times, x0, x1, _vel_model, _mean_fn, _std_fn,
                loss_mask=mask_j, rebalance_loss=True, axis=-2)
    assert np.allclose(np.asarray(rebal), np.asarray(base) / (N - 2), rtol=1e-6)
