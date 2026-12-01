"""Gated data-score heads (`build_score_network(emit_data_score_heads=False)`).

With conditioning_mode="posterior" EVERY data token is conditioned,
the DSM loss pins conditioned tokens and zeroes their residual, so the per-band
data heads (score_band_* and the FM/dual *_band_* variants) receive exactly zero
gradient and are dead weight (about a million params on an XYZ layout). The
gate skips creating them and emits an exact-zeros data segment instead, keeping
the (theta_dim + n_data) output shape.

Locked in here (tiny network, CPU):
  - the gated param tree contains NO *_band_* head modules (embedder + theta
    heads untouched);
  - a gated apply_fn run WITH a full (heads-present) param tree works (Haiku
    apply ignores extra params -> older checkpoints load) and produces
    BITWISE-identical theta scores (data head outputs never feed theta scores);
  - a manual reverse-Euler sampling loop is bitwise-identical between the two
    networks (only theta scores enter posterior sampling);
  - `_run_sampler` refuses any condition mask that leaves a data token free
    when the checkpoint was trained gated (zeros are NOT a score).
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

N_CG = 16


def _tiny_net(emit_data_score_heads: bool, head_spec: str | None = None):
    from simreturn.core import default_schema
    from simreturn.model.score_network import build_score_network, make_node_id

    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    init_fn, apply_fn, mip = build_score_network(
        schema=schema, n_cg=N_CG, embedder_cls="GlobalUNet1DEmbedder",
        embedder_kwargs={"channels": (4, 8)}, token_dim=16,
        condition_token_dim=8, time_embedding_dim=16, num_heads=2,
        num_layers=1, attn_size=8, widening_factor=2,
        head_spec=head_spec, emit_data_score_heads=emit_data_score_heads,
    )
    node_id = make_node_id(schema, N_CG, [(0, N_CG)])
    return schema, init_fn, apply_fn, mip, node_id


def _posterior_inputs(schema, batch=3, seed=1):
    td = schema.theta_dim
    total = td + N_CG
    t = jnp.full((batch,), 0.4)
    data = jax.random.normal(jax.random.PRNGKey(seed), (batch, total, 1))
    cond = jnp.broadcast_to(
        jnp.concatenate([jnp.zeros((td,)), jnp.ones((N_CG,))]).reshape(1, total),
        (batch, total),
    )
    return t, data, cond


def test_gated_param_tree_has_no_data_heads():
    schema, init_full, _, mip_full, node_id = _tiny_net(True)
    _, init_gated, _, mip_gated, _ = _tiny_net(False)
    t, data, cond = _posterior_inputs(schema)

    params_full = init_full(jax.random.PRNGKey(0), t, data, node_id, cond)
    params_gated = init_gated(jax.random.PRNGKey(0), t, data, node_id, cond)

    assert any("score_band" in m for m in params_full)
    assert not any("score_band" in m for m in params_gated)
    # Everything else (embedder, param embeds, theta heads) is untouched.
    assert any("embedder" in m for m in params_gated)
    assert any("score_param_0" in m for m in params_gated)
    non_band_full = {m for m in params_full if "score_band" not in m}
    assert non_band_full == set(params_gated)
    # The gate is recorded in model_init_params for checkpoint rehydration.
    assert mip_full["emit_data_score_heads"] is True
    assert mip_gated["emit_data_score_heads"] is False


def test_gated_forward_matches_ungated_theta_scores_bitwise():
    """Gated apply with a FULL param tree: (a) Haiku ignores the extra
    score_band params (old checkpoints load), (b) theta scores are bitwise
    identical (data heads never feed theta scores), (c) the data segment is
    exactly zero."""
    schema, init_full, apply_full, _, node_id = _tiny_net(True)
    _, _, apply_gated, _, _ = _tiny_net(False)
    t, data, cond = _posterior_inputs(schema)
    td = schema.theta_dim

    params_full = init_full(jax.random.PRNGKey(0), t, data, node_id, cond)
    out_full = apply_full(params_full, t, data, node_id, cond)
    out_gated = apply_gated(params_full, t, data, node_id, cond)

    assert out_full.shape == out_gated.shape == (3, td + N_CG, 1)
    assert bool(jnp.all(out_full[:, :td] == out_gated[:, :td]))
    assert bool(jnp.all(out_gated[:, td:] == 0.0))
    # And with heads present the data segment is NOT (generically) zero.
    assert not bool(jnp.all(out_full[:, td:] == 0.0))


def test_gated_manual_reverse_euler_sampling_parity():
    """Bitwise sampling parity: a fixed-noise reverse-Euler loop on the theta
    tokens (data tokens pinned, exactly what the posterior samplers do) gives
    identical trajectories with and without data heads."""
    schema, init_full, apply_full, _, node_id = _tiny_net(True)
    _, _, apply_gated, _, _ = _tiny_net(False)
    td = schema.theta_dim
    total = td + N_CG
    t0, data0, cond = _posterior_inputs(schema, batch=4, seed=2)
    params_full = init_full(jax.random.PRNGKey(0), t0, data0, node_id, cond)

    latent_mask = jnp.concatenate(
        [jnp.ones((td,)), jnp.zeros((N_CG,))]).reshape(1, total, 1)

    def run(apply_fn):
        X = data0
        for i, tv in enumerate(np.linspace(0.9, 0.1, 5)):
            t = jnp.full((4,), float(tv))
            s = apply_fn(params_full, t, X, node_id, cond)
            noise = jax.random.normal(jax.random.PRNGKey(100 + i), X.shape)
            X = X + (0.1 * s + 0.05 * noise) * latent_mask  # data stays pinned
        return np.asarray(X[:, :td, 0])

    np.testing.assert_array_equal(run(apply_full), run(apply_gated))


def test_fm_dual_heads_also_gated():
    """The FM/dual `_emit_head` path shares the gate: no vel_band_/den_band_
    modules when gated, tuple outputs keep the full shape with zero data
    segments."""
    schema, init_full, _, _, node_id = _tiny_net(True, head_spec="dual_denoiser")
    _, init_gated, apply_gated, _, _ = _tiny_net(False, head_spec="dual_denoiser")
    t, data, cond = _posterior_inputs(schema)
    td = schema.theta_dim

    params_full = init_full(jax.random.PRNGKey(0), t, data, node_id, cond)
    params_gated = init_gated(jax.random.PRNGKey(0), t, data, node_id, cond)
    assert any("vel_band" in m or "den_band" in m for m in params_full)
    assert not any("vel_band" in m or "den_band" in m for m in params_gated)

    v, den = apply_gated(params_gated, t, data, node_id, cond)
    assert v.shape == den.shape == (3, td + N_CG, 1)
    assert bool(jnp.all(v[:, td:] == 0.0)) and bool(jnp.all(den[:, td:] == 0.0))


def test_fm_velocity_head_also_gated():
    """The velocity head_spec ("velocity", single head) through the same
    `_emit_head` gate: no vel_band_ modules when gated; output keeps the full
    token shape with a zero data segment."""
    schema, init_full, _, _, node_id = _tiny_net(True, head_spec="velocity")
    _, init_gated, apply_gated, _, _ = _tiny_net(False, head_spec="velocity")
    t, data, cond = _posterior_inputs(schema)
    td = schema.theta_dim

    params_full = init_full(jax.random.PRNGKey(0), t, data, node_id, cond)
    params_gated = init_gated(jax.random.PRNGKey(0), t, data, node_id, cond)
    assert any("vel_band" in m for m in params_full)
    assert not any("vel_band" in m for m in params_gated)

    v = apply_gated(params_gated, t, data, node_id, cond)
    assert v.shape == (3, td + N_CG, 1)
    assert bool(jnp.all(v[:, td:] == 0.0))
    assert not bool(jnp.all(v[:, :td] == 0.0))


def test_run_sampler_refuses_unpinned_data_tokens_when_gated():
    """The guard sits where a condition mask meets a sampler: a gated
    checkpoint (training_config["emit_data_score_heads"]=False) + any mask
    with a FREE data token must fail loudly (the network emits zeros there,
    not a score). Raises before the model is ever touched."""
    from simreturn.core import FreqGrid, SimulationMetadata, default_schema
    from simreturn.inference.sampling import _run_sampler
    from simreturn.model.score_network import make_node_id

    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    md = SimulationMetadata(
        schema=schema, freq=FreqGrid(1e-4, 2.8e-2, n_fine=200, n_cg=N_CG))

    class _Stub:
        simulation_metadata = md
        training_config = {"objective": "dsm", "emit_data_score_heads": False}

    td = schema.theta_dim
    cond = np.concatenate([np.zeros(td, dtype=bool), np.ones(N_CG, dtype=bool)])
    cond[td] = False  # one data token left unconditioned (joint conditioning)
    node_id = np.asarray(make_node_id(schema, N_CG, [(0, N_CG)]))
    x_obs = np.zeros(N_CG, dtype=np.float32)

    with pytest.raises(ValueError, match="emit_data_score_heads"):
        _run_sampler(
            _Stub(), None, node_id, x_obs, cond,
            n_samples=2, batch_size=2, steps=2, method="sde", resampling=0,
            merged_kwargs={}, rng=jax.random.PRNGKey(0), verbose=False,
            x_obs_for_extras=x_obs, theta_true=None,
        )
