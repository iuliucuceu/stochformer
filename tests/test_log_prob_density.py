"""Exact probability-flow-ODE proposal density (inference.log_prob_posterior).

Validates the canonical NPE-IS proposal q(theta|x) end-to-end: the DSM path reuses
scoresbibm's own AllConditionalScoreModel.log_prob (conditional CNF over the theta
subspace), and the FM/dual path mirrors `_init_cns` with the velocity probability-flow
ODE. Both run through the same `log_prob_posterior` dispatch + the
z-scored-latent -> physical-theta Jacobian conversion.

Heavy (trains tiny models, then ODE log-density passes) -> GPU node. Reuses the
fabricate+train helpers from test_fm_dual_sampling_e2e to avoid duplicating setup.
The model-FREE IS math (the log_q reweighting path) is covered on CPU in
tests/test_refine.py; the contract round-trip in tests/test_contracts.py.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

# trains tiny models -> heavy: run with the gpu set.
pytestmark = pytest.mark.gpu


def _train_x_channel(tmp, *, objective, path_kind, score_param):
    """Tiny X-channel DSM/FM model via the shared e2e fabricate+train helpers."""
    from tests.test_fm_dual_sampling_e2e import _fabricate_run, _train_cfg

    from simreturn.core import default_schema
    from simreturn.data import OfflineShardReader
    from simreturn.training import train
    from simreturn.training.config import SamplerConfig
    from simreturn.training.checkpoint import load_checkpoint

    n_cg = 64
    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    root, md, ref = _fabricate_run(tmp, schema, n_cg)
    reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
    cfg = _train_cfg(
        root, objective=objective, path_kind=path_kind,
        score_parameterization=score_param,
        sampler=SamplerConfig(method="ode", num_steps=20, batch_size=16),
    )
    train(cfg, reader, md, ref_log_psd=ref)
    ckpt = load_checkpoint(root / "ckpt" / "checkpoint_final.pkl")
    x_obs = (np.linspace(-41, -40, n_cg)
             + 0.1 * np.random.default_rng(1).standard_normal(n_cg)).astype(np.float32)
    return ckpt, x_obs, schema


def test_log_prob_posterior_dsm():
    """DSM (score_sde): log q is finite, shaped (N,), deterministic, non-degenerate,
    and discriminative (the model's own draws beat prior-edge points)."""
    from simreturn.inference.sampling import sample_posterior
    from simreturn.inference.log_prob import log_prob_posterior
    from simreturn.core import sample_prior

    with tempfile.TemporaryDirectory() as tmp:
        ckpt, x_obs, schema = _train_x_channel(
            tmp, objective="dsm", path_kind="vp_equiv", score_param="denoiser")
        ps = sample_posterior(ckpt, x_obs, n_samples=64, rng=jax.random.PRNGKey(3))

        log_q = log_prob_posterior(ckpt, ps.theta, x_obs, num_steps=40)
        assert log_q.shape == (64,)
        assert np.all(np.isfinite(log_q))
        # deterministic (the PF-ODE density is not stochastic)
        log_q2 = log_prob_posterior(ckpt, ps.theta, x_obs, num_steps=40)
        np.testing.assert_allclose(log_q, log_q2, rtol=1e-5, atol=1e-4)
        # non-degenerate: a real conditional density varies across the draws
        assert np.std(log_q) > 0

        # discriminative smoke: a correct proposal density must drop OUTSIDE the
        # learned support. NB it must NOT be asked to rank the model's own draws
        # above an IN-support point: this fixture's x is independent of theta, so
        # the posterior ~ the prior and there is no in-support structure to detect
        # at any training budget. But points pushed several prior-widths BEYOND the
        # bounds (normalised |theta| >> 1) must be lower-density than the typical
        # set regardless.
        lo, hi = np.array(schema.low), np.array(schema.high)
        far = np.broadcast_to(hi + 3.0 * (hi - lo), ps.theta.shape).astype(np.float64)
        log_q_far = log_prob_posterior(ckpt, far, x_obs, num_steps=40)
        assert np.mean(log_q) > np.mean(log_q_far), (np.mean(log_q), np.mean(log_q_far))


def test_log_prob_posterior_fm_velocity_smoke():
    """FM-velocity (velocity_ode, EXPERIMENTAL): the dispatch + velocity-ODE CNF run
    end-to-end and return finite, shaped, deterministic log q."""
    from simreturn.inference.sampling import sample_posterior
    from simreturn.inference.log_prob import log_prob_posterior

    with tempfile.TemporaryDirectory() as tmp:
        ckpt, x_obs, schema = _train_x_channel(
            tmp, objective="fm_velocity", path_kind="ot", score_param="denoiser")
        ps = sample_posterior(ckpt, x_obs, n_samples=24, rng=jax.random.PRNGKey(5))
        log_q = log_prob_posterior(ckpt, ps.theta, x_obs, num_steps=40)
        assert log_q.shape == (24,)
        assert np.all(np.isfinite(log_q))
        log_q2 = log_prob_posterior(ckpt, ps.theta, x_obs, num_steps=40)
        np.testing.assert_allclose(log_q, log_q2, rtol=1e-5, atol=1e-4)
