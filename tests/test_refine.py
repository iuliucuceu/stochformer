"""Tests for the post-hoc refinement harness (IS-reweight + MCMC-refine)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


def _setup(tmp):
    """Tiny θ=13 (no-glitch) obs + central Wishart loglik (generic over refine)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from simreturn.core.metadata import (
        SimulationMetadata, FreqGrid, NoiseConfig, GalaxyConfig, PreprocessingConfig,
    )
    from simreturn.core.parameters import default_schema
    from simreturn.simulator.templates import make_noise_signal_models
    from simreturn.simulator.simulate import build_simulator_context, simulate_batch_jax
    from simreturn.reference.wishart import build_reference_loglikelihood

    md = SimulationMetadata(
        schema=default_schema("spline"),
        freq=FreqGrid(3e-5, 2.9e-2, n_fine=2000, n_cg=20, t_obs_seconds=1e6),
        channels="XYZ", noise=NoiseConfig(kind="spline"), galaxy=GalaxyConfig(),
        preprocessing=PreprocessingConfig(n_bootstrap=16),
    )
    root = Path(tmp)
    models = make_noise_signal_models(md, orbits_root=root)
    ctx = build_simulator_context(models, md)
    th = ((np.array(md.schema.low) + np.array(md.schema.high)) / 2).astype(np.float32)
    x = np.asarray(simulate_batch_jax(__import__("jax").random.PRNGKey(3), th[None, :], ctx))[0].astype(np.complex128)
    loglik, _ = build_reference_loglikelihood(md, orbits_root=root)
    return md.schema, loglik, x, th


def test_importance_reweight():
    pytest.importorskip("backgrounds")
    from simreturn.inference.refine import importance_reweight
    with tempfile.TemporaryDirectory() as tmp:
        schema, loglik, x, th = _setup(tmp)
        rng = np.random.default_rng(0)
        lo, hi = np.array(schema.low), np.array(schema.high)
        width = 0.2 * (hi - lo)
        i = schema.index_of("log_Agal")
        # proposal: broad, but OFFSET high in log_Agal (still covers the truth)
        centre = th.astype(np.float64).copy()
        centre[i] += 0.5 * width[i]
        samples = (centre[None, :] + rng.normal(size=(1500, schema.theta_dim)) * width).astype(np.float64)
        samples = np.clip(samples, lo + 1e-6, hi - 1e-6)
        res = importance_reweight(samples, loglik, schema, x, n_resample=600, seed=1,
                                  use_kde=True)
        assert res.mode == "is"
        assert res.report["proposal"] == "kde"
        assert 0.0 < res.report["ess_frac"] <= 1.0
        assert np.isfinite(res.report["log_evidence"])
        assert res.posterior.theta.shape == (600, schema.theta_dim)
        # reweighting must pull the offset galaxy amplitude back toward the truth
        assert abs(res.posterior.theta[:, i].mean() - th[i]) < abs(samples[:, i].mean() - th[i])


def _gaussian_target(schema):
    """A pure-jax isotropic-Gaussian log-likelihood centred in the prior box.

    Lets us exercise the IS math (log_q path) WITHOUT the backgrounds env or a
    trained model: it depends only on theta, ignores x_obs.
    """
    import jax.numpy as jnp

    lo, hi = np.array(schema.low, dtype=np.float64), np.array(schema.high, dtype=np.float64)
    mu = 0.5 * (lo + hi)
    sig = 0.05 * (hi - lo)
    mu_j, sig_j = jnp.asarray(mu), jnp.asarray(sig)

    def loglik(theta, x_obs):  # noqa: ARG001
        return -0.5 * jnp.sum(((theta - mu_j) / sig_j) ** 2)

    return loglik, mu, (hi - lo)


def test_importance_reweight_log_q_path():
    """Canonical NPE-IS: proposal density passed in as an explicit log_q array."""
    from simreturn.core.parameters import default_schema
    from simreturn.inference.refine import importance_reweight

    schema = default_schema("spline")
    d = schema.theta_dim
    lo, hi = np.array(schema.low), np.array(schema.high)
    loglik, mu, span = _gaussian_target(schema)

    rng = np.random.default_rng(0)
    qsig = 0.2 * span                              # broad proposal (covers the target)
    samples = np.clip(mu[None, :] + rng.normal(size=(3000, d)) * qsig, lo + 1e-6, hi - 1e-6)
    # exact proposal log-density q(theta) of these draws (a diagonal Gaussian)
    log_q = (-0.5 * np.sum(((samples - mu) / qsig) ** 2, axis=1)
             - np.sum(np.log(qsig)) - 0.5 * d * np.log(2 * np.pi))

    res = importance_reweight(samples, loglik, schema, np.zeros(1, dtype=np.float64),
                              log_q=log_q, n_resample=900, seed=1)
    assert res.mode == "is"
    assert res.report["proposal"] == "model-pf-ode"
    assert 0.0 < res.report["ess_frac"] <= 1.0
    assert np.isfinite(res.report["log_evidence"])
    assert res.posterior.theta.shape == (900, d)
    # the narrower target must shrink the spread vs the broad proposal
    assert res.posterior.theta[:, 0].std() < samples[:, 0].std()


def test_importance_reweight_log_q_constant_offset_is_invariant():
    """A constant added to log_q cancels in the self-normalised weights (ESS unchanged)."""
    from simreturn.core.parameters import default_schema
    from simreturn.inference.refine import importance_reweight

    schema = default_schema("spline")
    d = schema.theta_dim
    lo, hi = np.array(schema.low), np.array(schema.high)
    loglik, mu, span = _gaussian_target(schema)
    rng = np.random.default_rng(2)
    samples = np.clip(mu[None, :] + rng.normal(size=(1500, d)) * 0.2 * span, lo + 1e-6, hi - 1e-6)
    log_q = rng.normal(size=1500)
    r0 = importance_reweight(samples, loglik, schema, np.zeros(1), log_q=log_q, seed=0)
    r1 = importance_reweight(samples, loglik, schema, np.zeros(1), log_q=log_q + 12.34, seed=0)
    assert np.isclose(r0.report["ess"], r1.report["ess"], rtol=1e-9)
    # log-evidence shifts by exactly the offset (with our sign: -log_q -> -offset)
    assert np.isclose(r1.report["log_evidence"], r0.report["log_evidence"] - 12.34, atol=1e-6)


def test_importance_reweight_requires_a_proposal():
    """Neither log_q nor use_kde -> a loud error (never a silent KDE proxy)."""
    from simreturn.core.parameters import default_schema
    from simreturn.inference.refine import importance_reweight

    schema = default_schema("spline")
    loglik, mu, span = _gaussian_target(schema)
    samples = (mu[None, :] + np.zeros((10, schema.theta_dim))).astype(np.float64)
    with pytest.raises(ValueError, match="no proposal density"):
        importance_reweight(samples, loglik, schema, np.zeros(1))


def test_mcmc_refine():
    pytest.importorskip("backgrounds")
    pytest.importorskip("eryn")
    from simreturn.inference.refine import mcmc_refine
    with tempfile.TemporaryDirectory() as tmp:
        schema, loglik, x, th = _setup(tmp)
        rng = np.random.default_rng(0)
        lo, hi = np.array(schema.low), np.array(schema.high)
        samples = (th[None, :] + rng.normal(size=(400, schema.theta_dim)) * 0.1 * (hi - lo)).astype(np.float64)
        samples = np.clip(samples, lo + 1e-6, hi - 1e-6)
        res = mcmc_refine(samples, loglik, schema, x, n_walkers=32, n_steps=60, burn_in=10,
                          n_temps=1, seed=0, progress=False)
        assert res.mode == "mcmc"
        assert res.posterior.theta.shape[0] == 32 * 60
        assert np.all(np.isfinite(res.posterior.theta))
        assert res.posterior.source == "simformer-MCMC-refine"
