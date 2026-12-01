"""PAUSED (2026-11-06): post-hoc IS / MCMC refinement against a reference likelihood
(likelihood-correction thread); last used by runs 29-44 (2026-07, via
scripts/science_is_agreement.py and science_guided_is.py); known issues: none
recorded; resume: with inference/guided_flow.py. See DEPRECATED.md.

Post-hoc refinement of simformer posteriors against a reference likelihood.

One shared harness exposing BOTH modes:

  - IS-reweighting: proposal `q` = the simformer posterior; importance-weight
    against `likelihood × prior`; report ESS and weight degeneracy. The CANONICAL
    proposal (Dax et al. 2210.05686) is the network's OWN density q(theta|x),
    evaluated exactly via the probability-flow ODE and passed in as `log_q` (e.g.
    the `(n,)` array `inference.log_prob_posterior` returns, or a
    `PosteriorSamples.log_q`). A Gaussian-KDE over the draws is retained as an
    OPT-IN fallback (`use_kde=True`) for when an exact log_q is unavailable.
  - MCMC-refine: a short eryn chain on the reference likelihood, INITIALISED
    from the simformer draws (so it starts already near the typical set); report
    the integrated autocorrelation time and an ESS estimate.

Both share the interface

    refine(samples, log_likelihood, schema, x_obs, mode=...) -> RefinementResult

where `log_likelihood(theta, x_obs) -> log L` is any JAX-jittable reference
closure (e.g. the L1 explicit-glitch non-central Wishart; generic over
`reference/`). `samples` are PHYSICAL-unit posterior draws (e.g.
`PosteriorSamples.theta` from `inference.sample_posterior`), matching the units
the reference likelihood and `core.priors` expect.

Runs in the backgrounds env (it needs the reference likelihood + eryn); it
consumes simformer draws that were produced in the simformer env and handed over
on disk as a `PosteriorSamples` npz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..core.contracts import PosteriorSamples
from ..core.parameters import ParameterSchema
from ..core.priors import prior_log_prob


@dataclass
class RefinementResult:
    """Refined posterior + an efficiency report."""

    posterior: PosteriorSamples
    mode: str
    report: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Gaussian-KDE proposal density over the simformer draws
# ---------------------------------------------------------------------------

def kde_log_density(samples: np.ndarray, *, normalize: bool = True):
    """Return `log q(theta)` for a Gaussian-KDE fit to `samples` (n, d).

    The KDE is fit in a WHITENED frame (per-dim standardised) so wildly
    different parameter scales (log_Agal ~ −42 vs a spline coeff ~ 0) don't
    make the isotropic-bandwidth KDE degenerate. `normalize` keeps the proper
    log-density normalisation (so absolute log q is comparable across runs); it
    cancels in self-normalised IS either way.
    """
    from scipy.stats import gaussian_kde

    X = np.asarray(samples, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Xw = (X - mu) / sd
    kde = gaussian_kde(Xw.T)
    log_jac = float(np.sum(np.log(sd))) if normalize else 0.0

    def log_q(theta: np.ndarray) -> np.ndarray:
        th = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        thw = (th - mu) / sd
        return kde.logpdf(thw.T) - log_jac

    return log_q


# ---------------------------------------------------------------------------
# IS-reweighting
# ---------------------------------------------------------------------------

def _eval_loglike_batch(log_likelihood, thetas, x_obs):
    """Vectorised reference loglik over a batch of thetas (JAX, x_obs fixed)."""
    import jax
    import jax.numpy as jnp

    f = jax.jit(jax.vmap(log_likelihood, in_axes=(0, None)))
    return np.asarray(f(jnp.asarray(thetas, dtype=jnp.float64), jnp.asarray(x_obs)))


def importance_reweight(
    samples: np.ndarray,
    log_likelihood: Callable[[Any, Any], Any],
    schema: ParameterSchema,
    x_obs: np.ndarray,
    *,
    log_q: np.ndarray | None = None,
    use_kde: bool = False,
    source_label: str = "simformer-IS",
    n_resample: int | None = None,
    seed: int = 0,
    theta_true: np.ndarray | None = None,
) -> RefinementResult:
    """IS-reweight simformer draws against `likelihood × prior`.

    `w_i ∝ L(θ_i) π(θ_i) / q(θ_i)`. The proposal `q` comes from one of:

      - `log_q` (CANONICAL, default intent): a precomputed `(n,)` array of the
        network's exact proposal log-density on THESE draws (physical-θ units),
        e.g. the output of `inference.log_prob_posterior` (the
        probability-flow-ODE density) or `PosteriorSamples.log_q`. This is the
        Dax et al. 2210.05686 setup.
      - `use_kde=True`: a Gaussian-KDE over the draws (`kde_log_density`), the
        opt-in fallback for when an exact log_q is unavailable.

    Passing neither is an error (so a caller never silently gets the KDE proxy).
    A constant offset in `log_q` cancels in the self-normalised weights (ESS /
    resampling are unaffected); it only shifts the absolute `log_evidence`.

    Returns the weighted posterior (or a resample of `n_resample` draws) plus an
    efficiency report (ESS, ESS fraction, max normalised weight, log-evidence,
    and which proposal was used).
    """
    X = np.asarray(samples, dtype=np.float64)
    n = X.shape[0]
    if log_q is not None:
        log_q = np.asarray(log_q, dtype=np.float64).reshape(-1)
        if log_q.shape[0] != n:
            raise ValueError(
                f"log_q length {log_q.shape[0]} != n_samples {n}; it must be the "
                "proposal log-density of exactly these draws."
            )
        proposal = "model-pf-ode"
    elif use_kde:
        log_q = kde_log_density(X)(X)                    # (n,) Gaussian-KDE fallback
        proposal = "kde"
    else:
        raise ValueError(
            "importance_reweight: no proposal density. Pass log_q=<(n,) exact "
            "network log-density, e.g. PosteriorSamples.log_q> (canonical), or set "
            "use_kde=True for the Gaussian-KDE fallback."
        )
    log_prior = prior_log_prob(schema, X)               # (n,) -inf out of bounds
    log_like = _eval_loglike_batch(log_likelihood, X, x_obs)
    log_w = log_like + log_prior - log_q
    log_w = np.where(np.isfinite(log_w), log_w, -np.inf)
    m = np.max(log_w[np.isfinite(log_w)]) if np.any(np.isfinite(log_w)) else 0.0
    w = np.exp(log_w - m)
    w_sum = w.sum()
    if not np.isfinite(w_sum) or w_sum <= 0:
        raise RuntimeError("IS weights collapsed (all zero / non-finite).")
    w_norm = w / w_sum
    ess = float(1.0 / np.sum(w_norm ** 2))
    # log-evidence (up to the q normalisation): log mean_i (L π / q)
    log_evidence = float(m + np.log(w_sum) - np.log(n))

    rng = np.random.default_rng(seed)
    if n_resample is not None and n_resample > 0:
        idx = rng.choice(n, size=int(n_resample), p=w_norm)
        theta_out = X[idx]
        log_weights = None
    else:
        theta_out = X
        log_weights = log_w

    report = {
        "ess": ess,
        "ess_frac": ess / n,
        "n_input": int(n),
        "max_weight": float(np.max(w_norm)),
        "log_evidence": log_evidence,
        "n_finite_weights": int(np.sum(np.isfinite(log_w))),
        "proposal": proposal,
    }
    ps = PosteriorSamples(
        theta=theta_out.astype(np.float32), schema=schema, source=source_label,
        theta_true=(None if theta_true is None else np.asarray(theta_true, np.float32)),
        log_weights=(None if log_weights is None else log_weights.astype(np.float64)),
        extras={"refine_mode": "is", **report},
    )
    return RefinementResult(posterior=ps, mode="is", report=report)


# ---------------------------------------------------------------------------
# MCMC-refine (eryn seeded from simformer draws)
# ---------------------------------------------------------------------------

def mcmc_refine(
    samples: np.ndarray,
    log_likelihood: Callable[[Any, Any], Any],
    schema: ParameterSchema,
    x_obs: np.ndarray,
    *,
    n_walkers: int = 64,
    n_steps: int = 2000,
    burn_in: int = 200,
    n_temps: int = 1,
    seed: int = 0,
    source_label: str = "simformer-MCMC-refine",
    theta_true: np.ndarray | None = None,
    progress: bool = False,
) -> RefinementResult:
    """Short eryn chain on the reference likelihood, INITIALISED from `samples`.

    Walkers (per temperature) are seeded from a random subset of the simformer
    draws (clipped into the prior box), so the chain starts in the typical set
    and needs little burn-in. Reports the largest per-parameter integrated
    autocorrelation time and an ESS estimate (draws / that time); both are NaN
    when the estimate fails, which with eryn's dict-valued `get_autocorr_time`
    is every call.
    """
    if not hasattr(np, "in1d"):
        np.in1d = np.isin
    if not hasattr(np, "trapz"):
        np.trapz = np.trapezoid

    import jax
    import jax.numpy as jnp
    from eryn.ensemble import EnsembleSampler
    from eryn.prior import ProbDistContainer, uniform_dist

    from ..core.priors import prior_bounds_array

    ndim = schema.theta_dim
    bounds = prior_bounds_array(schema)
    X = np.asarray(samples, dtype=np.float64)
    rng = np.random.default_rng(seed)

    prior_dists = {i: uniform_dist(float(bounds[i, 0]), float(bounds[i, 1])) for i in range(ndim)}
    logprior = ProbDistContainer(prior_dists)

    # seed p0 from simformer draws (clipped into the prior box)
    lo, hi = bounds[:, 0], bounds[:, 1]
    Xc = np.clip(X, lo + 1e-9, hi - 1e-9)
    p0 = np.empty((n_temps, n_walkers, ndim))
    for t in range(n_temps):
        idx = rng.choice(Xc.shape[0], size=n_walkers, replace=Xc.shape[0] < n_walkers)
        p0[t] = Xc[idx]

    loglike_batch = jax.jit(jax.vmap(log_likelihood, in_axes=(0, None)))
    x_obs_j = jnp.asarray(x_obs)

    def vector_loglike(theta_arr):
        return np.asarray(loglike_batch(jnp.asarray(theta_arr), x_obs_j))

    sampler = EnsembleSampler(
        n_walkers, ndim, vector_loglike, logprior,
        tempering_kwargs={"ntemps": n_temps}, vectorize=True,
    )
    sampler.run_mcmc(p0, n_steps, burn=burn_in, progress=progress)
    chain = sampler.get_chain()["model_0"][:, 0, :, 0, :]   # (steps, walkers, ndim)
    theta = chain.reshape(-1, ndim)

    # integrated autocorrelation time + ESS estimate
    try:
        tau = sampler.get_autocorr_time(discard=0, tol=0)
        tau = np.asarray(tau).reshape(-1)
        ess = float(theta.shape[0] / max(np.nanmax(tau), 1.0))
    except Exception:
        tau = np.full(ndim, np.nan)
        ess = float("nan")

    report = {
        "n_walkers": int(n_walkers), "n_steps": int(n_steps), "burn_in": int(burn_in),
        "n_temps": int(n_temps), "ess": ess,
        "autocorr_time_max": float(np.nanmax(tau)) if np.any(np.isfinite(tau)) else float("nan"),
        "seeded_from": "simformer",
    }
    ps = PosteriorSamples(
        theta=theta.astype(np.float32), schema=schema, source=source_label,
        theta_true=(None if theta_true is None else np.asarray(theta_true, np.float32)),
        extras={"refine_mode": "mcmc", **report},
    )
    return RefinementResult(posterior=ps, mode="mcmc", report=report)


def refine(
    samples: np.ndarray,
    log_likelihood: Callable[[Any, Any], Any],
    schema: ParameterSchema,
    x_obs: np.ndarray,
    *,
    mode: str = "is",
    **kwargs: Any,
) -> RefinementResult:
    """Dispatch to `importance_reweight` (mode="is") or `mcmc_refine` (mode="mcmc")."""
    if mode == "is":
        return importance_reweight(samples, log_likelihood, schema, x_obs, **kwargs)
    if mode == "mcmc":
        return mcmc_refine(samples, log_likelihood, schema, x_obs, **kwargs)
    raise ValueError(f"mode must be 'is' or 'mcmc', got {mode!r}")
