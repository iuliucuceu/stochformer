"""Prior sampling / log-prob over a ParameterSchema (numpy + scipy.special).

Kept env-neutral (numpy, scipy, stdlib) so it loads in both the backgrounds env
and the simformer env.

Three prior kinds are supported:

  - ``"uniform"``      : U[low, high].
  - ``"log_uniform"``  : the bounds are already the log-space range, so the
    draw is uniform in the stored coordinate (this pipeline stores log10 beta,
    log10 Omega, ... directly in theta).
  - ``"normal"``       : N(loc, scale^2) TRUNCATED to [low, high], used by the
    per-block level deviations and the per-link noise groups. Sampling uses the
    inverse CDF, so the RNG stream consumes exactly one uniform per value per
    parameter, the same stream-length contract the uniform branch has. The
    offline writer's fast-forward resume (one `sample_prior` call replaying the
    skipped draws) depends on it; rejection sampling would break it.

`sample_prior` draws column by column (all `n` values of one parameter, then
the next); the chunked diagnostics sweeps rely on that order.
"""

from __future__ import annotations

import numpy as np

from .parameters import ParameterSchema, ParameterSpec


_LOG_SQRT_2PI: float = 0.5 * float(np.log(2.0 * np.pi))


def _normal_cdf(x: np.ndarray | float) -> np.ndarray:
    """Standard-normal CDF. `scipy.special.ndtr` when available, else erf."""
    try:
        from scipy.special import ndtr
    except ImportError:  # pragma: no cover - scipy is present in both envs
        from math import erf, sqrt

        return np.vectorize(lambda v: 0.5 * (1.0 + erf(v / sqrt(2.0))))(x)
    return ndtr(x)


def _normal_ppf(u: np.ndarray) -> np.ndarray:
    """Standard-normal inverse CDF (probit)."""
    from scipy.special import ndtri  # scipy is present in both conda envs

    return ndtri(u)


def _truncated_normal_bounds(spec: ParameterSpec) -> tuple[float, float]:
    """`(Phi(z_low), Phi(z_high))` for a normal spec's truncation."""
    z_lo = (float(spec.low) - float(spec.loc)) / float(spec.scale)
    z_hi = (float(spec.high) - float(spec.loc)) / float(spec.scale)
    return float(_normal_cdf(z_lo)), float(_normal_cdf(z_hi))


def sample_prior(schema: ParameterSchema, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw `n` independent samples from the prior implied by the schema.

    Returns float32 array of shape (n, schema.theta_dim). Uniform and
    log_uniform specs sample uniformly between low/high in the stored
    coordinate (for log_uniform the bounds are already log10 values); normal
    specs sample the truncated Gaussian by inverse CDF from one uniform per
    value.
    """
    d = schema.theta_dim
    out = np.empty((n, d), dtype=np.float32)
    for j, spec in enumerate(schema.specs):
        if spec.prior in ("uniform", "log_uniform"):
            # bounds interpreted in the stored (possibly log) coordinate.
            out[:, j] = rng.uniform(spec.low, spec.high, size=n)
        elif spec.prior == "normal":
            p_lo, p_hi = _truncated_normal_bounds(spec)
            u = rng.uniform(0.0, 1.0, size=n)
            z = _normal_ppf(p_lo + u * (p_hi - p_lo))
            out[:, j] = np.clip(
                float(spec.loc) + float(spec.scale) * z, spec.low, spec.high
            )
        else:
            raise ValueError(f"Unsupported prior kind {spec.prior!r} for {spec.name!r}")
    return out


def prior_log_prob(schema: ParameterSchema, theta: np.ndarray) -> np.ndarray:
    """Element-wise log p(theta) under the schema prior.

    Returns -inf where any component is out of its bounds (which for a normal
    spec means outside its truncation). Shape: (theta.shape[0],).
    """
    theta = np.atleast_2d(theta)
    if theta.shape[-1] != schema.theta_dim:
        raise ValueError(f"theta has {theta.shape[-1]} dims, schema has {schema.theta_dim}")
    logp = np.zeros(theta.shape[0], dtype=np.float64)
    for j, spec in enumerate(schema.specs):
        lo, hi = spec.low, spec.high
        col = theta[:, j]
        out_of_bounds = (col < lo) | (col > hi)
        if spec.prior == "normal":
            p_lo, p_hi = _truncated_normal_bounds(spec)
            z = (col - float(spec.loc)) / float(spec.scale)
            logp = logp + (
                -0.5 * z * z
                - np.log(float(spec.scale))
                - _LOG_SQRT_2PI
                - np.log(p_hi - p_lo)
            )
        else:
            # uniform and log_uniform (with bounds interpreted in the
            # sample-space) both contribute -log(hi - lo) per dimension.
            logp = logp - np.log(hi - lo)
        logp = np.where(out_of_bounds, -np.inf, logp)
    return logp


def unit_cube_to_theta(schema: ParameterSchema, u: np.ndarray) -> np.ndarray:
    """Inverse-CDF prior transform: `u in [0,1]^d` -> theta, per schema spec.

    This is the nested-sampling `prior_transform`. It is NOT the same as the
    affine `low + u*(high-low)` map once a non-uniform spec is in the schema:
    for a normal spec it maps through the truncated Gaussian's inverse CDF, so
    the sampler explores the actual prior rather than a box that merely shares
    its support.
    """
    u = np.asarray(u, dtype=np.float64)
    if u.shape[-1] != schema.theta_dim:
        raise ValueError(f"u has {u.shape[-1]} dims, schema has {schema.theta_dim}")
    out = np.empty_like(u)
    for j, spec in enumerate(schema.specs):
        if spec.prior in ("uniform", "log_uniform"):
            out[..., j] = spec.low + u[..., j] * (spec.high - spec.low)
        elif spec.prior == "normal":
            p_lo, p_hi = _truncated_normal_bounds(spec)
            z = _normal_ppf(p_lo + u[..., j] * (p_hi - p_lo))
            out[..., j] = np.clip(
                float(spec.loc) + float(spec.scale) * z, spec.low, spec.high
            )
        else:
            raise ValueError(f"Unsupported prior kind {spec.prior!r} for {spec.name!r}")
    return out


def has_non_uniform_prior(schema: ParameterSchema) -> bool:
    """True when any spec's prior is not flat in its stored coordinate.

    Consumers that treat the prior as a box (eryn's `uniform_dist` container,
    dynesty's affine `prior_transform`, an IS proposal that assumes a flat
    prior) must branch on this rather than assume.
    """
    return any(s.prior == "normal" for s in schema.specs)


def prior_bounds_array(schema: ParameterSchema) -> np.ndarray:
    """(theta_dim, 2) array of [low, high] bounds, handy for samplers.

    For a normal spec these are the truncation bounds, so a bounded sampler
    (eryn's uniform proposals, the guided-flow trust region) stays inside the
    prior's actual support. The Gaussian SHAPE is not conveyed here: a
    likelihood-based sampler must add it to its target (`prior_log_prob`), or
    use a shaped prior as `reference/runners.py` does (a `truncnorm` per normal
    spec in eryn's prior container).
    """
    return np.asarray([(s.low, s.high) for s in schema.specs], dtype=np.float64)
