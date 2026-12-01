"""Cornish-Robson galactic-confusion PSD (backgrounds-exact functional form).

Formula (matches `backgrounds.signal.Galaxy.psd`, see signal.py:604):

    S_gal(f; log_A, log_fr1, log_frk, α, fr2)
      = 10^log_A · f^(-7/3) · exp(-(f / 10^log_fr1)^α)
        · 0.5 · (1 + tanh(-(f - 10^log_frk) / fr2))

The 3 theta parameters (log_A, log_fr1, log_frk) are the schema's "galactic"
group. The 2 shape parameters (α, fr2) are NOT free: they come from
`GalaxyConfig.alpha` / `GalaxyConfig.fr2` at context-build time, with
backgrounds SNR=7 defaults. Callers that need different shape
characteristics (different SNR lookup, custom values) set those on the
config without touching theta.

Two evaluators are provided:

- `cornish_robson_psd_numpy(f, A, fr1, frk, alpha, fr2)`: cold-path,
  callable from reference-posterior code, plotting, sanity checks.
- `cornish_robson_psd_jax(f, A, fr1, frk, alpha, fr2)`: jit/vmap-friendly,
  called from the simulator hot path.

Both accept **linear-space** amplitudes A, fr1, frk so the caller decides
whether they come from `10 ** log_A` etc. or from another source.
"""

from __future__ import annotations

from typing import Any

import numpy as np


# Default shape parameters if the caller doesn't override. Values match
# `backgrounds.signal.Galaxy(snr=7)` lookup (backgrounds/signal.py:409).
# Provided here only as a convenience for callers that want to call the
# physics functions without a full GalaxyConfig; the simulator + reference
# posterior both read α and fr2 from GalaxyConfig.
DEFAULT_ALPHA: float = 1.56
DEFAULT_FR2: float = 6.7e-4


def cornish_robson_psd_numpy(
    f: np.ndarray,
    A: float,
    fr1: float,
    frk: float,
    alpha: float = DEFAULT_ALPHA,
    fr2: float = DEFAULT_FR2,
) -> np.ndarray:
    """NumPy path; identical math to the JAX version for cold-path callers."""
    f = np.asarray(f, dtype=np.float64)
    pow_term = A * f ** (-7.0 / 3.0)
    exp_term = np.exp(-((f / fr1) ** alpha))
    tanh_term = 0.5 * (1.0 + np.tanh(-(f - frk) / fr2))
    return pow_term * exp_term * tanh_term


def cornish_robson_psd_jax(
    f: Any,
    A: Any,
    fr1: Any,
    frk: Any,
    alpha: float = DEFAULT_ALPHA,
    fr2: float = DEFAULT_FR2,
) -> Any:
    """JAX path (jit/vmap-friendly). Matches backgrounds.signal.Galaxy.psd.

    `alpha` and `fr2` are floats baked into the traced graph (they come from
    the fixed `GalaxyConfig` at ctx-build time); (A, fr1, frk) can be jax
    tracers so vmap over a batch axis works.
    """
    import jax.numpy as jnp

    f = jnp.asarray(f)
    pow_term = A * f ** (-7.0 / 3.0)
    exp_term = jnp.exp(-((f / fr1) ** alpha))
    tanh_term = 0.5 * (1.0 + jnp.tanh(-(f - frk) / fr2))
    return pow_term * exp_term * tanh_term


def galactic_psd_from_theta_jax(
    f: Any,
    theta_galactic: Any,
    alpha: float = DEFAULT_ALPHA,
    fr2: float = DEFAULT_FR2,
) -> Any:
    """Hot-path convenience: theta_galactic = (log_A, log_fr1, log_frk).

    Exponentiates the three parameters and forwards to the JAX CR. (α, fr2)
    come from the simulator context, not theta.
    """
    import jax.numpy as jnp

    # Promote theta to float64 before exponentiating: log_A ~ -42 for the
    # galactic amplitude puts 10**log_A ~ 1e-42, below the float32 min-normal
    # (~1.2e-38). A float32 input silently underflows to A=0 and the galaxy
    # disappears from C(theta); the hot-path simulator and the eryn loglik
    # already coerce to float64 themselves, but the bare fiducial_theta(...)
    # array is float32, so cold-path callers can hit this. x64 must be
    # enabled for the promotion to stick.
    theta = jnp.asarray(theta_galactic, dtype=jnp.float64)
    log_A = theta[..., 0]
    log_fr1 = theta[..., 1]
    log_frk = theta[..., 2]
    A = jnp.power(10.0, log_A)
    fr1 = jnp.power(10.0, log_fr1)
    frk = jnp.power(10.0, log_frk)
    return cornish_robson_psd_jax(f, A, fr1, frk, alpha=alpha, fr2=fr2)
