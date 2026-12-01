"""Cosmological-SGWB power-law strain PSD (Omega_GW convention, backgrounds-exact).

A 2-parameter isotropic power law in the PHYSICAL Omega_GW convention, matching
`backgrounds.signal.sgwb_psd` so the spectral tilt is directly interpretable
(e.g. CBC inspirals: n_t = 2/3; cosmic strings: n_t ~ 0; slow-roll inflation:
n_t small):

    Omega_GW(f) = 10**log10_omega · (f_shift / f_ref)**n_t
    S_strain(f) = 3 H0^2 / (4 pi^2 f_shift^3) · Omega_GW(f)

with `f_shift = f + f_min_shift` (the backgrounds `fmin` regulariser, default
1e-5 Hz, avoids the f -> 0 divergence) and `H0_OVER_H = 3.24e-18 s^-1`
(100 km/s/Mpc). This is the SAME strain-PSD ("relative frequency shift", 1/Hz)
convention `backgrounds.signal.Galaxy.psd` uses, so the cosmo background reuses
the galaxy's isotropic TDI response (`simulator/noise.py::precompute_signal_response`):
the cosmo covariance is `signal_response_ref · S_cosmo(f)[:, None, None]`.

The two theta parameters are `(log10_omega_cosmo, n_t_cosmo)` (schema group
`cosmo`, see `core/parameters.py::cosmo_group`). The reference frequency `f_ref`
is a FIXED shape parameter on `core/metadata.py::CosmoConfig` (mirrors how the
galaxy's alpha / fr2 live on GalaxyConfig).

`tests/test_cosmo_psd.py` pins this to `backgrounds.signal.sgwb_psd` to machine
precision so the two never drift.
"""

from __future__ import annotations

from typing import Any

import numpy as np


# Hubble constant / h (100 km/s/Mpc) in s^-1; matches backgrounds.signal.H0_OVER_H.
H0_OVER_H: float = 3.24e-18

# Default reference frequency for the power law [Hz].
DEFAULT_F_REF: float = 1.0e-3
# Low-frequency shift regulariser [Hz]; matches backgrounds.signal.sgwb_psd `fmin`.
DEFAULT_F_MIN_SHIFT: float = 1.0e-5


def cosmo_psd_numpy(
    f: np.ndarray,
    log10_omega: float,
    n_t: float,
    f_ref: float = DEFAULT_F_REF,
    f_min_shift: float = DEFAULT_F_MIN_SHIFT,
) -> np.ndarray:
    """NumPy cold-path Omega_GW power-law strain PSD (== backgrounds sgwb_psd)."""
    f = np.asarray(f, dtype=np.float64)
    f_shift = f + f_min_shift
    h2_omega = (10.0 ** log10_omega) * (f_shift / f_ref) ** n_t
    return (3.0 * H0_OVER_H ** 2) * h2_omega / (4.0 * np.pi ** 2 * f_shift ** 3)


def cosmo_psd_jax(
    f: Any,
    log10_omega: Any,
    n_t: Any,
    f_ref: float = DEFAULT_F_REF,
    f_min_shift: float = DEFAULT_F_MIN_SHIFT,
) -> Any:
    """JAX hot-path Omega_GW power-law strain PSD (jit/vmap-friendly).

    `log10_omega` / `n_t` may be jax tracers (vmap over a batch axis); `f_ref`
    and `f_min_shift` are floats baked into the traced graph (fixed CosmoConfig
    shape params).
    """
    import jax.numpy as jnp

    f = jnp.asarray(f)
    # Promote to float64: 3 H0^2 ~ 3e-35 and the f^-3 factor span a huge dynamic
    # range; float32 underflows (same hazard as the galaxy amplitude).
    log10_omega = jnp.asarray(log10_omega, dtype=jnp.float64)
    n_t = jnp.asarray(n_t, dtype=jnp.float64)
    f_shift = f.astype(jnp.float64) + f_min_shift
    h2_omega = jnp.power(10.0, log10_omega) * jnp.power(f_shift / f_ref, n_t)
    return (3.0 * H0_OVER_H ** 2) * h2_omega / (4.0 * jnp.pi ** 2 * f_shift ** 3)


def cosmo_psd_from_theta_jax(
    f: Any,
    theta_cosmo: Any,
    f_ref: float = DEFAULT_F_REF,
    f_min_shift: float = DEFAULT_F_MIN_SHIFT,
) -> Any:
    """Hot-path convenience: `theta_cosmo = (log10_omega_cosmo, n_t_cosmo)`.

    `(log10_omega, n_t) = theta_cosmo`; `f_ref` / `f_min_shift` come from the
    simulator context (CosmoConfig), not theta.
    """
    import jax.numpy as jnp

    theta = jnp.asarray(theta_cosmo, dtype=jnp.float64)
    log10_omega = theta[..., 0]
    n_t = theta[..., 1]
    return cosmo_psd_jax(f, log10_omega, n_t, f_ref=f_ref, f_min_shift=f_min_shift)
