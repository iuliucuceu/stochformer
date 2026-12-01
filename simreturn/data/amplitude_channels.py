"""The 6 stored amplitude channels: `asinh` of the whitened Fourier amplitudes.

Env-neutral (numpy + stdlib).

```
z~_k = L_ref(f_k)^{-1} z_k                              (fine grid)
stored: asinh(Re z~_i), asinh(Im z~_i),  i = 0, 1, 2     6 channels, float16
```

Channel order is COMPONENT-MAJOR with `Re` before `Im`
(`Re0, Im0, Re1, Im1, Re2, Im2`), matching the existing band convention that
keeps the real and imaginary halves of one complex quantity adjacent so a
per-band slice is contiguous (cf. `whitening.BAND_PERMUTATION`).

**Why `asinh` and not a log or a floor.** Three properties, and the first two are
properties of `asinh` alone rather than of the whitener:

* **It replaces the entire scale apparatus.** The whitened diagonal `M_kk` spans
  many decades over the prior, but an AMPLITUDE carries `M^{1/2}`, so it spans
  *half* that: `max |z~|` over the prior is about 2.1e3 on the default grid, so
  `asinh(2.1e3) = 8.35` (`MEASURED_ASINH_MAX`) against a float16 max of 65504:
  raw `z~` is already safe and `asinh(z~)` is trivially safe. Contrast the pooled
  block's derived channels, where `tr ~ M`, `I2 ~ M^2`, `det ~ M^3` inherit 1x, 2x
  and 3x the diagonal's dex range (which is why they are stored as scale-free
  ratios, `data/physics_channels.py`). **The overflow problem is created by
  forming the outer product**, not by the dynamic range as such.
* **No floor, no clip.** The pooled block's diagonal floor
  (`whitening.SEGMENTED_DIAG_FLOOR`) exists to bound `log10` of a near-zero
  whitened diagonal. `asinh` is finite at 0, monotone and odd, so there is
  nothing to floor and no clip to justify. This applies to the amplitude block
  ONLY: the pooled block is still stored, and its floor still applies.
* **The float16 relative precision is NOT flat**, which matters for any
  round-trip test. With `a = asinh(z)`, `dz/z = a coth(a) . eps_f16` and
  `eps_f16 = 2^-11`, so the relative error grows linearly in `a`: 4.9e-4 near
  zero, and `8.35 x 4.88e-4 = 4.1e-3` at `MEASURED_ASINH_MAX`. A test written to
  a flat 2e-3 budget passes or fails depending on where the drawn values happen
  to land between float16 grid points: flaky, not a check. Use
  `amplitude_roundtrip_budget`.

Subnormals: values below float16's smallest normal, 6.1e-5, are stored as
subnormals. A real part with variance `M_kk / 2` lands there with probability
about `2 x 6.1e-5 / sqrt(pi M_kk)`, so they are most frequent at the SMALLEST
`M_kk`. They are harmless: float16 subnormals reach down to 6e-8 and
`asinh(x) = x` there, so these are near-zero amplitudes stored with a few bits
of mantissa, and a near-zero amplitude carries essentially no information
because the Gaussian score is flat there.
"""

from __future__ import annotations

import numpy as np


N_AMPLITUDE_CHANNELS: int = 6

# float16 unit roundoff: the mantissa has 10 explicit bits, so eps = 2^-11.
FLOAT16_EPS: float = 2.0 ** -11
FLOAT16_MAX: float = 65504.0

# max asinh|z~| over the prior on the default grid (max |z~| about 2.1e3): the
# reference point of `amplitude_roundtrip_budget` and of
# `tests/test_amplitude_layout.py`. No data is checked against it;
# `store_amplitude6` raises only at the storage dtype's maximum.
MEASURED_ASINH_MAX: float = 8.35


def to_amplitude6(z_tilde: np.ndarray) -> np.ndarray:
    """`(..., n, 3)` complex whitened amplitudes -> `(..., 6, n)` float64.

    `asinh` of the real and imaginary parts, component-major. Returned as
    float64; the caller casts to the storage dtype (float16 for the shard).
    """
    z = np.asarray(z_tilde)
    if z.shape[-1] != 3:
        raise ValueError(f"z_tilde must have shape (..., n, 3); got {z.shape}")
    n = z.shape[-2]
    leading = z.shape[:-2]
    out = np.empty(leading + (N_AMPLITUDE_CHANNELS, n), dtype=np.float64)
    for i in range(3):
        out[..., 2 * i, :] = np.arcsinh(np.real(z[..., i]))
        out[..., 2 * i + 1, :] = np.arcsinh(np.imag(z[..., i]))
    return out


def from_amplitude6(u: np.ndarray) -> np.ndarray:
    """Exact inverse of `to_amplitude6` (up to the storage dtype's precision)."""
    u = np.asarray(u, dtype=np.float64)
    if u.shape[-2] != N_AMPLITUDE_CHANNELS:
        raise ValueError(f"u must have shape (..., 6, n); got {u.shape}")
    n = u.shape[-1]
    leading = u.shape[:-2]
    z = np.empty(leading + (n, 3), dtype=np.complex128)
    for i in range(3):
        z[..., i] = np.sinh(u[..., 2 * i, :]) + 1j * np.sinh(u[..., 2 * i + 1, :])
    return z


def amplitude_roundtrip_budget(z_tilde: np.ndarray) -> np.ndarray:
    """Analytic float16 round-trip budget for `|z~|`, elementwise.

    `dz/z = a coth(a) . eps_f16` with `a = asinh(|z|)`. Returned as an ABSOLUTE
    tolerance on each component so a test can compare directly:

        |sinh(f16(asinh(x))) - x|  <=  |x| . a coth(a) . eps_f16

    At `a -> 0` the factor `a coth(a) -> 1`, giving the flat `eps_f16`; at
    `a = MEASURED_ASINH_MAX = 8.35` it is 8.35, i.e. 4.1e-3 relative. A flat 2e-3
    budget is exceeded above `|z| ~ 30`.
    """
    x = np.abs(np.asarray(z_tilde, dtype=np.float64))
    a = np.arcsinh(x)
    # a * coth(a), with the a -> 0 limit of 1 handled explicitly.
    factor = np.where(a > 1e-12, a / np.tanh(np.where(a > 1e-12, a, 1.0)), 1.0)
    return x * factor * FLOAT16_EPS


def store_amplitude6(z_tilde: np.ndarray, dtype=np.float16) -> np.ndarray:
    """`to_amplitude6` cast to the storage dtype, with the saturation check.

    Raises rather than returning `inf`: a saturated amplitude channel is a
    physics-level failure (the whitener or the band has moved), so storage
    allows exactly zero saturations and zero non-finite values.
    """
    u = to_amplitude6(z_tilde)
    if not np.isfinite(u).all():
        raise FloatingPointError(
            "non-finite value in the amplitude channels before storage: "
            f"{int((~np.isfinite(u)).sum())} of {u.size}"
        )
    info_max = float(np.finfo(dtype).max)
    if np.abs(u).max() >= info_max:
        raise FloatingPointError(
            f"amplitude channel saturates {np.dtype(dtype).name}: "
            f"max |asinh(z~)| = {np.abs(u).max():.4g} >= {info_max:.4g}. "
            "[measured] the prior gives 8.35, so this means the whitener, the "
            "band or the diagonal floor has changed."
        )
    return u.astype(dtype)


def amplitude_channel_labels() -> tuple[str, ...]:
    """Human labels in stored order, for plots and the checks summary."""
    return tuple(
        f"asinh({part} z~_{i})" for i in range(3) for part in ("Re", "Im")
    )
