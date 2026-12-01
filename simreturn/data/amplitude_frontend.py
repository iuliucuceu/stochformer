"""The fixed, parameter-free front end for the amplitude branch.

Env-neutral numpy. Computed **inside the embedder from the 6 stored channels**, so
it costs zero storage and has no parameters; this module is the reference
implementation, used by the cold-path checks and by the embedder's parity test.
The JAX mirror lives with the embedder (`embedding/segment_amplitude.py`).

```
 0- 5  asinh(Re z~_i), asinh(Im z~_i)                       6   raw amplitude (stored)
    6  log10 tr                                             1   the ONE scale channel
 7- 9  |z~_i|^2 / tr                                        3   on the simplex
10-15  arg(z~_i z~_j*) as (cos, sin), i<j                   6   relative phases
16-18  z~^H B~_k z~ / tr,  k = oms, tm, signal              3   TDI component basis
19-24  |t~_m^H z~|^2 / tr, 6 MOSAs                          6   glitch power
   25  null-mode projection |v^H z~|^2 / tr                  1   see below
26-37  (t~_m^H z~_{k+1})(t~_m^H z~_k)* / |.| as (cos, sin) 12   TAU-COHERENT
38-43  (z~_{i,k+1} z~*_{i,k}) / |.| as (cos, sin)           6   tau-coherent, raw
   44  log10 f_k                                            1   position
   45  log10(lambda_min/lambda_max)                          1   null-validity
```

**Why `tr` is the scale channel and not the individual diagonals.** `tr` is a sum
of three exponentials, so `P(tr < x) ~ x^3/6` for small `x` against `P ~ x` for one
diagonal. At `x = 1e-6` (the pooled block's floor coefficient,
`whitening.SEGMENTED_DIAG_FLOOR`) that is ~1.7e-19 instead of 1e-6, so **the heavy
left tail that forces the diagonal floor does not occur** for `tr`. The other
power channels (7-9, 16-25) are ratios to `tr` in `[0, 1]`; the phase channels
are unit-modulus (cos, sin) pairs.

**Why the relative phases are stored as (cos, sin) rather than (Re, Im).** At
`N_j = 1` the coherence moduli are identically 1, so only the phases carry
content; storing `(Re, Im)` of a unit-modulus number would waste half the channels
encoding a constraint.

**The cross-bin statistic, which is the reason the amplitude branch exists.** With
`z~_k = n_k + a m_k e^{-2 pi i f_k tau}`,

    (t~^H z~_{k+1})(t~^H z~_k)*  ~  a^2 |m|^2 exp(-2 pi i tau / T_chunk)

whose argument is constant in `k` and wraps exactly once as `tau` runs over the
chunk, so it encodes `tau` unambiguously within one chunk length. The periodogram
cannot represent this at all: the common phase cancels in the outer product, so
`E[S] = C + mu mu^H` is *exactly* tau-independent. And a conv net cannot learn it
either: it is a product of values at two different frequencies, a multiplicative
interaction that convolution plus a pointwise nonlinearity does not form. Hence
the fixed front end.

Two corrections, both small, which set the tolerance of the tau recovery
(`tests/test_amplitude_frontend.py::TestG14CrossBinTau`) rather than the
mechanism:

* the shapelet's own residual phase after pulling out `e^{-i omega tau}` is
  `2 arctan(1/(beta omega))`, drifting by up to `df/f` rad per bin (maximised at
  `beta omega = 1`): 0.50 rad at `f_min`, 0.035 at 1 mHz, 0.0012 at `f_max` with
  8 h chunks;
* TDI 2.0's `8 T_arm = 66.7 s` group delay adds a CONSTANT ramp of 0.0146 rad/bin
  (8 h chunks), so the statistic recovers `tau + 66.7 s`. Subtract it explicitly;
  do not absorb it into a tolerance.

**Two NaN sites.** The power channels (7-9, 16-25) divide by `tr` and the phase
channels (10-15, 26-43) divide by a modulus. On a DROPPED segment `presence = 0`
zeroes the data, so `z~ = 0` exactly, `tr = 0`, and `log10 tr = -inf`,
`|z~_i|^2/tr = 0/0`, `arg(0)` undefined. Separately, channels 26 to 43 reference
`z~_{k+1}`, so the **last bin of each chunk** has no partner and must not wrap
into the next chunk. Both are handled explicitly here and tested
(`tests/test_amplitude_frontend.py::TestG15Finiteness`): an absent bin yields
exactly zero in every channel, and the last bin's cross-bin channels are exactly
zero.
"""

from __future__ import annotations

import numpy as np

from .physics_channels import PhysicsChannelBasis


N_FRONTEND_CHANNELS: int = 46

# Channel block boundaries, for slicing and for plot labels.
CH_ASINH = slice(0, 6)
CH_LOG_TR = 6
CH_POWER_SIMPLEX = slice(7, 10)
CH_REL_PHASE = slice(10, 16)
CH_COMPONENT = slice(16, 19)
CH_MOSA_POWER = slice(19, 25)
CH_NULL_POWER = 25
CH_MOSA_CROSSBIN = slice(26, 38)
CH_RAW_CROSSBIN = slice(38, 44)
CH_LOG_F = 44
CH_NULL_VALIDITY = 45

_EPS: float = 1e-100
_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (1, 2))

# TDI 2.0 group delay: the cross-bin statistic recovers `tau + 8 T_arm`.
# `T_arm = L/c = 2.5e9 / 299792458`. Exposed so callers and tests subtract it
# explicitly.
TDI2_GROUP_DELAY_SECONDS: float = 8.0 * 2.5e9 / 299792458.0


def frontend_channels(
    z_tilde: np.ndarray,
    basis: PhysicsChannelBasis,
    *,
    present: np.ndarray | None = None,
) -> np.ndarray:
    """`(..., n, 3)` whitened amplitudes -> `(..., 46, n)` float64.

    `present` is an optional `(...,)` boolean per-SEGMENT flag (broadcast over
    bins). It is belt-and-braces: an absent segment already has `z~ = 0` and the
    `tr > 0` mask handles it, but passing the flag makes the intent explicit and
    lets a caller zero a segment whose data was not actually zeroed.

    The cross-bin channels compare bin `k` with `k + 1` **within this array
    only**: the caller must pass one chunk at a time (or a leading axis of
    chunks), never a flattened concatenation, or the statistic would wrap across
    a chunk boundary.
    """
    z = np.asarray(z_tilde)
    if z.shape[-1] != 3:
        raise ValueError(f"z_tilde must have shape (..., n, 3); got {z.shape}")
    n = z.shape[-2]
    if n != basis.n_bins:
        raise ValueError(f"z_tilde has {n} bins, basis has {basis.n_bins}")
    leading = z.shape[:-2]
    out = np.zeros(leading + (N_FRONTEND_CHANNELS, n), dtype=np.float64)

    p2 = np.abs(z) ** 2                                   # (..., n, 3)
    tr = p2.sum(axis=-1)                                  # (..., n)
    ok = tr > 0.0
    inv_tr = np.where(ok, 1.0 / np.maximum(tr, _EPS), 0.0)

    # 0-5 the stored channels themselves
    for i in range(3):
        out[..., 2 * i, :] = np.where(ok, np.arcsinh(np.real(z[..., i])), 0.0)
        out[..., 2 * i + 1, :] = np.where(ok, np.arcsinh(np.imag(z[..., i])), 0.0)

    # 6 the ONE scale channel
    out[..., CH_LOG_TR, :] = np.where(ok, np.log10(np.maximum(tr, _EPS)), 0.0)

    # 7-9 power on the simplex
    for i in range(3):
        out[..., 7 + i, :] = p2[..., i] * inv_tr

    # 10-15 relative phases as (cos, sin) of arg(z_i z_j*)
    for k, (i, j) in enumerate(_PAIRS):
        c = z[..., i] * np.conjugate(z[..., j])
        mag = np.abs(c)
        good = mag > 0.0
        inv = np.where(good, 1.0 / np.maximum(mag, _EPS), 0.0)
        out[..., 10 + 2 * k, :] = np.real(c) * inv
        out[..., 11 + 2 * k, :] = np.imag(c) * inv

    # 16-18 TDI component basis: z~^H B~_k z~ / tr
    for k in range(3):
        q = np.real(
            np.einsum("...ni,nij,...nj->...n", np.conjugate(z), basis.B_tilde[k], z)
        )
        out[..., 16 + k, :] = q * inv_tr / np.maximum(basis.B_norm[k], _EPS)

    # 19-24 glitch power per MOSA: |t~_m^H z~|^2 / tr
    proj = np.einsum("mni,...ni->...mn", np.conjugate(basis.t_tilde), z)  # (..., 6, n)
    for m in range(basis.n_mosa):
        out[..., 19 + m, :] = (
            np.abs(proj[..., m, :]) ** 2 * inv_tr
            / np.maximum(basis.t_norm2[m], _EPS)
        )

    # 25 null-mode projection. Direction from v_min(C_noise_ref), NOT
    # (1,1,1)/sqrt(3) (the equal-arm null, which leaks under unequal arms) and NOT
    # Cholesky channel 2 (not the null direction once theta moves); see
    # `data/physics_channels.py`.
    nproj = np.einsum("ni,...ni->...n", np.conjugate(basis.null_dir_whitened), z)
    out[..., CH_NULL_POWER, :] = (
        np.abs(nproj) ** 2 * inv_tr / np.maximum(basis.null_norm2, _EPS)
    )

    # 26-37 TAU-COHERENT per MOSA, and 38-43 raw per component.
    # The last bin has no partner: left at exactly zero, never wrapped.
    def _unit_crossbin(a):
        """`(a_{k+1} a_k*) / |.|` as (cos, sin), zero-padded at the last bin."""
        c = a[..., 1:] * np.conjugate(a[..., :-1])
        mag = np.abs(c)
        inv = np.where(mag > 0.0, 1.0 / np.maximum(mag, _EPS), 0.0)
        return np.real(c) * inv, np.imag(c) * inv

    for m in range(basis.n_mosa):
        cs, sn = _unit_crossbin(proj[..., m, :])
        out[..., 26 + 2 * m, :-1] = cs
        out[..., 27 + 2 * m, :-1] = sn
    for i in range(3):
        cs, sn = _unit_crossbin(np.moveaxis(z, -1, -2)[..., i, :])
        out[..., 38 + 2 * i, :-1] = cs
        out[..., 39 + 2 * i, :-1] = sn

    # 44-45 the two theta-INDEPENDENT constants (`basis.embedder_constants`)
    const = basis.embedder_constants()                    # (2, n)
    out[..., CH_LOG_F, :] = const[0]
    out[..., CH_NULL_VALIDITY, :] = const[1]

    if present is not None:
        mask = np.asarray(present, dtype=bool)
        if mask.shape != leading:
            raise ValueError(
                f"present must have shape {leading} (one flag per segment); "
                f"got {mask.shape}"
            )
        out = out * mask[..., None, None]

    # A dropped segment must be exactly zero in EVERY channel, including the two
    # constants, so the network reads "no data" rather than "data at log10 f".
    absent = ~ok
    if absent.any():
        out = np.where(absent[..., None, :], 0.0, out)
    return out


def crossbin_tau_estimate(
    frontend: np.ndarray,
    mosa_index: int,
    t_chunk_seconds: float,
    weights=None,
    *,
    wrap_to_chunk: bool = True,
) -> np.ndarray:
    """Recover `tau` from the MOSA cross-bin phase channels. `(...)` seconds.

    `arg((t~^H z~_{k+1})(t~^H z~_k)*) = -2 pi tau / T_chunk`, constant in `k`, so
    a weighted circular mean over the bins where the glitch has power estimates
    `tau`. The **TDI 2.0 group delay is subtracted explicitly**: the raw
    statistic recovers `tau + 8 T_arm = tau + 66.7 s`.

    `weights` defaults to the MOSA glitch-power channel, which is the natural
    weighting: bins where the glitch has no power contribute uniform noise.

    **`tau` is identified only MODULO `T_chunk`**: the phase wraps exactly once
    as `tau` runs over the chunk, so it is unambiguous *within one chunk length*,
    and `arctan2` returns the principal branch `(-T_chunk/2, T_chunk/2]`. With
    `wrap_to_chunk=True` (default) the result is mapped into `[0, T_chunk)`,
    which is where the bulk of the prior lives.

    That is a real limitation rather than a convention detail: under a glitch
    prior with a negative lower edge (`tau ~ U[-k beta, tau_high]`,
    `simulator/glitch.py`'s `tau_low_beta_multiple`) a glitch with `tau < 0` is
    ALIASED to `tau + T_chunk` and is indistinguishable from a late glitch by
    this statistic alone. Its amplitude envelope still differs (only the tail is
    in band), so the network can break the degeneracy; a single-statistic
    estimator cannot. Do not quote the cross-bin phase as recovering `tau`
    without this caveat.
    """
    f = np.asarray(frontend)
    cs = f[..., 26 + 2 * mosa_index, :-1]
    sn = f[..., 27 + 2 * mosa_index, :-1]
    if weights is None:
        weights = f[..., 19 + mosa_index, :-1]
    w = np.asarray(weights, dtype=np.float64)
    num_c = (w * cs).sum(axis=-1)
    num_s = (w * sn).sum(axis=-1)
    phase = np.arctan2(num_s, num_c)                       # = -2 pi tau / T_chunk
    tau = -phase * float(t_chunk_seconds) / (2.0 * np.pi) - TDI2_GROUP_DELAY_SECONDS
    if wrap_to_chunk:
        tau = np.mod(tau, float(t_chunk_seconds))
    return tau


def frontend_channel_labels() -> tuple[str, ...]:
    """Human labels in channel order, for figures and the checks summary."""
    labels = [f"asinh({p} z~_{i})" for i in range(3) for p in ("Re", "Im")]
    labels.append("log10 tr")
    labels += [f"|z~_{i}|^2/tr" for i in range(3)]
    for i, j in _PAIRS:
        labels += [f"cos arg(z~_{i} z~_{j}*)", f"sin arg(z~_{i} z~_{j}*)"]
    labels += [f"z~^H B~_{k} z~/tr" for k in ("oms", "tm", "sig")]
    labels += [f"|t~_{m}^H z~|^2/tr" for m in range(6)]
    labels.append("null |v^H z~|^2/tr")
    for m in range(6):
        labels += [f"cos xbin MOSA{m}", f"sin xbin MOSA{m}"]
    for i in range(3):
        labels += [f"cos xbin z~_{i}", f"sin xbin z~_{i}"]
    labels += ["log10 f", "log10 lam_min/lam_max"]
    assert len(labels) == N_FRONTEND_CHANNELS, len(labels)
    return tuple(labels)
