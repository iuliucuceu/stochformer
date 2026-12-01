"""MBHB waveform stage: phentax IMRPhenomTHM -> tapered polarisations on the record grid.

This is stage 1 of the three-stage MBHB injection:

    mbhb_waveform   theta -> h+(t), hx(t)  on the record time grid   <-- HERE
    mbhb_response   -> 6 one-way link responses y_l(t)  (tier A)
                    -> or straight to the frozen frequency kernel    (tier B)
                    -> per-chunk rfft + frequency-domain TDI -> delta_z

Everything here is JAX and batched. phentax batches natively (its
`_process_parameters` returns a batched `WaveformParams` and it vmaps internally
over the parameter axis), so a chunk of MBHB parameters is passed as arrays with
no outer vmap.

Parameter layout
----------------
`MBHB_PARAM_NAMES` deliberately matches `jaxmbhb.priors.PARAM_NAMES` slot for
slot, so the reference implementation stays usable as a cross-check without a
translation layer.

    0  log10_Mc    [log10 Msun]  detector-frame chirp mass
    1  log10_q     [log10]       q = m2/m1 <= 1
    2  chi1                      aligned dimensionless spin, primary
    3  chi2                      aligned dimensionless spin, secondary
    4  log10_DL    [log10 Mpc]   luminosity distance
    5  cos_inc                   [-1, 1]
    6  phi_ref     [rad]
    7  psi         [rad]         polarisation angle
    8  ra          [rad]
    9  sin_dec                   [-1, 1]
   10  t_merger    [s]           measured from the RECORD START, not from t0_abs

Note `log10_q` uses the jaxmbhb convention `q = m2/m1 <= 1`, so `log10_q <= 0`.

THE PADDED-GRID TRAP (do not "simplify" this away)
--------------------------------------------------
`phentax.utils.coarse_graining._generate_uniform_grid` builds the grid BACKWARDS
from `tmax` (`t_raw = tmax - i*delta_t`), masks `t_raw < tmin`, replaces the
invalid entries with the scalar `tmin`, then flips to ascending order. The result
is that the PADDING SITS AT THE START of the array and every padded entry holds
the same value:

    times = [tmin, tmin, ..., tmin, t_first_valid, t_first_valid + dt, ..., tmax]
             <------- n_pad ------>

`jaxmbhb.waveform.make_jax_waveform_fn` passes `t0 = times[0, 0]` as the origin of
a uniform grid. That is only correct when `n_pad == 0` (their production windows
are cut to roughly the waveform length). In OUR setting `T = t_obs` is much longer
than most waveforms, so `n_pad` is large (tens of thousands of samples for a
light system at `dt = 10 s` on a `1e6 s` record), and treating the array as
uniform from `times[0]` misplaces the waveform by `n_pad * dt`.

The fix used here: anchor the uniform grid at the array's END, i.e.

    t0_equiv = times[b, -1] - (n_steps - 1) * dt

For every VALID index `i >= n_pad` this reproduces the true time exactly
(`t_i = tmax - (N-1-i)*dt`), and the padded entries then map to times strictly
below the first valid sample, where the strain is exactly zero, which is
precisely the right value there (the signal has not turned on yet). No roll, no
dynamic slice, no per-sample gather.

Pinned by `tests/test_mbhb_waveform.py::test_end_anchored_grid_is_exact`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Parameter layout
# ---------------------------------------------------------------------------

MBHB_PARAM_NAMES: tuple[str, ...] = (
    "log10_Mc", "log10_q", "chi1", "chi2", "log10_DL",
    "cos_inc", "phi_ref", "psi", "ra", "sin_dec", "t_merger",
)
N_MBHB_PARAMS: int = len(MBHB_PARAM_NAMES)
P = {name: i for i, name in enumerate(MBHB_PARAM_NAMES)}

#: Solar mass in seconds (G M_sun / c^3). Matches `phentax.utils.constants.MTSUN_SI`.
MTSUN_SI: float = 4.925490947641267e-06


def _env_off(name: str) -> bool:
    import os
    return str(os.environ.get(name, "1")).strip().lower() in ("0", "false", "no", "off")


def _jit_hot_path_enabled() -> bool:
    """Is the MBHB device stage jitted?

    TWO switches, and they are deliberately not one:

    * `SIMRETURN_MBHB_JIT=0` turns off the jit of the MBHB stage ONLY.
    * `SIMRETURN_JIT_HOT_PATH=0` is `offline_writer`'s global kill switch for the
      noise hot path and turns this off as well, because a reader who sets it
      plainly means "no jit anywhere".

    Sharing a single switch would be a trap: turning off the MBHB jit would
    silently also turn off the noise-path jit, a far larger loss in time and
    memory than the MBHB stage's.

    Lives in this module, the lowest in the MBHB stack, so both `mbhb_waveform`
    and `mbhb` can read it with no import cycle and without pulling the writer in.
    """
    return not (_env_off("SIMRETURN_MBHB_JIT") or _env_off("SIMRETURN_JIT_HOT_PATH"))


# ---------------------------------------------------------------------------
# Host-side scalar helpers (pure numpy; used by the prior sampler and by checks)
# ---------------------------------------------------------------------------

def mc_q_to_m1_m2(
    mc: np.ndarray | float, q: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """`(Mc, q) -> (m1, m2)` in the same units as `Mc`, with `q = m2/m1 <= 1`.

    `Mc = (m1 m2)^(3/5) / (m1+m2)^(1/5)`, so with `m2 = q m1`:
    `m1 = Mc * (1+q)^(1/5) / q^(3/5)`.
    """
    mc = np.asarray(mc, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m1 = mc * (1.0 + q) ** 0.2 / q ** 0.6
    return m1, q * m1


def eta_of_q(q: np.ndarray | float) -> np.ndarray:
    """Symmetric mass ratio from `q = m2/m1`."""
    q = np.asarray(q, dtype=np.float64)
    return q / (1.0 + q) ** 2


def pn_duration_seconds(mc_msun: np.ndarray | float, f_low: float) -> np.ndarray:
    """Leading-order (Newtonian) time from GW frequency `f_low` to coalescence [s].

    `t = (5/256) (pi f)^(-8/3) (Mc MTSUN)^(-5/3)`. Depends on the CHIRP MASS
    alone, which is what makes the duration constraint a pure box constraint on
    `Mc` with no rejection sampling.

    ACCURACY against phentax:

    * At ZERO SPIN the true pre-merger span is always SHORTER than this
      estimate, so it is a strict bound.
    * At ALIGNED SPIN it is NOT. This formula has no spin dependence at all, but
      aligned spins delay the merger (the "hang-up" effect), and near-extremal
      aligned spins exceed this estimate by about a third. Anti-aligned spins
      shorten it.

    So `pre_safety` must cover the spin hang-up over whatever spin prior the run
    uses, and can be ~1.0 if spins are fixed at zero. `DEFAULT_PRE_SAFETY` is set
    for `|chi| <= 0.99`.

    It says nothing about the POST-merger side; see `POST_MERGER_SUPPORT_M`.
    `calibrate_duration_model` verifies both against phentax rather than trusting
    either, and reports the factor actually required for the configured box.
    """
    mc = np.asarray(mc_msun, dtype=np.float64)
    return 5.0 / 256.0 * (np.pi * float(f_low)) ** (-8.0 / 3.0) * (mc * MTSUN_SI) ** (-5.0 / 3.0)


def mc_min_for_duration(duration_seconds: float, f_low: float) -> float:
    """Smallest `Mc` whose `f_low`-to-merger time fits in `duration_seconds` [Msun].

    Inverse of `pn_duration_seconds`. Lighter systems chirp for longer, so this
    is a LOWER bound on the chirp mass.
    """
    d = float(duration_seconds)
    return float(
        (5.0 / 256.0 / d * (np.pi * float(f_low)) ** (-8.0 / 3.0)) ** 0.6 / MTSUN_SI
    )


def mc_min_for_budget(
    duration_cap_seconds: float, f_low: float, pre_safety: float = None  # type: ignore[assignment]
) -> float:
    """`Mc_min` such that the BUDGETED pre-merger span fits in `duration_cap_seconds`.

    The distinction from `mc_min_for_duration` is load-bearing. The record has to
    hold `pre_safety * pn_duration(Mc)`, not `pn_duration(Mc)`, so inverting the
    cap without dividing by `pre_safety` produces an `Mc_min` whose own
    `t_merger` lower bound already exceeds the cap: a NEGATIVE-width `t_merger`
    window at the light edge of the mass prior, i.e. no valid sample at all.
    """
    if pre_safety is None:
        pre_safety = DEFAULT_PRE_SAFETY
    return mc_min_for_duration(float(duration_cap_seconds) / float(pre_safety), f_low)


def f_isco_hz(m_total_msun: np.ndarray | float) -> np.ndarray:
    """GW frequency at the Schwarzschild ISCO for total mass `M` [Hz]."""
    m = np.asarray(m_total_msun, dtype=np.float64)
    return 1.0 / (6.0 ** 1.5 * np.pi * m * MTSUN_SI)


#: Post-merger record the ringdown actually needs, in units of `M_sec = M_tot * MTSUN`.
#:
#: phentax ALWAYS emits `500 * M_sec` after merger, but almost all of that is
#: decayed ringdown. What matters for truncation leakage is where `|h|` has dropped
#: below a negligible fraction of peak (1e-4 here). At ZERO SPIN that boundary is
#: nearly universal in mass and mass ratio, and well below this value. Aligned spin
#: breaks that universality: a near-extremal aligned merger leaves a near-extremal
#: remnant whose ringdown quality factor is far higher, so it decays much more
#: slowly.
#:
#: 350 covers `|chi| <= 0.99` with margin. Runs that fix the spins at zero can
#: lower it; `calibrate_duration_model` reports the value actually required for the
#: configured box.
#:
#: The part of phentax's 500 M_sec grid beyond this does NOT need to be inside the
#: record: `regrid_and_taper` zeroes everything past the record end and the
#: amplitude there is numerically zero, so nothing real is lost.
POST_MERGER_SUPPORT_M: float = 350.0

#: Default multiplier on `pn_duration_seconds` for the pre-merger record budget.
#:
#: Sized to cover the aligned-spin hang-up over `|chi| <= 0.99` with a small
#: margin. Runs that FIX the spins at zero can lower it and buy back a lot of
#: `t_merger` range; `calibrate_duration_model` reports the value actually required
#: for the configured box, so lowering it is a checked operation rather than a guess.
DEFAULT_PRE_SAFETY: float = 1.40

#: Default Planck onset-taper length [s]. Do not raise it "to be safe".
#:
#: The turn-on step matters because a step of amplitude A contributes
#: `|H(f)| ~ A/(2 pi f)`, a shallow tail that contaminates the HIGH-frequency
#: coarse bins where the instrument-noise parameters are constrained, i.e. far
#: from the signal band. The out-of-band suppression SATURATES at this length (a
#: longer taper leaves the same numerical floor), while the in-band signal loss
#: keeps growing with the taper.
#:
#: Sub-`f_low` power is NOT a useful diagnostic here: it falls monotonically with
#: taper length because it is dominated by the finite-duration chirp's own
#: physical low-frequency tail, which the taper eats.
DEFAULT_TAPER_SECONDS: float = 5.0e3


def post_merger_support_seconds(
    m_total_msun: np.ndarray | float, factor: float = POST_MERGER_SUPPORT_M
) -> np.ndarray:
    """Post-merger record the ringdown needs [s] = `factor * M_tot * MTSUN`."""
    m = np.asarray(m_total_msun, dtype=np.float64)
    return float(factor) * m * MTSUN_SI


# ---------------------------------------------------------------------------
# JAX kernels
# ---------------------------------------------------------------------------

def planck_ramp(x: Any) -> Any:
    """Smooth Planck taper ramp: 0 for `x <= 0`, 1 for `x >= 1`, C-infinity between.

    `w(x) = 1 / (1 + exp(1/x + 1/(x-1)))` on `(0, 1)`. The exponent is clipped at
    +/-60 (well past float64's useful range for `exp`) so the endpoints do not
    produce inf/nan under `jax.grad`.

    Taking a normalised coordinate rather than a sample count is deliberate: the
    MBHB turn-on happens at `t_merger - T_sig`, INSIDE the record, not at the
    record edge, so the taper has to be a function of time relative to the
    waveform's own start. A record-edge taper would leave the turn-on step
    completely untouched.
    """
    import jax.numpy as jnp

    xs = jnp.clip(x, 1.0e-12, 1.0 - 1.0e-12)
    z = jnp.clip(1.0 / xs + 1.0 / (xs - 1.0), -60.0, 60.0)
    w = 1.0 / (1.0 + jnp.exp(z))
    return jnp.where(x <= 0.0, 0.0, jnp.where(x >= 1.0, 1.0, w))


def interp_uniform_cubic(fp: Any, t_query: Any, t0: Any, dt: Any, umax: Any) -> Any:
    """Catmull-Rom cubic interpolation of `fp` (uniform grid) at `t_query`.

    Ported from `jaxmbhb.jax_links._interp_uniform_cubic` (credit: Jules Perret,
    Stas Babak). Kept bit-compatible with that kernel so cross-checks against
    their pipeline (`tests/test_local_mbhb_vs_jaxmbhb.py`) compare like with
    like.

    Its relative error on a sinusoid falls steeply with `f*dt` (about as its
    fourth power), which is what sets `dt` for the tier-A link stage.

    Edge behaviour is CLAMP, not zero: callers must apply their own in-range mask
    if they need zeros outside the grid.
    """
    import jax.numpy as jnp

    n = fp.shape[0]
    u = jnp.clip((t_query - t0) / dt, 0.0, umax)
    j = jnp.minimum(jnp.floor(u).astype(jnp.int32), n - 2)
    h = u - j

    j0 = jnp.clip(j - 1, 0, n - 1)
    j1 = jnp.clip(j, 0, n - 1)
    j2 = jnp.clip(j + 1, 0, n - 1)
    j3 = jnp.clip(j + 2, 0, n - 1)
    p0, p1, p2, p3 = fp[j0], fp[j1], fp[j2], fp[j3]

    h2 = h * h
    h3 = h2 * h
    return 0.5 * (
        (-h3 + 2.0 * h2 - h) * p0
        + (3.0 * h3 - 5.0 * h2 + 2.0) * p1
        + (-3.0 * h3 + 4.0 * h2 + h) * p2
        + (h3 - h2) * p3
    )


def regrid_and_taper(
    hp_src: Any,
    hc_src: Any,
    rel_time: Any,
    t0_src: Any,
    dt: float,
    psi: Any,
    taper_seconds: float,
    tail_taper_seconds: float = 0.0,
) -> tuple[Any, Any]:
    """Re-grid one sample's phentax polarisations onto `rel_time` and taper the onset.

    Args:
        hp_src, hc_src: `(n_steps,)` phentax output, already zeroed where its mask
            is False.
        rel_time: `(n_t,)` target times relative to merger [s].
        t0_src: END-ANCHORED origin of the source grid,
            `times[-1] - (n_steps-1)*dt` (see the module docstring's trap note).
        dt: source grid spacing [s] (equals the record spacing by construction).
        psi: polarisation angle [rad], applied after interpolation.
        taper_seconds: Planck onset ramp length [s], measured from the first
            non-zero sample of the source grid. 0 disables (NOT recommended: the
            turn-on is a sizeable fraction of the peak amplitude at these masses
            and leaks `|H|^2 ~ f^-2` across the whole high-frequency band). See
            `DEFAULT_TAPER_SECONDS` for the sizing.
        tail_taper_seconds: optional ramp DOWN over the last `tail_taper_seconds`
            of the source grid. 0 disables (the default: the ringdown has decayed
            to numerically zero by `t_ref`, and the `t_merger` prior's
            tail pad keeps it inside the record).

    Returns:
        `(hp, hc)` each `(n_t,)`, zero outside the source grid's span.
    """
    import jax.numpy as jnp

    n = hp_src.shape[0]
    umax = float(n - 1)
    t_end = t0_src + umax * dt

    in_range = (rel_time >= t0_src) & (rel_time <= t_end)
    hp = interp_uniform_cubic(hp_src, rel_time, t0_src, dt, umax)
    hc = interp_uniform_cubic(hc_src, rel_time, t0_src, dt, umax)
    hp = jnp.where(in_range, hp, 0.0)
    hc = jnp.where(in_range, hc, 0.0)

    # Onset taper, keyed on the first NON-ZERO source sample rather than on
    # `t0_src`: the padded head of the phentax array is exactly zero, so the real
    # turn-on is later than `t0_src` by `n_pad*dt`, and ramping from `t0_src`
    # would put the whole ramp inside the zero-padding and do nothing at all.
    if taper_seconds and taper_seconds > 0.0:
        amp = jnp.abs(hp_src) + jnp.abs(hc_src)
        nonzero = amp > 0.0
        # index of the first non-zero sample; n if the waveform is identically zero
        first_nz = jnp.argmax(nonzero)
        first_nz = jnp.where(jnp.any(nonzero), first_nz, 0)
        t_onset = t0_src + first_nz.astype(rel_time.dtype) * dt
        w = planck_ramp((rel_time - t_onset) / float(taper_seconds))
        hp = hp * w
        hc = hc * w

    if tail_taper_seconds and tail_taper_seconds > 0.0:
        w_tail = planck_ramp((t_end - rel_time) / float(tail_taper_seconds))
        hp = hp * w_tail
        hc = hc * w_tail

    c2 = jnp.cos(2.0 * psi)
    s2 = jnp.sin(2.0 * psi)
    return hp * c2 - hc * s2, hc * c2 + hp * s2


# ---------------------------------------------------------------------------
# The batched waveform generator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WaveformGridSpec:
    """The record time grid the MBHB is generated on.

    `n_t * dt_seconds == t_obs_seconds` EXACTLY is required, so that the record
    grid's rfft frequencies are `k / t_obs` and the band restriction onto the
    simulator's Fourier fine grid is a pure slice rather than an interpolation
    `dt_seconds` must therefore divide `t_obs_seconds`.
    """

    dt_seconds: float
    t_obs_seconds: float

    @property
    def n_t(self) -> int:
        return int(round(self.t_obs_seconds / self.dt_seconds))

    def validate(self) -> None:
        n = self.t_obs_seconds / self.dt_seconds
        if abs(n - round(n)) > 1e-9:
            raise ValueError(
                f"mbhb.dt_seconds={self.dt_seconds!r} does not divide "
                f"t_obs_seconds={self.t_obs_seconds!r} (ratio {n!r}). The record grid "
                "must have an integer number of samples so its rfft frequencies are "
                "exactly k/T_obs and the band restriction is a pure slice."
            )
        if self.dt_seconds <= 0.0:
            raise ValueError(f"mbhb.dt_seconds must be > 0; got {self.dt_seconds!r}")

    def nyquist_hz(self) -> float:
        return 0.5 / self.dt_seconds

    def record_rel_times(self) -> np.ndarray:
        """`(n_t,)` times measured from the RECORD START [s]."""
        return np.arange(self.n_t, dtype=np.float64) * self.dt_seconds


class PhentaxPolarizations:
    """Batched `theta -> (h+, hx)` on the record grid, via phentax IMRPhenomTHM.

    Cold-path construct once per run (it builds the phentax model object and
    triggers its lazy adaptive-grid sizing); the `__call__` is the hot path.

    Args:
        grid: the record `WaveformGridSpec`.
        f_low_hz: waveform start frequency (default 1e-4 Hz). Also the
            frequency the duration constraint is measured from, so it is a
            physics knob, not a numerical one.
        modes: higher modes beyond (2,2), e.g. `[21, 33, 44]`. `None` or empty
            means (2,2) only (the default).
        taper_seconds / tail_taper_seconds: see `regrid_and_taper`.
    """

    def __init__(
        self,
        grid: WaveformGridSpec,
        f_low_hz: float = 1.0e-4,
        modes: Sequence[int] | None = None,
        taper_seconds: float = DEFAULT_TAPER_SECONDS,
        tail_taper_seconds: float = 0.0,
    ) -> None:
        import jax

        if not jax.config.read("jax_enable_x64"):
            raise RuntimeError(
                "MBHB waveform generation needs float64. Call "
                "`jax.config.update('jax_enable_x64', True)` before building "
                "PhentaxPolarizations (the simulator entry points already do)."
            )
        grid.validate()
        self.grid = grid
        self.f_low_hz = float(f_low_hz)
        self.taper_seconds = float(taper_seconds)
        self.tail_taper_seconds = float(tail_taper_seconds)
        self.modes = tuple(int(m) for m in (modes or ()))

        from phentax.waveform import IMRPhenomTHM

        self._imr = IMRPhenomTHM(
            higher_modes=(list(self.modes) if self.modes else None),
            include_negative_modes=True,
        )
        # phentax's `compute_polarizations_at_once` signature differs between the
        # upstream (asantini29) package and the jperret21 fork that jaxmbhb
        # targets: the fork takes (..., phi_ref, f_ref, f_min, inclination, psi)
        # while upstream takes (..., phi_ref, inclination, psi, ..., f_min, f_ref).
        # Copying jaxmbhb's positional call sites therefore silently passes
        # f_ref/f_min as inclination/psi. We only ever call by KEYWORD, and this
        # assertion fails loudly if a future version renames anything.
        import inspect

        sig = inspect.signature(self._imr.compute_polarizations_at_once)
        required = {
            "m1", "m2", "chi1z", "chi2z", "distance", "phi_ref", "inclination",
            "psi", "delta_t", "f_min", "f_ref", "T",
        }
        missing = required - set(sig.parameters)
        if missing:
            raise RuntimeError(
                "phentax.IMRPhenomTHM.compute_polarizations_at_once is missing "
                f"expected keyword parameters {sorted(missing)}. Installed phentax "
                "is not API-compatible with simreturn's MBHB wrapper."
            )

    # -- host-side derived quantities ------------------------------------

    def physical_params(self, theta: np.ndarray) -> dict[str, np.ndarray]:
        """`(B, 11)` sampling-space theta -> dict of physical arrays (host, numpy)."""
        theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        mc = 10.0 ** theta[:, P["log10_Mc"]]
        q = 10.0 ** theta[:, P["log10_q"]]
        m1, m2 = mc_q_to_m1_m2(mc, q)
        return {
            "m1": m1,
            "m2": m2,
            "chi1": theta[:, P["chi1"]],
            "chi2": theta[:, P["chi2"]],
            "distance_mpc": 10.0 ** theta[:, P["log10_DL"]],
            "inclination": np.arccos(np.clip(theta[:, P["cos_inc"]], -1.0, 1.0)),
            "phi_ref": theta[:, P["phi_ref"]],
            "psi": theta[:, P["psi"]],
            "ra": theta[:, P["ra"]],
            "dec": np.arcsin(np.clip(theta[:, P["sin_dec"]], -1.0, 1.0)),
            "t_merger": theta[:, P["t_merger"]],
            "mc": mc,
            "q": q,
            "m_total": m1 + m2,
        }

    # -- hot path ---------------------------------------------------------

    def __call__(self, theta: np.ndarray) -> tuple[Any, Any]:
        """`(B, 11)` theta -> `(hp, hc)` each `(B, n_t)` on the record grid.

        The returned polarisations are psi-rotated, onset-tapered, and zero
        outside the waveform's own span.
        """
        import jax
        import jax.numpy as jnp

        phys = self.physical_params(theta)
        b = int(phys["m1"].shape[0])
        dt = float(self.grid.dt_seconds)
        n_t = self.grid.n_t

        times, mask, hp_raw, hc_raw = self._imr.compute_polarizations_at_once(
            m1=phys["m1"],
            m2=phys["m2"],
            chi1z=phys["chi1"],
            chi2z=phys["chi2"],
            distance=phys["distance_mpc"],
            phi_ref=phys["phi_ref"],
            inclination=phys["inclination"],
            # psi is applied in `regrid_and_taper`, NOT here, so that the source
            # array can be reused if a caller ever wants several psi values.
            psi=np.zeros(b),
            delta_t=dt,
            f_min=self.f_low_hz,
            f_ref=self.f_low_hz,
            T=float(self.grid.t_obs_seconds),
        )

        # phentax can emit nan in the padded region for extreme parameters; zero
        # both the invalid mask and any non-finite entry before interpolating,
        # otherwise one nan poisons four output samples through the cubic stencil.
        valid = mask & jnp.isfinite(hp_raw) & jnp.isfinite(hc_raw)
        hp_src = jnp.where(valid, hp_raw, 0.0)
        hc_src = jnp.where(valid, hc_raw, 0.0)

        n_steps = hp_src.shape[-1]
        # END-anchored origin. See the module docstring: `times[:, 0]` is the
        # padding value, not the first valid sample.
        t0_src = times[:, -1] - float(n_steps - 1) * dt

        rel_grid = jnp.asarray(self.grid.record_rel_times())
        t_merger = jnp.asarray(phys["t_merger"])
        psi = jnp.asarray(phys["psi"])

        return self._regrid_fn()(hp_src, hc_src, t0_src, t_merger, psi, rel_grid)

    def _regrid_fn(self) -> Any:
        """Jitted `vmap(regrid_and_taper)`, built once and cached on the generator.

        Jitted for the same reason as `mbhb.PhentaxMBHBInjector._device_block_fn`:
        run eagerly, two cubic interpolations plus a taper are many small XLA
        dispatches and a lot of HBM traffic per active sample.

        Safe to jit ONLY because the source grid is a fixed shape:
        `compute_polarizations_at_once` is called with a fixed `T` and `delta_t`
        and emits exactly `(B, n_t)` regardless of the parameters (checked over
        the mass prior). If phentax's grid ever becomes adaptive in the parameters
        this retraces per call and must be padded to a quantum instead, exactly
        like `MBHB_SHAPE_QUANTUM`.

        `rel_grid` is an ARGUMENT rather than a closure for the reason given in
        `_device_block_fn`: closed-over device arrays are emitted as dense HLO
        literals.

        `taper_seconds` / `tail_taper_seconds` are closed over on purpose: they
        gate `if` branches inside `regrid_and_taper`, so they have to be Python
        scalars at trace time.
        """
        fn = getattr(self, "_regrid_jit", None)
        if fn is not None:
            return fn

        import jax

        dt = float(self.grid.dt_seconds)
        taper_s = self.taper_seconds
        tail_s = self.tail_taper_seconds

        def one(hp_s, hc_s, t0_s, tm, ps, rel_grid):
            return regrid_and_taper(
                hp_s, hc_s, rel_grid - tm, t0_s, dt, ps, taper_s, tail_s,
            )

        batched = jax.vmap(one, in_axes=(0, 0, 0, 0, 0, None))
        fn = jax.jit(batched) if _jit_hot_path_enabled() else batched
        self._regrid_jit = fn
        return fn

    # -- diagnostics ------------------------------------------------------

    def measure_support_seconds(
        self, theta: np.ndarray, rel_threshold: float = 1.0e-4
    ) -> tuple[np.ndarray, np.ndarray]:
        """`(pre, post)` amplitude support either side of merger [s], each `(B,)`.

        Cold-path only (it loops on the host). `pre` is `|t_first|` where the
        amplitude first exceeds `rel_threshold * peak`; `post` is the last such
        time after merger. Threshold-based rather than mask-based on purpose:
        phentax's grid extends `500 * M_sec` past merger but the signal there is
        numerically zero, so the raw grid span wildly overstates what the record
        has to contain (see `POST_MERGER_SUPPORT_M`).
        """
        import numpy as _np
        import jax.numpy as jnp

        phys = self.physical_params(theta)
        b = int(phys["m1"].shape[0])
        times, mask, hp_raw, hc_raw = self._imr.compute_polarizations_at_once(
            m1=phys["m1"], m2=phys["m2"], chi1z=phys["chi1"], chi2z=phys["chi2"],
            distance=phys["distance_mpc"], phi_ref=phys["phi_ref"],
            inclination=phys["inclination"], psi=_np.zeros(b),
            delta_t=float(self.grid.dt_seconds), f_min=self.f_low_hz,
            f_ref=self.f_low_hz, T=float(self.grid.t_obs_seconds),
        )
        finite = _np.asarray(mask & jnp.isfinite(hp_raw) & jnp.isfinite(hc_raw))
        t = _np.asarray(times)
        amp = _np.hypot(_np.nan_to_num(_np.asarray(hp_raw)),
                        _np.nan_to_num(_np.asarray(hc_raw)))
        pre = _np.zeros(b, dtype=_np.float64)
        post = _np.zeros(b, dtype=_np.float64)
        for i in range(b):
            ok = finite[i]
            if not ok.any():
                continue
            ti, ai = t[i][ok], amp[i][ok]
            loud = _np.flatnonzero(ai >= float(rel_threshold) * ai.max())
            if loud.size == 0:
                continue
            pre[i] = max(0.0, -float(ti[loud[0]]))
            post[i] = max(0.0, float(ti[loud[-1]]))
        return pre, post


def calibrate_duration_model(
    gen: PhentaxPolarizations,
    mc_low: float,
    mc_high: float,
    q_low: float,
    chi_abs_max: float,
    pre_safety: float = DEFAULT_PRE_SAFETY,
    post_factor_m: float = POST_MERGER_SUPPORT_M,
    rel_threshold: float = 1.0e-4,
    n_probe: int = 8,
) -> dict[str, float]:
    """Verify the `t_merger` window model against phentax over the prior box.

    The host-side sampler needs a CHEAP per-sample bound on the waveform's
    support, because `t_merger` must satisfy

        pre_safety * pn_duration(Mc)  <=  t_merger  <=  T_obs - post_factor_m * M_sec

    for the whole signal to sit inside the record. Only phentax knows the true
    support, so this scans the corners of the (Mc, q, chi) box plus a log sweep in
    `Mc` and checks BOTH bounds, reporting the factors actually required.

    Raises when either bound is violated: a waveform that runs off the front of
    the record is truncated mid-inspiral (real signal lost, and a step
    discontinuity that leaks broadband), and one that runs off the back is cut
    mid-ringdown. Neither may happen silently, and neither is repaired here.
    """
    mcs = np.geomspace(float(mc_low), float(mc_high), int(n_probe))
    corners = [
        (float(q_low), abs(chi_abs_max)), (float(q_low), -abs(chi_abs_max)),
        (1.0, abs(chi_abs_max)), (1.0, -abs(chi_abs_max)),
    ]
    rows = []
    for q, chi in corners:
        for mc in mcs:
            rows.append((mc, q, chi))
    theta = np.zeros((len(rows), N_MBHB_PARAMS), dtype=np.float64)
    for i, (mc, q, chi) in enumerate(rows):
        theta[i, P["log10_Mc"]] = np.log10(mc)
        theta[i, P["log10_q"]] = np.log10(q)
        theta[i, P["chi1"]] = chi
        theta[i, P["chi2"]] = chi
    theta[:, P["log10_DL"]] = 4.0
    theta[:, P["cos_inc"]] = 1.0

    pre_meas, post_meas = gen.measure_support_seconds(theta, rel_threshold)
    mc_col = 10.0 ** theta[:, P["log10_Mc"]]
    q_col = 10.0 ** theta[:, P["log10_q"]]
    m1, m2 = mc_q_to_m1_m2(mc_col, q_col)
    m_sec = (m1 + m2) * MTSUN_SI

    pn = pn_duration_seconds(mc_col, gen.f_low_hz)
    pre_budget = float(pre_safety) * pn
    post_budget = float(post_factor_m) * m_sec

    out = {
        "max_pre_over_pn": float(np.max(pre_meas / np.maximum(pn, 1e-30))),
        "max_post_over_msec": float(np.max(post_meas / np.maximum(m_sec, 1e-30))),
        "required_pre_safety": float(np.max(pre_meas / np.maximum(pn, 1e-30))),
        "required_post_factor_m": float(np.max(post_meas / np.maximum(m_sec, 1e-30))),
        "worst_pre_margin_seconds": float(np.min(pre_budget - pre_meas)),
        "worst_post_margin_seconds": float(np.min(post_budget - post_meas)),
        "n_probe_total": int(len(rows)),
    }

    if out["worst_pre_margin_seconds"] < 0.0:
        i = int(np.argmax(pre_meas - pre_budget))
        raise ValueError(
            f"MBHB pre-merger budget too small: at Mc={mc_col[i]:.4g}, q={q_col[i]:.3g} "
            f"the measured pre-merger support is {pre_meas[i]:.6g} s but "
            f"pre_safety={pre_safety} x PN gives only {pre_budget[i]:.6g} s. Raise "
            f"mbhb.duration_pre_safety to at least {out['required_pre_safety']:.4f}. "
            "Refusing to run: the inspiral would start before the record."
        )
    if out["worst_post_margin_seconds"] < 0.0:
        i = int(np.argmax(post_meas - post_budget))
        raise ValueError(
            f"MBHB post-merger budget too small: at Mc={mc_col[i]:.4g}, q={q_col[i]:.3g} "
            f"the measured post-merger support is {post_meas[i]:.6g} s but "
            f"post_factor_m={post_factor_m} x M_sec gives only {post_budget[i]:.6g} s. "
            f"Raise mbhb.post_merger_support_m to at least "
            f"{out['required_post_factor_m']:.2f}. Refusing to run: the ringdown "
            "would be cut by the record end."
        )
    return out


def t_merger_bounds(
    mc_msun: np.ndarray | float,
    m_total_msun: np.ndarray | float,
    t_obs_seconds: float,
    f_low_hz: float,
    pre_safety: float = DEFAULT_PRE_SAFETY,
    post_factor_m: float = POST_MERGER_SUPPORT_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample `(t_merger_low, t_merger_high)` [s from record start].

    `low` keeps the whole inspiral inside the record; `high` keeps the ringdown
    inside it. Both are cheap closed forms, validated against phentax by
    `calibrate_duration_model`.

    Note the two bounds move in OPPOSITE directions with mass: heavier systems
    have a much shorter inspiral (so `low` drops fast) but a longer ringdown
    support (so `high` drops slowly), which means the usable window WIDENS with
    mass. At the light edge it is narrow, and that is the real cost of the
    `f_low = 1e-4` duration reading.
    """
    lo = float(pre_safety) * pn_duration_seconds(mc_msun, f_low_hz)
    hi = float(t_obs_seconds) - post_merger_support_seconds(m_total_msun, post_factor_m)
    return lo, hi
