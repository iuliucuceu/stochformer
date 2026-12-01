"""Metadata objects that flow with every artifact (dataset, checkpoint).

All dataclasses here are JSON-round-trippable: `SimulationMetadata` is written
as the run's `metadata.json` sidecar and pickled inside checkpoints.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal

import numpy as np

from .parameters import ParameterSchema


ChannelSet = Literal["X", "A", "AET", "XYZ"]
TDIGeneration = Literal["1.5", "2.0"]


@dataclass(frozen=True)
class NoiseConfig:
    """Configuration of the instrumental-noise model used by the simulator.

    `kind` selects the implementation; `n_coeffs` / `fixed_knots` / `knots_hz`
    are spline-specific. For analytic fallbacks, `kind="analytic"` and the
    other fields are ignored.

    Knot conventions (backgrounds' `SplineNoiseModel`): `knots_hz` holds the
    **interior** knots only, `n_coeffs - 2` of them, because the two edge
    knots are pinned to the model grid's band edges with amplitude-only
    fitting (`noise.py::log_psd_fixed_knots` concatenates `x_min`/`x_max`
    around `logf_knots`). Matches arXiv:2507.06300.

    `knots_hz_oms` / `knots_hz_tm` are per-component overrides: OMS is
    shot-noise dominated with a fixed shape, TM carries the low-frequency
    excess, so the two families do not have to share a knot placement. Each
    falls back to the shared `knots_hz` when `None`. Resolve via
    `knots_for(component)` rather than reading the fields directly.
    """

    kind: Literal["spline", "analytic"] = "spline"
    n_coeffs: int = 5
    fixed_knots: bool = True
    knots_hz: tuple[float, ...] | None = None  # optional explicit interior knots
    spline_type: Literal["akima", "bspline"] = "akima"
    # Per-component interior-knot overrides (None -> fall back to `knots_hz`).
    knots_hz_oms: tuple[float, ...] | None = None
    knots_hz_tm: tuple[float, ...] | None = None

    def knots_for(self, component: str) -> tuple[float, ...] | None:
        """Interior knots for `component` ("oms" / "tm"), or None for the default.

        Per-component override wins; otherwise the shared `knots_hz`; otherwise
        `None`, which lets backgrounds place `n_coeffs - 2` log-uniform interior
        knots itself.
        """
        if component == "oms":
            return self.knots_hz_oms if self.knots_hz_oms is not None else self.knots_hz
        if component == "tm":
            return self.knots_hz_tm if self.knots_hz_tm is not None else self.knots_hz
        raise ValueError(f"Unknown noise component {component!r}; expected 'oms' or 'tm'")

    def __post_init__(self) -> None:
        for comp in ("oms", "tm"):
            kk = self.knots_for(comp)
            if kk is None:
                continue
            if len(kk) != self.n_coeffs - 2:
                raise ValueError(
                    f"NoiseConfig: {comp} has {len(kk)} interior knots but "
                    f"n_coeffs={self.n_coeffs} requires {self.n_coeffs - 2} "
                    "(backgrounds pins the two edge knots to the band edges)."
                )
            if not all(kk[i] < kk[i + 1] for i in range(len(kk) - 1)):
                raise ValueError(f"NoiseConfig: {comp} interior knots are not increasing: {kk}")

    def to_dict(self) -> dict:
        d = asdict(self)
        for key in ("knots_hz", "knots_hz_oms", "knots_hz_tm"):
            if d[key] is not None:
                d[key] = list(d[key])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "NoiseConfig":
        def _knots(key: str) -> tuple[float, ...] | None:
            kk = d.get(key)
            return None if kk is None else tuple(float(x) for x in kk)

        return cls(
            kind=d.get("kind", "spline"),
            n_coeffs=int(d.get("n_coeffs", 5)),
            fixed_knots=bool(d.get("fixed_knots", True)),
            knots_hz=_knots("knots_hz"),
            spline_type=d.get("spline_type", "akima"),
            knots_hz_oms=_knots("knots_hz_oms"),
            knots_hz_tm=_knots("knots_hz_tm"),
        )


@dataclass(frozen=True)
class GalaxyConfig:
    """Cornish-Robson galactic-confusion configuration.

    The three log-scale parameters (log_Agal, log_fr1, log_frk) are part of
    the theta vector. The shape parameters (α, fr2) live HERE rather than in
    theta so a run can pin them without enlarging the schema; the defaults are
    the backgrounds SNR=7 lookup values (backgrounds/signal.py:409).
    `tobs_yrs` + `snr_thresh` select the backgrounds `Galaxy` lookup row that
    seeds the reference template (`simulator/templates.py`); `alpha` and `fr2`
    then override that row's shape, so the template and the JAX galaxy PSD use
    the same shape parameters.
    """

    kind: Literal["cornish_robson"] = "cornish_robson"
    tobs_yrs: float = 1.0
    snr_thresh: float = 7.0
    # Cornish-Robson shape parameters held fixed during inference.
    # Defaults match backgrounds.signal.Galaxy(snr=7) lookup values.
    alpha: float = 1.56
    fr2: float = 6.7e-4

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GalaxyConfig":
        return cls(
            kind=d.get("kind", "cornish_robson"),
            tobs_yrs=float(d.get("tobs_yrs", 1.0)),
            snr_thresh=float(d.get("snr_thresh", 7.0)),
            alpha=float(d.get("alpha", 1.56)),
            fr2=float(d.get("fr2", 6.7e-4)),
        )


@dataclass(frozen=True)
class CosmoConfig:
    """Cosmological-SGWB power-law shape configuration (Omega_GW convention).

    The two power-law parameters `(log10_omega_cosmo, n_t_cosmo)` live in the
    theta vector (schema group `cosmo`); the spectrum is
    `Omega_GW(f) = 10**log10_omega · (f/f_ref)**n_t` (matches
    `backgrounds.signal.sgwb_psd`, so `n_t` is the physical tilt: CBC 2/3,
    cosmic strings ~0). The single FIXED shape parameter `f_ref` (reference
    frequency) lives here, mirroring how the galaxy's α/fr2 live on
    GalaxyConfig. Inert unless the schema carries a `cosmo` group.
    """

    kind: Literal["power_law"] = "power_law"
    f_ref: float = 1.0e-3

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CosmoConfig":
        return cls(
            kind=d.get("kind", "power_law"),
            f_ref=float(d.get("f_ref", 1.0e-3)),
        )


@dataclass(frozen=True)
class GlitchConfig:
    """Glitch-injection configuration.

    Canonical rate parameterisation is Poisson: each sample draws
    `N ~ Poisson(rate_hz · t_obs)` and is clipped to `n_max`. With
    `rate_hz == 0.0` (default) the injector is a no-op. `family` selects
    among registered GlitchInjector implementations; `params` is a free-form
    dict forwarded to the injector constructor.

    `p_glitch` is the LEGACY Bernoulli probability. If set on a config that
    does not specify `rate_hz`, `resolved_rate_hz` converts it to
    `rate_hz = -ln(1 - p_glitch) / t_obs`, so old configs keep working. New
    configs should set `rate_hz` directly.

    `count_mode` controls the per-sample glitch *count*: `"poisson"` (default,
    implicit marginalisation) draws `N ~ Poisson(...)` clipped to `n_max`;
    `"exact"` forces EXACTLY `n_max` glitches on every sample. `"exact"` exists
    for the opt-in EXPLICIT-glitch configuration, where every sample must carry
    a glitch so its `(log_dv, β)` is always defined and can be folded into θ.

    `in_theta` is the SIM-SIDE switch (paired with the schema's `glitch` group)
    that tells the writer to fold each sample's drawn `(log_dv, log10 β)` into
    the θ vector's glitch columns. DEFAULT False: glitches stay a simulator-only
    nuisance and the network marginalises them implicitly. See
    `core/parameters.py::glitch_group` and `simulator/offline_writer.py`.
    """

    rate_hz: float = 0.0
    n_max: int = 0
    family: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    # Legacy Bernoulli knob, resolved to rate_hz when rate_hz==0 and this is set.
    p_glitch: float | None = None
    # Opt-in explicit-glitch knobs (default = implicit marginalisation).
    count_mode: Literal["poisson", "exact"] = "poisson"
    in_theta: bool = False
    # SEGMENTED ONLY. Fraction of RECORDS drawn with no glitch in any chunk, on
    # top of the per-chunk Poisson process. A record is clean with probability
    # exp(-lambda n_seg) at lambda glitches per chunk, negligible at realistic
    # rates, so without this a glitch-free observation is outside the training
    # support and the exact segmented Wishart/Whittle reference can validate the
    # forward model but not the network. 0.0 (default) draws nothing extra (the
    # RNG stream is that of the plain Poisson process). Consumed by
    # `simulate_segmented.sample_segmented_glitch_inputs`; refused on the
    # non-segmented path (`cli/common.py`), where P(>=1) is already set by the
    # rate itself.
    clean_fraction: float = 0.0

    def to_dict(self) -> dict:
        out: dict[str, Any] = {
            "rate_hz": float(self.rate_hz),
            "n_max": int(self.n_max),
            "family": self.family,
            "params": dict(self.params),
            "count_mode": str(self.count_mode),
            "in_theta": bool(self.in_theta),
        }
        if self.p_glitch is not None:
            out["p_glitch"] = float(self.p_glitch)
        # Emitted only when non-zero, so a config without it round-trips to an
        # identical dict.
        if float(self.clean_fraction) != 0.0:
            out["clean_fraction"] = float(self.clean_fraction)
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "GlitchConfig":
        cf = float(d.get("clean_fraction", 0.0) or 0.0)
        if not 0.0 <= cf < 1.0:
            raise ValueError(
                f"glitch.clean_fraction must be in [0, 1); got {cf}. 1.0 would mean "
                "no glitches at all: set rate_hz: 0.0 instead."
            )
        return cls(
            rate_hz=float(d.get("rate_hz", 0.0)),
            n_max=int(d.get("n_max", 0)),
            family=d.get("family"),
            params=dict(d.get("params", {})),
            p_glitch=(None if d.get("p_glitch") is None else float(d["p_glitch"])),
            count_mode=str(d.get("count_mode", "poisson")),
            in_theta=bool(d.get("in_theta", False)),
            clean_fraction=cf,
        )

    def resolved_rate_hz(self, t_obs_seconds: float) -> float:
        """Resolve `rate_hz`, falling back to the legacy `p_glitch` Bernoulli alias."""
        if self.rate_hz > 0.0:
            return float(self.rate_hz)
        if self.p_glitch is not None and self.p_glitch > 0.0:
            import math
            return float(-math.log(1.0 - float(self.p_glitch)) / float(t_obs_seconds))
        return 0.0

    def effective_per_sample_probability(self, t_obs_seconds: float) -> float:
        """Per-sample P(>=1 glitch). Stored on each DatasetShard for diagnostics."""
        lam = self.resolved_rate_hz(t_obs_seconds) * float(t_obs_seconds)
        if lam <= 0.0:
            return 0.0
        import math
        return float(1.0 - math.exp(-lam))


@dataclass(frozen=True)
class MBHBConfig:
    """Massive-black-hole-binary injection configuration.

    Mirrors `GlitchConfig`: an MBHB is treated as one more additive transient the
    network must marginalise over. Defaults are a NO-OP (`family=None`,
    `rate_hz=0`), so a config without an MBHB round-trips through
    `to_dict`/`from_dict` unchanged.

    `rate_hz` gives `P(>=1) = 1 - exp(-rate_hz * t_obs)` per sample, clipped to
    `n_max` (which must be 1, see `SimulationMetadata.validate_mbhb`).
    `count_mode="exact"` forces one MBHB on every sample, for the explicit-theta
    configuration.

    `in_theta` is the sim-side switch (paired with a schema `mbhb` group) that folds
    each sample's parameters into theta. DEFAULT False: the MBHB stays a
    simulator-only nuisance.

    `dt_seconds` is the record time grid for the waveform and the link response. It
    must divide `freq.t_obs_seconds` exactly AND give a Nyquist above `freq.f_max`,
    because `delta_z` has to be defined on every fine bin up to `f_max`. At
    `f_max = 2.9e-2 Hz` that means `dt <= 17.2 s`; 10 s is the default, and the
    waveform stage's cost barely depends on `dt` (it is launch-overhead bound).

    `response`: `"exact_links"` (tier A, default) carries the Doppler and antenna
    modulation through the record; `"frozen_kernel"` (tier B) freezes the geometry
    at each sample's merger epoch, a cheaper approximation of tier A.

    `sub_chunk_size` is how many ACTIVE samples go through the time-domain stage at
    once. Deliberately independent of `sim_chunk_size`: the `(B, n_t)` polarisation
    and link arrays are the memory ceiling, not the noise stage's `(B, n_fine, 3, 3)`.
    """

    rate_hz: float = 0.0
    n_max: int = 0
    family: str | None = None
    count_mode: Literal["poisson", "exact"] = "poisson"
    in_theta: bool = False
    dt_seconds: float = 10.0
    response: Literal["exact_links", "frozen_kernel"] = "exact_links"
    sub_chunk_size: int = 256
    # Batch shapes are rounded UP to a multiple of this before reaching the jitted
    # waveform/response kernels. Without it the Poisson-varying active count
    # recompiles them on every chunk. See `simulator/mbhb.py::MBHB_SHAPE_QUANTUM`.
    shape_quantum: int = 64
    taper_seconds: float = 5.0e3
    tail_taper_seconds: float = 0.0
    modes: tuple[int, ...] = ()
    prior: dict[str, Any] = field(default_factory=dict)
    # SNR-TARGETED AMPLITUDE. When set, the drawn `log10_DL` is only a
    # reference distance: the waveform is rescaled per sample so that its STANDARD
    # matched-filter SNR (`simulator/snr.py` convention block: `sqrt(2 * sum dz^H
    # C^-1 dz)`) against THAT sample's TOTAL stochastic covariance equals a target
    # drawn from this box. The realised `log10_DL` is written back into the sample's
    # parameter row (the amplitude is exactly linear in 1/D_L, so the rescaled
    # injection IS the injection at the derived distance) and the realised SNR is
    # stored per sample, so nothing is lost.
    #
    # WHY this exists rather than a `log10_DL` box: at FIXED MBHB parameters the SNR
    # varies by well over an order of magnitude across prior theta draws, because
    # the transient sits at 0.5-2 mHz where the total PSD is dominated by the
    # galactic foreground and `log_Agal` spans 3 decades. That spread is wider than
    # any useful SNR box, so no fixed distance prior can deliver a controlled SNR
    # range.
    #
    # COST: this makes the transient's amplitude depend on theta (an
    # intrinsically quiet source on a loud foreground is scaled UP to reach its
    # target), so the training joint is NOT the astrophysical one, where amplitude
    # and background are independent. It is self-consistent (SBC/TARP use the same
    # joint), and it is the standard way to get controlled SNR coverage in a
    # marginalisation study, but a network trained this way has seen a narrower
    # range of contamination-to-background ratios than reality provides.
    #
    # `kind`: "log_uniform" (default, equal weight per octave) or "uniform".
    snr_target: dict[str, Any] = field(default_factory=dict)

    @property
    def enabled(self) -> bool:
        return self.family is not None and (
            self.rate_hz > 0.0 or self.count_mode == "exact"
        )

    @property
    def snr_target_enabled(self) -> bool:
        st = self.snr_target or {}
        return bool(st) and st.get("low") is not None and st.get("high") is not None

    def snr_target_box(self) -> tuple[float, float, str]:
        """`(low, high, kind)` with validation. Only call when enabled."""
        st = dict(self.snr_target or {})
        low, high = float(st["low"]), float(st["high"])
        kind = str(st.get("kind", "log_uniform"))
        if not (0.0 < low < high):
            raise ValueError(
                f"mbhb.snr_target needs 0 < low < high; got low={low}, high={high}"
            )
        if kind not in ("log_uniform", "uniform"):
            raise ValueError(
                f"mbhb.snr_target.kind must be 'log_uniform' or 'uniform'; got {kind!r}"
            )
        return low, high, kind

    def to_dict(self) -> dict:
        return {
            "rate_hz": float(self.rate_hz),
            "n_max": int(self.n_max),
            "family": self.family,
            "count_mode": str(self.count_mode),
            "in_theta": bool(self.in_theta),
            "dt_seconds": float(self.dt_seconds),
            "response": str(self.response),
            "sub_chunk_size": int(self.sub_chunk_size),
            "shape_quantum": int(self.shape_quantum),
            "taper_seconds": float(self.taper_seconds),
            "tail_taper_seconds": float(self.tail_taper_seconds),
            "modes": [int(m) for m in self.modes],
            "prior": dict(self.prior),
            "snr_target": dict(self.snr_target),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MBHBConfig":
        d = dict(d or {})
        return cls(
            rate_hz=float(d.get("rate_hz", 0.0)),
            n_max=int(d.get("n_max", 0)),
            family=d.get("family"),
            count_mode=str(d.get("count_mode", "poisson")),
            in_theta=bool(d.get("in_theta", False)),
            dt_seconds=float(d.get("dt_seconds", 10.0)),
            response=str(d.get("response", "exact_links")),
            sub_chunk_size=int(d.get("sub_chunk_size", 256)),
            shape_quantum=int(d.get("shape_quantum", 64)),
            taper_seconds=float(d.get("taper_seconds", 5.0e3)),
            tail_taper_seconds=float(d.get("tail_taper_seconds", 0.0)),
            modes=tuple(int(m) for m in d.get("modes", ()) or ()),
            prior=dict(d.get("prior", {})),
            snr_target=dict(d.get("snr_target", {}) or {}),
        )

    def effective_per_sample_probability(self, t_obs_seconds: float) -> float:
        """Per-sample P(>=1 MBHB). Stored on each DatasetShard for diagnostics."""
        if self.count_mode == "exact":
            return 1.0 if self.enabled else 0.0
        lam = float(self.rate_hz) * float(t_obs_seconds)
        if lam <= 0.0:
            return 0.0
        import math

        return float(1.0 - math.exp(-lam))


@dataclass(frozen=True)
class OrbitsConfig:
    """LISA orbit configuration.

    Selects the `lisaorbits` orbit family used to seed the static orbits
    HDF5 file. `keplerian` (default): static Keplerian orbits with unequal arm
    lengths. `equal_arm` uses `lisaorbits.EqualArmlengthOrbits` so the link-12
    single-arm transfer (used by the Muratore shapelet glitch injector) is
    exact. `esa_trailing` reads the numerically integrated ESA CReMA 1.0
    trajectory from the file `SIMRETURN_ESA_ORBITS` points at
    (`simulator/templates.py::ESA_TRAILING_ORBITS_SRC`),
    rebased to `t_init = 0`; its arm-length spread is several times the
    Keplerian one, the realistic end of the ladder.

    `T_arm_override_seconds` lets a unit test pin the arm-light-travel
    time to a known value (e.g. 8.3 s) without touching the orbits file.
    """

    kind: Literal["keplerian", "equal_arm", "esa_trailing"] = "keplerian"
    duration_years: float = 1.5
    dt_seconds: float = 8640.0
    T_arm_override_seconds: float | None = None

    def to_dict(self) -> dict:
        out = asdict(self)
        if out["T_arm_override_seconds"] is None:
            out.pop("T_arm_override_seconds")
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "OrbitsConfig":
        return cls(
            kind=d.get("kind", "keplerian"),
            duration_years=float(d.get("duration_years", 1.5)),
            dt_seconds=float(d.get("dt_seconds", 8640.0)),
            T_arm_override_seconds=(
                None
                if d.get("T_arm_override_seconds") is None
                else float(d["T_arm_override_seconds"])
            ),
        )


@dataclass(frozen=True)
class FreqGrid:
    """Frequency-grid description (enough to reconstruct the grid).

    `t_obs_seconds` is the observation time; it sets `Δf_obs = 1/T_obs`, the
    physical Fourier resolution, and hence the Welch DOF of a coarse bin,
    `round(Δf_cg,j / Δf_obs)` (`ctx.n_fine_per_cg_physical`). The simulator's
    coarse-grain statistics use the COUNT of fine bins per coarse bin
    (`ctx.n_fine_per_cg`) as the DOF; the two agree only when the fine grid is
    linear at Δf_obs (`cg_scheme="hybrid_fourier"` by construction), not on the
    geomspace grid of the default "log" scheme. See
    `simulator.coarse_grain.derive_n_fine`.

    `n_fine` is the resolution of our simulator's *internal* fine grid
    used for the complex-Gaussian draw. When `None` it is the full physical
    Fourier bin count `round((f_max - f_min) · T_obs)` (`effective_n_fine`);
    a smaller explicit value trades per-bin statistics for memory (e.g. a CPU
    smoke test). Refused under `hybrid_fourier`.
    """

    f_min: float
    f_max: float
    t_obs_seconds: float = 3.15576e7  # 1 year; defaults to keep unit tests working
    n_fine: int | None = None
    n_cg: int = 400
    cg_scheme: Literal["log", "linear", "hybrid_fourier"] = "log"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FreqGrid":
        nf = d.get("n_fine")
        return cls(
            f_min=float(d["f_min"]),
            f_max=float(d["f_max"]),
            t_obs_seconds=float(d.get("t_obs_seconds", 3.15576e7)),
            n_fine=None if nf is None else int(nf),
            n_cg=int(d.get("n_cg", 400)),
            cg_scheme=d.get("cg_scheme", "log"),
        )

    @property
    def delta_f_obs(self) -> float:
        """Observation-derived frequency resolution [Hz].

        For `cg_scheme="hybrid_fourier"` this is `df = 1/T_chunk`, the spacing
        of the chunk's own Fourier grid: a segmented run sets `t_obs_seconds` to
        T_chunk, not to the record length (`SegmentConfig.n_seg · t_obs_seconds`).
        """
        return 1.0 / float(self.t_obs_seconds)

    @property
    def is_segmented_grid(self) -> bool:
        """True for the chunk-Fourier / hybrid-coarse scheme of the segmented pipeline."""
        return self.cg_scheme == "hybrid_fourier"

    def hybrid_partition(self):
        """The exact `SegmentedFreqPartition` backing `cg_scheme="hybrid_fourier"`.

        Cached on the identifying scalars, so calling this repeatedly (metadata
        accessors, cold-path checks, the reference likelihood) is cheap.
        """
        if not self.is_segmented_grid:
            raise ValueError(
                f"hybrid_partition() requires cg_scheme='hybrid_fourier'; "
                f"this grid is {self.cg_scheme!r}."
            )
        from .segment_grid import _cached_hybrid_partition

        return _cached_hybrid_partition(
            float(self.f_min), float(self.f_max),
            float(self.t_obs_seconds), int(self.n_cg),
        )

    def effective_n_fine(self) -> int:
        """Resolved `n_fine`: user override if set, else the full physical
        Fourier bin count `round((f_max - f_min) · T_obs)`.

        This matches `simulator.coarse_grain.derive_n_fine`. The simulator
        fine grid is geomspace ("log") or linspace ("linear") at this count;
        the coarse-grain DOF is `ctx.n_fine_per_cg` (the count of fine bins per
        coarse bin).

        For `cg_scheme="hybrid_fourier"` the fine grid IS the chunk's Fourier
        grid, so the count is `k_max - k_min + 1` and an `n_fine` override is
        meaningless: it is refused rather than silently ignored.
        """
        if self.is_segmented_grid:
            if self.n_fine is not None:
                raise ValueError(
                    "FreqGrid.n_fine cannot be set with cg_scheme='hybrid_fourier': "
                    "the fine grid IS the chunk's own Fourier grid "
                    "(df = 1/t_obs_seconds), so its size is derived, not chosen. "
                    "Set n_fine: null."
                )
            return self.hybrid_partition().n_fine
        if self.n_fine is not None:
            return int(self.n_fine)
        return int(round((self.f_max - self.f_min) * self.t_obs_seconds))

    def fine_freqs(self) -> np.ndarray:
        """Fine frequency grid (used by the simulator before coarse-graining).

        Spaced like the coarse grid's `cg_scheme` (geomspace for "log",
        linspace for "linear"), so every coarse bin receives roughly
        `n_fine / n_cg` of our fine bins. The *physical* Welch DOF per coarse
        bin comes from T_obs (see `delta_f_obs`), not from the count of our
        simulator's fine bins.

        `cg_scheme="hybrid_fourier"` breaks that convention deliberately: the
        grid is LINEAR at `df = 1/T_chunk`, i.e. the chunk's own Fourier grid,
        so the count of fine bins per coarse bin IS the physical Welch DOF and
        the two conventions coincide.
        """
        if self.is_segmented_grid:
            return self.hybrid_partition().fine_freqs
        nf = self.effective_n_fine()
        if self.cg_scheme == "log":
            return np.geomspace(self.f_min, self.f_max, nf).astype(np.float64)
        return np.linspace(self.f_min, self.f_max, nf, dtype=np.float64)

    def coarse_freqs(self) -> np.ndarray:
        """Coarse-grained output grid (the x-axis of the periodogram shards).

        For `cg_scheme="hybrid_fourier"` this returns the partition's `f_rep`,
        the ARITHMETIC MEAN of the Fourier frequencies in each bin, never the
        geometric midpoint of the bin edges. See `core/segment_grid.py`.
        """
        if self.is_segmented_grid:
            return self.hybrid_partition().f_rep
        if self.cg_scheme == "log":
            return np.logspace(np.log10(self.f_min), np.log10(self.f_max), self.n_cg)
        return np.linspace(self.f_min, self.f_max, self.n_cg, dtype=np.float64)


@dataclass(frozen=True)
class SegmentConfig:
    """Chunk / noise-block structure of the segmented (nonstationary) pipeline.

    Three timescales:

      - the SIGNAL (galaxy + cosmo) is shared over the whole record,
        `T_total = n_seg · T_chunk`;
      - the NOISE LEVEL is constant within each of `n_block` blocks of
        `T_block = (n_seg / n_block) · T_chunk`;
      - one data token per CHUNK of `T_chunk = FreqGrid.t_obs_seconds`, and
        there are `n_seg` of them.

    **`n_seg % n_block == 0` is a hard constraint**, not a convenience. Aligning
    chunk edges with block edges means every chunk sees an exactly stationary
    process, which kills the Dirichlet-tail off-diagonal structure that
    Cornish's Gramian (arXiv:2607.13168) gives a piecewise-constant level.
    A misaligned chunk would straddle a level jump and the diagonal Wishart
    would silently stop being the exact sampling distribution.

    Defaults are the single-segment case (`n_seg = n_block = 1`), so `segments`
    is inert unless a config asks for it.

    `t_chunk_seconds` is an OPTIONAL cross-check: T_chunk is by definition
    `FreqGrid.t_obs_seconds` (that is what sets the chunk's Fourier resolution).
    When set it must agree, and `SimulationMetadata.validate_segments()` raises
    if it does not: cheap insurance against a YAML where the two drifted.

    `sigma_block_level` is the prior sd of the per-block log-level deviations,
    in natural-log PSD (0.2 = 20% in PSD; the literature behind it, Alvey
    arXiv:2408.00832, arXiv:2507.06300 and Edwards' repointing scenario at 3.5
    sigma, is in `core.parameters.block_level_group`). 0.0 drops the group.
    """

    n_seg: int = 1
    n_block: int = 1
    t_chunk_seconds: float | None = None
    sigma_block_level: float = 0.2

    def __post_init__(self) -> None:
        if self.n_seg < 1:
            raise ValueError(f"SegmentConfig.n_seg must be >= 1; got {self.n_seg}")
        if self.n_block < 1:
            raise ValueError(f"SegmentConfig.n_block must be >= 1; got {self.n_block}")
        if self.n_seg % self.n_block != 0:
            raise ValueError(
                f"SegmentConfig: n_seg={self.n_seg} must be an exact multiple of "
                f"n_block={self.n_block}. Chunk edges MUST align with noise-block "
                "edges (plan §1.1 A3); a straddling chunk breaks the exact "
                "piecewise-stationarity the diagonal Wishart relies on."
            )
        ################################################################
        ###  BLOCK LEVELS (prior zeroing)                            ###
        ###  0.0 means "every block shares one noise level":         ###
        ###  `with_block_level_group` drops the group, so theta has  ###
        ###  no block-level slots and every block gets the same      ###
        ###  covariance. Negative is an error. Useful for isolating  ###
        ###  the per-link effect from the per-block one in a         ###
        ###  segmented run.                                          ###
        ################################################################
        if self.sigma_block_level < 0.0:
            raise ValueError(
                f"SegmentConfig.sigma_block_level must be >= 0; got "
                f"{self.sigma_block_level} (0.0 means every block shares one "
                "noise level, i.e. no per-block deviations)."
            )

    @property
    def enabled(self) -> bool:
        """False for the legacy single-chunk case (`n_seg == 1`)."""
        return self.n_seg > 1

    @property
    def seg_per_block(self) -> int:
        """Number of chunks in each noise block (e.g. 7 for n_seg = 35, n_block = 5)."""
        return self.n_seg // self.n_block

    def block_of_segment(self) -> np.ndarray:
        """`(n_seg,)` int64 map chunk index -> block index."""
        return np.arange(self.n_seg, dtype=np.int64) // self.seg_per_block

    def segments_of_block(self, b: int) -> np.ndarray:
        """`(seg_per_block,)` int64 chunk indices belonging to block `b`."""
        if not 0 <= int(b) < self.n_block:
            raise IndexError(f"block {b} out of range [0, {self.n_block})")
        s = self.seg_per_block
        return np.arange(int(b) * s, (int(b) + 1) * s, dtype=np.int64)

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["t_chunk_seconds"] is not None:
            d["t_chunk_seconds"] = float(d["t_chunk_seconds"])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SegmentConfig":
        tc = d.get("t_chunk_seconds")
        return cls(
            n_seg=int(d.get("n_seg", 1)),
            n_block=int(d.get("n_block", 1)),
            t_chunk_seconds=None if tc is None else float(tc),
            sigma_block_level=float(d.get("sigma_block_level", 0.2)),
        )


@dataclass(frozen=True)
class PreprocessingConfig:
    """What's been applied to (theta, x) before the shards hit disk.

    Shards are written with model-ready float32 data: theta has been
    prior-scaled to [-1, 1] (if `normalize_params`) and z-scored (if
    `z_score_data`); x has been ref-PSD-subtracted (single-channel layout, if
    `normalize_by_ref_psd`; the XYZ layouts are matrix-whitened instead) and
    z-scored. Stats live in `<data_root>/zscore_stats.npz`; this sidecar just
    remembers which transforms were enabled so inference can invert them.
    """

    normalize_params: bool = True
    normalize_by_ref_psd: bool = True
    z_score_data: bool = True
    n_bootstrap: int = 2048
    # Estimator for the per-node z-score location/scale:
    #   "moment" (default): mean / std. Fragile on heavy-tailed data.
    #   "robust": median / 1.4826·MAD. Required for glitch-mixed XYZ runs,
    #     where the cross-band bright tail from rare bright link-12 glitches
    #     destroys a moment-based std and squashes the SGWB+noise signal to ~0
    #     after z-scoring.
    zscore_kind: str = "moment"
    # FLOOR on the per-node z-score scale, `std = max(scale, zscore_min_std)`.
    # It BINDS on channels whose whitened scale is ~1e-2 by construction (e.g.
    # the segmented layout's channel 11, `det/tr^3`), where it under-scales that
    # channel without muting it. Changing it changes the DATA, so it must never
    # be touched mid-run, nor between the two arms of an objective head-to-head.
    zscore_min_std: float = 1.0e-2
    # Selects between the two SEGMENTED shard layouts:
    #   False (default) -> "matrix9_xyz_seg": the 22 pooled scale-free channels.
    #   True            -> "amplitude6_xyz_seg": the above PLUS `z_amp`, the 6
    #                      `asinh` float16 amplitude channels on the FULL chunk
    #                      Fourier grid (6 x n_fine float16 per chunk).
    # Inert on every non-segmented layout. The pooled block is identical between
    # the two layouts by construction (the amplitude layout is strictly `x` plus
    # one extra array), so the two form a controlled comparison.
    store_amplitudes: bool = False

    # ------------------------------------------------------------------------
    # CROSS-CHANNEL REPRESENTATION for the non-segmented `matrix9_xyz` layout.
    #
    #   "linear" (default): stores `Re S~_ij`, `Im S~_ij` directly.
    #   "coherence":        stores `Re g_ij`, `Im g_ij` with the complex
    #                       coherence `g_ij = S~_ij / sqrt(S~_ii S~_jj)`.
    #
    # `coherence` is `MatrixWhitening.to_scale_free_9channel`, already used by the
    # segmented layout, with an exact inverse (`from_scale_free_9channel`). Why: on
    # the linear layout the cross channels are products of amplitudes, so they
    # inherit twice the whitened diagonal's dynamic range over the prior, and no
    # single linear scale normalises them next to the log-diagonals. `|g| <= 1` by
    # Cauchy-Schwarz, so the coherence BOUNDS the channel instead of compressing
    # it, and it turns the rank-1 `N_j = 1` bins into a sharp `|g| = 1` flag
    # instead of a scale problem.
    #
    # RECORDED HERE because it is not invertible without knowing which was used:
    # `inference/sampling.py`, the writers and the device packer dispatch on it.
    cross_channel_repr: str = "linear"
    # Diagonal floor for the `coherence` path: a COEFFICIENT on the per-bin
    # whitened trace, `floor_k = c * tr(S~)/3`, not a value in whitened units (at
    # the reference `tr(S~)/3` is ~1). Relative because the whitened SAMPLE
    # diagonal spans many decades over the prior: an absolute floor would sit
    # inside the legitimate range and let `max(tr S~)` into the round-off bound on
    # `|g| - 1`; with the relative floor the trace cancels out of the bound. Full
    # argument in the banner in `data/whitening.py`. Ignored when repr is
    # "linear", whose 1e-100 floor can never fire either way.
    coherence_diag_floor: float = 1.0e-6

    # WHITENING REFERENCE. Which stochastic components the `MatrixWhitening`
    # reference covariance is built from, and at what parameter values.
    #
    #   components: any subset of ("noise", "galaxy", "cosmo") that contains
    #               "noise"; default ("noise",).
    #   values:     optional overrides for the reference point, e.g.
    #                 {"galaxy": {"log_A": -42.5, "log_fr1": -2.75, "log_frk": -2.75}}
    #               Anything not given falls back to each coordinate's natural
    #               reference (`simulator/templates.py`: noise splines at 0 = the
    #               LISA mission-spec OMS+TM ASD, analytic amplitudes at their
    #               fiducials, normal specs at `loc`, the galaxy at
    #               `GALAXY_WHITENING_REFERENCE`).
    #
    # WHY this is configurable: the whitener's job is to make the network's input
    # order unity, and in the galactic-foreground band (0.1-1 mHz) the
    # instrument-noise-only reference sits far below the true total covariance,
    # so the whitened diagonal is well above 1 there, with the galactic prior's 3
    # decades on top. Adding the galaxy at its prior median re-centres that band.
    # It does NOT shrink the global dynamic range, because the galaxy amplitude
    # prior is 3 decades wide: that part is what `cross_channel_repr: coherence`
    # is for. The two fixes are complementary, not alternatives.
    #
    # The SGWB is deliberately NOT in the default component set: it is the science
    # target, its prior spans 5 decades, and whitening by it would bake a prior
    # choice into the data representation.
    whitening_components: tuple[str, ...] = ("noise",)
    whitening_values: dict[str, Any] = field(default_factory=dict)
    # HOW the reference covariance is factored. "cholesky" (default) is the full
    # matrix whitening `L^-1 S L^-H`. "diagonal" divides each channel by its OWN
    # fiducial auto-power, with no channel mixing at all.
    #
    # Only an AET-diagonal analysis needs "diagonal", and only because of its T
    # channel. `np.linalg.cholesky` is LOWER-triangular, so under "cholesky" the
    # whitened (0,0) element is already `S_00 / C_00` up to float round-off in
    # `L_ref_inv`: a pure scalar divide that cannot see another channel, so a
    # single-channel analysis is already diagonally whitened under "cholesky"
    # (and stays on it). The protection does not extend past row 0: decomposed at
    # `S = C_ref`, the whitened A and E diagonals are almost purely their own
    # term, while the whitened T diagonal is a large own contribution cancelled by
    # a large foreign one, a cancellation residue rather than T's spectrum.
    # See `data/whitening.py:MatrixWhitening.from_C_noise_ref`.
    whitening_factorisation: str = "cholesky"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PreprocessingConfig":
        kind = str(d.get("zscore_kind", "moment"))
        if kind not in ("moment", "robust"):
            raise ValueError(
                f"PreprocessingConfig.zscore_kind must be 'moment' or 'robust'; got {kind!r}"
            )
        repr_ = str(d.get("cross_channel_repr", "linear"))
        if repr_ not in ("linear", "coherence"):
            raise ValueError(
                "PreprocessingConfig.cross_channel_repr must be 'linear' or "
                f"'coherence'; got {repr_!r}"
            )
        fact = str(d.get("whitening_factorisation", "cholesky"))
        if fact not in ("cholesky", "diagonal"):
            raise ValueError(
                "PreprocessingConfig.whitening_factorisation must be 'cholesky' "
                f"or 'diagonal'; got {fact!r}"
            )
        comps = tuple(str(c) for c in (d.get("whitening_components") or ("noise",)))
        allowed = {"noise", "galaxy", "cosmo"}
        bad = [c for c in comps if c not in allowed]
        if bad:
            raise ValueError(
                f"PreprocessingConfig.whitening_components has unknown entries {bad}; "
                f"allowed: {sorted(allowed)}"
            )
        if "noise" not in comps:
            raise ValueError(
                "PreprocessingConfig.whitening_components must contain 'noise': the "
                "instrument noise is the only component present at every frequency, "
                "so dropping it makes the reference covariance singular at the band "
                f"edges. Got {comps}."
            )
        if len(set(comps)) != len(comps):
            raise ValueError(f"whitening_components has duplicates: {comps}")
        vals = dict(d.get("whitening_values") or {})
        bad_v = [k for k in vals if k not in allowed]
        if bad_v:
            raise ValueError(
                f"PreprocessingConfig.whitening_values has unknown keys {bad_v}; "
                f"allowed: {sorted(allowed)}"
            )
        floor = float(d.get("coherence_diag_floor", 1.0e-6))
        if not floor > 0.0:
            raise ValueError(f"coherence_diag_floor must be > 0; got {floor}")
        z_floor = float(d.get("zscore_min_std", 1.0e-2))
        if not z_floor > 0.0:
            raise ValueError(f"zscore_min_std must be > 0; got {z_floor}")
        return cls(
            normalize_params=bool(d.get("normalize_params", True)),
            normalize_by_ref_psd=bool(d.get("normalize_by_ref_psd", True)),
            z_score_data=bool(d.get("z_score_data", True)),
            n_bootstrap=int(d.get("n_bootstrap", 2048)),
            zscore_kind=kind,
            zscore_min_std=z_floor,
            store_amplitudes=bool(d.get("store_amplitudes", False)),
            cross_channel_repr=repr_,
            coherence_diag_floor=floor,
            whitening_components=comps,
            whitening_values=vals,
            whitening_factorisation=fact,
        )


# Config-facing names for the likelihood the reference (eryn/dynesty) MCMC
# posterior assumes. Deliberately phrased in physics terms (not the internal
# `glitch_mode`) so a sim config can declare it explicitly.
REFERENCE_LIKELIHOODS = (
    "background",                           # SGWB + noise (+cosmo): central complex Wishart
    "background_with_glitch",               # + explicit glitch in theta: L1 non-central Wishart
    "background_with_glitch_marginalized",  # glitch integrated out: L2 Laplace/GN marginal
)
_GLITCH_LIKELIHOOD_MODES = ("exact", "series", "central_augmented")


@dataclass(frozen=True)
class ReferenceConfig:
    """Which likelihood the reference (eryn/dynesty) MCMC posterior assumes.

    Selected by `likelihood` (config-facing, simulator-neutral wording):

      - "background" (default): the SGWB + instrument-noise model only (galactic
        confusion, plus the cosmological power law when the schema carries a
        `cosmo` group). Central complex Wishart; theta carries NO glitch
        non-centrality. The `glitch_mode=None` (central) path of
        `build_reference_loglikelihood`.
      - "background_with_glitch": the explicit-glitch model with the glitch
        amplitude params in theta. L1 exact non-central complex Wishart
        (`reference/noncentral_wishart.py`). Requires a `glitch` schema group
        and a multi-channel (XYZ/AET) run. `glitch_mode` picks the L1 numerical
        sub-method.
      - "background_with_glitch_marginalized": the glitch integrated out
        analytically (theta = galaxy+noise). L2 Laplace / single Gauss-Newton
        marginal (`reference/marginal_wishart.py`). It needs the retained fine
        d_f + a fixed glitch fiducial x0, so it is built by
        `build_l2_marginal_loglikelihood`, NOT `build_reference_loglikelihood`
        (and not by the offline sim-side eryn pass).

    `glitch_mode` is the L1 numerical sub-method, consulted only for
    "background_with_glitch": "exact" (rank-1 Bessel 0F1, production), "series"
    (rank-2 Schur, low-SNR validation), or "central_augmented" (C~=C+M/N).

    `blocks` restricts the likelihood to a subset of the 3 channels,
    as a list of INDEX BLOCKS into the stored `(n_cg, 3, 3)` covariance. One
    complex Wishart of dimension `p = len(block)` is built per block and their
    log-likelihoods are SUMMED. The same index list slices both the observation
    and the model covariance, so they cannot desync.

        None (default)      -> the full 3x3
        [[0]]               -> p=1 on channel 0 (A under AET) = the
                               Whittle-gamma likelihood
        [[0], [1], [2]]     -> three p=1 Wisharts summed, i.e. the three
                               autos treated as INDEPENDENT: a deliberately
                               MISSPECIFIED diagonal analysis (the autos are
                               not independent)
        [[0, 1, 2]]         -> the full 3x3 written explicitly

    Single-channel runs (`channels` in ("X", "A")) ignore it: there is only one
    channel to select and the p=1 branch is already what they build.
    """

    likelihood: str = "background"
    glitch_mode: str = "exact"
    blocks: tuple[tuple[int, ...], ...] | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["blocks"] = None if self.blocks is None else [list(b) for b in self.blocks]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ReferenceConfig":
        lk = str(d.get("likelihood", "background"))
        if lk not in REFERENCE_LIKELIHOODS:
            raise ValueError(
                f"ReferenceConfig.likelihood must be one of {REFERENCE_LIKELIHOODS}; got {lk!r}"
            )
        gm = str(d.get("glitch_mode", "exact"))
        if gm not in _GLITCH_LIKELIHOOD_MODES:
            raise ValueError(
                f"ReferenceConfig.glitch_mode must be one of {_GLITCH_LIKELIHOOD_MODES}; got {gm!r}"
            )
        blocks = d.get("blocks")
        if blocks is not None:
            blocks = tuple(tuple(int(i) for i in b) for b in blocks)
            if not blocks:
                raise ValueError("ReferenceConfig.blocks, if given, must be non-empty")
            seen: list[int] = []
            for b in blocks:
                if not b:
                    raise ValueError(f"ReferenceConfig.blocks has an empty block: {blocks}")
                if any(i < 0 or i > 2 for i in b):
                    raise ValueError(
                        f"ReferenceConfig.blocks indices must be in 0..2 (the TDI "
                        f"channel axis); got {blocks}"
                    )
                if len(set(b)) != len(b):
                    raise ValueError(f"ReferenceConfig.blocks has a repeated index: {b}")
                seen.extend(b)
            if len(set(seen)) != len(seen):
                raise ValueError(
                    f"ReferenceConfig.blocks reuses a channel across blocks, which "
                    f"would double-count that channel's data: {blocks}"
                )
        return cls(likelihood=lk, glitch_mode=gm, blocks=blocks)


@dataclass(frozen=True)
class SimulationMetadata:
    """Everything downstream needs to interpret a dataset or checkpoint.

    Saved as the `metadata.json` sidecar of every dataset and inside every
    model checkpoint. `templates_hash` is carried but not set by the pipeline
    (None).
    """

    schema: ParameterSchema
    freq: FreqGrid
    channels: ChannelSet = "X"
    tdi_gen: TDIGeneration = "2.0"
    t0_seconds: float = 0.0
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    galaxy: GalaxyConfig = field(default_factory=GalaxyConfig)
    cosmo: CosmoConfig = field(default_factory=CosmoConfig)
    glitch: GlitchConfig = field(default_factory=GlitchConfig)
    # MBHB transient. Default is a no-op, so a config without an MBHB round-trips
    # unchanged.
    mbhb: MBHBConfig = field(default_factory=MBHBConfig)
    orbits: OrbitsConfig = field(default_factory=OrbitsConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    # Which likelihood the reference (eryn/dynesty) MCMC posterior assumes.
    # Default "background" (central Wishart).
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    # Chunk / noise-block structure. Default (1, 1) is the single-chunk case.
    segments: SegmentConfig = field(default_factory=SegmentConfig)
    # Which simulator hot path to use. The default draws on the full physical
    # fine grid by Cholesky, then coarse-grains. "direct_coarse_wishart" draws
    # ComplexWishart_{k_j}(C_j/k_j) directly per coarse bin.
    # "segmented_fine_cholesky" is the segmented path: one Cholesky per noise
    # block on the chunk's own Fourier grid, reused by that block's chunks.
    simulator_draw_method: Literal[
        "fine_cholesky_coarse_grain", "direct_coarse_wishart", "segmented_fine_cholesky"
    ] = "fine_cholesky_coarse_grain"
    templates_hash: str | None = None
    backgrounds_version: str | None = None
    simreturn_version: str | None = None

    # --- derived views / validation --------------------------------------

    @property
    def t_chunk_seconds(self) -> float:
        """One chunk's duration [s]: by definition `freq.t_obs_seconds`."""
        return float(self.freq.t_obs_seconds)

    @property
    def t_total_seconds(self) -> float:
        """Full record length [s] = `n_seg · T_chunk`. Equals T_chunk when n_seg=1."""
        return float(self.segments.n_seg) * self.t_chunk_seconds

    @property
    def t_block_seconds(self) -> float:
        """Noise-block duration [s] = `seg_per_block · T_chunk`."""
        return float(self.segments.seg_per_block) * self.t_chunk_seconds

    def validate_segments(self) -> None:
        """Raise if the segment block and the frequency grid disagree.

        Checks the cross-consistency that no single dataclass can see:
        `SegmentConfig.t_chunk_seconds` (optional, informational) against
        `FreqGrid.t_obs_seconds` (authoritative), and that a segmented run uses
        the segmented grid scheme and draw method. Cheap; call it from the CLI
        materialiser and from the cold-path context builders.
        """
        seg = self.segments
        if seg.t_chunk_seconds is not None:
            if not np.isclose(seg.t_chunk_seconds, self.t_chunk_seconds, rtol=1e-12, atol=0.0):
                raise ValueError(
                    f"segments.t_chunk_seconds={seg.t_chunk_seconds!r} disagrees with "
                    f"freq.t_obs_seconds={self.t_chunk_seconds!r}. T_chunk IS "
                    "freq.t_obs_seconds (it sets the chunk's Fourier resolution); "
                    "drop the duplicate key or make them equal."
                )
        if seg.enabled and not self.freq.is_segmented_grid:
            raise ValueError(
                f"segments.n_seg={seg.n_seg} > 1 requires "
                "freq.cg_scheme='hybrid_fourier' (the chunk's own Fourier grid). "
                f"Got cg_scheme={self.freq.cg_scheme!r}: that grid's DOF profile is "
                "not that of a real chunked observation (plan §2)."
            )
        if seg.enabled and self.simulator_draw_method != "segmented_fine_cholesky":
            raise ValueError(
                f"segments.n_seg={seg.n_seg} > 1 requires "
                "simulator.draw_method='segmented_fine_cholesky'; got "
                f"{self.simulator_draw_method!r}."
            )
        if self.simulator_draw_method == "segmented_fine_cholesky" and not seg.enabled:
            raise ValueError(
                "simulator.draw_method='segmented_fine_cholesky' needs a "
                "`segments:` block with n_seg > 1."
            )

    def validate_mbhb(self) -> None:
        """Raise if the MBHB block is inconsistent with the rest of the run.

        No-op when the MBHB is disabled.
        Call from the CLI materialiser and from the cold-path context builders.
        """
        m = self.mbhb
        if not m.enabled:
            return

        if m.n_max != 1:
            raise ValueError(
                f"mbhb.n_max must be 1 (got {m.n_max}): a superposition of MBHBs in "
                "one record is out of scope for v1."
            )
        if self.freq.cg_scheme != "hybrid_fourier":
            raise ValueError(
                f"mbhb requires freq.cg_scheme='hybrid_fourier' (got "
                f"{self.freq.cg_scheme!r}). Only then is the simulator's fine grid the "
                "record's own Fourier grid, which is what makes the rfft band slice "
                "exact. On the legacy geomspace grid the fake fine bins outnumber the "
                "physical Fourier bins by 42x at 1e-4 Hz and undercount by 7x at "
                "2.9e-2 Hz, so a deterministic transient would have its "
                "matched-filter SNR misallocated across the band by those factors."
            )
        if self.simulator_draw_method != "fine_cholesky_coarse_grain":
            raise ValueError(
                f"mbhb requires simulator.draw_method='fine_cholesky_coarse_grain' "
                f"(got {self.simulator_draw_method!r}): delta_z is added to the "
                "complex-normal fine-grid draw before the periodogram is formed, and "
                "the direct-Wishart path has no such draw to add it to."
            )
        if self.segments.enabled:
            raise NotImplementedError(
                "mbhb with segments.enabled is not wired yet. The spectral stage "
                "already emits (n_chunks, 3, n_fine) and needs no redesign, but the "
                "segmented writer does not pass an MBHB delta_z. Keep n_seg = 1."
            )
        if self.glitch.resolved_rate_hz(self.freq.t_obs_seconds) > 0.0:
            raise ValueError(
                "mbhb and glitch cannot both be enabled in v1. Their Fourier "
                "normalisations differ by sqrt(2) on purpose (glitch.py keeps a "
                "deliberate 1/sqrt(2) offset folded into its log_dv prior for "
                "run43/44 reproducibility; the MBHB uses the true noise footing), so "
                "a run containing both would mix two amplitude conventions with no "
                "way to tell them apart downstream."
            )

        if m.snr_target_enabled:
            # Validates the box (raises on low >= high or an unknown kind).
            low, high, _kind = m.snr_target_box()
            if m.in_theta:
                raise ValueError(
                    "mbhb.snr_target cannot be combined with mbhb.in_theta=True: the "
                    "rescaling CHANGES the amplitude away from the drawn log10_DL, so "
                    "the injected source would no longer be the theta the posterior is "
                    "scored against. Use a log10_DL prior for the explicit-parameter "
                    "run, and snr_target only for marginalisation runs."
                )
            if str(self.channels) not in ("XYZ", "AET"):
                raise ValueError(
                    "mbhb.snr_target requires a multi-channel run (XYZ/AET): the "
                    "target SNR is defined against the full 3x3 total covariance. "
                    f"Got channels={self.channels!r}."
                )
            del low, high

        # dt must divide the record AND reach f_max.
        n = self.freq.t_obs_seconds / m.dt_seconds
        if abs(n - round(n)) > 1e-9:
            raise ValueError(
                f"mbhb.dt_seconds={m.dt_seconds!r} does not divide "
                f"freq.t_obs_seconds={self.freq.t_obs_seconds!r} into a whole number "
                f"of samples ({n!r}); the rfft frequencies would not be exactly "
                "k/T_obs and the band slice would need interpolation."
            )
        nyquist = 0.5 / m.dt_seconds
        if nyquist < self.freq.f_max:
            raise ValueError(
                f"mbhb.dt_seconds={m.dt_seconds!r} gives Nyquist {nyquist:.4g} Hz, "
                f"below freq.f_max={self.freq.f_max:.4g} Hz. delta_z must be defined "
                f"on EVERY fine bin up to f_max, so dt must be <= "
                f"{0.5 / self.freq.f_max:.4g} s."
            )

        if m.in_theta and "mbhb" not in self.schema.groups:
            raise ValueError(
                "mbhb.in_theta=true but the schema has no `mbhb` group: the writer "
                "would build the source from theta columns that do not exist."
            )
        if (not m.in_theta) and "mbhb" in self.schema.groups:
            raise ValueError(
                "the schema carries an `mbhb` group but mbhb.in_theta is false: theta "
                "would hold unfed MBHB columns. Keep the two in lockstep."
            )

    # --- serialisation ---------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "schema": self.schema.to_dict(),
            "freq": self.freq.to_dict(),
            "channels": self.channels,
            "tdi_gen": self.tdi_gen,
            "t0_seconds": float(self.t0_seconds),
            "noise": self.noise.to_dict(),
            "galaxy": self.galaxy.to_dict(),
            "cosmo": self.cosmo.to_dict(),
            "glitch": self.glitch.to_dict(),
            "mbhb": self.mbhb.to_dict(),
            "orbits": self.orbits.to_dict(),
            "preprocessing": self.preprocessing.to_dict(),
            "reference": self.reference.to_dict(),
            "segments": self.segments.to_dict(),
            "simulator_draw_method": self.simulator_draw_method,
            "templates_hash": self.templates_hash,
            "backgrounds_version": self.backgrounds_version,
            "simreturn_version": self.simreturn_version,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SimulationMetadata":
        return cls(
            schema=ParameterSchema.from_dict(d["schema"]),
            freq=FreqGrid.from_dict(d["freq"]),
            channels=d.get("channels", "X"),
            tdi_gen=d.get("tdi_gen", "2.0"),
            t0_seconds=float(d.get("t0_seconds", 0.0)),
            noise=NoiseConfig.from_dict(d.get("noise", {})),
            galaxy=GalaxyConfig.from_dict(d.get("galaxy", {})),
            cosmo=CosmoConfig.from_dict(d.get("cosmo", {})),
            glitch=GlitchConfig.from_dict(d.get("glitch", {})),
            mbhb=MBHBConfig.from_dict(d.get("mbhb", {})),
            orbits=OrbitsConfig.from_dict(d.get("orbits", {})),
            preprocessing=PreprocessingConfig.from_dict(d.get("preprocessing", {})),
            reference=ReferenceConfig.from_dict(d.get("reference", {})),
            segments=SegmentConfig.from_dict(d.get("segments", {})),
            simulator_draw_method=d.get(
                "simulator_draw_method", "fine_cholesky_coarse_grain"
            ),
            templates_hash=d.get("templates_hash"),
            backgrounds_version=d.get("backgrounds_version"),
            simreturn_version=d.get("simreturn_version"),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, s: str) -> "SimulationMetadata":
        return cls.from_dict(json.loads(s))


@dataclass(frozen=True)
class TokenMetadata:
    """What the embedding produced for the model.

    Stored as `ModelCheckpoint.token_metadata` so the score network can be
    rebuilt after unpickle (`training.checkpoint.rebuild_apply_fn`) without the
    embedder instance being live.
    """

    embedder_cls_name: str
    n_tokens: int
    token_dim: int
    band_ranges: tuple[tuple[int, int], ...] | None = None
    embedder_extra_kwargs: dict[str, Any] = field(default_factory=dict)
    # Which output head(s) the score network exposes (the objectives seam):
    #   None / "single_score" (DSM) | "velocity" (FM) | "dual_denoiser" |
    #   "dual_raw" (velocity + denoiser / raw score; see `model/score_network.py`).
    # None on legacy checkpoints -> treated as "single_score" (rebuild_apply_fn
    # reads this via getattr with a None fallback, and an old pickled
    # TokenMetadata instance resolves the class-level default).
    head_spec: str | None = None

    def to_dict(self) -> dict:
        return {
            "embedder_cls_name": self.embedder_cls_name,
            "n_tokens": int(self.n_tokens),
            "token_dim": int(self.token_dim),
            "band_ranges": (
                None if self.band_ranges is None
                else [list(br) for br in self.band_ranges]
            ),
            "embedder_extra_kwargs": dict(self.embedder_extra_kwargs),
            "head_spec": self.head_spec,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TokenMetadata":
        br = d.get("band_ranges")
        return cls(
            embedder_cls_name=d["embedder_cls_name"],
            n_tokens=int(d["n_tokens"]),
            token_dim=int(d["token_dim"]),
            band_ranges=None if br is None else tuple(tuple(int(x) for x in b) for b in br),
            embedder_extra_kwargs=dict(d.get("embedder_extra_kwargs", {})),
            head_spec=d.get("head_spec"),
        )


@dataclass(frozen=True)
class DiffusionMetadata:
    """SDE hyperparameters so post-training samplers match train-time schedule.

    `sigma_min` / `sigma_max` matter for VESDE, `beta_min` / `beta_max` for
    VPSDE, `scale_min` for both. All fields are always populated (no `None`
    defaults) so downstream code never has to guess.

    `scale_min` is the floor of `output_scale_fn`'s `sqrt(Σ variance)` clamp
    used by scoresbibm's `init_sde_related`. `model/sde.py` fills an unset value
    with scoresbibm's own defaults: 0 for VPSDE (no floor needed, the variance
    stays O(1)) and 1e-3 for VESDE (the variance can collapse to 0 at small t
    and must be clipped). The dataclass default 1e-3 applies only to a bare
    constructor.
    """

    sde_name: Literal["vpsde", "vesde"] = "vpsde"
    beta_min: float = 0.01
    beta_max: float = 10.0
    sigma_min: float = 0.01
    sigma_max: float = 10.0
    T_min: float = 1e-5
    T_max: float = 1.0
    scale_min: float = 1e-3

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DiffusionMetadata":
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in allowed})
