"""ParameterSchema: the canonical description of the theta vector.

Every downstream module (prior, task, embedder node-id layout, condition-mask
factory, reference-posterior likelihood, corner plots) reads its parameter
layout from a `ParameterSchema` instance rather than from module-global
`THETA_DIM / PRIOR_LOW / PRIOR_HIGH / PARAM_NAMES` constants. The schema is
serialisable (JSON) and is stored inside every dataset's metadata sidecar and
every model checkpoint, so a saved artifact always knows what its theta
vector means.

A schema is a list of `ParameterSpec`s grouped by semantic role (e.g.
"galactic", "inst_oms_spline", "perlink_tm"). Groups let downstream code select
parameters by role (e.g. `simulator/noise.py::split_theta`, the DAG in
`model/dag.py`) without hardcoding index offsets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np


PriorKind = Literal["uniform", "log_uniform", "normal"]

# Default truncation of a `prior="normal"` spec, in units of its own scale.
# 5 sigma clips 5.7e-7 of the mass, which is below any statistic this pipeline
# resolves, and buys three structural properties that are worth far more than
# that tail: (1) `low`/`high` stay meaningful, so eryn's bounded proposals,
# the corner-plot ranges, the guided-flow trust region and the theta-marginal
# checks work as for a uniform spec; (2) `normalize()` stays ONE affine map to
# [-1, 1] for every coordinate, so `inference/log_prob.py`'s Jacobian and
# `guided_flow`'s [-1, 1] clipping remain correct; (3) the prior has compact
# support, so `prior_log_prob` is finite or -inf, as for a uniform spec.
# Edwards' factor-2 repointing jump (ln 2 = 0.69 = 3.5 sigma at sigma = 0.2)
# sits comfortably inside.
DEFAULT_NORMAL_TRUNCATION_SIGMA: float = 5.0


@dataclass(frozen=True)
class ParameterSpec:
    """One scalar parameter in the theta vector.

    `low` / `high` are ALWAYS the hard support of the prior: for a
    `prior="normal"` spec they are the truncation bounds, and `loc` / `scale`
    carry the Gaussian's location and width. Every consumer that only needs a
    box (eryn bounds, corner ranges, the [-1, 1] normalisation) can therefore
    keep reading `low`/`high` and stays correct; only `sample_prior` and
    `prior_log_prob` need to know the shape. See `normal_spec`.
    """

    name: str
    group: str
    low: float
    high: float
    prior: PriorKind = "uniform"
    label: str | None = None  # LaTeX-style display label; falls back to name
    # Gaussian parameters: required iff prior == "normal", else must be None.
    loc: float | None = None
    scale: float | None = None

    def __post_init__(self) -> None:
        if self.high <= self.low:
            raise ValueError(
                f"ParameterSpec {self.name!r}: high ({self.high}) must be > low ({self.low})"
            )
        if self.prior not in ("uniform", "log_uniform", "normal"):
            raise ValueError(f"Unknown prior kind {self.prior!r} for {self.name!r}")
        if self.prior == "normal":
            if self.loc is None or self.scale is None:
                raise ValueError(
                    f"ParameterSpec {self.name!r}: prior='normal' requires loc and scale "
                    "(build it with `normal_spec`, which also derives the truncation bounds)."
                )
            if self.scale <= 0.0:
                raise ValueError(
                    f"ParameterSpec {self.name!r}: scale must be > 0; got {self.scale}"
                )
            if not (self.low < self.loc < self.high):
                raise ValueError(
                    f"ParameterSpec {self.name!r}: loc={self.loc} must lie strictly inside "
                    f"the truncation bounds [{self.low}, {self.high}]"
                )
        elif self.loc is not None or self.scale is not None:
            raise ValueError(
                f"ParameterSpec {self.name!r}: loc/scale are only meaningful for "
                f"prior='normal'; got prior={self.prior!r}"
            )

    @property
    def display_label(self) -> str:
        return self.label if self.label is not None else self.name

    @property
    def truncation_sigma(self) -> float:
        """Half-width of the support in units of `scale` (normal specs only)."""
        if self.prior != "normal":
            raise ValueError(f"{self.name!r} is not a normal spec")
        return 0.5 * (self.high - self.low) / float(self.scale)


def normal_spec(
    name: str,
    group: str,
    loc: float,
    scale: float,
    *,
    truncate_sigma: float = DEFAULT_NORMAL_TRUNCATION_SIGMA,
    label: str | None = None,
) -> ParameterSpec:
    """A truncated-Gaussian `ParameterSpec` with bounds at `loc ± truncate_sigma·scale`.

    Use this rather than constructing `ParameterSpec(prior="normal", ...)` by
    hand so the bounds and the Gaussian can never disagree. See
    `DEFAULT_NORMAL_TRUNCATION_SIGMA` for why the prior is truncated at all.
    """
    if truncate_sigma <= 0.0:
        raise ValueError(f"truncate_sigma must be > 0; got {truncate_sigma}")
    half = float(truncate_sigma) * float(scale)
    return ParameterSpec(
        name=name,
        group=group,
        low=float(loc) - half,
        high=float(loc) + half,
        prior="normal",
        label=label,
        loc=float(loc),
        scale=float(scale),
    )


@dataclass(frozen=True)
class ParameterSchema:
    """Ordered list of ParameterSpec plus convenience views."""

    specs: tuple[ParameterSpec, ...]

    def __post_init__(self) -> None:
        names = [s.name for s in self.specs]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate parameter name in schema: {names}")

    # --- basic views -----------------------------------------------------

    def __len__(self) -> int:
        return len(self.specs)

    @property
    def theta_dim(self) -> int:
        return len(self.specs)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.specs)

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(s.display_label for s in self.specs)

    @property
    def low(self) -> list[float]:
        return [s.low for s in self.specs]

    @property
    def high(self) -> list[float]:
        return [s.high for s in self.specs]

    @property
    def groups(self) -> tuple[str, ...]:
        # ordered list of unique groups, first-seen order
        seen: list[str] = []
        for s in self.specs:
            if s.group not in seen:
                seen.append(s.group)
        return tuple(seen)

    # --- lookups ---------------------------------------------------------

    def index_of(self, name: str) -> int:
        for i, s in enumerate(self.specs):
            if s.name == name:
                return i
        raise KeyError(f"Parameter {name!r} not in schema")

    def indices_of_group(self, group: str) -> tuple[int, ...]:
        return tuple(i for i, s in enumerate(self.specs) if s.group == group)

    def slice_of_group(self, group: str) -> slice:
        idx = self.indices_of_group(group)
        if not idx:
            raise KeyError(f"Group {group!r} not in schema")
        if tuple(range(min(idx), max(idx) + 1)) != idx:
            raise ValueError(
                f"Group {group!r} indices {idx} are not contiguous; use "
                "indices_of_group() instead of slice_of_group()."
            )
        return slice(min(idx), max(idx) + 1)

    # --- prior-bound normalisation --------------------------------------

    def prior_low_high(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (low, high) float64 arrays of shape (theta_dim,)."""
        low = np.array([s.low for s in self.specs], dtype=np.float64)
        high = np.array([s.high for s in self.specs], dtype=np.float64)
        return low, high

    def normalize(self, theta: np.ndarray) -> np.ndarray:
        """Map theta from prior range to [-1, 1] per component.

        theta: (..., theta_dim) any float dtype. Output dtype matches input.
        The transform is `2*(theta-low)/(high-low) - 1`; invertible via
        `denormalize`. Uses schema bounds exactly, so no stats are needed
        at inference time, just the schema that already lives on the
        checkpoint's `SimulationMetadata`.
        """
        low, high = self.prior_low_high()
        return (2.0 * (np.asarray(theta) - low) / (high - low) - 1.0).astype(theta.dtype)

    def denormalize(self, theta_norm: np.ndarray) -> np.ndarray:
        """Inverse of `normalize`: map from [-1, 1] back to the prior range."""
        low, high = self.prior_low_high()
        return (0.5 * (np.asarray(theta_norm) + 1.0) * (high - low) + low).astype(theta_norm.dtype)

    # --- serialisation ---------------------------------------------------

    def to_dict(self) -> dict:
        out = []
        for s in self.specs:
            e = {
                "name": s.name,
                "group": s.group,
                "low": float(s.low),
                "high": float(s.high),
                "prior": s.prior,
                "label": s.label,
            }
            # Only emitted for normal specs, so a schema without one serialises
            # without these keys.
            if s.loc is not None:
                e["loc"] = float(s.loc)
            if s.scale is not None:
                e["scale"] = float(s.scale)
            out.append(e)
        return {"specs": out}

    @classmethod
    def from_dict(cls, d: dict) -> "ParameterSchema":
        return cls(
            specs=tuple(
                ParameterSpec(
                    name=e["name"],
                    group=e["group"],
                    low=float(e["low"]),
                    high=float(e["high"]),
                    prior=e.get("prior", "uniform"),
                    label=e.get("label"),
                    loc=None if e.get("loc") is None else float(e["loc"]),
                    scale=None if e.get("scale") is None else float(e["scale"]),
                )
                for e in d["specs"]
            )
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, s: str) -> "ParameterSchema":
        return cls.from_dict(json.loads(s))


# ---------------------------------------------------------------------------
# Built-in schemas
# ---------------------------------------------------------------------------

def cornish_robson_galactic(
    low_A: float = -44.0, high_A: float = -41.0,
    low_fr1: float = -3.5, high_fr1: float = -2.0,
    low_frk: float = -3.5, high_frk: float = -2.0,
) -> tuple[ParameterSpec, ...]:
    """3-parameter Cornish-Robson galactic-confusion schema.

    Matches the backgrounds functional form (see simulator/galaxy.py):
        S_gal(f) = 10^log_Agal · f^(-7/3) · exp(-(f/10^log_fr1)^α)
                   · 0.5 · (1 + tanh(-(f - 10^log_frk)/fr2))
    where α, fr2 are NOT free parameters of the schema: they live in
    GalaxyConfig so different (α, fr2) choices can be made at the
    simulator level without touching the schema.

    Defaults match the priors of the `stochastic` predecessor code. Callers
    building a custom schema pass explicit bounds (typically via YAML).
    """
    return (
        ParameterSpec("log_Agal", "galactic", low=low_A,   high=high_A,   label=r"$\log_{10} A_{\rm gal}$"),
        ParameterSpec("log_fr1",  "galactic", low=low_fr1, high=high_fr1, label=r"$\log_{10} f_{r1}$"),
        ParameterSpec("log_frk",  "galactic", low=low_frk, high=high_frk, label=r"$\log_{10} f_{rk}$"),
    )


def spline_noise_coeffs(
    component: str,
    n_coeffs: int = 5,
    low: float = -2.302585,
    high: float = 2.302585,
) -> tuple[ParameterSpec, ...]:
    """`n_coeffs` spline single-link log-PSD deviations from reference for one noise component.

    Bounds default to ±ln(10) ≈ ±2.303, matching the `log_psd_range` used by
    backgrounds' spline-noise tutorial (uniform in natural-log deviation around
    the reference PSD, i.e. ±1 decade). Knot frequencies for fixed-knot splines
    live in `SimulationMetadata.noise.knots_hz`, not in theta.

    `component` is typically "oms" or "tm"; it becomes both the group and the
    name prefix.
    """
    group = f"inst_{component}_spline"
    return tuple(
        ParameterSpec(
            name=f"c_{component}_{i}",
            group=group,
            low=low,
            high=high,
            label=rf"$c^{{\rm {component.upper()}}}_{{{i}}}$",
        )
        for i in range(n_coeffs)
    )


def warped_log_knots_hz(
    f_min: float,
    f_max: float,
    n_coeffs: int,
    p: float = 1.0,
    *,
    interior_only: bool = True,
) -> tuple[float, ...]:
    """Log-warped spline knot frequencies: `f_i = f_min (f_max/f_min)^{u_i^p}`.

    `u_i = i / (n_coeffs - 1)` for `i = 0 .. n_coeffs-1`, so `p = 1` is plain
    log-uniform and `p > 1` pushes interior knots DOWN in frequency (the whole
    point: LISA's TM excess and the galactic knee both live at low f).

    `interior_only=True` (the default, and what
    `NoiseConfig.knots_hz` / `SplineNoiseModel(f_knots=...)` expect) drops the
    two edge knots, which backgrounds pins to the model grid's band edges.

    The warp is a config knob (`noise.knot_placement.warp_p`, resolved in
    `cli/common.py::_resolve_knots`).
    """
    n_coeffs = int(n_coeffs)
    if n_coeffs < 3:
        raise ValueError(f"n_coeffs must be >= 3 to have an interior knot; got {n_coeffs}")
    if not 0.0 < float(f_min) < float(f_max):
        raise ValueError(f"need 0 < f_min < f_max; got ({f_min}, {f_max})")
    if float(p) <= 0.0:
        raise ValueError(f"warp exponent p must be > 0; got {p}")
    u = np.arange(n_coeffs, dtype=np.float64) / (n_coeffs - 1)
    f = float(f_min) * (float(f_max) / float(f_min)) ** (u ** float(p))
    # Pin the ends exactly (the power/exp round-trip is not bit-exact at u=0,1).
    f[0] = float(f_min)
    f[-1] = float(f_max)
    return tuple(float(x) for x in (f[1:-1] if interior_only else f))


def analytic_noise_amplitude(
    component: str,
    low: float | None = None,
    high: float | None = None,
) -> ParameterSpec:
    """Single LINEAR amplitude for the analytic noise mode (stochastic
    convention, matching `gw_response.LISA_acceleration_noise(acc_param)`
    and `LISA_interferometric_noise(inter_param)` units).

    The schema parameter `a_<component>` is a linear amplitude in the
    same units saqqara/stochastic uses for `A_noise` (TM) and `P_noise`
    (OMS). The simulator hot path
    (`simulator/noise.py::schema_to_bg_noise_thetas`) converts to the
    backgrounds analytic models' internal log10 multiplier via
    `theta_bg = 2 * log10(a_linear / fiducial)`, so the schema number is
    1:1 with stochastic.

    Defaults (when `low`/`high` are `None`) match stochastic exactly:

      - OMS: `[0, 25]`, fiducial 15 (LISA L3 spec).
      - TM:  `[0, 6]`,  fiducial 3  (LISA L3 spec).

    Note on the lower edge: `a_linear = 0` corresponds to PSD = 0
    (no noise) and the `log10(0) = -∞` conversion would NaN-out
    backgrounds. The hot path clips at `_AMP_FLOOR = 1e-3` (linear units)
    before the log; the prior mass below the floor is 4e-5 (OMS) and 1.7e-4
    (TM) of the default supports, and the model can't physically distinguish
    such amplitudes anyway. See `simulator/noise.py::_AMP_FLOOR`.

    Override via `default_schema(analytic_noise_bounds=...)` for tighter
    or wider priors. `component` is typically "oms" or "tm"; group becomes
    `inst_<component>_analytic`.
    """
    if component == "oms":
        if low is None:
            low = 0.0
        if high is None:
            high = 25.0
    elif component == "tm":
        if low is None:
            low = 0.0
        if high is None:
            high = 6.0
    else:
        raise ValueError(f"Unknown analytic noise component {component!r}; expected 'oms' or 'tm'")
    return ParameterSpec(
        name=f"a_{component}",
        group=f"inst_{component}_analytic",
        low=low,
        high=high,
        label=rf"$a^{{\rm {component.upper()}}}$",
    )


def _resolve_component_bounds(
    bounds: dict | None,
    *,
    component: str,
    default_low: float,
    default_high: float,
) -> dict[str, float]:
    """Resolve `{low, high}` for a noise component from a possibly-nested dict.

    Accepted forms (all backward compatible):

    1. `None` → defaults `{low: default_low, high: default_high}`.
    2. Flat `{low, high}` → applies to both OMS and TM (legacy / shared form).
    3. Nested `{oms: {low, high}, tm: {low, high}}` → per-component override.
       Either subkey may be absent → that component falls back to the flat
       siblings (if any) or the defaults.
    4. Mixed `{low, high, oms: {...}}` → flat values are the shared baseline;
       any per-component override (`oms` / `tm` subkey) wins for that component.

    Returns a dict with exactly the keys `{low, high}` so callers can splat
    it into `spline_noise_coeffs` / `analytic_noise_amplitude`.
    """
    if bounds is None:
        return {"low": float(default_low), "high": float(default_high)}

    flat_low = float(bounds.get("low", default_low))
    flat_high = float(bounds.get("high", default_high))

    sub = bounds.get(component)
    if isinstance(sub, dict):
        return {
            "low": float(sub.get("low", flat_low)),
            "high": float(sub.get("high", flat_high)),
        }
    return {"low": flat_low, "high": flat_high}


def default_schema(
    noise_kind: Literal["spline", "analytic"] = "spline",
    n_spline_oms: int = 5,
    n_spline_tm: int = 5,
    galactic_bounds: dict[str, float] | None = None,
    spline_bounds: dict | None = None,
    analytic_noise_bounds: dict | None = None,
) -> ParameterSchema:
    """Canonical v1 schema: 3 galactic params + instrumental noise params.

    `noise_kind` selects the instrumental-noise parametrisation:
      - `"spline"` (default): `n_spline_oms` + `n_spline_tm` log-deviation
        coefficients (groups `inst_oms_spline` / `inst_tm_spline`). Total
        theta_dim = 3 + n_spline_oms + n_spline_tm (13 with 5+5).
      - `"analytic"`: one LINEAR amplitude per noise component (groups
        `inst_oms_analytic` / `inst_tm_analytic`, see
        `analytic_noise_amplitude`). Total theta_dim = 5.

    `galactic_bounds` overrides CR prior bounds; recognised keys are
    `low_A`, `high_A`, `low_fr1`, `high_fr1`, `low_frk`, `high_frk`.

    `spline_bounds` and `analytic_noise_bounds` accept either a flat
    `{low, high}` (shared across OMS and TM, the legacy form) OR a nested
    `{oms: {low, high}, tm: {low, high}}` for per-component priors. The two
    forms can be mixed: a flat baseline plus per-component overrides for
    just one component. See `_resolve_component_bounds`.

    Pass `noise_kind` consistent with `metadata.noise.kind`: `cli/common.py`
    threads them together so YAML stays the single source of truth.
    """
    gal_kw = dict(galactic_bounds or {})
    specs = cornish_robson_galactic(**gal_kw)

    if noise_kind == "spline":
        # ±ln(10) ≈ ±2.303 default; see spline_noise_coeffs.
        oms_kw = _resolve_component_bounds(
            spline_bounds, component="oms",
            default_low=-2.302585, default_high=2.302585,
        )
        tm_kw = _resolve_component_bounds(
            spline_bounds, component="tm",
            default_low=-2.302585, default_high=2.302585,
        )
        specs = specs + spline_noise_coeffs("oms", n_spline_oms, **oms_kw)
        specs = specs + spline_noise_coeffs("tm", n_spline_tm, **tm_kw)
    elif noise_kind == "analytic":
        # Linear-amplitude (stochastic) defaults; see
        # `analytic_noise_amplitude` docstring. OMS [0, 25] with fiducial
        # 15, TM [0, 6] with fiducial 3.
        oms_kw = _resolve_component_bounds(
            analytic_noise_bounds, component="oms",
            default_low=0.0, default_high=25.0,
        )
        tm_kw = _resolve_component_bounds(
            analytic_noise_bounds, component="tm",
            default_low=0.0, default_high=6.0,
        )
        specs = specs + (
            analytic_noise_amplitude("oms", **oms_kw),
            analytic_noise_amplitude("tm", **tm_kw),
        )
    else:
        raise ValueError(
            f"Unknown noise_kind {noise_kind!r}; expected 'spline' or 'analytic'"
        )

    return ParameterSchema(specs=specs)


def with_glitch_group(base: ParameterSchema, glitch_specs: Iterable[ParameterSpec]) -> ParameterSchema:
    """Append a glitch parameter group to an existing schema.

    The concrete glitch family is not fixed by the schema (glitches are off by
    default), so this helper lets a simulator config declare glitch parameters
    without the base schema assuming a shape.

    IMPORTANT (architecture): glitches are a SIMULATOR feature. The default
    scheme is *implicit* marginalisation: θ OMITS the glitch params and the
    network never sees them. This helper exists only for the opt-in
    EXPLICIT-glitch configuration, which puts the 2 glitch params into θ to
    cross-check that the marginalising network agrees with explicit
    estimation. Do NOT add a glitch group to the default schema.
    """
    return ParameterSchema(specs=base.specs + tuple(glitch_specs))


def glitch_group(
    log_dv_low: float = -32.0,
    log_dv_high: float = -24.0,
    log_beta_low: float = 0.0,
    log_beta_high: float = 5.0,
) -> tuple[ParameterSpec, ...]:
    """2-parameter glitch inference group `(log_dv, log_beta)` for the explicit run.

    Conventions (kept consistent with `simulator/glitch.py`):
      - `log_dv` is the NATURAL log of the shapelet Δv̇ amplitude (the same
        convention as `shapelet_ft_jax`'s `log_dv` arg and `ShapeletPriors.log_dv`).
        The default band is `[-32, -24]`.
      - `log_beta` is `log10(β)` with `β` the shapelet decay scale in seconds.
        Storing the log10 coordinate makes the β prior *log-uniform* over
        `β ∈ [10^low, 10^high]` (default `[1, 1e5] s`).
        The waveform consumes `β = 10**log_beta`.

    τ is deliberately ABSENT: it cancels in the coarse-grained / modulus
    statistic (the L1 likelihood is τ-free by construction), so it is
    unrecoverable in the frequency domain and dropped from θ.
    """
    return (
        ParameterSpec(
            "log_dv", "glitch", low=float(log_dv_low), high=float(log_dv_high),
            prior="uniform", label=r"$\ln \Delta\dot{\nu}$",
        ),
        ParameterSpec(
            "log_beta", "glitch", low=float(log_beta_low), high=float(log_beta_high),
            prior="uniform", label=r"$\log_{10}\beta$",
        ),
    )


MBHB_GROUP: str = "mbhb"

#: The MBHB parameters that a coarse-grained periodogram can actually constrain.
#:
#: Deliberately 3 of the 11, mirroring how the explicit-glitch group folds only
#: `(log_dv, log10 beta)` into theta and leaves `tau` out. Rationale:
#:   * `log10_Mc` sets the spectral shape (where the merger and ringdown sit);
#:   * `log10_DL` sets the amplitude, i.e. the SNR;
#:   * `u_merger` sets almost nothing, which is exactly why it is worth including:
#:     a single periodogram of the record destroys the time information, so SBC
#:     on this dimension should come out FLAT. It is a negative control: if it
#:     does not come out flat, something is leaking time information that should
#:     not be.
#: The other 8 (spins, mass ratio, sky, inclination, polarisation, phase) stay
#: simulator-only nuisances and are marginalised as in the default configuration.
MBHB_EXPLICIT_PARAMS: tuple[str, ...] = ("log10_Mc", "log10_DL", "u_merger")


def with_mbhb_group(
    base: ParameterSchema, mbhb_specs: Iterable[ParameterSpec]
) -> ParameterSchema:
    """Append an MBHB parameter group to an existing schema.

    Same architecture note as `with_glitch_group`: the MBHB is a SIMULATOR feature
    and the DEFAULT is implicit marginalisation (theta omits it entirely). This
    helper exists only for the opt-in explicit-MBHB configuration, which
    cross-checks that the marginalising network agrees with explicit estimation.
    """
    return ParameterSchema(specs=base.specs + tuple(mbhb_specs))


def mbhb_group(
    log10_mc_low: float,
    log10_mc_high: float,
    log10_dl_low: float = 3.8,
    log10_dl_high: float = 5.3,
) -> tuple[ParameterSpec, ...]:
    """3-parameter MBHB inference group `(log10_Mc, log10_DL, u_merger)`.

    `u_merger` is the load-bearing design choice. The physical merger time has a
    per-sample box: it must satisfy

        pre_safety * pn_duration(Mc)  <=  t_merger  <=  T_obs - post * M_sec

    and BOTH edges move with the drawn masses (the window widens severalfold from
    the light to the heavy end of the mass prior). The schema's
    normalisation assumes a STATIC box per parameter, so putting `t_merger` in
    theta directly would normalise every sample against the wrong interval.

    `u_merger = (t_merger - lo(Mc)) / (hi(M_tot) - lo(Mc))` is uniform on `[0, 1]`
    by construction, static, and invertible given the other parameters, so it is
    the correct coordinate to infer. `simulator/mbhb.py` draws exactly this `u` and
    the physical `t_merger` is reconstructed from it.

    `log10_mc_low` / `log10_mc_high` have no defaults on purpose: the mass box is
    DERIVED from the duration cap (`mbhb_waveform.mc_min_for_budget`), so a config
    that hard-codes a different one is almost certainly a mistake. Pass the values
    the injector actually resolved.
    """
    if log10_mc_high < log10_mc_low:
        raise ValueError(
            f"mbhb_group: log10_mc_high={log10_mc_high} < low={log10_mc_low}"
        )
    return (
        ParameterSpec(
            "log10_Mc", MBHB_GROUP, low=float(log10_mc_low), high=float(log10_mc_high),
            prior="uniform", label=r"$\log_{10} \mathcal{M}_c$",
        ),
        ParameterSpec(
            "log10_DL", MBHB_GROUP, low=float(log10_dl_low), high=float(log10_dl_high),
            prior="uniform", label=r"$\log_{10} D_L$",
        ),
        ParameterSpec(
            "u_merger", MBHB_GROUP, low=0.0, high=1.0,
            prior="uniform", label=r"$u_{\rm merger}$",
        ),
    )


BLOCK_LEVEL_GROUP: str = "block_level"


def block_level_group(
    n_block: int,
    sigma: float = 0.2,
    components: tuple[str, ...] = ("oms", "tm"),
    *,
    truncate_sigma: float = DEFAULT_NORMAL_TRUNCATION_SIGMA,
) -> tuple[ParameterSpec, ...]:
    """`len(components) x n_block` per-block log-LEVEL deviations, iid N(0, sigma^2).

    The model is `log S_comp(f, block b) = log S_ref,comp(f) + spline_comp(f; c)
    + d_{b,comp}`: a pure LEVEL shift per block and per noise component, in
    natural-log PSD, no shape change.

    Why level-only: Edwards et al. (arXiv:2004.07515) find that a glitch-free
    LPF segment does NOT reject stationarity (p = 0.20 to 0.84) while the
    amplitude-modulation data set does (p <= 0.008). Level variation is
    observed; shape variation is not.

    Why sigma = 0.2: four independent sources agree (Alvey et al.
    arXiv:2408.00832, 20% per-segment scatter; arXiv:2507.06300, 0.1 dex knot
    perturbation; Edwards' repointing factor-2 jump at 3.5 sigma;
    arXiv:2602.12781's 5%/yr TDI drift). A block of a few days is far finer than
    any documented drift timescale, so this is a conservative stress test
    rather than a calibrated model of a known nonstationarity.

    Ordering is component-major (`d_oms_blk0..`, then `d_tm_blk0..`) so each
    component's block levels are contiguous and `slice_of_group` stays usable
    on the per-component sub-groups.

    The deviations are iid, so the DAG stays clean (`d_b` and `d_b'` share no
    child, so the derived faithful mask never couples them) at the price of a
    soft prior ridge of sd `sigma / sqrt(n_block)` between the global spline
    level and `mean(d)`.
    """
    if int(n_block) < 1:
        raise ValueError(f"n_block must be >= 1; got {n_block}")
    specs: list[ParameterSpec] = []
    for comp in components:
        for b in range(int(n_block)):
            specs.append(
                normal_spec(
                    name=f"d_{comp}_blk{b}",
                    group=f"{BLOCK_LEVEL_GROUP}_{comp}",
                    loc=0.0,
                    scale=float(sigma),
                    truncate_sigma=truncate_sigma,
                    label=rf"$\delta^{{\rm {comp.upper()}}}_{{{b}}}$",
                )
            )
    return tuple(specs)


def with_block_level_group(
    base: ParameterSchema,
    n_block: int = 5,
    sigma: float = 0.2,
    components: tuple[str, ...] = ("oms", "tm"),
    *,
    truncate_sigma: float = DEFAULT_NORMAL_TRUNCATION_SIGMA,
) -> ParameterSchema:
    """Append the per-block noise-level deviations to an existing schema.

    APPENDED, not interleaved: the base group order
    (galactic, inst_oms_spline, inst_tm_spline, [cosmo]) is preserved exactly,
    so the base parameters keep their indices and every group-symbolic consumer
    (`simulator/noise.py::split_theta`, the corner plots, the z-score node ids)
    keeps working. The schema is looked up by group name everywhere.

    `sigma = 0.0` DROPS the group and returns `base` unchanged: the supported
    way to pin every block to the same noise level while keeping the rest of
    the segmented model. See `with_perlink_group` for why zeroing means
    dropping rather than keeping a zero-variance coordinate.
    """
    if float(sigma) == 0.0:
        return base
    return ParameterSchema(
        specs=base.specs
        + block_level_group(
            n_block=n_block, sigma=sigma, components=components,
            truncate_sigma=truncate_sigma,
        )
    )


def block_level_indices(
    schema: ParameterSchema, component: str
) -> tuple[int, ...]:
    """Theta indices of `component`'s per-block level deviations, in block order.

    Empty tuple when the schema carries no block-level group, so callers can
    branch on `if idx:` without a try/except.
    """
    return schema.indices_of_group(f"{BLOCK_LEVEL_GROUP}_{component}")


########################################################################
########################################################################
###  PER-LINK NOISE                                                  ###
###                                                                  ###
###  Two mutually exclusive schemas for unequal per-link instrument  ###
###  noise, both following arXiv:2303.15929 (Hartwig, Lilley,        ###
###  Muratore, Pieroni), which generalises LISA noise "from two to   ###
###  twelve noise parameters":                                       ###
###                                                                  ###
###    MODEL A: `perlink_analytic_group`                             ###
###      Muratore's own model. Fixed analytic TM/OMS spectral        ###
###      shapes, one free LINEAR amplitude per link:                 ###
###          S_k(f) = (a_k / a_fid)^2 * S_ref,k(f)                   ###
###      12 parameters, no spline, no degeneracy.                    ###
###                                                                  ###
###    MODEL B: `perlink_offset_group`                               ###
###      The project's shared single-link spline (Baghi et al.,      ###
###      arXiv:2302.12573, which uses ONE spline for all six links)  ###
###      plus a per-link log-LEVEL offset:                           ###
###          log S_k(f) = log S_ref(f) + spline(f; c) + e_k          ###
###      12 offsets on top of the 2 x n_coeffs knots.                ###
###                                                                  ###
###  Link ordering is `backgrounds.tdi.mosa_order`, i.e. the column  ###
###  order of the TDI transfer matrices. It is NOT `noise.MOSAS`,    ###
###  whose last two entries are swapped. `PERLINK_MOSAS` below is    ###
###  this package's copy; `simulator/noise.py` checks it against     ###
###  backgrounds at use time.                                        ###
########################################################################
########################################################################

PERLINK_GROUP: str = "perlink"
"""Group-name stem for both per-link schemas: `perlink_oms`, `perlink_tm`."""

PERLINK_MOSAS: tuple[str, ...] = ("12", "23", "31", "13", "21", "32")
"""Link (MOSA) ordering, matching `backgrounds.tdi.mosa_order` column order.

NOT `backgrounds.noise.MOSAS`, which is the same six labels with the last
two swapped. Getting this wrong silently permutes two links.
"""

# --- Prior widths --------------------------------------------------------
# Module-level defaults. `schema.per_link_sigma` overrides the per-link width for
# one run (`cli/common.py`), and setting a width to 0.0 drops the group entirely
# (see `with_perlink_group` / `with_block_level_group`).

PERLINK_AMP_REL_SIGMA: float = 0.20
"""Model A: per-link amplitude scatter as a FRACTION of the face value.

arXiv:2303.15929 §II A 2 draws `A_ij` and `P_ij` from Gaussians centred on
the face values `A = 3`, `P = 15` with "a standard deviation equal to the
20% of the central value", noting that this "causes the largest and
smallest noise terms to be approximately within a factor 2. This is
roughly in line with what was observed in LISA PathFinder". arXiv:2410.10342
(Kume, Peloso, Pieroni, Ricciardone) runs the same setup at 10% and 20%.
"""

PERLINK_SIGMA_LN_PSD: float = 0.36464311358790924  # = 2 * ln(1.2)
"""Model B: per-link log-LEVEL offset width, in NATURAL-log PSD units.

Same physical prior as `PERLINK_AMP_REL_SIGMA`, converted: the spline
coefficients (and hence these offsets) live in natural-log PSD, backgrounds
exponentiates them, and `S ∝ a^2`, so a 20% scatter in ASD amplitude is
`d(ln S) = 2 d(ln a) = 2 ln(1.2) = 0.3646`.

NOTE this is nearly TWICE `block_level_group`'s default `sigma = 0.2`,
which is 20% in PSD (10% in ASD). The two families are not on the same
scale and must not be copied across.
"""

PERLINK_AMP_TRUNCATION_SIGMA: float = 4.0
"""Model A truncation, in units of sigma. Deliberately 4, not the package
default 5: sigma is 20% of the mean here, so a 5-sigma clip would land
exactly on `a = 0` (zero PSD) and collide with `simulator/noise.py`'s
`_AMP_FLOOR`. At 4 sigma the supports are [3, 27] and [0.6, 5.4], both
nested inside the pre-existing uniform bounds [0, 25] and [0, 6].
"""


def perlink_analytic_group(
    fiducials: dict[str, float] | None = None,
    rel_sigma: float = PERLINK_AMP_REL_SIGMA,
    components: tuple[str, ...] = ("oms", "tm"),
    *,
    truncate_sigma: float = PERLINK_AMP_TRUNCATION_SIGMA,
) -> tuple[ParameterSpec, ...]:
    """MODEL A: 6 x `len(components)` per-link LINEAR amplitudes (Muratore).

    Replaces the single `a_<component>` of `analytic_noise_amplitude` with one
    amplitude per link, same linear-amplitude convention (see that function's
    docstring): the simulator converts via `theta_bg = 2 log10(a / fiducial)`.

    Defaults are `a_oms_* ~ N(15, 3)` and `a_tm_* ~ N(3, 0.6)`, i.e. exactly
    the face values and 20% width of arXiv:2303.15929. For reference, the
    specific realisation that paper analyses (its eq. 3.1) is

        A_ij = {3.61, 3.02, 2.87, 3.43, 2.65, 3.45}
        P_ij = {14.00, 16.93, 9.43, 21.55, 17.04, 20.83}

    with `ij` in `{12, 23, 31, 21, 32, 13}` (note: that paper's own ordering,
    not `PERLINK_MOSAS`).

    Ordering is component-major, link-minor, so each component's six
    amplitudes are contiguous and `slice_of_group` stays usable.
    """
    fid = {"oms": 15.0, "tm": 3.0}
    fid.update(fiducials or {})
    if float(rel_sigma) <= 0.0:
        raise ValueError(
            f"rel_sigma must be > 0 to build the group; got {rel_sigma}. Pass "
            "0.0 to `with_perlink_group` to drop the group entirely instead."
        )
    specs: list[ParameterSpec] = []
    for comp in components:
        if comp not in fid:
            raise ValueError(
                f"No fiducial amplitude for component {comp!r}; pass one via "
                "`fiducials={...}`."
            )
        loc = float(fid[comp])
        for mosa in PERLINK_MOSAS:
            specs.append(
                normal_spec(
                    name=f"a_{comp}_{mosa}",
                    group=f"{PERLINK_GROUP}_{comp}",
                    loc=loc,
                    scale=loc * float(rel_sigma),
                    truncate_sigma=truncate_sigma,
                    label=rf"$a^{{\rm {comp.upper()}}}_{{{mosa}}}$",
                )
            )
    return tuple(specs)


def perlink_offset_group(
    sigma: float = PERLINK_SIGMA_LN_PSD,
    components: tuple[str, ...] = ("oms", "tm"),
    *,
    truncate_sigma: float = DEFAULT_NORMAL_TRUNCATION_SIGMA,
) -> tuple[ParameterSpec, ...]:
    """MODEL B: 6 x `len(components)` per-link log-LEVEL offsets, iid N(0, sigma^2).

    `log S_k(f) = log S_ref(f) + spline_comp(f; c) + e_{k,comp}`: a pure level
    shift per link, on top of the shape shared by all six links. Exactly the
    same construction as `block_level_group`, with links in place of blocks,
    and realised the same way: adding `e_k` to every spline coefficient of
    link `k`, which is exact because the spline is affine-equivariant in its
    coefficients.

    KNOWN DEGENERACY. The likelihood is invariant under
    `mean(e_comp) -> mean(e_comp) + a` together with a uniform `-a` shift of
    every knot `c_comp`, i.e. there is one exactly-flat direction per
    component. The posterior stays proper because `e` carries a tight
    truncated-normal prior while the knots carry a bounded uniform one, so
    that direction is prior-dominated rather than unbounded. This is
    harmless for an amortised posterior (and is SBC-checkable: the network
    should return the prior along it), but it is a genuine ridge for the eryn
    reference chains. `block_level_group` already carries the same structure
    and documents it as its "soft prior ridge".

    Separately, arXiv:2303.15929 reports degeneracies between the `A_ij` and
    `A_ji` (and `P_ij`, `P_ji`) pairs, "expected because ... all measurements
    that involve the quantity eta_ij also involve its time-delayed
    counterpart eta_ji", and finds some `A_ij` posteriors no narrower than
    their priors.
    """
    if float(sigma) <= 0.0:
        raise ValueError(
            f"sigma must be > 0 to build the group; got {sigma}. Pass 0.0 to "
            "`with_perlink_group` to drop the group entirely instead."
        )
    specs: list[ParameterSpec] = []
    for comp in components:
        for mosa in PERLINK_MOSAS:
            specs.append(
                normal_spec(
                    name=f"e_{comp}_{mosa}",
                    group=f"{PERLINK_GROUP}_{comp}",
                    loc=0.0,
                    scale=float(sigma),
                    truncate_sigma=truncate_sigma,
                    label=rf"$\epsilon^{{\rm {comp.upper()}}}_{{{mosa}}}$",
                )
            )
    return tuple(specs)


def with_perlink_group(
    base: ParameterSchema,
    kind: str = "spline_offsets",
    sigma: float | None = None,
    components: tuple[str, ...] = ("oms", "tm"),
    *,
    fiducials: dict[str, float] | None = None,
    truncate_sigma: float | None = None,
    gauge: str = "none",
    tm_grouping: str = "link",
) -> ParameterSchema:
    """Append a per-link noise group to an existing schema.

    `kind`:
      - `"analytic"`       -> MODEL A, `perlink_analytic_group`. The caller is
        responsible for having built `base` WITHOUT the single-amplitude
        `inst_*_analytic` groups (see `default_schema(noise_kind=...)` and
        `cli/common.py::materialise_schema`).
      - `"spline_offsets"` -> MODEL B, `perlink_offset_group`, on top of the
        `inst_*_spline` groups already in `base`.

    `gauge="sum_zero"` swaps Model B's six offsets per component for the five
    orthonormal sum-zero contrasts of `perlink_gauged_group`, removing the
    exactly-flat offset/knot direction. `tm_grouping="arm"` additionally keeps
    only TM's two arm-mean contrasts in theta, the remaining three becoming
    simulator latents. Both default off; see the GAUGED PER-LINK NOISE banner.

    `sigma = 0.0` DROPS the group and returns `base` unchanged, which is the
    supported way to pin every per-link deviation to zero. Every consumer
    treats an absent group as "no per-link deviation", so this recovers the
    equal-link model exactly, with theta shrinking accordingly. Keeping a
    zero-variance coordinate in theta instead would break the per-node
    z-scoring (`std -> 0`) and feed the network a constant token.

    APPENDED, not interleaved, exactly like `with_block_level_group`, so
    every group-symbolic consumer keeps working and the base schema stays a
    prefix.
    """
    if sigma is not None and float(sigma) == 0.0:
        return base
    if gauge not in ("none", "sum_zero"):
        raise ValueError(f"gauge must be 'none' or 'sum_zero'; got {gauge!r}.")
    if tm_grouping not in ("link", "arm"):
        raise ValueError(f"tm_grouping must be 'link' or 'arm'; got {tm_grouping!r}.")
    if gauge != "none" and kind != "spline_offsets":
        raise ValueError(
            f"gauge={gauge!r} is only defined for kind='spline_offsets' (MODEL B); "
            f"got kind={kind!r}. Model A has no flat direction to gauge away."
        )
    if tm_grouping == "arm" and gauge != "sum_zero":
        # Refused rather than supported: an ungauged arm model would put the TM
        # common level back in theta alongside the knots, i.e. reinstate exactly
        # the flat direction the gauge exists to remove.
        raise ValueError(
            "tm_grouping='arm' requires gauge='sum_zero'. The arm restriction is "
            "defined on the gauged contrast basis; without the gauge the TM "
            "common level would re-enter theta and be exactly degenerate with "
            "the TM knots."
        )
    if gauge == "sum_zero":
        specs = perlink_gauged_group(
            sigma=PERLINK_SIGMA_LN_PSD if sigma is None else float(sigma),
            components=components,
            tm_grouping=tm_grouping,
            truncate_sigma=(
                DEFAULT_NORMAL_TRUNCATION_SIGMA if truncate_sigma is None
                else float(truncate_sigma)
            ),
        )
        return ParameterSchema(specs=base.specs + specs)
    if kind == "analytic":
        specs = perlink_analytic_group(
            fiducials=fiducials,
            rel_sigma=PERLINK_AMP_REL_SIGMA if sigma is None else float(sigma),
            components=components,
            truncate_sigma=(
                PERLINK_AMP_TRUNCATION_SIGMA if truncate_sigma is None
                else float(truncate_sigma)
            ),
        )
    elif kind == "spline_offsets":
        specs = perlink_offset_group(
            sigma=PERLINK_SIGMA_LN_PSD if sigma is None else float(sigma),
            components=components,
            truncate_sigma=(
                DEFAULT_NORMAL_TRUNCATION_SIGMA if truncate_sigma is None
                else float(truncate_sigma)
            ),
        )
    else:
        raise ValueError(
            f"Unknown per-link kind {kind!r}; expected 'analytic' (Model A, "
            "Muratore 12-parameter) or 'spline_offsets' (Model B, shared "
            "spline + 12 per-link offsets)."
        )
    return ParameterSchema(specs=base.specs + specs)


def perlink_indices(schema: ParameterSchema, component: str) -> tuple[int, ...]:
    """Theta indices of `component`'s per-link parameters, in `PERLINK_MOSAS` order.

    Empty tuple when the schema carries no per-link group, so callers can
    branch on `if idx:` without a try/except.
    """
    return schema.indices_of_group(f"{PERLINK_GROUP}_{component}")


def has_perlink_group(schema: ParameterSchema) -> bool:
    """True when the schema carries any per-link noise group."""
    return any(g.startswith(f"{PERLINK_GROUP}_") for g in schema.groups)


def perlink_kind(schema: ParameterSchema) -> str | None:
    """`"analytic"`, `"spline_offsets"`, `"spline_offsets_gauged"` or None.

    Inferred from the parameter NAMES, so the schema is self-describing and
    nothing extra has to be serialised:

        `a_<comp>_<mosa>`   MODEL A, linear amplitudes
        `e_<comp>_<mosa>`   MODEL B, one log-level offset per link
        `u_<comp>_<label>`  MODEL B GAUGED, orthonormal sum-zero contrasts
                            (`perlink_gauged_group`)
    """
    for comp in ("oms", "tm"):
        idx = perlink_indices(schema, comp)
        if idx:
            first = schema.names[idx[0]]
            if first.startswith("a_"):
                return "analytic"
            return "spline_offsets_gauged" if first.startswith("u_") else "spline_offsets"
    return None


########################################################################
########################################################################
###  GAUGED PER-LINK NOISE, AND THE TM ARM RESTRICTION               ###
###                                                                  ###
###  Two independent, additive refinements of MODEL B (default OFF). ###
###                                                                  ###
###  1. THE GAUGE (`schema.per_link_gauge: sum_zero`).               ###
###     `perlink_offset_group`'s six offsets carry an exactly-flat   ###
###     likelihood direction per component: `e_k -> e_k + a` for all ###
###     six together with a uniform `-a` shift of that component's   ###
###     knots leaves every single-link spectrum unchanged. The gauge ###
###     removes it by construction: theta carries the FIVE           ###
###     orthonormal sum-zero contrasts, `sum_k e_k = 0`, and the     ###
###     common level is carried by the knots, whose prior is a       ###
###     decade wide rather than 20%. This is the projected prior     ###
###     `N(0, sigma^2 (I - 11^T/6))`; the per-link marginal sd       ###
###     becomes `sigma sqrt(5/6)`.                                   ###
###                                                                  ###
###     NOTE the simulator must draw from the SAME projected prior:  ###
###     drawing six iid offsets while theta holds only contrasts     ###
###     would leave `mean(e)` an unmodelled latent of sd             ###
###     `sigma / sqrt(6)` in ln PSD, exactly degenerate with the     ###
###     knots. `sample_prior` on this schema does the right thing    ###
###     automatically: the contrasts ARE the drawn quantities.       ###
###                                                                  ###
###  2. THE TM ARM RESTRICTION (`schema.per_link_tm_grouping: arm`). ###
###     For TM only, theta carries the two arm-MEAN contrasts and    ###
###     not the three arm-ANTISYMMETRIC ones. The simulator still    ###
###     draws all five, so its fidelity is unchanged: the            ###
###     antisymmetric trio becomes a per-sample LATENT that the      ###
###     network marginalises over. The data barely constrain those   ###
###     directions and they absorb little of a glitch's power (a     ###
###     glitch hides in the shared TM spline, not in the per-link    ###
###     splitting), so a classical reference may pin them at 0.      ###
###                                                                  ###
###  The inferred coordinate is the mean of the two LOG offsets,     ###
###  i.e. the GEOMETRIC mean of the two MOSA PSDs. It sits           ###
###  `<ln cosh d>`, about 0.033 (3.3% in PSD) at the default sigma,  ###
###  below the arithmetic mean the low-frequency auto-spectra        ###
###  weight; the log mean is used because its prior is then exactly  ###
###  Gaussian and the split into inferred and latent coordinates is  ###
###  orthogonal.                                                     ###
########################################################################
########################################################################

PERLINK_ARM_OF_LINK: tuple[int, ...] = (0, 1, 2, 2, 0, 1)
"""Arm index of each link, in `PERLINK_MOSAS` = (12, 23, 31, 13, 21, 32) order.

So the arms are {12, 21}, {23, 32}, {31, 13}: pairs (0, 4), (1, 5), (2, 3) of
`PERLINK_MOSAS`. VERIFIED numerically (5.6e-16 against 1.00 for the plausible
mispairing; pinned by `tests/test_perlink_arm_gauge.py`), because
`lisaorbits.LINKS` has the last two entries swapped relative to `PERLINK_MOSAS`
and pairing by position instead pairs 12 with 32.
"""

PERLINK_ARM_PAIRS: tuple[tuple[int, int], ...] = ((0, 4), (1, 5), (2, 3))
"""The three (near, far) index pairs of `PERLINK_MOSAS` that share an arm."""

PERLINK_ARM_LABELS: tuple[str, ...] = ("12_21", "23_32", "31_13")


def perlink_contrast_basis() -> np.ndarray:
    """`(6, 5)` orthonormal basis of the sum-zero subspace of the six links.

    Columns, in order:

        0, 1   the two ARM-MEAN contrasts: the arm-mean lift `A` (column `a`
               is `1/sqrt2` on both links of arm `a`) composed with a Helmert
               basis of `{x in R^3 : sum x = 0}`;
        2, 3, 4  the three ARM-ANTISYMMETRIC directions, `+1/sqrt2` on the near
               link and `-1/sqrt2` on the far link of each arm.

    All five columns are orthonormal and sum to zero over links, so a vector of
    iid `N(0, sigma^2)` coefficients maps to offsets with the exactly-projected
    prior `N(0, sigma^2 (I - 11^T/6))`. The block structure is what makes the
    TM arm restriction a pure column selection: the arm-mean contrasts stay
    in theta, the antisymmetric ones become latents.

    An arm-mean coordinate of unit norm here corresponds to an arm-LEVEL vector
    of norm `1/sqrt2`, which is why the arm level's prior sd is `sigma/sqrt2`
    even though every column carries `sigma`. That is the exact marginal of two
    iid per-MOSA offsets, so nothing is chosen here that could have been chosen
    differently.
    """
    A = np.zeros((6, 3), dtype=np.float64)
    for k, a in enumerate(PERLINK_ARM_OF_LINK):
        A[k, a] = 1.0 / np.sqrt(2.0)
    W = np.array([[1.0, 1.0], [-1.0, 1.0], [0.0, -2.0]], dtype=np.float64)
    W /= np.linalg.norm(W, axis=0)
    D = np.zeros((6, 3), dtype=np.float64)
    for a, (k_near, k_far) in enumerate(PERLINK_ARM_PAIRS):
        D[k_near, a] = 1.0 / np.sqrt(2.0)
        D[k_far, a] = -1.0 / np.sqrt(2.0)
    B = np.concatenate([A @ W, D], axis=1)
    # Cheap invariants, checked every call: this matrix is load bearing and a
    # silent permutation of two links is otherwise invisible.
    if not np.allclose(B.T @ B, np.eye(5), atol=1e-12):
        raise RuntimeError("perlink_contrast_basis is not orthonormal")
    if not np.allclose(B.sum(axis=0), 0.0, atol=1e-12):
        raise RuntimeError("perlink_contrast_basis columns are not sum-zero")
    return B


PERLINK_CONTRAST_LABELS: tuple[str, ...] = (
    "s1", "s2", f"d{PERLINK_ARM_LABELS[0]}", f"d{PERLINK_ARM_LABELS[1]}",
    f"d{PERLINK_ARM_LABELS[2]}",
)

PERLINK_N_ARM_MEAN: int = 2
"""Columns of `perlink_contrast_basis` that are arm-MEAN contrasts (inferred)."""


def perlink_gauged_group(
    sigma: float = PERLINK_SIGMA_LN_PSD,
    components: tuple[str, ...] = ("oms", "tm"),
    *,
    tm_grouping: str = "link",
    truncate_sigma: float = DEFAULT_NORMAL_TRUNCATION_SIGMA,
) -> tuple[ParameterSpec, ...]:
    """MODEL B, GAUGED: orthonormal sum-zero contrasts instead of six offsets.

    Five per component at `tm_grouping="link"`; at `"arm"` the TM component
    contributes only its two arm-mean contrasts and the three antisymmetric
    ones become simulator latents (`perlink_latent_names`).

    Every contrast carries the same `N(0, sigma^2)` as an ungauged offset
    does, because the basis is orthonormal: this is a rotation of the projected
    prior, not a reweighting of it.
    """
    if float(sigma) <= 0.0:
        raise ValueError(
            f"sigma must be > 0 to build the group; got {sigma}. Pass 0.0 to "
            "`with_perlink_group` to drop the group entirely instead."
        )
    if tm_grouping not in ("link", "arm"):
        raise ValueError(
            f"tm_grouping must be 'link' or 'arm'; got {tm_grouping!r}."
        )
    specs: list[ParameterSpec] = []
    for comp in components:
        n = (
            PERLINK_N_ARM_MEAN
            if (comp == "tm" and tm_grouping == "arm")
            else len(PERLINK_CONTRAST_LABELS)
        )
        for lab in PERLINK_CONTRAST_LABELS[:n]:
            specs.append(
                normal_spec(
                    name=f"u_{comp}_{lab}",
                    group=f"{PERLINK_GROUP}_{comp}",
                    loc=0.0,
                    scale=float(sigma),
                    truncate_sigma=truncate_sigma,
                    label=rf"$u^{{\rm {comp.upper()}}}_{{\rm {lab}}}$",
                )
            )
    return tuple(specs)


def perlink_tm_grouping(schema: ParameterSchema) -> str:
    """`"arm"` when TM carries only its arm-mean contrasts, else `"link"`."""
    if perlink_kind(schema) != "spline_offsets_gauged":
        return "link"
    return "arm" if len(perlink_indices(schema, "tm")) == PERLINK_N_ARM_MEAN else "link"


def perlink_latent_names(schema: ParameterSchema) -> tuple[str, ...]:
    """Names of the per-sample per-link coordinates that are NOT in theta.

    Empty unless the schema restricts TM to arm means, in which case it is the
    three arm-antisymmetric contrasts, drawn by the simulator from the same
    `N(0, sigma^2)` as their inferred siblings and marginalised by the network.
    """
    if perlink_tm_grouping(schema) != "arm":
        return ()
    return tuple(f"d_tm_{lab}" for lab in PERLINK_ARM_LABELS)


def perlink_latent_sigma(schema: ParameterSchema) -> float:
    """Prior sd of each latent contrast: the same one its siblings carry."""
    idx = perlink_indices(schema, "tm")
    if not idx:
        raise KeyError("Schema has no per-link TM group.")
    return float(schema.specs[idx[0]].scale)


def draw_perlink_latents(
    schema: ParameterSchema, rng: np.random.Generator, n: int
) -> np.ndarray | None:
    """`(n, 3)` latent contrasts, or None when the schema declares none.

    Truncated at the same `truncate_sigma` as the inferred contrasts, by
    rejection, so the latent and inferred halves of one physical prior cannot
    drift apart.
    """
    names = perlink_latent_names(schema)
    if not names:
        return None
    idx = perlink_indices(schema, "tm")
    spec = schema.specs[idx[0]]
    sigma = float(spec.scale)
    lo = float(getattr(spec, "low", -np.inf))
    hi = float(getattr(spec, "high", np.inf))
    out = rng.normal(0.0, sigma, size=(int(n), len(names)))
    for _ in range(64):
        bad = (out < lo) | (out > hi)
        if not bad.any():
            break
        out[bad] = rng.normal(0.0, sigma, size=int(bad.sum()))
    return np.clip(out, lo, hi)


def perlink_link_offsets_matrix(
    schema: ParameterSchema, component: str
) -> tuple[np.ndarray, np.ndarray | None]:
    """`(B_theta, B_latent)` mapping this component's coordinates to 6 offsets.

    `e = B_theta @ theta_block + B_latent @ latent`, with `B_latent` None when
    the component has no latents. Returns the identity for the ungauged Model B
    so callers need only one code path.
    """
    kind = perlink_kind(schema)
    n_theta = len(perlink_indices(schema, component))
    if kind != "spline_offsets_gauged":
        return np.eye(n_theta, dtype=np.float64), None
    B = perlink_contrast_basis()
    if n_theta == B.shape[1]:
        return B, None
    if n_theta != PERLINK_N_ARM_MEAN:
        raise ValueError(
            f"Gauged per-link {component.upper()} group has {n_theta} entries; "
            f"expected {B.shape[1]} (link grouping) or {PERLINK_N_ARM_MEAN} "
            "(arm grouping)."
        )
    return B[:, :PERLINK_N_ARM_MEAN], B[:, PERLINK_N_ARM_MEAN:]


def prior_sigmas(schema: ParameterSchema) -> np.ndarray:
    """`(theta_dim,)` marginal prior standard deviations, per coordinate.

    Truncated normals report their `scale` (ignoring the truncation, which at
    4 to 5 sigma changes it by well under a percent); uniform boxes report
    `(high - low) / sqrt(12)`. Used wherever a proposal or a diagnostic needs a
    natural scale per coordinate.
    """
    out = np.empty(schema.theta_dim, dtype=np.float64)
    for i, s in enumerate(schema.specs):
        if getattr(s, "prior", "uniform") in ("normal", "truncnormal", "truncated_normal"):
            out[i] = float(s.scale)
        else:
            out[i] = (float(s.high) - float(s.low)) / np.sqrt(12.0)
    return out


def flat_likelihood_directions(schema: ParameterSchema) -> list[tuple[str, np.ndarray]]:
    """Unit vectors along which the likelihood is EXACTLY invariant, if any.

    Model B (`per_link: spline_offsets`) has one such direction per component,
    documented in `perlink_offset_group`: the spline is affine-equivariant in its
    coefficients, so

        eps^(k)_n -> eps^(k)_n + a   for all six links k
        c_{n,i}   -> c_{n,i}   - a   for all n_coeffs knots i

    leaves every single-link spectrum, and hence the likelihood, unchanged. The
    posterior stays proper only because `eps` carries a tight truncated normal
    while the knots carry a bounded uniform, so the direction is
    prior-dominated rather than unbounded.

    Returns `[(component, v), ...]` with `v` a unit vector in theta space, empty
    when the schema has no such direction. Model A (`per_link: analytic`) has
    NONE: its per-link amplitudes replace the shared amplitude rather than adding
    to a spline, so there is nothing to trade against.

    Two consumers, and they want it for opposite reasons: an MCMC needs a
    proposal that can MOVE along these directions (an affine-invariant ensemble
    move cannot re-expand along one once it has contracted), and SBC needs to
    know that the correct posterior there is the prior, so a network returning
    the prior along them is right rather than broken.

    A WARNING FOR WHOEVER CHECKS THAT: the target for a posterior/prior width
    ratio along `v` is the prior's CONDITIONAL spread, not its marginal one,
    because a product prior does not factorise along a rotated direction. The
    conditional precision is `sum_i v_i^2 / sigma_i^2`; at the default prior
    widths that gives a target ratio of about 0.5, NOT 1.0.
    """
    if perlink_kind(schema) != "spline_offsets":
        return []
    out: list[tuple[str, np.ndarray]] = []
    for comp in ("oms", "tm"):
        e_idx = perlink_indices(schema, comp)
        c_idx = schema.indices_of_group(f"inst_{comp}_spline")
        if not e_idx or not c_idx:
            continue
        v = np.zeros(schema.theta_dim, dtype=np.float64)
        v[list(e_idx)] = 1.0
        v[list(c_idx)] = -1.0
        out.append((comp, v / np.linalg.norm(v)))
    return out


########################################################################
###  END PER-LINK NOISE                                              ###
########################################################################


def with_cosmo_group(base: ParameterSchema, cosmo_specs: Iterable[ParameterSpec]) -> ParameterSchema:
    """Append a cosmological-SGWB parameter group to an existing schema.

    A 2-parameter power-law background added alongside the galactic
    confusion. The cosmo background shares the galaxy's isotropic TDI response
    (`signal_response_ref`), so it enters the covariance as one extra additive
    contribution.
    """
    return ParameterSchema(specs=base.specs + tuple(cosmo_specs))


def cosmo_group(
    log10_omega_low: float = -13.0,
    log10_omega_high: float = -8.0,
    nt_low: float = -4.0,
    nt_high: float = 4.0,
) -> tuple[ParameterSpec, ...]:
    """2-parameter power-law cosmological-SGWB group `(log10_omega_cosmo, n_t_cosmo)`.

    PHYSICAL Omega_GW convention (matches `backgrounds.signal.sgwb_psd`), so the
    spectral tilt `n_t` is directly interpretable (CBC inspirals n_t = 2/3,
    cosmic strings n_t ~ 0, etc.):

        Omega_GW(f) = 10**log10_omega_cosmo · (f / f_ref)**n_t_cosmo
        S_strain(f) = 3 H0^2 / (4 pi^2 f^3) · Omega_GW(f)

    in the same strain-PSD units as the galaxy, so it reuses the galaxy's
    isotropic TDI response (see `simulator/cosmo.py`). `f_ref` is a fixed
    reference frequency on `CosmoConfig` (NOT a free parameter). Defaults
    (log10 Omega in [-13, -8], n_t in [-4, 4]) are deliberately broad; tune per
    run via the schema's `cosmo_bounds`.
    """
    return (
        ParameterSpec(
            "log10_omega_cosmo", "cosmo", low=float(log10_omega_low), high=float(log10_omega_high),
            prior="uniform", label=r"$\log_{10}\Omega_{\rm cosmo}$",
        ),
        ParameterSpec(
            "n_t_cosmo", "cosmo", low=float(nt_low), high=float(nt_high),
            prior="uniform", label=r"$n_t$",
        ),
    )
