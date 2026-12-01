"""MBHB injection: priors, host-side sampler, and the batched `delta_z` producer.

Mirrors `simulator/glitch.py`'s two-sided structure (host-side `sample_params`,
JAX-side `delta_z`) but is a PARALLEL module rather than a generalisation of it.
Reasons, in order of importance:

1. Refactoring `glitch.py` into a shared "transient" abstraction would change the
   host RNG draw order and break the reproducibility of existing glitch shards and
   their reference posteriors.
2. The two sources have genuinely different shapes: 4 params vs 11, an analytic
   closed-form FT vs a time-domain waveform plus a full sky-dependent response, a
   scalar link transfer vs the six-link TDI contraction.
3. `glitch.py` carries a load-bearing `sqrt(2)` normalisation quirk that must NOT
   propagate (see `mbhb_response.delta_z_from_links`).

ONE INTERFACE DIFFERENCE FROM THE GLITCH, AND WHY
--------------------------------------------------
`GlitchInjector.delta_z_jax` is called PER SAMPLE inside `jax.vmap`, which is right
for a closed-form FT costing a handful of flops per bin. The MBHB cannot work that
way:

* phentax batches natively over its own parameter axis, so it wants the batch, not
  one sample at a time;
* the cost is dominated by a `(B, n_t)` time-domain stage that must be sub-batched
  independently of the noise stage's chunk size to fit in memory;
* with a Poisson occupancy below one we only want to pay for the ACTIVE samples,
  which means a host-side gather that cannot happen inside a vmap.

So the MBHB produces a whole chunk's `delta_z` as a `(N, 3, n_fine)` array BEFORE
the noise vmap, and `simulate.py` simply adds `delta_z[i]` inside the per-sample
function. Inactive samples get exact zeros.

Per-slot parameter layout is `mbhb_waveform.MBHB_PARAM_NAMES` (11 columns).
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Sequence

import numpy as np

from .mbhb_waveform import (
    DEFAULT_PRE_SAFETY,
    DEFAULT_TAPER_SECONDS,
    MBHB_PARAM_NAMES,
    N_MBHB_PARAMS,
    P,
    POST_MERGER_SUPPORT_M,
    PhentaxPolarizations,
    WaveformGridSpec,
    _jit_hot_path_enabled,
    f_isco_hz,
    mc_min_for_budget,
    mc_q_to_m1_m2,
    t_merger_bounds,
)


class MBHBInputs(NamedTuple):
    """Host-side container for per-batch MBHB metadata.

    `mask` is the ground truth of "did slot g hold an active MBHB?"; `params` holds
    the drawn parameters (zero-padded in inactive slots). Same contract as
    `glitch.GlitchInputs`, so the shard plumbing is symmetric.
    """

    mask: np.ndarray    # (N, n_max) bool
    params: np.ndarray  # (N, n_max, 11) float64

    @classmethod
    def empty(cls, n_samples: int, n_max: int = 0) -> "MBHBInputs":
        n_max = max(int(n_max), 0)
        return cls(
            mask=np.zeros((n_samples, n_max), dtype=np.bool_),
            params=np.zeros((n_samples, n_max, N_MBHB_PARAMS), dtype=np.float64),
        )


#: Batch-shape quantum for the MBHB time-domain stage. THE MOST IMPORTANT
#: PERFORMANCE CONSTANT IN THIS MODULE.
#:
#: The number of ACTIVE samples in a chunk is a Poisson draw, so it differs from
#: chunk to chunk. phentax's `compute_polarizations_at_once` is jitted with the batch
#: size baked into the signature, so feeding it the raw active count means a full XLA
#: RECOMPILE on essentially every chunk, which then dominates the producer's time.
#: A synthetic fixed-batch benchmark cannot see this at all: it only appears once
#: the active count is allowed to vary.
#:
#: The fix is to round the active count UP to a multiple of this quantum and pad the
#: batch with repeats (discarded afterwards). That bounds the number of distinct
#: compiled shapes to a handful per run while wasting at most `quantum - 1` waveform
#: slots per block: with 64, at most 12% of a 512-sample block (~6% on average).
MBHB_SHAPE_QUANTUM: int = 64



def padded_block_sizes(
    n_active: int, sub_chunk: int, quantum: int = MBHB_SHAPE_QUANTUM
) -> list[int]:
    """Block sizes for `n_active` samples: multiples of `quantum`, each <= `sub_chunk`.

    Every returned size is a multiple of `quantum`, so across a whole run only a few
    distinct shapes ever reach the jitted kernels. Their sum is >= `n_active`; the
    caller pads and then discards the surplus.

    >>> padded_block_sizes(205, 512, 64)
    [256]
    >>> padded_block_sizes(512, 512, 64)
    [512]
    >>> padded_block_sizes(600, 512, 64)
    [512, 128]
    """
    n_active = int(n_active)
    sub_chunk = int(sub_chunk)
    quantum = max(int(quantum), 1)
    if n_active <= 0:
        return []
    if sub_chunk % quantum != 0:
        raise ValueError(
            f"mbhb.sub_chunk_size={sub_chunk} must be a multiple of the shape quantum "
            f"{quantum}, otherwise the last block of a full sub-chunk is not a "
            "multiple of the quantum and the shape set is unbounded."
        )
    total = int(np.ceil(n_active / quantum) * quantum)
    sizes = []
    while total > 0:
        take = min(sub_chunk, total)
        sizes.append(take)
        total -= take
    return sizes


# ---------------------------------------------------------------------------
# Priors: every parameter is independently a box or a fixed scalar
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParamPrior:
    """One parameter's prior: uniform on `[low, high]`, or pinned to `fixed`.

    A fixed parameter still occupies its column in `params` (so the layout never
    changes and downstream readers are stable), it just has zero variance. This is
    what makes "very narrow priors, widen later" a pure YAML edit: the default
    priors show the MBHB can be marginalised over, they are not astrophysically
    complete.
    """

    low: float | None = None
    high: float | None = None
    fixed: float | None = None

    def __post_init__(self) -> None:
        has_box = self.low is not None and self.high is not None
        if self.fixed is not None and has_box:
            raise ValueError(
                f"ParamPrior takes EITHER fixed or (low, high), got both: {self}"
            )
        if self.fixed is None and not has_box:
            raise ValueError(
                f"ParamPrior needs either fixed or both low and high, got {self}"
            )
        if has_box and float(self.high) < float(self.low):
            raise ValueError(f"ParamPrior high < low: {self}")

    @property
    def is_fixed(self) -> bool:
        return self.fixed is not None

    def draw(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.is_fixed:
            return np.full(n, float(self.fixed), dtype=np.float64)
        return rng.uniform(float(self.low), float(self.high), size=n)

    def to_dict(self) -> dict:
        if self.is_fixed:
            return {"fixed": float(self.fixed)}
        return {"low": float(self.low), "high": float(self.high)}

    @classmethod
    def from_dict(cls, d: Any) -> "ParamPrior":
        if isinstance(d, (int, float)):
            return cls(fixed=float(d))
        d = dict(d)
        if "fixed" in d:
            return cls(fixed=float(d["fixed"]))
        return cls(low=float(d["low"]), high=float(d["high"]))


#: Default: deliberately NARROW. Only `log10_DL` (the SNR axis), `phi_ref`, `t_merger`
#: and `log10_Mc` vary; everything else is pinned. `log10_Mc` is a box from the
#: duration-cap lower edge to `log10_mc_high`, filled in by `MBHBPriors.resolved()`
#: unless the config overrides it.
DEFAULT_PRIORS: dict[str, dict] = {
    "log10_q": {"fixed": 0.0},          # equal mass
    "chi1": {"fixed": 0.0},             # non-spinning: lets pre_safety drop towards 1
    "chi2": {"fixed": 0.0},
    "log10_DL": {"low": 3.8, "high": 5.3},   # Mpc; the SNR axis.
    "cos_inc": {"fixed": 0.5},
    "phi_ref": {"low": 0.0, "high": 6.283185307179586},
    "psi": {"fixed": 0.4},
    "ra": {"fixed": 1.1},
    "sin_dec": {"fixed": 0.3},
}


@dataclass
class MBHBPriors:
    """Prior box for the 11 MBHB parameters plus the duration budget.

    `t_merger` is NOT a plain box: its bounds are per-sample and depend on `Mc`
    (inspiral length) and `M_tot` (ringdown support), see
    `mbhb_waveform.t_merger_bounds`. It is drawn as a fraction `u ~ U(0, 1)` of the
    allowed window, and the resulting seconds value is what lands in `params`.
    (The explicit-theta variant puts `u` in theta, as `u_merger`, since the
    schema's normalisation assumes a STATIC box.)
    """

    f_low_hz: float = 1.0e-4
    duration_cap_seconds: float = 8.0 * 86400.0
    pre_safety: float = DEFAULT_PRE_SAFETY
    post_factor_m: float = POST_MERGER_SUPPORT_M
    log10_mc_high: float = 7.0
    #: Explicit override for the derived `log10_Mc` lower edge. None = derive.
    log10_mc_low: float | None = None
    params: dict[str, dict] = field(default_factory=lambda: dict(DEFAULT_PRIORS))

    def resolved(self) -> dict[str, ParamPrior]:
        """Full 11-entry prior dict with `log10_Mc` and `t_merger` filled in."""
        out: dict[str, ParamPrior] = {}
        for name, spec in self.params.items():
            if name not in P:
                raise ValueError(
                    f"unknown MBHB parameter {name!r}; expected one of "
                    f"{list(MBHB_PARAM_NAMES)}"
                )
            out[name] = ParamPrior.from_dict(spec)

        if "log10_Mc" not in out:
            lo = (
                float(self.log10_mc_low)
                if self.log10_mc_low is not None
                else float(np.log10(mc_min_for_budget(
                    self.duration_cap_seconds, self.f_low_hz, self.pre_safety)))
            )
            hi = float(self.log10_mc_high)
            if hi < lo:
                raise ValueError(
                    f"log10_Mc box is empty: derived low={lo:.4f} > high={hi:.4f}. The "
                    f"duration cap {self.duration_cap_seconds:.4g} s at "
                    f"f_low={self.f_low_hz:.3g} Hz with pre_safety={self.pre_safety} "
                    f"forces Mc >= {10**lo:.4g} Msun. Raise the cap, raise "
                    "log10_mc_high, or lower pre_safety (fixing the spins at zero "
                    "allows ~1.02)."
                )
            out["log10_Mc"] = (
                ParamPrior(fixed=lo) if hi == lo else ParamPrior(low=lo, high=hi)
            )
        # t_merger is derived per sample; store a placeholder so the key exists.
        out.setdefault("t_merger", ParamPrior(fixed=0.0))

        missing = set(MBHB_PARAM_NAMES) - set(out)
        if missing:
            raise ValueError(f"MBHB prior is missing {sorted(missing)}")
        return out

    def check_band(self, f_max_hz: float) -> dict[str, float]:
        """Verify the merger stays inside the analysis band across the mass box.

        A system whose `f_ISCO` is not comfortably (1.5x) above `f_low` has
        nothing to generate (phentax would be asked to start at or past merger), so
        the heaviest corner of the box is refused rather than clipped. The
        lightest system's ISCO frequency is reported (`f_isco_lightest`) next to
        `f_max` but not checked against it.
        """
        pri = self.resolved()
        mc_lo = pri["log10_Mc"].fixed if pri["log10_Mc"].is_fixed else pri["log10_Mc"].low
        mc_hi = pri["log10_Mc"].fixed if pri["log10_Mc"].is_fixed else pri["log10_Mc"].high
        q_pri = pri["log10_q"]
        q_lo = 10.0 ** (q_pri.fixed if q_pri.is_fixed else q_pri.low)
        m1_hi, m2_hi = mc_q_to_m1_m2(10.0 ** float(mc_hi), q_lo)
        m1_lo, m2_lo = mc_q_to_m1_m2(10.0 ** float(mc_lo), 1.0)
        f_isco_heaviest = float(f_isco_hz(m1_hi + m2_hi))
        f_isco_lightest = float(f_isco_hz(m1_lo + m2_lo))
        out = {
            "f_isco_heaviest": f_isco_heaviest,
            "f_isco_lightest": f_isco_lightest,
            "f_low": float(self.f_low_hz),
            "f_max": float(f_max_hz),
        }
        if f_isco_heaviest <= 1.5 * self.f_low_hz:
            raise ValueError(
                f"MBHB mass prior upper edge is too heavy: at log10_Mc="
                f"{float(mc_hi):.3f}, q={q_lo:.3g} the ISCO frequency is "
                f"{f_isco_heaviest:.4g} Hz, which is not comfortably above "
                f"f_low={self.f_low_hz:.4g} Hz. phentax would be asked to start the "
                "waveform at or past merger. Lower log10_mc_high."
            )
        return out

    def sample(
        self,
        rng: np.random.Generator,
        n: int,
        t_obs_seconds: float,
    ) -> np.ndarray:
        """`(n, 11)` prior draw. Draw ORDER is part of the RNG contract.

        Parameters are drawn in `MBHB_PARAM_NAMES` order EXCEPT that `t_merger` is
        drawn last (as a unit fraction), because its bounds depend on the already
        drawn `log10_Mc` and `log10_q`. Changing this order changes every shard.
        """
        pri = self.resolved()
        theta = np.zeros((int(n), N_MBHB_PARAMS), dtype=np.float64)
        for name in MBHB_PARAM_NAMES:
            if name == "t_merger":
                continue
            theta[:, P[name]] = pri[name].draw(rng, int(n))

        mc = 10.0 ** theta[:, P["log10_Mc"]]
        q = 10.0 ** theta[:, P["log10_q"]]
        m1, m2 = mc_q_to_m1_m2(mc, q)
        lo, hi = t_merger_bounds(
            mc, m1 + m2, float(t_obs_seconds), self.f_low_hz,
            pre_safety=self.pre_safety, post_factor_m=self.post_factor_m,
        )
        width = hi - lo
        if np.any(width <= 0.0):
            i = int(np.argmin(width))
            raise ValueError(
                f"empty t_merger window for {int((width <= 0).sum())} of {n} draws "
                f"(worst: Mc={mc[i]:.4g}, M_tot={(m1 + m2)[i]:.4g}, window "
                f"[{lo[i]:.4g}, {hi[i]:.4g}] s in a {t_obs_seconds:.4g} s record). The "
                "inspiral budget plus the ringdown support exceed the record. Lower "
                "mbhb.duration_cap_seconds, or raise log10_Mc's lower edge."
            )
        u = rng.uniform(0.0, 1.0, size=int(n))
        theta[:, P["t_merger"]] = lo + u * width
        return theta

    def to_dict(self) -> dict:
        return {
            "f_low_hz": float(self.f_low_hz),
            "duration_cap_seconds": float(self.duration_cap_seconds),
            "pre_safety": float(self.pre_safety),
            "post_factor_m": float(self.post_factor_m),
            "log10_mc_high": float(self.log10_mc_high),
            "log10_mc_low": (
                None if self.log10_mc_low is None else float(self.log10_mc_low)
            ),
            "params": {k: ParamPrior.from_dict(v).to_dict() for k, v in self.params.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MBHBPriors":
        d = dict(d or {})
        return cls(
            f_low_hz=float(d.get("f_low_hz", 1.0e-4)),
            duration_cap_seconds=float(d.get("duration_cap_seconds", 8.0 * 86400.0)),
            pre_safety=float(d.get("pre_safety", DEFAULT_PRE_SAFETY)),
            post_factor_m=float(d.get("post_factor_m", POST_MERGER_SUPPORT_M)),
            log10_mc_high=float(d.get("log10_mc_high", 7.0)),
            log10_mc_low=(
                None if d.get("log10_mc_low") is None else float(d["log10_mc_low"])
            ),
            params=dict(d.get("params", DEFAULT_PRIORS)),
        )


# ---------------------------------------------------------------------------
# Injectors
# ---------------------------------------------------------------------------

class MBHBInjector(ABC):
    """Abstract MBHB injector. Subclass and register in `MBHB_REGISTRY`."""

    name: str = "<abstract>"
    n_max: int = 0
    n_params_per_source: int = N_MBHB_PARAMS

    @abstractmethod
    def sample_params(
        self, rng: np.random.Generator, n_samples: int, t_obs_seconds: float
    ) -> MBHBInputs:
        """Host-side draw of the MBHB population for a batch of `n_samples`."""

    @abstractmethod
    def delta_z_batch(self, inputs: MBHBInputs) -> Any:
        """`(N, 3, n_fine)` complex additive Fourier increment for the batch.

        Exact zeros on inactive samples. Called ONCE per chunk on the host side,
        before the noise vmap (see the module docstring).
        """


class NullMBHBInjector(MBHBInjector):
    """No-op injector. Selected when the MBHB is disabled (`MBHBConfig.enabled`)."""

    name = "null"
    n_max = 0

    def __init__(self, n_fine: int = 0) -> None:
        self.n_fine = int(n_fine)

    def sample_params(
        self, rng: np.random.Generator, n_samples: int, t_obs_seconds: float  # noqa: ARG002
    ) -> MBHBInputs:
        return MBHBInputs.empty(n_samples, n_max=0)

    def delta_z_batch(self, inputs: MBHBInputs) -> Any:
        import jax.numpy as jnp

        n = int(inputs.mask.shape[0])
        return jnp.zeros((n, 3, self.n_fine), dtype=jnp.complex128)


class PhentaxMBHBInjector(MBHBInjector):
    """One MBHB per sample at most, phentax IMRPhenomTHM + LISA response.

    Host-side draws `N_i ~ Poisson(rate_hz * t_obs)` clipped to `n_max` (the
    marginalisation setting, mirroring `ShapeletInjector`), or exactly `n_max` when
    `count_mode == "exact"` (the explicit-theta validation run, where every sample
    must carry a source so its parameters are always defined).

    Args:
        rate_hz: Poisson rate; per-sample probability is `1 - exp(-rate_hz*t_obs)`.
        n_max: slot count. Must be 1 (a superposition of MBHBs is out of scope
            and would need a coherent sum plus an n_max-deep waveform stage).
        grid: the record `WaveformGridSpec`.
        spec: the `ChunkSpectralSpec`; only `n_chunks = 1` is wired.
        orbital: `OrbitalQuantities` on the record grid, as JAX arrays.
        tdi_tf: `(n_fine, 3, 6)` link->XYZ transfer in LINK_ORDER.
        channel_basis_mat: `(3,3)` rotation applied AFTER the XYZ TDI, identity for
            X/XYZ and `backgrounds.tdi.aet_mat` for A/AET. Never pre-rotate: the
            TDI transfer is always built in XYZ.
        response: "exact_links" (tier A) or "frozen_kernel" (tier B).
        sub_chunk_size: how many ACTIVE samples to run through the time-domain
            stage at once. Independent of the noise stage's chunk size because the
            `(B, n_t)` arrays are the memory ceiling. Must be a multiple of
            `shape_quantum`.
        shape_quantum: batch shapes are rounded UP to a multiple of this so the
            jitted kernels compile a handful of times per run rather than once per
            chunk. See `MBHB_SHAPE_QUANTUM`; do not raise it without reading that.
        priors: the `MBHBPriors` box.
        count_mode: "poisson" or "exact" (above).
        modes, taper_seconds, tail_taper_seconds: passed to `PhentaxPolarizations`.
        t0_abs_seconds: absolute time of the record start (`models.t0_seconds`).
    """

    name = "phentax_imrphenomthm"

    def __init__(
        self,
        rate_hz: float,
        n_max: int,
        grid: WaveformGridSpec,
        spec: Any,
        orbital: Any,
        tdi_tf: np.ndarray,
        channel_basis_mat: np.ndarray | None = None,
        response: str = "exact_links",
        sub_chunk_size: int = 256,
        count_mode: str = "poisson",
        shape_quantum: int = MBHB_SHAPE_QUANTUM,
        priors: MBHBPriors | None = None,
        modes: Sequence[int] | None = None,
        taper_seconds: float = DEFAULT_TAPER_SECONDS,
        tail_taper_seconds: float = 0.0,
        t0_abs_seconds: float = 0.0,
    ) -> None:
        import jax.numpy as jnp

        if rate_hz < 0.0:
            raise ValueError(f"rate_hz must be >= 0, got {rate_hz}")
        if count_mode not in ("poisson", "exact"):
            raise ValueError(f"count_mode must be 'poisson' or 'exact', got {count_mode!r}")
        if n_max != 1:
            raise NotImplementedError(
                f"PhentaxMBHBInjector supports n_max=1 only (got {n_max}). A "
                "superposition of MBHBs in one record is out of scope for v1: it "
                "needs a coherent sum over slots and an n_max-deep waveform stage."
            )
        if response not in ("exact_links", "frozen_kernel"):
            raise ValueError(
                f"mbhb.response must be 'exact_links' or 'frozen_kernel', got "
                f"{response!r}"
            )
        if spec.n_chunks != 1:
            raise NotImplementedError(
                f"spec.n_chunks={spec.n_chunks}: the SEGMENTED MBHB path is not wired "
                "yet. The spectral stage already produces (n_chunks, 3, n_fine) and "
                "needs no redesign, but the segmented writer call site does not pass "
                "an MBHB delta_z. Keep segments disabled for MBHB runs."
            )

        self.rate_hz = float(rate_hz)
        self.n_max = int(n_max)
        self.count_mode = str(count_mode)
        self.response = str(response)
        self.sub_chunk_size = max(int(sub_chunk_size), 1)
        self.shape_quantum = max(int(shape_quantum), 1)
        if self.sub_chunk_size % self.shape_quantum != 0:
            raise ValueError(
                f"mbhb.sub_chunk_size={self.sub_chunk_size} must be a multiple of the "
                f"shape quantum {self.shape_quantum}; otherwise the trailing block of "
                "a multi-block chunk is not quantised and the jitted waveform kernel "
                "recompiles per chunk (measured 52x slowdown, see MBHB_SHAPE_QUANTUM)."
            )
        self.priors = priors if priors is not None else MBHBPriors()
        self.grid = grid
        self.spec = spec
        self.orbital = orbital
        self.t0_abs_seconds = float(t0_abs_seconds)
        self.n_fine = int(spec.n_fine)

        tf = np.asarray(tdi_tf)
        if tf.shape != (self.n_fine, 3, 6):
            raise ValueError(
                f"tdi_tf must be ({self.n_fine}, 3, 6); got {tf.shape}"
            )
        cb = np.eye(3, dtype=np.complex128) if channel_basis_mat is None \
            else np.asarray(channel_basis_mat)
        if cb.shape != (3, 3):
            raise ValueError(f"channel_basis_mat must be (3, 3); got {cb.shape}")
        # Fold the channel rotation into the transfer once, cold: it is a constant
        # 3x3 acting on the XYZ axis, so `cb @ tdi_tf` is the same as rotating every
        # delta_z afterwards and costs nothing per sample.
        self.tdi_tf = jnp.asarray(np.einsum("ij,fjl->fil", cb, tf))

        self._gen = PhentaxPolarizations(
            grid, f_low_hz=self.priors.f_low_hz, modes=modes,
            taper_seconds=taper_seconds, tail_taper_seconds=tail_taper_seconds,
        )

    # -- host side --------------------------------------------------------

    def sample_params(
        self, rng: np.random.Generator, n_samples: int, t_obs_seconds: float
    ) -> MBHBInputs:
        n_samples = int(n_samples)
        mask = np.zeros((n_samples, self.n_max), dtype=np.bool_)
        params = np.zeros((n_samples, self.n_max, N_MBHB_PARAMS), dtype=np.float64)

        if self.count_mode == "exact":
            counts = np.full(n_samples, self.n_max, dtype=np.int64)
        else:
            if self.rate_hz <= 0.0:
                return MBHBInputs(mask=mask, params=params)
            lam = self.rate_hz * float(t_obs_seconds)
            counts = np.minimum(
                rng.poisson(lam=lam, size=n_samples).astype(np.int64), self.n_max
            )

        # Draw the FULL batch's parameters in one call regardless of occupancy, so
        # the RNG stream does not depend on the realised Poisson counts. That keeps
        # a shard reproducible from its index alone, which the online producer's
        # never-repeat guarantee relies on.
        theta_all = self.priors.sample(rng, n_samples, t_obs_seconds)
        active = counts > 0
        mask[active, 0] = True
        params[active, 0, :] = theta_all[active]
        return MBHBInputs(mask=mask, params=params)

    def effective_per_sample_probability(self, t_obs_seconds: float) -> float:
        if self.count_mode == "exact":
            return 1.0
        return float(-np.expm1(-self.rate_hz * float(t_obs_seconds)))

    # -- JAX side ---------------------------------------------------------

    def _device_block_fn(self) -> Any:
        """The per-block device stage, JITTED and cached on the injector.

        ####################################################################
        ###  WHY JITTED. `delta_z_batch` runs outside the noise-path     ###
        ###  jit (`offline_writer._hot_path_jit`), so unjitted the link  ###
        ###  response, the spectral stage and the cubic interpolations   ###
        ###  under them run op by op, every intermediate written to      ###
        ###  HBM in full. The stage is memory-bound (not launch- or      ###
        ###  compute-bound), and fusing it is what removes the traffic.  ###
        ###                                                              ###
        ###  DO NOT benchmark this stage on CPU: there the working set   ###
        ###  is cache-resident and the same A/B understates the win.     ###
        ###                                                              ###
        ###  WHY THE RUN CONSTANTS ARE ARGUMENTS AND NOT A CLOSURE.      ###
        ###  Closing this jit over `orbital` + `tdi_tf` (tens of MB of   ###
        ###  device arrays) makes JAX hoist them into the jaxpr as       ###
        ###  constants and emit them as DENSE LITERALS, a StableHLO      ###
        ###  hundreds of times larger, per distinct block shape. Pass    ###
        ###  them. Never close over them.                                ###
        ###                                                              ###
        ###  SHAPE SET IS BOUNDED, which is what makes jitting safe      ###
        ###  here at all: `padded_block_sizes` quantises to              ###
        ###  `MBHB_SHAPE_QUANTUM`, so only a handful of block sizes      ###
        ###  ever appear, `n_t` is fixed by the record, and phentax      ###
        ###  emits a CONSTANT (B, n_t) regardless of the parameters.     ###
        ###  A few compiles per run, not one per chunk.                  ###
        ####################################################################

        Cached per response tier, because a caller (a benchmark, say) can flip
        `self.response` on a live injector.
        """
        key = "tierA" if self.response == "exact_links" else "tierB"
        cache = getattr(self, "_device_block_fns", None)
        if cache is None:
            cache = {}
            self._device_block_fns = cache
        if key in cache:
            return cache[key]

        import jax

        from .mbhb_response import (
            OrbitalQuantities, delta_z_from_links,
            delta_z_from_polarizations_frozen, links_time_domain,
            receiver_dedup_is_exact,
        )

        # Closed over, and all of them are Python scalars / a frozen dataclass of
        # Python scalars, so they are compile-time constants rather than literals.
        spec = self.spec
        dt = float(self.grid.dt_seconds)
        t0_src = float(self.t0_abs_seconds)

        # RECEPTION-SIDE DEDUP. `h(t_rec)` depends only on the receiving
        # spacecraft, of which there are 3, so 6 of this stage's 24 cubic
        # interpolations would recompute an array already in hand. Exact, not
        # approximate, but only while the `position_receiver` rows of links sharing
        # a receiver really do agree, which is guaranteed by construction in
        # `build_orbital_quantities` and CHECKED here rather than assumed, because
        # `orbital` can come from anywhere (the tests hand in frozen and stubbed
        # geometries). A failure falls back to the full 24, loudly: the LINK-ORDER
        # TRAP note of `mbhb_response` applies, and a wrong grouping would not
        # crash, it would produce a plausible and incorrect XYZ triplet.
        dedup = False
        if self.orbital is not None and self.orbital.position_receiver is not None:
            dedup = bool(receiver_dedup_is_exact(self.orbital))
            if not dedup:
                warnings.warn(
                    "MBHB: links that share a receiving spacecraft have different "
                    "`position_receiver` rows, so the reception-side interpolation "
                    "cannot be shared. Falling back to 24 interpolations per "
                    "sample (~19% slower). This usually means the orbital "
                    "quantities were not built by `build_orbital_quantities`.",
                    RuntimeWarning, stacklevel=2,
                )

        if key == "tierA":
            # LINK-MAJOR `(6, n_t)`, so the rfft runs along the MINOR axis. The
            # default `(n_t, 6)` layout makes XLA wrap the transform in two full
            # transposes of the link array plus one of the output: shuffle passes
            # over multi-GB buffers (memory traffic, not wall-clock time). See
            # `mbhb_response.links_time_domain`.
            def one(hp, hc, ra, dec, t_rec, t_em, p_rec, p_em, n_vec, tdi_tf):
                oq = OrbitalQuantities(t_rec, t_em, p_rec, p_em, n_vec)
                ys = links_time_domain(
                    hp, hc, t0_src, dt, ra, dec, oq,
                    links_axis=0, dedup_receivers=dedup,
                )
                return delta_z_from_links(ys, spec, tdi_tf, links_axis=0)
            fn = jax.vmap(one, in_axes=(0, 0, 0, 0) + (None,) * 6)
        else:
            def one(hp, hc, ra, dec, i_anchor,
                    t_rec, t_em, p_rec, p_em, n_vec, tdi_tf):
                oq = OrbitalQuantities(t_rec, t_em, p_rec, p_em, n_vec)
                return delta_z_from_polarizations_frozen(
                    hp, hc, spec, tdi_tf, ra, dec, i_anchor, oq
                )
            fn = jax.vmap(one, in_axes=(0, 0, 0, 0, 0) + (None,) * 6)

        # Kill switches: `SIMRETURN_MBHB_JIT=0` for this stage alone, or
        # `SIMRETURN_JIT_HOT_PATH=0` for every jit in the simulator.
        cache[key] = jax.jit(fn) if _jit_hot_path_enabled() else fn
        return cache[key]

    def delta_z_batch(self, inputs: MBHBInputs) -> Any:
        import jax.numpy as jnp

        mask = np.asarray(inputs.mask, dtype=bool)
        params = np.asarray(inputs.params, dtype=np.float64)
        n = int(mask.shape[0])

        idx = np.flatnonzero(mask[:, 0])
        if idx.size == 0:
            return jnp.zeros((n, 3, self.n_fine), dtype=jnp.complex128)

        dt = float(self.grid.dt_seconds)
        tier_a = self.response == "exact_links"
        oq = self.orbital
        # The run constants, in the order `_device_block_fn` declares them. They are
        # already device arrays (`build_mbhb_injector` calls `.as_jax()`), so passing
        # them per block is a pointer hand-off, not a transfer.
        consts = (
            oq.time_reception, oq.time_emission, oq.position_receiver,
            oq.position_emitter, oq.unit_link_vector, self.tdi_tf,
        )
        block_fn = self._device_block_fn()

        # Blocks are PADDED to multiples of `MBHB_SHAPE_QUANTUM` so the jitted
        # waveform + response kernels see a handful of fixed shapes over the whole
        # run instead of recompiling on every Poisson-varying active count. See
        # `MBHB_SHAPE_QUANTUM`.
        #
        # THE OUTPUT NEVER LEAVES THE DEVICE. Both consumers
        # (`rescale_delta_z_to_target_snr`, `simulate_batch_jax`) want it there, and
        # a host scatter would cost several GB of round-trip traffic per chunk (the
        # `(n, 3, n_fine)` complex128 output is 3.32 GiB at n = 2560 on the
        # 28,971-bin grid).
        #
        # `.at[sel].set(...)` per block rather than one scatter over a
        # concatenation: both are exact (the blocks partition `idx` in order and
        # the indices are unique), but this holds only the output plus ONE block
        # rather than the output plus every block.
        out = jnp.zeros((n, 3, self.n_fine), dtype=jnp.complex128)
        cursor = 0
        for block in padded_block_sizes(idx.size, self.sub_chunk_size, self.shape_quantum):
            sel = idx[cursor : cursor + block]
            k = int(sel.size)
            if k < block:
                # pad by repeating the last active index; the extra rows are computed
                # and then thrown away, which costs < quantum slots per block
                sel_pad = np.concatenate([sel, np.full(block - k, sel[-1])])
            else:
                sel_pad = sel
            theta = params[sel_pad, 0, :]
            hp, hc = self._gen(theta)                       # (block, n_t)
            ra = jnp.asarray(theta[:, P["ra"]])
            dec = jnp.arcsin(jnp.clip(jnp.asarray(theta[:, P["sin_dec"]]), -1.0, 1.0))
            if tier_a:
                dz = block_fn(hp, hc, ra, dec, *consts)
            else:
                # Anchor the frozen geometry at the MERGER sample, never the record
                # centre: see `mbhb_response.frozen_link_kernel`.
                i_anchor = np.clip(
                    np.round(theta[:, P["t_merger"]] / dt).astype(np.int64),
                    0, self.grid.n_t - 1,
                )
                dz = block_fn(hp, hc, ra, dec, jnp.asarray(i_anchor), *consts)
            # n_chunks == 1. The cast is explicit so the dtype does not depend on
            # whether x64 happens to be enabled in the caller's context.
            out = out.at[jnp.asarray(sel)].set(
                dz[:k, 0, :, :].astype(jnp.complex128)
            )
            cursor += k
        return out


MBHB_REGISTRY: dict[str, type[MBHBInjector]] = {
    PhentaxMBHBInjector.name: PhentaxMBHBInjector,
}


def resolve_mbhb_injector_cls(family: str | None) -> type[MBHBInjector] | None:
    if family is None:
        return None
    try:
        return MBHB_REGISTRY[family]
    except KeyError:
        raise ValueError(
            f"Unknown MBHB family {family!r}; registered: {sorted(MBHB_REGISTRY)}"
        ) from None


def u_merger_from_t_merger(
    theta_mbhb: np.ndarray,
    t_obs_seconds: float,
    priors: MBHBPriors,
) -> np.ndarray:
    """`(N,)` the unit-interval merger coordinate implied by an 11-column draw.

    Inverse of the mapping `MBHBPriors.sample` applies. Exact, not approximate: the
    window edges are closed forms in `(Mc, M_tot)`, both of which are in the row.

    This is what the explicit-theta run puts in theta instead of `t_merger`, because
    the physical window is per-sample while the schema's normalisation assumes a
    static box. See
    `core/parameters.py::mbhb_group`.
    """
    th = np.atleast_2d(np.asarray(theta_mbhb, dtype=np.float64))
    mc = 10.0 ** th[:, P["log10_Mc"]]
    q = 10.0 ** th[:, P["log10_q"]]
    m1, m2 = mc_q_to_m1_m2(mc, q)
    lo, hi = t_merger_bounds(
        mc, m1 + m2, float(t_obs_seconds), priors.f_low_hz,
        pre_safety=priors.pre_safety, post_factor_m=priors.post_factor_m,
    )
    width = np.maximum(hi - lo, 1e-30)
    return np.clip((th[:, P["t_merger"]] - lo) / width, 0.0, 1.0)


def t_merger_from_u(
    u: np.ndarray,
    mc: np.ndarray,
    m_total: np.ndarray,
    t_obs_seconds: float,
    priors: MBHBPriors,
) -> np.ndarray:
    """`(N,)` physical merger time [s] from the unit coordinate. Inverse of the above."""
    lo, hi = t_merger_bounds(
        mc, m_total, float(t_obs_seconds), priors.f_low_hz,
        pre_safety=priors.pre_safety, post_factor_m=priors.post_factor_m,
    )
    return lo + np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0) * (hi - lo)


def mbhb_inputs_from_theta(
    schema: Any,
    thetas: np.ndarray,
    t_obs_seconds: float,
    rng: np.random.Generator,
    priors: MBHBPriors,
    n_max: int = 1,
) -> MBHBInputs:
    """Build MBHB inputs whose inferred parameters come from theta, not from the prior.

    The explicit-theta counterpart of `PhentaxMBHBInjector.sample_params`, mirroring
    `glitch.glitch_inputs_from_theta`. For each sample:

      * `log10_Mc`, `log10_DL` and `u_merger` are READ from the theta row's `mbhb`
        group, guaranteeing that the injected source is exactly the one theta claims
        (so a posterior can be scored against it);
      * the other 8 parameters are drawn from `priors` as nuisances;
      * `t_merger` is reconstructed from `u_merger` and the drawn masses.

    Every sample is active: the explicit run uses `count_mode="exact"` so each
    sample's MBHB parameters are always defined.
    """
    from ..core.parameters import MBHB_GROUP

    thetas = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
    n = int(thetas.shape[0])
    names = [sp.name for sp in schema.specs if sp.group == MBHB_GROUP]
    if not names:
        raise ValueError(
            "mbhb_inputs_from_theta: the schema has no `mbhb` group. The "
            "explicit-MBHB run needs `with_mbhb_group(base, mbhb_group(...))`."
        )
    idx = {sp.name: i for i, sp in enumerate(schema.specs) if sp.group == MBHB_GROUP}
    missing = set(("log10_Mc", "log10_DL", "u_merger")) - set(idx)
    if missing:
        raise ValueError(
            f"mbhb_inputs_from_theta: schema `mbhb` group is missing {sorted(missing)}; "
            f"got {names}."
        )

    # Nuisances first, so the RNG stream does not depend on the theta values.
    params = priors.sample(rng, n, t_obs_seconds)
    params[:, P["log10_Mc"]] = thetas[:, idx["log10_Mc"]]
    params[:, P["log10_DL"]] = thetas[:, idx["log10_DL"]]

    mc = 10.0 ** params[:, P["log10_Mc"]]
    q = 10.0 ** params[:, P["log10_q"]]
    m1, m2 = mc_q_to_m1_m2(mc, q)
    params[:, P["t_merger"]] = t_merger_from_u(
        thetas[:, idx["u_merger"]], mc, m1 + m2, t_obs_seconds, priors,
    )

    return MBHBInputs(
        mask=np.ones((n, int(n_max)), dtype=np.bool_),
        params=params[:, None, :].astype(np.float64),
    )


def build_mbhb_injector(
    metadata: Any,
    models: Any,
    calibrate: bool = True,
) -> MBHBInjector:
    """Cold-path: assemble the MBHB injector for a run, or a no-op when disabled.

    Called from `build_simulator_context`. Everything expensive happens here once:
    the orbital-quantity tables on the record grid, the TDI transfer, the phentax
    model object, and (unless `calibrate=False`) the duration-budget verification
    against phentax.

    The geometry comes from `models.noise_tm` and the TDI epoch from
    `models.t0_seconds`, which already carries backgrounds' `+100 s` interpolation
    offset. That is deliberate: it puts the MBHB response at the SAME epoch and on
    the SAME constellation as the instrument-noise and galactic-foreground
    responses in the same run.
    """
    from .mbhb_response import (
        ChunkSpectralSpec, build_orbital_quantities, tdi_transfer_links_to_xyz,
    )

    cfg = metadata.mbhb
    spec_n_fine = int(metadata.freq.effective_n_fine())
    if not cfg.enabled:
        return NullMBHBInjector(n_fine=spec_n_fine)

    metadata.validate_mbhb()

    cls = resolve_mbhb_injector_cls(cfg.family)
    if cls is not PhentaxMBHBInjector:
        raise NotImplementedError(f"MBHB family {cfg.family!r} has no builder")

    spec = ChunkSpectralSpec.from_metadata(metadata, cfg.dt_seconds)
    grid = WaveformGridSpec(
        dt_seconds=float(cfg.dt_seconds),
        t_obs_seconds=float(metadata.freq.t_obs_seconds) * spec.n_chunks,
    )
    grid.validate()

    t0_abs = float(models.t0_seconds)
    abs_times = t0_abs + grid.record_rel_times()
    oq = build_orbital_quantities(models.noise_tm, abs_times)

    tdi_tf = tdi_transfer_links_to_xyz(
        spec.fine_freqs(), models.noise_tm, t0_abs, tdi_gen=str(metadata.tdi_gen),
    )

    priors = MBHBPriors.from_dict(cfg.prior)
    priors.check_band(float(metadata.freq.f_max))

    injector = PhentaxMBHBInjector(
        rate_hz=float(cfg.rate_hz),
        n_max=int(cfg.n_max),
        grid=grid,
        spec=spec,
        orbital=oq.as_jax(),
        tdi_tf=tdi_tf,
        channel_basis_mat=channel_basis_mat_for(metadata.channels),
        response=str(cfg.response),
        sub_chunk_size=int(cfg.sub_chunk_size),
        shape_quantum=int(getattr(cfg, "shape_quantum", MBHB_SHAPE_QUANTUM)),
        count_mode=str(cfg.count_mode),
        priors=priors,
        modes=cfg.modes or None,
        taper_seconds=float(cfg.taper_seconds),
        tail_taper_seconds=float(cfg.tail_taper_seconds),
        t0_abs_seconds=t0_abs,
    )

    if calibrate:
        from .mbhb_waveform import calibrate_duration_model

        pri = priors.resolved()
        mc = pri["log10_Mc"]
        mc_lo = 10.0 ** float(mc.fixed if mc.is_fixed else mc.low)
        mc_hi = 10.0 ** float(mc.fixed if mc.is_fixed else mc.high)
        qp = pri["log10_q"]
        q_lo = 10.0 ** float(qp.fixed if qp.is_fixed else qp.low)
        c1, c2 = pri["chi1"], pri["chi2"]
        chi_max = max(
            abs(float(c1.fixed if c1.is_fixed else max(abs(c1.low), abs(c1.high)))),
            abs(float(c2.fixed if c2.is_fixed else max(abs(c2.low), abs(c2.high)))),
        )
        calibrate_duration_model(
            injector._gen,
            mc_low=mc_lo, mc_high=max(mc_hi, mc_lo * 1.000001),
            q_low=q_lo, chi_abs_max=chi_max,
            pre_safety=priors.pre_safety, post_factor_m=priors.post_factor_m,
        )
    return injector


def channel_basis_mat_for(channels: str) -> np.ndarray:
    """`(3,3)` rotation from the XYZ TDI basis into the run's channel basis.

    Identity for X/XYZ; `backgrounds.tdi.aet_mat` for A/AET. Same helper the glitch
    injector uses, duplicated deliberately so `mbhb.py` does not import `glitch.py`
    (they must stay independently removable).
    """
    if channels in ("X", "XYZ"):
        return np.eye(3, dtype=np.complex128)
    if channels in ("A", "AET"):
        from backgrounds.tdi import aet_mat

        return np.asarray(aet_mat, dtype=np.complex128)
    raise ValueError(f"unknown channel set {channels!r}")


# ---------------------------------------------------------------------------
# SNR-targeted amplitude
# ---------------------------------------------------------------------------

def draw_target_snrs(
    rng: np.random.Generator,
    n: int,
    low: float,
    high: float,
    kind: str = "log_uniform",
) -> np.ndarray:
    """`(n,)` target STANDARD matched-filter SNRs from the configured box.

    Drawn for the whole batch regardless of occupancy, exactly as
    `sample_params` draws parameters for the whole batch, so a shard stays a pure
    function of its index and the never-repeat guarantee holds.
    """
    if kind == "uniform":
        return rng.uniform(float(low), float(high), size=int(n))
    if kind == "log_uniform":
        return np.exp(
            rng.uniform(np.log(float(low)), np.log(float(high)), size=int(n))
        )
    raise ValueError(f"unknown snr_target kind {kind!r}")


#: Samples per device block in `mbhb_snr_batch_jax`. The block is PADDED to this size
#: so XLA sees one shape for the whole run instead of recompiling on every
#: Poisson-varying active count (same argument as `MBHB_SHAPE_QUANTUM`). Memory is
#: `block x n_fine x 3 x 3` complex128 = 267 MB at block 64 on the 28,971-bin grid.
MBHB_SNR_BLOCK: int = 64


def mbhb_snr_batch_jax(
    delta_z: Any,
    thetas: np.ndarray,
    ctx: Any,
    active: np.ndarray | None = None,
    block: int = MBHB_SNR_BLOCK,
) -> np.ndarray:
    """`(n,)` STANDARD matched-filter SNR for a batch of active samples, ON DEVICE.

    Device-side sibling of `snr.mbhb_matched_filter_snr_fine`: the host version
    builds the (n_fine, 3, 3) covariance in numpy and inverts every 3x3 matrix PER
    SAMPLE, serially, which is far too slow for the producer. Everything else in
    the sim stage is vmapped and jitted; this is too.

    Mirrors the hot path exactly (`simulate._single_sample_fine_data_jax`): the same
    `compute_total_covariance` call, the same per-bin relative regularisation, and the
    Cholesky rather than an explicit inverse, so

        A = sum_f dz^H C^-1 dz = sum_f |L^-1 dz|^2 ,   SNR = sqrt(2 A)

    is one triangular solve per bin. Using the REGULARISED `L` is deliberate: it is
    the covariance the data is actually drawn from, and the perturbation is 1e-12
    relative. The unit tests cover the host path; device-host parity was checked
    on a GPU by a preflight script outside the package.

    THE ARRAY STAYS ON THE DEVICE. `delta_z` for one 2560-sample shard is 3.32 GiB
    (2560 x 3 x 28,971 complex128), so pulling it to the host to select the active
    rows costs more than the arithmetic ever will. Active rows are gathered with
    `jnp.take` and only the `(n_active,)` SNRs ever cross to the host.

    Args:
        delta_z: `(N, 3, n_fine)` complex, ideally already a device array.
        thetas: `(N, theta_dim)` the matching stochastic parameters.
        ctx: fine-grid `SimulatorContext`.
        active: indices of the rows to score; `None` means every row.
        block: samples per device call; padded, so only one shape is ever compiled.

    Returns:
        `(n_active,)` float64 host array of standard SNRs, in `active` order.
    """
    import jax
    import jax.numpy as jnp

    from .noise import compute_total_covariance

    dz = jnp.asarray(delta_z)                     # no-op when already on device
    N = int(dz.shape[0])
    idx = (np.arange(N) if active is None else np.asarray(active, dtype=np.int64))
    n = int(idx.size)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    th_all = np.asarray(thetas, dtype=np.float64)
    if th_all.shape[0] != N:
        raise ValueError(f"thetas has {th_all.shape[0]} rows but delta_z has {N}")
    th = th_all[idx]

    cached = getattr(ctx, "_mbhb_snr_fn", None)
    if cached is None:
        def _one(theta: Any, dz_i: Any) -> Any:
            C = compute_total_covariance(
                ctx.models, theta, ctx.signal_response_ref, ctx.galaxy_psd_ref,
                ctx.schema, alpha=ctx.galaxy_alpha, fr2=ctx.galaxy_fr2,
                cosmo_f_ref=ctx.cosmo_f_ref, jax_mode=True,
            )                                             # (nf, 3, 3) complex
            trace = jnp.real(jnp.einsum("nii->n", C)) / 3.0
            eps = jnp.maximum(trace * 1e-12, 1e-100)
            L = jnp.linalg.cholesky(
                C + eps[:, None, None] * jnp.eye(3, dtype=C.dtype)[None, :, :]
            )
            u = jax.vmap(
                lambda Lf, bf: jax.scipy.linalg.solve_triangular(Lf, bf, lower=True)
            )(L, dz_i.T)                                  # (nf, 3)
            return jnp.sqrt(2.0 * jnp.sum(jnp.abs(u) ** 2))

        cached = jax.jit(jax.vmap(_one))
        # Cache on the context so the run compiles this ONCE, not once per shard.
        # `object.__setattr__` covers both the plain-dataclass ctx and a frozen one.
        try:
            object.__setattr__(ctx, "_mbhb_snr_fn", cached)
        except (AttributeError, TypeError) as exc:        # __slots__ or similar
            raise RuntimeError(
                "mbhb_snr_batch_jax cannot cache its jitted function on this context "
                f"({type(ctx).__name__}), so it would recompile on every shard. Give "
                "the context a writable attribute or pass a pre-built function."
            ) from exc

    out = np.zeros(n, dtype=np.float64)
    for start in range(0, n, block):
        sel = slice(start, min(start + block, n))
        rows = idx[sel]
        k = int(rows.size)
        if k < block:                                     # pad to the fixed shape
            rows = np.concatenate([rows, np.repeat(rows[-1:], block - k)])
            th_b = np.concatenate([th[sel], np.repeat(th[sel][-1:], block - k, 0)])
        else:
            th_b = th[sel]
        # Device-side gather: the 3.32 GiB `dz` never leaves the accelerator.
        dz_b = jnp.take(dz, jnp.asarray(rows), axis=0)
        out[sel] = np.asarray(cached(th_b, dz_b), dtype=np.float64)[:k]
    return out


def rescale_delta_z_to_target_snr(
    delta_z: Any,
    inputs: MBHBInputs,
    thetas: np.ndarray,
    ctx: Any,
    target_snr: np.ndarray,
    device: bool = True,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Scale each active sample's `delta_z` to hit its target SNR. In-place on params.

    The amplitude of an MBHB waveform is exactly linear in `1/D_L` and the TDI
    response is linear, so multiplying `delta_z` by `s_target / s_unit` is IDENTICAL
    to having drawn `D_L_eff = D_L_ref * s_unit / s_target`. That derived distance is
    written back into `inputs.params[:, 0, P["log10_DL"]]`, which keeps the 11-column
    layout intact and makes the sample exactly reproducible from its sidecar row.

    SNR here is the STANDARD `sqrt(2 * sum_f dz^H C^-1 dz)` of
    `snr.mbhb_matched_filter_snr_fine`, with `C` the TOTAL stochastic covariance
    (instrument noise + galaxy + SGWB) at THAT sample's own theta. Never a fiducial:
    at fixed MBHB parameters the SNR changes by more than an order of magnitude
    across the prior.

    Cost: one `compute_total_covariance` + one contraction per ACTIVE sample, i.e.
    ~occupancy x the noise stage, evaluated in blocks to bound peak memory.

    Args:
        delta_z: `(N, 3, n_fine)` complex, as `delta_z_batch` returns.
        inputs: the matching `MBHBInputs`; `params` is MUTATED (derived `log10_DL`).
        thetas: `(N, theta_dim)` the stochastic parameters of the same samples.
        ctx: fine-grid `SimulatorContext` (for `models`, responses, schema).
        target_snr: `(N,)` desired standard SNR; only active entries are used.
        device: True (the producer) scores on the device via `mbhb_snr_batch_jax`
            and keeps `delta_z` there; False is the host reference path.

    Returns:
        `(delta_z_scaled, snr_realised, snr_unit)` with `(N,)` real arrays that are
        0 on inactive samples. `snr_realised` is what the sidecar stores.
    """
    import numpy as _np

    from .mbhb_waveform import P
    from .snr import mbhb_matched_filter_snr_fine, total_covariance_fine

    n = int(_np.asarray(inputs.mask).shape[0])
    mask = _np.asarray(inputs.mask, dtype=bool)
    active = _np.flatnonzero(mask[:, 0]) if mask.ndim == 2 else _np.flatnonzero(mask)
    snr_unit = _np.zeros(n, dtype=_np.float64)
    snr_out = _np.zeros(n, dtype=_np.float64)
    if active.size == 0:
        return delta_z, snr_out, snr_unit

    tgt = _np.asarray(target_snr, dtype=_np.float64)
    if tgt.shape[0] != n:
        raise ValueError(f"target_snr has {tgt.shape[0]} entries but delta_z has {n}")

    if device:
        # ONE jitted, vmapped device call per block of active samples, and `delta_z`
        # NEVER LEAVES THE DEVICE: a host loop over samples, or a host round trip of
        # the multi-GiB array to select and scale the active rows, costs far more
        # than the arithmetic. So the scale is applied as a single device multiply
        # against a length-N vector that is 1.0 on inactive rows.
        import jax.numpy as jnp

        dz_dev = jnp.asarray(delta_z)
        s_active = mbhb_snr_batch_jax(dz_dev, thetas, ctx, active=active)
        _check_unit_snrs(s_active, active)
        scale_full = _np.ones(n, dtype=_np.float64)
        scale_full[active] = tgt[active] / s_active
        dz_out = dz_dev * jnp.asarray(scale_full)[:, None, None]
    else:
        # Host reference path: the readable definition, used by the unit tests and any
        # cold-path caller. NEVER use it inside the producer.
        dz_out = _np.array(_np.asarray(delta_z), dtype=_np.complex128, copy=True)
        s_active = _np.array([
            float(mbhb_matched_filter_snr_fine(
                dz_out[i], total_covariance_fine(
                    _np.asarray(thetas[i], _np.float64), ctx,
                ),
            )[0]) for i in active
        ])
        _check_unit_snrs(s_active, active)
        dz_out[active] *= (tgt[active] / s_active)[:, None, None]

    snr_unit[active] = s_active
    snr_out[active] = tgt[active]
    # Derived distance: amplitude ~ 1/D_L, so D_L_eff = D_L_ref / scale.
    inputs.params[active, 0, P["log10_DL"]] -= _np.log10(tgt[active] / s_active)
    return dz_out, snr_out, snr_unit


def _check_unit_snrs(s_active: np.ndarray, active: np.ndarray) -> None:
    """Refuse to rescale off a zero or non-finite unit SNR: that is a waveform bug."""
    bad = ~(np.isfinite(s_active) & (s_active > 0.0))
    if bad.any():
        k = int(np.flatnonzero(bad)[0])
        raise RuntimeError(
            f"MBHB sample {int(active[k])}: unit SNR is {s_active[k]!r}, cannot "
            "rescale to a target. This means delta_z is zero or non-finite on an "
            "ACTIVE sample, which is a waveform/response bug, not a prior edge case."
        )
