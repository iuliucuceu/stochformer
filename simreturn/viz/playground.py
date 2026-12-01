"""Interactive source playground: the machinery behind a notebook source viewer.

Purely ADDITIVE. Nothing here is imported by the simulator, the writer or the
training side; it is a cold-path viewer that reuses the production builders
(`cli/common.materialise_metadata`, `simulator/templates`, `simulator/snr`,
`data/whitening`) so a slider can never show physics the producer would not
generate.

WHAT IT IS FOR
--------------
Move a knob, see what it does to the spectral matrix and to the SNR. Every
contributor the simulator knows about is a separate cell in the notebook:
instrument noise (three parametrisations), the galactic foreground, the
cosmological background, a Muratore shapelet glitch on any MOSA, and an MBHB.

TWO LENSES ON THE SAME MATRIX (`lens=`)
---------------------------------------
`"physics"`
    The covariance as physics: `diag(C)` per channel with the component
    breakdown, and the raw off-diagonals `Re/Im C_ij` on a symlog axis.

`"data"`
    The covariance as the network sees it: matrix-whitened against the run's
    OWN reference (`preprocessing.whitening_components`, noise + galaxy here,
    as in production), then `MatrixWhitening.to_scale_free_9channel` -> 3
    log10 whitened diagonals plus the three complex coherences
    `g_ij = S~_ij / sqrt(S~_ii S~_jj)`. This is the 9-channel tensor a shard
    stores, before the writer's z-score.

The flip is a keyword, not a different code path: both lenses are rendered from
the same `(n_cg, 3, 3)` model covariance and the same realisations.

SNR CONVENTION
--------------
Follows `simulator/snr.py`'s convention block: the quantity reported is ALWAYS
the SNR, never its square, and no component sits on both sides of a ratio or
is missing from both:

* stochastic component `s` against stochastic background `n`
  (`stochastic_snr`)::

      SNR = sqrt( sum_j N_j tr[(C_n^-1 C_s)^2] )

  the basis-invariant trace form, which reduces to
  `sqrt(T int df (S_s/S_n)^2)` for one channel. `N_j = ctx.n_fine_per_cg`
  (the DOF convention this repo uses everywhere; on the `hybrid_fourier`
  grid it IS the physical Welch DOF).

* deterministic transient against ALL stochastics (`transient_snr`)::

      SNR = sqrt( 2 * sum_f dz^H C_tot^-1 dz )   ==   sqrt(4 int |h~|^2/S df)

  delegated to `simulator/snr.mbhb_matched_filter_snr_fine`, with `C_tot`
  built at THAT theta, never a fiducial.

Signal/noise splits used by `render`:

    galaxy  : signal = galaxy,   noise = instrument (OMS + TM)
    cosmo   : signal = cosmo,    noise = instrument + galaxy
    glitch  : signal = glitch,   noise = instrument + galaxy + cosmo
    MBHB    : signal = MBHB,     noise = instrument + galaxy + cosmo

Per-channel numbers are reported where useful but are labelled non-additive:
XYZ are strongly correlated, so adding them in quadrature overstates the total.

THE GLITCH/MBHB AMPLITUDE OFFSET. `glitch.py` keeps a deliberate `1/sqrt(2)`
folded into its `log_dv` prior (so existing glitch shards and their reference
posteriors stay reproducible) while the MBHB uses the true noise footing
`sqrt(2/T) dt rfft`. A glitch and an MBHB with equal `sum |dz|^2/C` therefore
describe transients whose physical amplitudes differ by sqrt(2).
`SimulationMetadata.validate_mbhb` forbids both in one run, so a `Playground`
carries at most one of them and the notebook builds two.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

__all__ = [
    "BANDS",
    "NOISE_MODELS",
    "MBHB_EXPLORE_PRIOR",
    "MOSAS",
    "Playground",
    "build",
    "coherence_sigma",
    "playground_config",
    "stochastic_snr",
    "transient_snr",
    "snr_sweep",
    "fslider",
    "slider_panel",
]


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

#: MOSA order of `backgrounds.tdi` / `core.parameters.PERLINK_MOSAS`.
MOSAS: tuple[int, ...] = (12, 23, 31, 13, 21, 32)

#: Frequency-grid presets. `prod` IS the production grid.
#:
#: `wide` keeps the same record length and opens the band to the LISA Nyquist
#: neighbourhood. It costs ~17x the fine bins, so the cold path runs in minutes
#: rather than seconds and the MBHB needs `dt <= 1/(2 f_max)` (set
#: automatically). Everything stays correct; only the wall clock moves.
BANDS: dict[str, dict] = {
    "prod": {"f_min": 3e-5, "f_max": 2.9e-2, "t_obs_seconds": 1.0e6,
             "n_cg": 512, "cg_scheme": "hybrid_fourier"},
    "wide": {"f_min": 3e-5, "f_max": 5.0e-1, "t_obs_seconds": 1.0e6,
             "n_cg": 512, "cg_scheme": "hybrid_fourier"},
}

#: Instrument-noise parametrisations, as `(schema block, noise block)` overlays.
#:
#: `spline`            shared akima log-deviation knots, 6 per component, with
#:                     the production warped placement (OMS p=0.8, TM p=2.0).
#: `perlink_A`         MODEL A of arXiv:2303.15929: 12 per-link LINEAR
#:                     amplitudes, no spline. `a_oms ~ N(15, 3)`,
#:                     `a_tm ~ N(3, 0.6)`.
#: `perlink_B`         MODEL B: the shared spline plus 12 per-link log-level
#:                     offsets, UNGAUGED. Carries one exactly-flat direction per
#:                     component (mean offset vs a uniform knot shift).
#: `perlink_B_gauged`  MODEL B with `gauge=sum_zero` and `tm_grouping=arm`:
#:                     the production per-link schema. Theta holds 5 OMS
#:                     contrasts and 2 TM arm-mean contrasts; the 3 TM
#:                     arm-antisymmetric contrasts are per-sample latents.
NOISE_MODELS: dict[str, dict] = {
    "spline": {
        "schema": {"n_spline_oms": 6, "n_spline_tm": 6},
        "noise": {"kind": "spline", "n_coeffs": 6, "spline_type": "akima",
                  "knot_placement": {"oms": {"warp_p": 0.8}, "tm": {"warp_p": 2.0}}},
    },
    "perlink_A": {
        "schema": {"per_link": "analytic"},
        "noise": {"kind": "analytic"},
    },
    "perlink_B": {
        "schema": {"n_spline_oms": 6, "n_spline_tm": 6, "per_link": "spline_offsets"},
        "noise": {"kind": "spline", "n_coeffs": 6, "spline_type": "akima",
                  "knot_placement": {"oms": {"warp_p": 0.8}, "tm": {"warp_p": 2.0}}},
    },
    "perlink_B_gauged": {
        "schema": {"n_spline_oms": 6, "n_spline_tm": 6, "per_link": "spline_offsets",
                   "per_link_gauge": "sum_zero", "per_link_tm_grouping": "arm"},
        "noise": {"kind": "spline", "n_coeffs": 6, "spline_type": "akima",
                  "knot_placement": {"oms": {"warp_p": 0.8}, "tm": {"warp_p": 2.0}}},
    },
}

#: Glitch block: the production glitch arm's, with `mosa_set` opened to all
#: six MOSAs (the production arm injects on one).
_GLITCH_BLOCK: dict = {
    "family": "muratore_shapelet_general",
    "rate_hz": 6.93147e-07, "n_max": 1, "count_mode": "poisson", "in_theta": False,
    "params": {
        "mosa_set": list(MOSAS),
        "prior": {"tau_low_beta_multiple": 0.0, "tau_high": 1.0e6,
                  "log_dv_low": -34.0, "log_dv_high": -26.0,
                  "beta_low": 1.0, "beta_high": 1000.0, "beta_log_uniform": True},
    },
}

#: MBHB block: the production MBHB arm's, except `count_mode: exact` (the
#: playground always wants the source present) and a small `shape_quantum` and
#: `sub_chunk_size` (one source at a time, not a shard-sized chunk).
_MBHB_BLOCK: dict = {
    "family": "phentax_imrphenomthm",
    "rate_hz": 6.93147e-07, "n_max": 1, "count_mode": "exact", "in_theta": False,
    "dt_seconds": 10.0, "response": "exact_links", "sub_chunk_size": 8,
    "shape_quantum": 8, "taper_seconds": 5000.0, "tail_taper_seconds": 0.0,
    "modes": [],
    "prior": {
        "f_low_hz": 1.0e-4, "duration_cap_seconds": 691200.0,
        "pre_safety": 1.4, "post_factor_m": 350.0, "log10_mc_high": 7.0,
        "params": {
            "log10_q": {"fixed": 0.0}, "chi1": {"fixed": 0.0}, "chi2": {"fixed": 0.0},
            "log10_DL": {"fixed": 4.0}, "cos_inc": {"fixed": 0.5}, "psi": {"fixed": 0.4},
            "phi_ref": {"low": 0.0, "high": 6.283185307179586},
            "ra": {"low": 0.0, "high": 6.283185307179586},
            "sin_dec": {"low": -1.0, "high": 1.0},
        },
    },
    "snr_target": {"low": 5.0, "high": 500.0, "kind": "log_uniform"},
}

#: Widened MBHB prior for exploring, to be passed as `build(..., overrides=...)`.
#:
#: The production prior PINS the spins and the mass ratio, and
#: `build_mbhb_injector` calibrates its duration model over whatever the prior
#: allows. Dragging a spin or `q` slider past a pinned value would then ask
#: phentax for a waveform LONGER than the budget the calibration assumed, which
#: can overrun the record. Widening the boxes first makes the calibration cover
#: the slider range, at the cost of a higher derived `log10_Mc` floor, since a
#: slow-spinning unequal-mass inspiral needs a heavier chirp mass to fit in the
#: duration cap.
MBHB_EXPLORE_PRIOR: dict = {
    "mbhb": {"prior": {"params": {
        "log10_q": {"low": 0.0, "high": 1.0},
        "chi1": {"low": -0.8, "high": 0.8},
        "chi2": {"low": -0.8, "high": 0.8},
    }}},
}

#: Everything that is the same across every cell of the notebook. Values are
#: the production configs', so the playground and the production runs agree
#: bin for bin.
_BASE_CONFIG: dict = {
    "run_id": "playground", "channels": "XYZ", "tdi_gen": "2.0", "t0_seconds": 0.0,
    "simulator": {"draw_method": "fine_cholesky_coarse_grain"},
    "schema": {
        "spline_bounds": {"low": -2.303, "high": 2.303},
        "galactic_bounds": {"low_A": -44.0, "high_A": -41.0,
                            "low_fr1": -3.5, "high_fr1": -2.0,
                            "low_frk": -3.5, "high_frk": -2.0},
        "cosmo": True,
        "cosmo_bounds": {"log10_omega_low": -13.0, "log10_omega_high": -8.0,
                         "nt_low": -4.0, "nt_high": 4.0},
    },
    "galaxy": {"kind": "cornish_robson", "tobs_yrs": 1.0, "snr_thresh": 7.0,
               "alpha": 1.56, "fr2": 6.7e-4},
    "cosmo": {"kind": "power_law", "f_ref": 1.0e-3},
    "orbits": {"kind": "keplerian", "duration_years": 1.5, "dt_seconds": 8640.0},
    "segments": {"n_seg": 1, "n_block": 1},
    "preprocessing": {
        "cross_channel_repr": "coherence", "coherence_diag_floor": 1e-6,
        "whitening_components": ["noise", "galaxy"],
        "whitening_values": {"galaxy": {"log_A": -42.5, "log_fr1": -2.75,
                                        "log_frk": -2.75}},
    },
}


def _deep_merge(base: dict, overlay: dict) -> dict:
    """Recursive dict merge; `overlay` wins. Neither input is mutated."""
    out = dict(base)
    for k, v in (overlay or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def playground_config(
    band: str = "prod",
    noise_model: str = "spline",
    transient: str = "none",
    *,
    channels: str = "XYZ",
    n_cg: int | None = None,
    overrides: dict | None = None,
) -> dict:
    """The YAML-equivalent config dict `cli.common.materialise_metadata` consumes.

    `transient` is `"none"`, `"glitch"` or `"mbhb"`. It cannot be both: the two
    Fourier normalisations differ by sqrt(2) on purpose and
    `validate_mbhb` refuses a run carrying both (see the module docstring).
    """
    if band not in BANDS:
        raise ValueError(f"band must be one of {sorted(BANDS)}; got {band!r}")
    if noise_model not in NOISE_MODELS:
        raise ValueError(
            f"noise_model must be one of {sorted(NOISE_MODELS)}; got {noise_model!r}"
        )
    if transient not in ("none", "glitch", "mbhb"):
        raise ValueError(
            f"transient must be 'none', 'glitch' or 'mbhb'; got {transient!r}"
        )

    cfg = _deep_merge(_BASE_CONFIG, NOISE_MODELS[noise_model])
    freq = dict(BANDS[band])
    if n_cg is not None:
        freq["n_cg"] = int(n_cg)
    cfg["freq"] = freq
    cfg["channels"] = channels

    if transient == "glitch":
        cfg["glitch"] = json.loads(json.dumps(_GLITCH_BLOCK))
        cfg["glitch"]["params"]["prior"]["tau_high"] = float(freq["t_obs_seconds"])
    elif transient == "mbhb":
        mb = json.loads(json.dumps(_MBHB_BLOCK))
        # The record grid must resolve every fine bin up to f_max, so Nyquist
        # has to clear it: dt <= 1/(2 f_max). It must also divide t_obs exactly.
        dt_max = 0.5 / float(freq["f_max"])
        if mb["dt_seconds"] > dt_max:
            t_obs = float(freq["t_obs_seconds"])
            dt = t_obs / np.ceil(t_obs / dt_max)
            mb["dt_seconds"] = float(dt)
        cfg["mbhb"] = mb

    return _deep_merge(cfg, overrides or {})


# ---------------------------------------------------------------------------
# The playground object
# ---------------------------------------------------------------------------

@dataclass
class Playground:
    """One cold-path build: metadata, models, whitener and (maybe) a transient.

    Build with `build(...)`, which caches on the config so re-running a cell is
    free. Everything below the build is a sub-second model evaluation.
    """

    cfg: dict
    md: Any
    schema: Any
    models: Any                 # fine-grid TemplateBundle (backgrounds models)
    ctx: Any                    # SimulatorContext, fine-Cholesky path
    whitening: Any              # MatrixWhitening at the run's own reference
    orbits_root: str
    mbhb_injector: Any = None

    # -- grid accessors ----------------------------------------------------

    @property
    def cg_freqs(self) -> np.ndarray:
        return np.asarray(self.ctx.cg_freqs)

    @property
    def fine_freqs(self) -> np.ndarray:
        return np.asarray(self.ctx.fine_freqs)

    @property
    def n_cg(self) -> int:
        return int(self.cg_freqs.shape[0])

    @property
    def N_j(self) -> np.ndarray:
        """Per-coarse-bin DOF. `ctx.n_fine_per_cg`, never `_physical` (see
        `derive_n_fine`'s convention note). On `hybrid_fourier` they coincide."""
        return np.asarray(self.ctx.n_fine_per_cg, dtype=np.float64)

    @property
    def cg_assignment(self) -> np.ndarray:
        return np.asarray(self.ctx.cg_assignment)

    @property
    def t_obs(self) -> float:
        return float(self.md.freq.t_obs_seconds)

    @property
    def channel_labels(self) -> tuple[str, str, str]:
        """Axis labels for the three channels. XYZ unless the run rotates to AET.

        Under keplerian orbits the AET basis is not the clean A/E/T
        decomposition it is for equal arms, so do not read a T panel as a null
        channel here.
        """
        return ("A", "E", "T") if str(self.md.channels) == "AET" else ("X", "Y", "Z")

    # -- theta ------------------------------------------------------------

    def index(self, name: str) -> int:
        return self.schema.index_of(name)

    def group(self, name: str) -> list[int]:
        return list(self.schema.indices_of_group(name))

    def theta0(self) -> np.ndarray:
        """Reference theta: each coordinate at its own natural reference point.

        This IS `templates.whitening_reference_theta` for the noise and galaxy
        coordinates, deliberately, so that at `theta0()` the data lens reads
        ~0 everywhere and any departure you then see is something you moved.
        Reusing the builder rather than restating its rules also means the two
        cannot drift when a config overrides `whitening_values`.

        Amplitudes are the exception. A component that is NOT a whitening
        component gets pushed to a numerically dead `log10 A = -99` there, so
        that the reference covariance contains exactly nothing of it. That is
        right for a whitener and wrong for a viewer: the curve would be a flat
        line at zero. So any dead amplitude is restored to a visible default:
        the galaxy to `GALAXY_WHITENING_REFERENCE`, the cosmo pair to
        `log10_omega = -11`, `n_t = 2/3` (the CBC tilt), which is where the
        cosmo sits regardless, since the whitening here never includes it.
        """
        from ..simulator.templates import (
            GALAXY_WHITENING_REFERENCE, whitening_reference_theta,
        )

        out, _prov = whitening_reference_theta(self.md, self.schema)
        out = np.asarray(out, dtype=np.float64).copy()
        names = self.schema.names
        if "log_Agal" in names and out[self.index("log_Agal")] < -90.0:
            for key, name in (("log_A", "log_Agal"), ("log_fr1", "log_fr1"),
                              ("log_frk", "log_frk")):
                out[self.index(name)] = float(GALAXY_WHITENING_REFERENCE[key])
        if "log10_omega_cosmo" in names:
            out[self.index("log10_omega_cosmo")] = -11.0
            out[self.index("n_t_cosmo")] = 2.0 / 3.0
        return out

    def theta_from(self, base: np.ndarray | None = None, **named: float) -> np.ndarray:
        """`theta0()` (or `base`) with the named coordinates overwritten.

        Accepts schema names (`log_Agal`, `c_oms_0`, `a_oms_12`, ...) plus two
        conveniences: `oms_level` / `tm_level` set every shared spline knot of
        that component to one value, and `link_offsets_oms` /
        `link_offsets_tm` take a length-6 vector of PHYSICAL per-link log
        offsets in `MOSAS` order (projected onto whatever basis theta uses).
        """
        theta = (self.theta0() if base is None else np.asarray(base, float)).copy()
        names = list(self.schema.names)
        for key, val in named.items():
            if key in ("oms_level", "tm_level"):
                comp = key.split("_")[0]
                idx = self.group(f"inst_{comp}_spline")
                if not idx:
                    raise KeyError(
                        f"{key!r} needs the shared 'inst_{comp}_spline' knots, "
                        f"which the {self.cfg['schema'].get('per_link', 'spline')!r} "
                        "schema does not carry."
                    )
                theta[idx] = float(val)
            elif key in ("link_offsets_oms", "link_offsets_tm"):
                comp = key.rsplit("_", 1)[1]
                theta = self.set_link_offsets(theta, comp, np.asarray(val, float))
            elif key in names:
                theta[names.index(key)] = float(val)
            else:
                raise KeyError(
                    f"{key!r} is not a parameter of this schema. Names: {names}"
                )
        return theta

    def set_link_offsets(
        self, theta: np.ndarray, component: str, e: np.ndarray
    ) -> np.ndarray:
        """Write six PHYSICAL per-link log offsets into theta's per-link block.

        Model B stores the offsets directly. The gauged schema stores
        orthonormal sum-zero CONTRASTS instead, so the offsets are projected:
        `theta_block = B_theta^T e`. The projection is exact for any sum-zero
        `e` and silently drops the common mode otherwise, which is the point
        of the gauge (the common mode is exactly degenerate with a uniform knot
        shift). Under `tm_grouping='arm'` it additionally drops the three
        arm-antisymmetric directions from theta; they live in the latents, so
        pass them through `latents=` at render time if you want them.

        Model A's block is LINEAR amplitudes, not log offsets, so this refuses
        there: use `a_oms_12`-style names via `theta_from` instead.
        """
        from ..core.parameters import perlink_indices, perlink_kind, perlink_link_offsets_matrix

        kind = perlink_kind(self.schema)
        if kind is None:
            raise KeyError("This schema carries no per-link group.")
        if kind == "analytic":
            raise ValueError(
                "Model A's per-link block holds LINEAR amplitudes, not log "
                "offsets. Set `a_oms_12=...` etc. through `theta_from`."
            )
        e = np.asarray(e, dtype=np.float64)
        if e.shape != (6,):
            raise ValueError(f"expected 6 per-link offsets in MOSAS order; got {e.shape}")
        idx = list(perlink_indices(self.schema, component))
        B_theta, _B_lat = perlink_link_offsets_matrix(self.schema, component)
        out = np.asarray(theta, float).copy()
        out[idx] = B_theta.T @ e
        return out

    def link_offsets(
        self, theta: np.ndarray, component: str, latents: Any = "zero"
    ) -> np.ndarray:
        """The six physical per-link log offsets this theta implies (`MOSAS` order)."""
        from ..simulator.noise import perlink_link_offsets

        lat = self._resolve_latents(latents)
        return np.asarray(
            perlink_link_offsets(
                self.schema, np.asarray(theta, float), component, lat, jax_mode=False
            )
        )

    def _resolve_latents(self, latents: Any) -> np.ndarray | None:
        """`"zero"` (or `None`) -> None, which `noise.perlink_link_offsets` reads
        AS zero; an array is passed straight through.

        The simulator refuses a defaulted `None` on purpose: it must never
        quietly simulate an arm-symmetric instrument. A VIEWER is the one caller
        for which the arm-symmetric point is a legitimate default, so the two
        spellings are accepted here and the pinning is stated in the figure's
        provenance rather than guessed at.
        """
        from ..core.parameters import perlink_latent_names

        if not perlink_latent_names(self.schema):
            return None
        if latents is None:
            return None
        if isinstance(latents, str):
            if latents != "zero":
                raise ValueError(f'latents must be an array or "zero"; got {latents!r}')
            return None
        return np.asarray(latents, dtype=np.float64)

    # -- component covariances --------------------------------------------

    def components_fine(
        self, theta: np.ndarray, *, latents: Any = "zero"
    ) -> dict[str, np.ndarray]:
        """`{oms, tm, galaxy, cosmo}`, each `(n_fine, 3, 3)` complex, at `theta`.

        Term by term the same sum `noise.compute_total_covariance` forms on the
        hot path, on the same fine grid the simulator draws on, so the
        components add up to exactly the covariance a realisation is drawn from.
        """
        from ..core.parameters import has_perlink_group
        from ..simulator.cosmo import cosmo_psd_numpy
        from ..simulator.galaxy import cornish_robson_psd_numpy
        from ..simulator.noise import perlink_shared_and_weights, schema_to_bg_noise_thetas

        theta = np.asarray(theta, dtype=np.float64)
        lat = self._resolve_latents(latents)

        if has_perlink_group(self.schema):
            theta_gal, (ts_o, w_o), (ts_t, w_t) = perlink_shared_and_weights(
                self.schema, theta, jax_mode=False, perlink_latents=lat,
            )
            C_oms = np.asarray(self.models.noise_oms.compute_covariances_separable(ts_o, w_o))
            C_tm = np.asarray(self.models.noise_tm.compute_covariances_separable(ts_t, w_t))
        else:
            theta_gal, to, tt = schema_to_bg_noise_thetas(
                self.schema, theta, jax_mode=False, perlink_latents=lat,
            )
            C_oms = np.asarray(self.models.noise_oms.compute_covariances(to))
            C_tm = np.asarray(self.models.noise_tm.compute_covariances(tt))

        freqs = self.fine_freqs
        R = np.asarray(self.ctx.signal_response_ref)          # isotropic TDI response

        S_gal = cornish_robson_psd_numpy(
            freqs, 10.0 ** float(theta_gal[0]), 10.0 ** float(theta_gal[1]),
            10.0 ** float(theta_gal[2]),
            alpha=self.ctx.galaxy_alpha, fr2=self.ctx.galaxy_fr2,
        )
        C_gal = R * S_gal[:, None, None]

        ci = self.group("cosmo")
        if ci:
            S_cos = cosmo_psd_numpy(
                freqs, float(theta[ci[0]]), float(theta[ci[1]]),
                f_ref=self.ctx.cosmo_f_ref,
            )
            C_cos = R * S_cos[:, None, None]
        else:
            C_cos = np.zeros_like(C_gal)

        return {"oms": C_oms, "tm": C_tm, "galaxy": C_gal, "cosmo": C_cos}

    def to_coarse(self, C_fine: np.ndarray) -> np.ndarray:
        """Segment-mean `(n_fine, 3, 3) -> (n_cg, 3, 3)`.

        The simulator's OWN coarse-graining (`_coarse_grain_segment_jax`): a
        plain mean over the fine bins assigned to each coarse bin. Exact on the
        `hybrid_fourier` grid, where the coarse bins partition the record's
        Fourier grid by construction.
        """
        C = np.asarray(C_fine)
        assign = self.cg_assignment
        n_cg = self.n_cg
        flat = C.reshape(C.shape[0], 9)
        out = np.empty((n_cg, 9), dtype=np.complex128)
        for k in range(9):
            out[:, k] = (
                np.bincount(assign, weights=flat[:, k].real, minlength=n_cg)[:n_cg]
                + 1j * np.bincount(assign, weights=flat[:, k].imag, minlength=n_cg)[:n_cg]
            )
        counts = np.maximum(np.bincount(assign, minlength=n_cg)[:n_cg], 1)
        return (out / counts[:, None]).reshape(n_cg, 3, 3)

    def components_cg(
        self, theta: np.ndarray, *, latents: Any = "zero"
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """`(components_fine, components_coarse)` in one pass.

        Both are returned because the deterministic-transient SNR needs the
        fine-grid total and the plots need the coarse one; evaluating the
        models twice would double the cost of every slider move.
        """
        fine = self.components_fine(theta, latents=latents)
        return fine, {k: self.to_coarse(v) for k, v in fine.items()}

    # -- realisations ------------------------------------------------------

    def draw(
        self,
        theta: np.ndarray,
        n: int = 4,
        *,
        seed: int = 0,
        glitch_params: np.ndarray | None = None,
        delta_z: np.ndarray | None = None,
        latents: Any = "zero",
    ) -> np.ndarray:
        """`(n, n_cg, 3, 3)` complex sample covariances from the production hot path.

        `glitch_params` is one `(tau, log_dv, beta, mosa_id)` row, injected on
        every drawn sample through the run's own `GlitchInputs` route.
        `delta_z` is a `(3, n_fine)` complex increment added to `z` before the
        periodogram (the MBHB slot). Passing both is refused, for the sqrt(2)
        reason in the module docstring.

        Note `n` is part of the jit signature: changing it recompiles. Keep it a
        constant per cell rather than a slider.
        """
        import jax
        import jax.numpy as jnp

        from ..simulator.glitch import GlitchInputs
        from ..simulator.simulate import simulate_batch_jax

        if n <= 0:
            return np.zeros((0, self.n_cg, 3, 3), dtype=np.complex128)
        if glitch_params is not None and delta_z is not None:
            raise ValueError(
                "pass either glitch_params or delta_z, not both: the two carry "
                "Fourier normalisations that differ by sqrt(2) (module docstring)."
            )

        thetas = np.tile(np.asarray(theta, np.float64)[None, :], (int(n), 1))
        gi = None
        if glitch_params is not None:
            p = np.asarray(glitch_params, dtype=np.float64).reshape(1, 1, 4)
            gi = GlitchInputs(
                mask=np.ones((int(n), 1), dtype=bool),
                params=np.broadcast_to(p, (int(n), 1, 4)).astype(np.float64),
            )
        dz = None
        if delta_z is not None:
            dz = jnp.broadcast_to(
                jnp.asarray(delta_z, dtype=jnp.complex128)[None, ...],
                (int(n), 3, self.fine_freqs.shape[0]),
            )

        lat = latents
        if isinstance(latents, np.ndarray) and latents.ndim == 1:
            lat = np.tile(latents[None, :], (int(n), 1))
        out = simulate_batch_jax(
            jax.random.PRNGKey(int(seed)), thetas, self.ctx,
            glitch_inputs=gi, mbhb_delta_z=dz, perlink_latents=lat,
        )
        return np.asarray(out)

    # -- transients --------------------------------------------------------

    def glitch_delta_z(
        self, *, mosa: int = 12, log_dv: float = -28.0, beta: float = 100.0,
        tau: float | None = None,
    ) -> np.ndarray:
        """`(3, n_fine)` complex glitch increment, in the run's channel basis.

        Exactly what `GlitchInjector.delta_z_jax` adds to `z`:
        `channel_basis @ (TF_link(mosa) * shapelet_ft) / sqrt(t_obs)`.
        `tau` defaults to mid-record.
        """
        import jax.numpy as jnp

        from ..simulator.glitch import shapelet_ft_jax

        inj = self.ctx.glitch_injector
        if inj is None or type(inj).__name__ == "NullInjector":
            raise RuntimeError(
                "This playground has no glitch injector. Build it with "
                "transient='glitch'."
            )
        tau = self.t_obs * 0.5 if tau is None else float(tau)
        freqs = self.fine_freqs
        dnu = np.asarray(shapelet_ft_jax(jnp.asarray(freqs), tau, float(log_dv), float(beta)))
        tf_xyz = np.asarray(inj.tf_xyz_for_mosa(freqs, int(mosa)))       # (3, n_fine)
        cb = np.asarray(inj.channel_basis_mat)
        return cb @ (tf_xyz * dnu[None, :] / np.sqrt(self.t_obs))

    def glitch_params(
        self, *, mosa: int = 12, log_dv: float = -28.0, beta: float = 100.0,
        tau: float | None = None,
    ) -> np.ndarray:
        """The `(tau, log_dv, beta, mosa_id)` row the simulator consumes."""
        tau = self.t_obs * 0.5 if tau is None else float(tau)
        return np.array([tau, float(log_dv), float(beta), float(mosa)], dtype=np.float64)

    def mbhb_params(self, **named: float) -> np.ndarray:
        """An 11-column MBHB parameter row, prior mid-point plus overrides.

        Names are `mbhb_waveform.MBHB_PARAM_NAMES`. `t_merger` is in SECONDS
        from the record start; pass `u_merger` in [0, 1] instead to give it as a
        fraction of the per-sample allowed window (which depends on Mc and
        M_tot, so it is the only safe way to move it without leaving the window).
        """
        from ..simulator.mbhb import MBHBPriors
        from ..simulator.mbhb_waveform import (
            MBHB_PARAM_NAMES, N_MBHB_PARAMS, P, mc_q_to_m1_m2, t_merger_bounds,
        )

        if self.mbhb_injector is None:
            raise RuntimeError(
                "This playground has no MBHB injector. Build it with transient='mbhb'."
            )
        pri = MBHBPriors.from_dict(self.md.mbhb.prior)
        res = pri.resolved()
        row = np.zeros(N_MBHB_PARAMS, dtype=np.float64)
        for name in MBHB_PARAM_NAMES:
            if name == "t_merger":
                continue
            p = res[name]
            row[P[name]] = float(p.fixed) if p.is_fixed else 0.5 * (p.low + p.high)

        u = float(named.pop("u_merger", 0.5))
        for key, val in named.items():
            if key not in P:
                raise KeyError(f"{key!r} is not an MBHB parameter; expected {list(MBHB_PARAM_NAMES)}")
            row[P[key]] = float(val)

        if "t_merger" not in named:
            mc = 10.0 ** row[P["log10_Mc"]]
            q = 10.0 ** row[P["log10_q"]]
            m1, m2 = mc_q_to_m1_m2(np.array([mc]), np.array([q]))
            lo, hi = t_merger_bounds(
                np.array([mc]), m1 + m2, self.t_obs, pri.f_low_hz,
                pre_safety=pri.pre_safety, post_factor_m=pri.post_factor_m,
            )
            if hi[0] <= lo[0]:
                raise ValueError(
                    f"empty t_merger window for Mc={mc:.4g}, M_tot={(m1 + m2)[0]:.4g} "
                    f"in a {self.t_obs:.4g} s record: the inspiral budget plus the "
                    "ringdown support exceed the record. Lower log10_Mc."
                )
            row[P["t_merger"]] = float(lo[0] + u * (hi[0] - lo[0]))
        return row

    def mbhb_prior_box(self) -> dict[str, tuple[float, float]]:
        """`{name: (low, high)}` for the 11 MBHB parameters, fixed ones as `(v, v)`.

        `log10_Mc`'s lower edge is DERIVED from the duration cap, so read it from
        here rather than hard-coding a slider range that the injector would then
        refuse.
        """
        from ..simulator.mbhb import MBHBPriors

        if self.mbhb_injector is None:
            raise RuntimeError("This playground has no MBHB injector.")
        res = MBHBPriors.from_dict(self.md.mbhb.prior).resolved()
        return {
            k: ((float(p.fixed), float(p.fixed)) if p.is_fixed
                else (float(p.low), float(p.high)))
            for k, p in res.items()
        }

    def mbhb_delta_z(
        self,
        params: np.ndarray,
        theta: np.ndarray,
        *,
        target_snr: float | None = None,
        latents: Any = "zero",
    ) -> tuple[np.ndarray, dict]:
        """`((3, n_fine) increment, info)` for one MBHB.

        `target_snr` rescales the waveform so its STANDARD matched-filter SNR
        against THAT theta's total stochastic covariance equals the target (the
        production convention), the only amplitude knob this playground
        exposes (see the module docstring). The derived `log10_DL` is reported
        in `info`, because amplitude is exactly linear in `1/D_L`, so the
        rescaled injection IS the injection at that distance.
        """
        from ..simulator.mbhb import MBHBInputs
        from ..simulator.mbhb_waveform import P
        from ..simulator.snr import mbhb_matched_filter_snr_fine

        if self.mbhb_injector is None:
            raise RuntimeError(
                "This playground has no MBHB injector. Build it with transient='mbhb'."
            )
        row = np.asarray(params, dtype=np.float64).reshape(1, 1, -1)
        mi = MBHBInputs(mask=np.ones((1, 1), dtype=bool), params=row.copy())
        dz = np.asarray(self.mbhb_injector.delta_z_batch(mi))[0]         # (3, n_fine)

        comp = self.components_fine(theta, latents=latents)
        C_tot = comp["oms"] + comp["tm"] + comp["galaxy"] + comp["cosmo"]
        snr_unit = float(mbhb_matched_filter_snr_fine(dz, C_tot)[0])
        info = {"snr_unit": snr_unit, "log10_DL": float(row[0, 0, P["log10_DL"]])}
        if target_snr is None:
            info["snr"] = snr_unit
            return dz, info
        if not np.isfinite(snr_unit) or snr_unit <= 0.0:
            raise ValueError(
                f"unit-amplitude SNR is {snr_unit!r}: the waveform produced no "
                "power in band. Check log10_Mc against the band edges."
            )
        scale = float(target_snr) / snr_unit
        info["snr"] = float(target_snr)
        info["log10_DL"] = info["log10_DL"] - float(np.log10(scale))
        return dz * scale, info

    # -- lenses ------------------------------------------------------------

    def whitened_9(self, S: np.ndarray) -> np.ndarray:
        """`(..., n_cg, 3, 3) -> (..., 9, n_cg)` band-ordered scale-free channels.

        `L_ref^-1 S L_ref^-H`, then `to_scale_free_9channel`: 3 log10 whitened
        diagonals + Re/Im of the three complex coherences. This is a shard's
        content for `cross_channel_repr: coherence`, before the writer's z-score.
        """
        S = np.asarray(S)
        squeeze = S.ndim == 3
        if squeeze:
            S = S[None, ...]
        out = self.whitening.to_scale_free_9channel(self.whitening.whiten(S))
        return out[0] if squeeze else out

    # -- rendering ---------------------------------------------------------

    def render(
        self,
        theta: np.ndarray,
        *,
        lens: str = "physics",
        n_real: int = 0,
        seed: int = 0,
        glitch: dict | None = None,
        mbhb: dict | None = None,
        latents: Any = "zero",
        ylim: tuple[float, float] | None = None,
        show_snr: bool = True,
        title: str = "",
        return_info: bool = False,
    ):
        """Draw the figure for one theta. See the module docstring for the lenses.

        `glitch` is a kwargs dict for `glitch_delta_z` (`mosa`, `log_dv`,
        `beta`, `tau`); `mbhb` is `{"params": row, "target_snr": float}`.
        """
        info = _render(
            self, np.asarray(theta, float), lens=lens, n_real=int(n_real),
            seed=int(seed), glitch=glitch, mbhb=mbhb, latents=latents,
            ylim=ylim, show_snr=show_snr, title=title,
        )
        return info if return_info else None

    def render_complex(
        self,
        theta: np.ndarray,
        *,
        lens: str = "physics",
        n_real: int = 8,
        seed: int = 0,
        latents: Any = "zero",
        probe_freqs: Sequence[float] = (1.0e-4, 1.0e-3, 1.0e-2),
        title: str = "",
        return_info: bool = True,
    ):
        """`render`'s cross-spectrum row, drawn as complex numbers instead of Re/Im.

        Same theta, same lenses, same realisations; a different reading of the
        off-diagonals. Two columns per channel pair:

        * the coherence in the **Argand plane**, model track and realisations
          both coloured by frequency, with the one-draw 1-sigma ellipse at the
          probe frequencies and an inset that autoscales the imaginary axis:
          the only view in which the imaginary structure is visible at all.
        * `|Im g|` on a **log** axis (sign by filled/open marker) against the
          1-sigma noise floor of one draw and of the `n_real` mean.

        WHY THIS EXISTS. On `render`'s physics-lens cross panel the imaginary
        model curve sits decades below the real one, inside a point cloud whose
        scatter is set by the AUTO spectra, so even on a well-chosen symlog axis
        the imaginary structure is hard to read. Nothing is wrong with the draw
        (see `coherence_sigma`).

        Returns `{snr_re, snr_im, snr_im_total}`: the band-summed significance
        of each half against its own scatter, which is the number that says
        whether the imaginary part is worth looking at. No transient slot;
        a deterministic increment makes `E[S] = C + dz dz^H`, which this does
        not model. Use `render` for those.
        """
        info = _cross_complex(
            self, np.asarray(theta, float), lens=lens, n_real=int(n_real),
            seed=int(seed), latents=latents, probe_freqs=tuple(probe_freqs),
            title=title,
        )
        return info if return_info else None

    # -- widgets -----------------------------------------------------------

    def sliders(
        self,
        groups: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
        *,
        n_sigma: float = 3.0,
        steps: int = 100,
        continuous_update: bool = False,
    ) -> dict:
        """`{name: FloatSlider}` built from the schema's own priors.

        Uniform specs span their box; normal specs span `loc +- n_sigma*scale`,
        clipped to the truncation. Pass `groups` (schema group names) and/or
        `names` (exact parameters); the default is every parameter, which for a
        gauged per-link schema is 24 sliders.
        """
        import ipywidgets as W

        theta0 = self.theta0()
        pick: list[int] = []
        if groups is None and names is None:
            pick = list(range(self.schema.theta_dim))
        else:
            for g in groups or ():
                pick.extend(self.group(g))
            for n in names or ():
                pick.append(self.index(n))
        seen: set[int] = set()
        out: dict = {}
        for i in pick:
            if i in seen:
                continue
            seen.add(i)
            sp = self.schema.specs[i]
            if getattr(sp, "prior", "uniform") in ("normal", "truncnormal", "truncated_normal"):
                loc, sc = float(getattr(sp, "loc", 0.0)), float(getattr(sp, "scale", 1.0))
                lo, hi = loc - n_sigma * sc, loc + n_sigma * sc
                lo = max(lo, float(getattr(sp, "low", lo)))
                hi = min(hi, float(getattr(sp, "high", hi)))
            else:
                lo, hi = float(sp.low), float(sp.high)
            out[sp.name] = W.FloatSlider(
                value=float(theta0[i]), min=lo, max=hi, step=(hi - lo) / steps,
                description=sp.name, continuous_update=continuous_update,
                style={"description_width": "initial"},
                layout=W.Layout(width="330px"), readout_format=".3f",
            )
        return out

    def link_sliders(
        self,
        components: Sequence[str] = ("oms", "tm"),
        *,
        n_sigma: float = 3.0,
        continuous_update: bool = False,
    ) -> dict:
        """`{f"e_{comp}_{mosa}": FloatSlider}` over PHYSICAL per-link log offsets.

        For MODEL B (gauged or not), where theta may store contrasts rather
        than offsets: feed the values back through `set_link_offsets`, which
        does the projection. Range is `+- n_sigma * PERLINK_SIGMA_LN_PSD`.
        """
        import ipywidgets as W

        from ..core.parameters import PERLINK_MOSAS, PERLINK_SIGMA_LN_PSD, perlink_kind

        if perlink_kind(self.schema) in (None, "analytic"):
            raise ValueError(
                "link_sliders is for MODEL B (log offsets). Model A's block holds "
                "linear amplitudes -- use `sliders(groups=['perlink_oms', "
                "'perlink_tm'])` there."
            )
        hi = float(n_sigma) * PERLINK_SIGMA_LN_PSD
        out: dict = {}
        for comp in components:
            for mosa in PERLINK_MOSAS:
                out[f"e_{comp}_{mosa}"] = W.FloatSlider(
                    value=0.0, min=-hi, max=hi, step=2 * hi / 100,
                    description=f"e_{comp}_{mosa}",
                    continuous_update=continuous_update,
                    style={"description_width": "initial"},
                    layout=W.Layout(width="300px"), readout_format=".3f",
                )
        return out

    def theta_from_link_sliders(self, base: np.ndarray | None = None, **named) -> np.ndarray:
        """Consume `link_sliders` output (plus any schema names) into one theta."""
        from ..core.parameters import PERLINK_MOSAS

        offsets: dict[str, np.ndarray] = {}
        rest: dict[str, float] = {}
        for key, val in named.items():
            if key.startswith(("e_oms_", "e_tm_")) and key.split("_")[-1] in PERLINK_MOSAS:
                comp = key.split("_")[1]
                offsets.setdefault(comp, np.zeros(6))[
                    PERLINK_MOSAS.index(key.split("_")[-1])
                ] = float(val)
            else:
                rest[key] = val
        theta = self.theta_from(base, **rest)
        for comp, e in offsets.items():
            theta = self.set_link_offsets(theta, comp, e)
        return theta


# ---------------------------------------------------------------------------
# Build (cached)
# ---------------------------------------------------------------------------

_BUILD_CACHE: dict[str, Playground] = {}
_MODELS_CACHE: dict[str, Any] = {}
_ORBITS_ROOT: list[str] = []


def _default_orbits_root() -> str:
    """One temp dir per process, so the orbits HDF5 is written once.

    A fresh `mkdtemp` per build would re-seed `lisaorbits` for every cell AND
    defeat the models cache, whose key includes the root. Pass
    `orbits_root=` an explicit path (somewhere persistent, e.g. the scratch
    area) to keep the file across sessions.
    """
    if not _ORBITS_ROOT:
        _ORBITS_ROOT.append(tempfile.mkdtemp(prefix="simreturn_playground_"))
    os.makedirs(_ORBITS_ROOT[0], exist_ok=True)
    return _ORBITS_ROOT[0]

#: Config keys `make_noise_signal_models` actually reads. The glitch, MBHB,
#: preprocessing, cosmo and reference blocks are NOT among them, so the base
#: build and its glitch/MBHB siblings can share one `SimulatorModels`, which
#: is what makes the notebook's later cells cost seconds instead of another
#: full cold path. `SimulatorModels` is an immutable bundle of backgrounds
#: objects (nothing in the repo writes to it), so sharing is safe.
_MODEL_KEYS: tuple[str, ...] = (
    "freq", "channels", "tdi_gen", "t0_seconds", "noise", "galaxy", "orbits", "schema",
)


def _models_for(cfg: dict, md: Any, root: str, verbose: bool) -> Any:
    """`make_noise_signal_models(md, root)`, memoised on what it actually reads."""
    import time

    from ..simulator.templates import make_noise_signal_models

    key = json.dumps(
        {"root": root, **{k: cfg.get(k) for k in _MODEL_KEYS}},
        sort_keys=True, default=str,
    )
    hit = _MODELS_CACHE.get(key)
    if hit is not None:
        if verbose:
            print("  models        cached")
        return hit
    t0 = time.time()
    models = make_noise_signal_models(md, orbits_root=root)
    if verbose:
        print(f"  models      {time.time() - t0:6.1f}s  "
              f"n_fine={models.freqs.shape[0]}  n_cg={md.freq.n_cg}")
    _MODELS_CACHE[key] = models
    return models


def build(
    band: str = "prod",
    noise_model: str = "spline",
    transient: str = "none",
    *,
    channels: str = "XYZ",
    n_cg: int | None = None,
    overrides: dict | None = None,
    orbits_root: str | None = None,
    verbose: bool = True,
) -> Playground:
    """Cold path: metadata, fine-grid models, simulator context, whitener, injector.

    Cached on the resolved config, so re-running a notebook cell is free, and
    the backgrounds models are cached separately on the subset of the config
    they actually depend on, so a `glitch` or `mbhb` build reuses the base
    build's models instead of spending another cold path on them.

    On the `prod` grid (29k fine bins) the first build costs tens of seconds on
    one CPU core (the backgrounds models dominate; the MBHB injector's orbital
    tables and duration calibration add a few more), and everything afterwards
    is a sub-second-to-seconds model evaluation.
    """
    cfg = playground_config(
        band, noise_model, transient, channels=channels, n_cg=n_cg, overrides=overrides
    )
    key = json.dumps(cfg, sort_keys=True, default=str)
    hit = _BUILD_CACHE.get(key)
    if hit is not None:
        return hit

    import time

    from ..cli.common import materialise_metadata
    from ..data.whitening import MatrixWhitening
    from ..simulator.simulate import build_simulator_context
    from ..simulator.templates import compute_reference_C_whitening_coarse

    t0 = time.time()
    md = materialise_metadata(cfg)
    root = orbits_root or _default_orbits_root()

    models = _models_for(cfg, md, root, verbose)
    ctx = build_simulator_context(models, md)

    C_ref, prov = compute_reference_C_whitening_coarse(models, md, md.schema)
    pp = md.preprocessing
    whitening = MatrixWhitening.from_C_noise_ref(
        C_ref, md.freq.coarse_freqs(),
        np.zeros(int(models.noise_oms.ndim) + int(models.noise_tm.ndim)),
        diag_floor=(float(pp.coherence_diag_floor)
                    if pp.cross_channel_repr == "coherence" else 1e-100),
        factorisation=str(getattr(pp, "whitening_factorisation", "cholesky")),
    )
    from dataclasses import replace as _replace

    whitening = _replace(
        whitening, reference_provenance=json.dumps(prov, sort_keys=True)
    )

    injector = None
    if md.mbhb.enabled:
        from ..simulator.mbhb import build_mbhb_injector

        t1 = time.time()
        injector = build_mbhb_injector(md, models, calibrate=True)
        if verbose:
            print(f"  mbhb        {time.time() - t1:6.1f}s  "
                  f"dt={md.mbhb.dt_seconds:g}s  response={md.mbhb.response}")

    pg = Playground(
        cfg=cfg, md=md, schema=md.schema, models=models, ctx=ctx,
        whitening=whitening, orbits_root=root, mbhb_injector=injector,
    )
    if verbose:
        print(f"  total       {time.time() - t0:6.1f}s  "
              f"theta_dim={md.schema.theta_dim}  channels={md.channels}  "
              f"whitener={prov['components']}")
    _BUILD_CACHE[key] = pg
    return pg


# ---------------------------------------------------------------------------
# SNR
# ---------------------------------------------------------------------------

def stochastic_snr(
    C_signal: np.ndarray, C_noise: np.ndarray, N_j: np.ndarray
) -> dict:
    """SNR of a STOCHASTIC component against a stochastic background.

        SNR = sqrt( sum_j N_j tr[(C_n^-1 C_s)^2] )

    The basis-invariant trace form. For one channel it reduces to
    `sqrt(sum_j N_j (S_s/S_n)^2) = sqrt(T int df (S_s/S_n)^2)`; for correlated
    channels it is the correct generalisation, and the per-channel values below
    must NOT be added in quadrature to recover it (quadrature assumes
    independence and overstates the total).

    `C_noise` must be every stochastic component present EXCEPT the one being
    quoted: never the instrument alone when a foreground is in the data, and
    never with the signal itself back in the denominator.

    Returns `{"snr", "snr2_per_bin", "per_channel"}`. **`snr` is the SNR. Do
    not square-root it again.** `snr2_per_bin` sums to `snr**2`.
    """
    Cs = np.asarray(C_signal)
    Cn = np.asarray(C_noise)
    N = np.asarray(N_j, dtype=np.float64)
    M = np.linalg.solve(Cn, Cs)                        # C_n^-1 C_s, per bin
    tr2 = np.real(np.einsum("fij,fji->f", M, M))
    snr2_per_bin = N * np.maximum(tr2, 0.0)
    ds = np.real(np.diagonal(Cs, axis1=1, axis2=2))
    dn = np.maximum(np.real(np.diagonal(Cn, axis1=1, axis2=2)), 1e-300)
    per_channel = np.sqrt((N[:, None] * (ds / dn) ** 2).sum(axis=0))
    return {
        "snr": float(np.sqrt(snr2_per_bin.sum())),
        "snr2_per_bin": snr2_per_bin,
        "per_channel": per_channel,
    }


def transient_snr(
    delta_z: np.ndarray, C_total_fine: np.ndarray, pg: Playground
) -> dict:
    """SNR of a DETERMINISTIC transient against all stochastics.

        SNR = sqrt( 2 * sum_f dz^H C_tot^-1 dz )  ==  sqrt( 4 int |h~|^2/S df )

    Delegates to `simulator/snr.py` so the factor 2 has exactly one home.
    `C_total_fine` must be instrument + galaxy + SGWB at THIS theta.

    Returns `{"snr", "snr2_per_cg"}`; `snr2_per_cg` sums to `snr**2`.
    **`snr` is the SNR.**
    """
    from ..simulator.snr import mbhb_matched_filter_snr_fine, mbhb_snr_per_coarse_bin

    dz = np.asarray(delta_z)
    snr = float(mbhb_matched_filter_snr_fine(dz, C_total_fine)[0])
    per_cg = mbhb_snr_per_coarse_bin(dz, C_total_fine, pg.cg_assignment, pg.n_cg)
    return {"snr": snr, "snr2_per_cg": per_cg}


def snr_sweep(
    pg: Playground,
    values: Sequence[float],
    theta_fn,
    *,
    glitch_fn=None,
    mbhb_fn=None,
    latents: Any = "zero",
    xlabel: str = "",
    logx: bool = False,
    plot: bool = True,
) -> dict:
    """Every component's SNR along a 1-D scan, with the same splits `render` uses.

    `theta_fn(v) -> theta`; the optional `glitch_fn(v) -> kwargs-for-
    glitch_delta_z` / `mbhb_fn(v) -> {"params":..., "target_snr":...}` let the
    transient move with the scan too.

    Returns `{"values", "galaxy", "cosmo", "transient"}`, each an array of SNRs
    (not squares). Costs one model evaluation per point, far more with an MBHB
    (its waveform is regenerated at every point).
    """
    vals = np.asarray(list(values), dtype=np.float64)
    out = {"values": vals, "galaxy": [], "cosmo": [], "transient": []}
    for v in vals:
        theta = np.asarray(theta_fn(v), dtype=np.float64)
        fine = pg.components_fine(theta, latents=latents)
        comp = {k: pg.to_coarse(x) for k, x in fine.items()}
        C_inst = comp["oms"] + comp["tm"]
        out["galaxy"].append(stochastic_snr(comp["galaxy"], C_inst, pg.N_j)["snr"])
        out["cosmo"].append(
            stochastic_snr(comp["cosmo"], C_inst + comp["galaxy"], pg.N_j)["snr"]
        )
        if glitch_fn is not None or mbhb_fn is not None:
            if glitch_fn is not None:
                dz = pg.glitch_delta_z(**glitch_fn(v))
            else:
                spec = mbhb_fn(v)
                dz, _ = pg.mbhb_delta_z(
                    spec["params"], theta, target_snr=spec.get("target_snr"),
                    latents=latents,
                )
            out["transient"].append(
                transient_snr(dz, sum(fine.values()), pg)["snr"]
            )
    for k in ("galaxy", "cosmo", "transient"):
        out[k] = np.asarray(out[k], dtype=np.float64)

    if plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        for k, col in (("galaxy", "tab:green"), ("cosmo", "tab:purple"),
                       ("transient", "tab:red")):
            if out[k].size:
                ax.plot(vals, np.maximum(out[k], 1e-12), color=col, lw=1.6,
                        marker="o", ms=3, label=k)
        ax.axhline(1.0, color="k", lw=0.5, ls=":")
        ax.set_yscale("log")
        if logx:
            ax.set_xscale("log")
        ax.set(xlabel=xlabel, ylabel="SNR")
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8)
        ax.set_title("SNR along the scan  (galaxy vs instrument; cosmo vs "
                     "inst+galaxy; transient vs all stochastics)", fontsize=9)
        plt.show()
    return out


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

_COMP_STYLE = {
    "oms": ("tab:blue", "OMS"),
    "tm": ("tab:orange", "TM"),
    "galaxy": ("tab:green", "galaxy"),
    "cosmo": ("tab:purple", "cosmo"),
}
_PAIRS = ((0, 1), (0, 2), (1, 2))


def _pos(y):
    y = np.asarray(y)
    return np.where(y > 0, y, np.nan)


def _render(
    pg: Playground,
    theta: np.ndarray,
    *,
    lens: str,
    n_real: int,
    seed: int,
    glitch: dict | None,
    mbhb: dict | None,
    latents: Any,
    ylim,
    show_snr: bool,
    title: str,
) -> dict:
    import matplotlib.pyplot as plt

    if lens not in ("physics", "data"):
        raise ValueError(f"lens must be 'physics' or 'data'; got {lens!r}")
    if glitch is not None and mbhb is not None:
        raise ValueError(
            "a Playground carries at most one transient family (module docstring)."
        )

    cg = pg.cg_freqs
    lab = pg.channel_labels
    fine, comp = pg.components_cg(theta, latents=latents)
    C_tot_cg = sum(comp.values())
    C_tot_fine = sum(fine.values())

    # -- transient ---------------------------------------------------------
    dz = None
    gp = None
    snr_lines: list[str] = []
    info: dict = {}
    if glitch is not None:
        gp = pg.glitch_params(**glitch)
        dz = pg.glitch_delta_z(**glitch)
    elif mbhb is not None:
        dz, minfo = pg.mbhb_delta_z(
            mbhb["params"], theta,
            target_snr=mbhb.get("target_snr"), latents=latents,
        )
        info["mbhb"] = minfo

    # -- SNRs --------------------------------------------------------------
    # Signal / noise splits: no component on both sides, none missing from both.
    C_inst = comp["oms"] + comp["tm"]
    s_gal = stochastic_snr(comp["galaxy"], C_inst, pg.N_j)
    s_cos = stochastic_snr(comp["cosmo"], C_inst + comp["galaxy"], pg.N_j)
    info["snr_galaxy"] = s_gal["snr"]
    info["snr_cosmo"] = s_cos["snr"]
    snr_lines.append(f"galaxy vs instrument: SNR = {s_gal['snr']:.6g}")
    snr_lines.append(f"cosmo vs instrument+galaxy: SNR = {s_cos['snr']:.6g}")
    s_tr = None
    if dz is not None:
        s_tr = transient_snr(dz, C_tot_fine, pg)
        kind = "glitch" if glitch is not None else "MBHB"
        info["snr_transient"] = s_tr["snr"]
        snr_lines.append(
            f"{kind} vs all stochastics: SNR = {s_tr['snr']:.6g}"
        )

    # -- realisations ------------------------------------------------------
    S = None
    if n_real > 0:
        S = pg.draw(
            theta, n_real, seed=seed,
            glitch_params=gp, delta_z=(dz if mbhb is not None else None),
            latents=latents,
        )

    # -- transient power on the coarse grid, for the physics overlay --------
    dz2_cg = None
    if dz is not None:
        a2 = np.real(dz * np.conj(dz))                     # (3, n_fine)
        counts = np.maximum(np.bincount(pg.cg_assignment, minlength=pg.n_cg)[:pg.n_cg], 1)
        dz2_cg = np.stack([
            np.bincount(pg.cg_assignment, weights=a2[c], minlength=pg.n_cg)[:pg.n_cg]
            / counts for c in range(3)
        ])

    # -- figure ------------------------------------------------------------
    nrows = 2 + (1 if show_snr else 0)
    fig = plt.figure(figsize=(15.5, 3.7 * nrows))
    # Explicit margins rather than tight_layout: the symlog and the row-spanning
    # axes are not tight_layout-compatible and it warns on every render.
    gs = fig.add_gridspec(
        nrows, 3, hspace=0.42, wspace=0.24,
        left=0.055, right=0.99, bottom=0.07, top=0.86 if nrows == 2 else 0.90,
    )

    if lens == "physics":
        # One y-range for all three autos: 9 decades below the loudest bin. The
        # galactic PSD underflows to ~1e-63 at the top of the band, so an
        # autoscaled axis would spend most of its height on nothing.
        top = float(np.max(np.real(np.diagonal(C_tot_cg, axis1=1, axis2=2))))
        auto_ylim = ylim or (top * 1e-9, top * 3.0)
        for c in range(3):
            ax = fig.add_subplot(gs[0, c])
            if S is not None:
                ax.loglog(cg, _pos(np.real(S[:, :, c, c]).T), ".", color="0.45",
                          ms=1.4, alpha=0.30, zorder=0)
            for k, (col, name) in _COMP_STYLE.items():
                ax.loglog(cg, _pos(np.real(comp[k][:, c, c])), color=col, ls="--",
                          lw=1.0, label=name)
            ax.loglog(cg, _pos(np.real(C_tot_cg[:, c, c])), "k-", lw=1.6, label="total")
            if dz2_cg is not None:
                ax.loglog(cg, _pos(dz2_cg[c]), color="tab:red", lw=1.2,
                          label=r"transient $|\delta z|^2$")
            ax.set_title(f"{lab[c]}{lab[c]}"), ax.set_xlabel("f [Hz]")
            ax.grid(alpha=0.25, which="both")
            ax.set_ylim(*auto_ylim)
            if c == 0:
                ax.set_ylabel("PSD  [1/Hz]")
                # Upper left: every LISA noise curve rises with f, so that corner
                # is the one reliably empty one.
                ax.legend(fontsize=7, ncol=2, loc="upper left", framealpha=0.85)
        for p, (i, j) in enumerate(_PAIRS):
            ax = fig.add_subplot(gs[1, p])
            re, im = np.real(C_tot_cg[:, i, j]), np.imag(C_tot_cg[:, i, j])
            vmax = float(max(np.abs(re).max(), np.abs(im).max(), 1e-300))
            # symlog around zero: the cross-spectra change sign, so a plain log
            # axis cannot show them. The tick positions are set EXPLICITLY:
            # matplotlib's symlog locator puts a label at each side of the
            # linear region and at this dynamic range they land on top of each
            # other.
            #
            # `linthresh` is set from the smallest structure either curve
            # actually has, capped at 9 decades so the axis stays legible. A
            # fixed few decades below `vmax` would not do: |Im S| sits decades
            # below |Re S|, so the imaginary curve would fall INSIDE the linear
            # region over most of the band and be rendered flat on zero.
            dec = int(np.floor(np.log10(vmax)))
            finite = np.abs(np.concatenate([re, im]))
            finite = finite[finite > 0.0]
            lo_dec = (int(np.floor(np.log10(finite.min()))) if finite.size
                      else dec - 3)
            n_dec = int(np.clip(dec - lo_dec, 3, 9))
            ax.set_yscale("symlog", linthresh=10.0 ** (dec - n_dec), linscale=0.6)
            ax.set_xscale("log")
            ax.set_ylim(-vmax * 2.0, vmax * 2.0)
            side = [10.0 ** (dec - k) for k in range(0, n_dec + 1, max(n_dec // 4, 1))]
            ax.set_yticks([-t for t in side] + [0.0] + side[::-1])
            # The scatter on a cross-periodogram is set by the AUTO spectra, not
            # by the cross term: sd(Im) = sqrt((Sii Sjj - Re(Sij^2))/(2 N_j)),
            # which is orders of magnitude above the |Im| model curve it
            # straddles. Without this envelope the panel reads as a broken
            # simulator. It is not (see `coherence_sigma`).
            dd = np.real(np.diagonal(C_tot_cg, axis1=1, axis2=2))
            base = dd[:, i] * dd[:, j]
            sq = np.real(C_tot_cg[:, i, j] ** 2)
            sd_re = np.sqrt(np.maximum(base + sq, 0.0) / (2.0 * pg.N_j))
            sd_im = np.sqrt(np.maximum(base - sq, 0.0) / (2.0 * pg.N_j))
            if S is not None:
                # Tinted to match their own model curve, so the Re cloud (which
                # straddles zero) is not read as scatter about the Im curve.
                ax.plot(cg, np.real(S[:, :, i, j]).T, ".", color="#9ecae1", ms=1.3,
                        alpha=0.40, zorder=0)
                ax.plot(cg, np.imag(S[:, :, i, j]).T, ".", color="#fcae91", ms=1.3,
                        alpha=0.40, zorder=0)
            # Edges rather than a filled band: at this dynamic range each band
            # spans most of the axis, and two filled bands just mush together.
            for curve, sd, col in ((re, sd_re, "C0"), (im, sd_im, "C3")):
                for sign in (+1.0, -1.0):
                    ax.plot(cg, curve + sign * sd, color=col, lw=0.7, ls=":",
                            alpha=0.85, zorder=1)
            ax.plot(cg, re, "C0-", lw=1.3, label="Re model", zorder=2)
            ax.plot(cg, im, "C3-", lw=1.3, label="Im model", zorder=2)
            ax.axhline(0.0, color="k", lw=0.5)
            ax.set_title(f"{lab[i]}{lab[j]} cross-spectrum"
                         r"   (bands = $\pm1\sigma$ of one draw)", fontsize=9.5)
            ax.set_xlabel("f [Hz]")
            ax.grid(alpha=0.25)
            if p == 0:
                ax.set_ylabel("cross PSD  [1/Hz]")
                ax.legend(fontsize=7, loc="lower left", framealpha=0.85)
    else:
        u_model = pg.whitened_9(C_tot_cg)                  # (9, n_cg)
        u_real = pg.whitened_9(S) if S is not None else None
        ax = fig.add_subplot(gs[0, :])
        for c in range(3):
            if u_real is not None:
                ax.plot(cg, u_real[:, c, :].T, ".", color=f"C{c}", ms=1.4, alpha=0.30,
                        zorder=0)
            ax.plot(cg, u_model[c], color=f"C{c}", lw=1.8,
                    label=rf"$\log_{{10}}\tilde{{S}}_{{{lab[c]}{lab[c]}}}$")
        ax.axhline(0.0, color="k", lw=0.5)
        ax.set_xscale("log")
        ax.set(xlabel="f [Hz]", ylabel=r"$\log_{10}$ whitened diagonal")
        ax.set_title(
            "data lens: matrix-whitened against "
            f"{json.loads(pg.whitening.reference_provenance)['components']}, "
            "coarse-grained  (0 = the reference)"
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, ncol=3)
        for p, (i, j) in enumerate(_PAIRS):
            ax = fig.add_subplot(gs[1, p])
            re, im = u_model[3 + 2 * p], u_model[4 + 2 * p]
            if u_real is not None:
                # |g| = 1 EXACTLY wherever a coarse bin holds one Fourier bin, so
                # the low-f scatter filling the unit disc is the rank deficiency,
                # not noise on a small number.
                ax.plot(cg, u_real[:, 3 + 2 * p, :].T, ".", color="C0", ms=1.2,
                        alpha=0.25, zorder=0)
                ax.plot(cg, u_real[:, 4 + 2 * p, :].T, ".", color="C3", ms=1.2,
                        alpha=0.25, zorder=0)
            ax.plot(cg, re, "C0-", lw=1.6, label=r"Re $g$")
            ax.plot(cg, im, "C3-", lw=1.6, label=r"Im $g$")
            ax.axhline(0.0, color="k", lw=0.5)
            ax.set_xscale("log")
            ax.set_ylim(-1.05, 1.05)
            ax.set_title(rf"coherence $g_{{{lab[i]}{lab[j]}}}$")
            ax.set_xlabel("f [Hz]")
            ax.grid(alpha=0.25)
            if p == 0:
                ax.set_ylabel(r"$g_{ij}=\tilde S_{ij}/\sqrt{\tilde S_{ii}\tilde S_{jj}}$")
                ax.legend(fontsize=7)

    if show_snr:
        ax = fig.add_subplot(gs[2, :])
        for key, res, col in (
            ("galaxy vs instrument", s_gal, "tab:green"),
            ("cosmo vs inst+galaxy", s_cos, "tab:purple"),
        ):
            ax.loglog(cg, _pos(np.sqrt(np.cumsum(res["snr2_per_bin"]))), color=col,
                      lw=1.4, label=f"{key}  (total {res['snr']:.3g})")
        if s_tr is not None:
            kind = "glitch" if glitch is not None else "MBHB"
            ax.loglog(cg, _pos(np.sqrt(np.cumsum(s_tr["snr2_per_cg"]))), color="tab:red",
                      lw=1.4, label=f"{kind} vs all stochastics  (total {s_tr['snr']:.3g})")
        ax.axhline(1.0, color="k", lw=0.5, ls=":")
        ax.set(xlabel="f [Hz]", ylabel="cumulative SNR below f")
        ax.set_title("SNR accumulation  (each curve is the SNR, not its square)")
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8)

    head = title or f"{pg.md.channels}  {lens} lens"
    fig.suptitle(head + "\n" + "     ".join(snr_lines), y=0.995, fontsize=10,
                 va="top")
    plt.show()
    return info


# ---------------------------------------------------------------------------
# Widget layout helper
# ---------------------------------------------------------------------------

def fslider(value, low, high, description, *, step=None, width="330px"):
    """A `FloatSlider` with this notebook's house style, for knobs that are not
    schema parameters (a glitch's beta, an MBHB's inclination, ...).

    `continuous_update=False` on purpose: a render costs seconds, so committing on
    release rather than on every pixel of drag is the difference between a
    usable slider and a queue of stale redraws.
    """
    import ipywidgets as W

    return W.FloatSlider(
        value=value, min=low, max=high, step=step or (high - low) / 100,
        description=description, continuous_update=False,
        style={"description_width": "initial"}, layout=W.Layout(width=width),
    )


def slider_panel(controls: dict, render_fn, *, ncols: int = 3, header: str = ""):
    """Lay `controls` out in a grid, wire them to `render_fn(**values)`, display.

    Uses `ipywidgets.interactive_output`, so the plot re-renders once per
    committed change rather than once per widget. Combine with
    `continuous_update=False` (the default in `Playground.sliders`) to keep a
    1-second render responsive.

    Returns `(ui, out)` so a caller can re-display or restyle them.
    """
    import ipywidgets as W
    from IPython.display import display

    items = list(controls.items())
    rows = [
        W.HBox([w for _n, w in items[i:i + ncols]])
        for i in range(0, len(items), ncols)
    ]
    ui = W.VBox(([W.HTML(f"<b>{header}</b>")] if header else []) + rows)
    out = W.interactive_output(render_fn, dict(items))
    display(ui, out)
    return ui, out


# ---------------------------------------------------------------------------
# The off-diagonals as complex numbers
# ---------------------------------------------------------------------------

def coherence_sigma(g: np.ndarray, N_j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(sd_Re, sd_Im)` of the SAMPLE coherence, per coarse bin.

    For a circular complex Gaussian averaged over `N_j` fine bins,

        Var(Re S_ij) = (S_ii S_jj + Re(S_ij^2)) / (2 N_j)
        Var(Im S_ij) = (S_ii S_jj - Re(S_ij^2)) / (2 N_j)

    which in coherence units (`g = S_ij / sqrt(S_ii S_jj)`) is
    `(1 +- Re(g^2)) / (2 N_j)`. The denominator of `g_hat` fluctuates too, so
    this is the leading order, not exact (close to the empirical scatter on the
    `prod` grid).

    THE POINT OF THIS FUNCTION. The scatter is set by the AUTO-spectra, not by
    the cross term it sits on. At `theta0` the model `Im g` sits orders of
    magnitude below this sd across the band, so the imaginary model curve is
    buried in the noise of the points that are supposed to trace it. Any plot
    of `Im S_ij` or `Im g` that does not carry this band invites the reader to
    conclude the simulator is broken. It is not.
    """
    g = np.asarray(g)
    n = 2.0 * np.asarray(N_j, dtype=np.float64)
    re_g2 = np.real(g ** 2)
    return (np.sqrt(np.maximum(1.0 + re_g2, 0.0) / n),
            np.sqrt(np.maximum(1.0 - re_g2, 0.0) / n))


def _coherences(M: np.ndarray) -> np.ndarray:
    """`(..., n_cg, 3, 3) -> (..., 3, n_cg)` complex, one column per `_PAIRS` entry."""
    M = np.asarray(M)
    d = np.real(np.diagonal(M, axis1=-2, axis2=-1))            # (..., n_cg, 3)
    return np.stack([
        M[..., i, j] / np.sqrt(np.maximum(d[..., i] * d[..., j], 1e-300))
        for (i, j) in _PAIRS
    ], axis=-2)


def _cross_complex(
    pg: Playground,
    theta: np.ndarray,
    *,
    lens: str,
    n_real: int,
    seed: int,
    latents: Any,
    probe_freqs: Sequence[float],
    title: str,
) -> dict:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Ellipse

    if lens not in ("physics", "data"):
        raise ValueError(f"lens must be 'physics' or 'data'; got {lens!r}")

    cg, Nj, lab = pg.cg_freqs, pg.N_j, pg.channel_labels
    fine, comp = pg.components_cg(theta, latents=latents)
    C_cg = sum(comp.values())
    S = pg.draw(theta, n_real, seed=seed, latents=latents) if n_real > 0 else None

    if lens == "data":
        C_view = pg.whitening.whiten(C_cg[None, ...])[0]
        S_view = pg.whitening.whiten(S) if S is not None else None
        sym, what = r"\tilde g", (
            "matrix-whitened against "
            f"{json.loads(pg.whitening.reference_provenance)['components']}"
        )
    else:
        C_view, S_view, sym, what = C_cg, S, "g", "raw off-diagonals"

    g0 = _coherences(C_view)                                   # (3, n_cg)
    gh = _coherences(S_view) if S_view is not None else None   # (n, 3, n_cg)
    sd_re, sd_im = coherence_sigma(g0, Nj)
    probe = [int(np.argmin(np.abs(cg - f))) for f in probe_freqs]
    info: dict = {"snr_im": {}, "snr_re": {}}

    # The left column is aspect-locked square, so its axes box is only ever as
    # tall as it is wide: starve it of width and the inset collides with the
    # title. Keep the columns near-equal and take the height that implies.
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 11.8),
                             gridspec_kw={"width_ratios": [1.0, 1.15]})
    for p, (i, j) in enumerate(_PAIRS):
        name = f"{lab[i]}{lab[j]}"
        snr_im = float(np.sqrt(np.sum((g0[p].imag / sd_im[p]) ** 2)))
        snr_re = float(np.sqrt(np.sum((g0[p].real / sd_re[p]) ** 2)))
        info["snr_im"][name], info["snr_re"][name] = snr_im, snr_re

        # -- Argand: the whole complex number at once ----------------------
        ax = axes[p, 0]
        circ = np.linspace(0.0, 2.0 * np.pi, 400)
        ax.plot(np.cos(circ), np.sin(circ), color="0.82", lw=1.0, zorder=1)
        if gh is not None:
            ax.scatter(gh[:, p].real.ravel(), gh[:, p].imag.ravel(),
                       c=np.tile(cg, gh.shape[0]), norm=LogNorm(), cmap="viridis",
                       s=1.2, alpha=0.22, zorder=0)
        sc = ax.scatter(g0[p].real, g0[p].imag, c=cg, norm=LogNorm(),
                        cmap="viridis", s=13, edgecolor="k", linewidth=0.3, zorder=4)
        # One-draw 1-sigma ellipse at each probe frequency. Cov(Re, Im) is
        # Im(g^2)/(4 N_j), negligible next to the semi-axes while Im g is tiny,
        # so an axis-aligned ellipse is the honest drawing.
        for k in probe:
            ax.add_patch(Ellipse(
                (g0[p, k].real, g0[p, k].imag), 2 * sd_re[p, k], 2 * sd_im[p, k],
                fill=False, ec="C3", lw=0.8, ls="--", alpha=0.75, zorder=3,
            ))
            # On the right edge, not the top: the ellipses are near-concentric,
            # so top labels would stack on each other.
            ax.annotate(f"{cg[k]*1e3:.2g} mHz",
                        (g0[p, k].real + sd_re[p, k], g0[p, k].imag),
                        fontsize=5.5, color="C3", ha="left", va="center")
        ax.axhline(0.0, color="k", lw=0.5), ax.axvline(0.0, color="k", lw=0.5)
        ax.set_aspect("equal")
        ax.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15),
               xlabel=rf"$\mathrm{{Re}}\,{sym}$", ylabel=rf"$\mathrm{{Im}}\,{sym}$")
        ax.set_title(rf"{name}    ${sym}$ in the unit disc"
                     + (r"   ($|\hat g|\equiv1$ where $N_j=1$)" if gh is not None else ""),
                     fontsize=9.5)
        if p == 0:
            fig.colorbar(sc, ax=ax, label="f [Hz]", fraction=0.046, pad=0.02)
        # The model track alone, imaginary axis autoscaled: this is the only
        # place the imaginary structure is visible at all.
        # Bottom-right: outside both the unit circle and the sigma ellipses,
        # which all sit around Re g < 0.
        iax = ax.inset_axes([0.625, 0.025, 0.355, 0.25])
        iax.plot(g0[p].real, g0[p].imag, "-", color="0.35", lw=0.8, zorder=1)
        iax.scatter(g0[p].real, g0[p].imag, c=cg, norm=LogNorm(), cmap="viridis",
                    s=5, zorder=2)
        iax.axhline(0.0, color="k", lw=0.4)
        iax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        iax.tick_params(labelsize=5.5)
        iax.yaxis.get_offset_text().set_fontsize(5.5)
        iax.set_title("model track, Im autoscaled", fontsize=5.5, pad=2)
        iax.patch.set_alpha(0.93)

        # -- |Im g| against the noise it lives in --------------------------
        ax = axes[p, 1]
        pos, neg = g0[p].imag > 0.0, g0[p].imag < 0.0
        ax.loglog(cg[pos], np.abs(g0[p].imag[pos]), "o", color="C3", ms=2.6,
                  label=rf"model $\mathrm{{Im}}\,{sym}>0$")
        ax.loglog(cg[neg], np.abs(g0[p].imag[neg]), "o", mfc="none", mec="C3",
                  mew=0.8, ms=2.6, label=rf"model $\mathrm{{Im}}\,{sym}<0$")
        ax.loglog(cg, sd_im[p], "C0--", lw=1.5, label=r"$1\sigma$, one draw")
        if n_real > 1:
            ax.loglog(cg, sd_im[p] / np.sqrt(n_real), "C2:", lw=1.5,
                      label=rf"$1\sigma$, mean of {n_real}")
        for k in probe:
            ax.axvline(cg[k], color="0.85", lw=0.7, zorder=0)
        nz = np.abs(g0[p].imag)[np.abs(g0[p].imag) > 0.0]
        lo = float(nz.min()) if nz.size else 1e-9
        ax.set(ylim=(lo * 0.3, 3.0), xlabel="f [Hz]",
               ylabel=rf"$|\mathrm{{Im}}\,{sym}|$")
        ax.set_title(f"{name}    imaginary part vs its noise floor    "
                     f"band SNR {snr_im:.3f}  (Re: {snr_re:.1f})", fontsize=9.5)
        ax.grid(alpha=0.25, which="both")
        if p == 0:
            ax.legend(fontsize=6.5, loc="lower left", ncol=2, framealpha=0.9)

    tot = float(np.sqrt(sum(v ** 2 for v in info["snr_im"].values())))
    info["snr_im_total"] = tot
    fig.suptitle(
        (title or f"{pg.md.channels}  {lens} lens: the off-diagonals as complex "
                  f"numbers  ({what})")
        + f"\nanti-Hermitian half, all pairs in quadrature: SNR = {tot:.3f}"
          f"   ({n_real} realisation{'' if n_real == 1 else 's'};"
          r"  dashed ellipses are the one-draw $1\sigma$ at the marked f)",
        y=0.995, fontsize=10, va="top",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    plt.show()
    return info
