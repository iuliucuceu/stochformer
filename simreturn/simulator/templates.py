"""Cold-path simulator-side setup: orbits + backgrounds models + reference PSD.

This module lives in the `backgrounds` conda env. It:

1. Builds (or reuses) a LISA orbit file via `lisaorbits` (`KeplerianOrbits`
   by default; equal-arm or the ESA trailing trajectory on request, see
   `ensure_orbits_file`).
2. Instantiates the OMS and TM noise models (spline or analytic) on a given
   frequency grid, following the backgrounds spline-noise tutorial.
3. Instantiates the galactic-confusion signal model (`GeneralSignalModel` with
   an isotropic HEALPix skymap and `Galaxy.psd` as the stochastic-background
   strain PSD).
4. Computes the coarse-grid references the preprocessing subtracts or whitens
   by: the instrumental-noise log-PSD (single channel) and the 3x3 reference
   covariance (multichannel).

The models returned by `make_noise_signal_models` are JAX-friendly (their
`compute_covariances(theta)` is jit/vmap-compatible), so they can be wired
straight into the hot-path simulator callable. Nothing from this module is
pickled across the env boundary: what crosses it is files (the
`SimulationMetadata` JSON, `DatasetShard` npz files, the reference log-PSD and
the whitener).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import logging
import os

import numpy as np

from ..core.metadata import ChannelSet, FreqGrid, OrbitsConfig, SimulationMetadata
from .channels import tdi_tf_func_for, tdi_tf_func_tm_for, tdi_var_for

# LISA arm-length (L3 spec). `lisaorbits.EqualArmlengthOrbits` defaults to this
# too; we hold a single constant here so the glitch transfer (which needs
# `T_arm = L / c`) and the equal-arm orbits file stay consistent without a
# round-trip through HDF5.
LISA_ARM_LENGTH_M: float = 2.5e9
C_LIGHT_M_PER_S: float = 299792458.0

_logger = logging.getLogger(__name__)

# Backgrounds' orbit-time interpolation has a singularity precisely at the
# orbit-file's t0 sample; following the backgrounds spline-noise tutorial,
# we shift the requested observation time by +100 s to land safely inside
# the orbit interpolator's valid range. The shift is mission-time-stationary
# for any stochastic / Gaussian-stationary background, so it has no physics
# consequence, but it does mean `metadata.t0_seconds` (saved on the
# `SimulationMetadata` contract) and the t0 actually used to build the
# response/noise tables differ by +100 s. Anyone reconstructing the
# response from `metadata.t0_seconds` outside `make_noise_signal_models`
# must apply the same offset.
_BACKGROUNDS_T0_OFFSET_SECONDS: float = 100.0


# Default orbit parameters: a 2-year orbit file is more than enough for
# any single-epoch observation with t0 in (0, 2 yr).
DEFAULT_ORBIT_DT: float = 100_000.0
DEFAULT_ORBIT_DURATION_YEARS: float = 2.0
SECONDS_PER_YEAR: float = 365.25 * 24 * 3600


# `orbits.kind: esa_trailing` source file, read from the path in
# `SIMRETURN_ESA_ORBITS` (no default; lisa-analysis-tools ships it as
# `src/lisatools/orbit_files/esa-trailing-orbits.h5`). Numerically integrated ESA
# CReMA 1.0 "MIDA 20 deg" trajectory; it is an `OEMOrbits` product, i.e. neither
# of the two analytic families `lisaorbits` can construct, which is why it is a
# FILE and not a class.
#
# Two things it is NOT, both of which bite silently:
#   * it is a **v2.3** orbit file, carrying `t0`/`dt`/`size` but no `t_init`, so
#     `lisaorbits.ResampledOrbits` (3.0.3) raises `KeyError: 't_init'` on it.
#     `ensure_orbits_file` re-writes it through `InterpolatedOrbits`, which
#     takes the stored positions and derives everything else itself.
#   * its epoch is TCB 2.0732e9 s and the constellation's arm-length spread
#     swings by a factor 30 over the 8.8 yr it covers (0.057% to 1.92% of the
#     round trip, against 0.341% Keplerian and 0.000% equal-arm). We rebase to
#     `t_init = 0` so `t0_seconds: 0.0` keeps its usual meaning, which pins the
#     epoch at the FILE START (spread 1.82%). That is a physics choice, not
#     bookkeeping: the OMS arm-antisymmetric leakage into the real parts of the
#     cross-spectra scales with exactly this mismatch.
ESA_TRAILING_ORBITS_SRC: str | None = None   # used when SIMRETURN_ESA_ORBITS is unset


# LISA mission-spec single-link noise ASDs. backgrounds' AnalyticOMS/TMNoiseModel
# defaults (`oms_isi_carrier_asds=7.9e-12`, `tm_isi_carrier_asds=2.4e-15`) are
# the LISA Pathfinder / pre-2017 numbers; the reference values in
# `gw_response.LISA_acceleration_noise(acc_param=3.0)` and
# `gw_response.LISA_interferometric_noise(inter_param=15.0)` (used by
# saqqara) are the L3 mission-requirement values 3 fm/s²/√Hz and 15 pm/√Hz,
# which the analytic mode (and the spline mode's `ref_psd_func`) use at
# theta = 0.
#
# NOTE for spline mode: changing the reference here shifts the absolute PSD
# level the spline modulates around, but does NOT change the spline's relative
# parametrisation (coefficients are still log-deviations on the natural log).
LISA_OMS_ASD: float = 15e-12   # m/√Hz, interferometric (OMS) carrier ASD
LISA_TM_ASD: float = 3e-15     # m/s²/√Hz, test-mass acceleration ASD

# High-frequency break of the TM acceleration noise. The single-link TM spectrum
# is `A² [1 + (0.4 mHz/f)²][1 + (f/8 mHz)⁴] / (2πfc)²`; see Babak, Petiteau &
# Hewitson, LISA-LCST-SGS-TN-001 (arXiv:2108.01167) Eqs. (11)-(13), Hartwig,
# Lilley, Muratore & Pieroni PRD 107 123531 (arXiv:2303.15929) Eq. (2.22a), and
# the L3 proposal (arXiv:1702.00786) §4.2 where the requirement is written. It is
# also the form `gw_response.LISA_acceleration_noise` implements, so without this
# the "reproduces gw_response(acc_param=3)" claim below is false above ~4 mHz.
#
# backgrounds defaults `tm_fbreak=np.inf`, i.e. NO break, so the break is passed
# explicitly. At link level the term is a factor 2 at 8 mHz, but TM is already
# buried under OMS there: in the TDI-2.0 total it is a percent-level change
# above ~4 mHz and negligible below 1 mHz, where TM dominates. Spline mode only
# feels it through `ref_psd_func`, which the spline coefficients absorb.
LISA_TM_FBREAK_HZ: float = 8e-3  # Hz

# Linear amplitude fiducials in stochastic / saqqara units. With our schema's
# linear-amplitude convention (analytic mode), `a_oms = 15` reproduces
# `gw_response.LISA_interferometric_noise(inter_param=15)`, and `a_tm = 3`
# reproduces `gw_response.LISA_acceleration_noise(acc_param=3)`. The
# simulator/noise.py conversion `theta_bg = 2*log10(a_linear / fiducial)`
# maps these to the backgrounds analytic models' internal log10-multiplier
# theta, and at the fiducial point the two pipelines produce identical
# PSDs.
LISA_OMS_FIDUCIAL_LINEAR: float = 15.0
LISA_TM_FIDUCIAL_LINEAR: float = 3.0


@dataclass
class SimulatorModels:
    """Bundle of live backgrounds objects + auxiliary arrays.

    `noise_oms`, `noise_tm`, `signal_model` are backgrounds instances whose
    `compute_covariances(theta)` returns a JAX (nf, 3, 3) covariance, where
    `nf == freqs.shape[0]` is the grid the models were built on. The bundle
    is grid-agnostic: the simulator hot path builds it on the **fine** grid
    (large `nf`), the reference-posterior code builds it on the **coarse**
    grid (small `nf`); `compute_total_covariance` works in both cases.

    `orbits_path` is the h5 file path (useful for reference posterior
    code that may re-instantiate the models independently). `t0_seconds` is
    the epoch the models were built at, `metadata.t0_seconds +
    _BACKGROUNDS_T0_OFFSET_SECONDS`.
    """

    noise_oms: Any
    noise_tm: Any
    signal_model: Any
    freqs: np.ndarray
    orbits_path: str
    t0_seconds: float
    channels: ChannelSet


def ensure_orbits_file(
    path: str | Path,
    duration_years: float = DEFAULT_ORBIT_DURATION_YEARS,
    dt: float = DEFAULT_ORBIT_DT,
    t_init: float = 0.0,
    overwrite: bool = False,
    kind: str = "keplerian",
) -> str:
    """Create a static LISA orbit file if missing.

    `kind` selects the `lisaorbits` orbit class:
      - "keplerian": `KeplerianOrbits` (default): arm lengths unequal at the
        ~0.3% level.
      - "equal_arm": `EqualArmlengthOrbits`, uniform arm length
        `LISA_ARM_LENGTH_M`. Required by the Muratore link-12 glitch transfer
        (`muratore_shapelet`), which assumes a single scalar arm light-travel
        time.
      - "esa_trailing": the numerically integrated ESA CReMA 1.0 trajectory
        read from the file `SIMRETURN_ESA_ORBITS` points at (see
        `ESA_TRAILING_ORBITS_SRC` for the two traps), rebased to
        `t_init = 0` and resampled onto the same
        `(dt, duration_years)` grid the other two kinds use, so all three
        orbit files are structurally identical downstream. The resampling is
        an order-5 spline through the source's 1.87-day samples, i.e. the ONE
        high-order interpolation, done once at write time; `backgrounds`
        re-splines whatever it finds at order >= 3, and handing it a dense
        grid keeps that second pass harmless.

    Serialises an interpolatable orbit HDF5. We keep it out of the repo and
    only materialise it on disk when the simulator is invoked.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        return str(path)

    from lisaorbits import EqualArmlengthOrbits, KeplerianOrbits

    path.parent.mkdir(parents=True, exist_ok=True)
    size = int(duration_years * SECONDS_PER_YEAR // dt) + 1
    if kind == "equal_arm":
        orbits = EqualArmlengthOrbits(t_init=t_init, L=LISA_ARM_LENGTH_M)
    elif kind == "keplerian":
        orbits = KeplerianOrbits(t_init=t_init)
    elif kind == "esa_trailing":
        orbits = _load_esa_trailing_orbits(t_init=t_init)
    else:
        raise ValueError(
            f"Unknown orbits kind {kind!r}; expected 'keplerian', 'equal_arm' "
            "or 'esa_trailing'"
        )
    orbits.write(str(path), dt=dt, size=size, mode="w")
    return str(path)


def _load_esa_trailing_orbits(t_init: float = 0.0, src: str | Path | None = None):
    """`InterpolatedOrbits` over the ESA CReMA 1.0 trailing trajectory.

    Reads the stored spacecraft positions out of the v2.3 file and hands them
    to `lisaorbits.InterpolatedOrbits`, which re-derives light travel times,
    velocities and proper-time deviations itself. Time is REBASED so the first
    sample sits at `t_init` (0 by default): the response is evaluated at a
    single epoch, so this is an exact relabelling that pins the epoch at the
    file start and lets `t0_seconds` keep its usual meaning.
    """
    import h5py
    from lisaorbits import InterpolatedOrbits

    if src is None:
        src = os.environ.get("SIMRETURN_ESA_ORBITS", ESA_TRAILING_ORBITS_SRC)
    if src is None:
        raise FileNotFoundError(
            "orbits.kind='esa_trailing' needs an ESA orbit file: point "
            "SIMRETURN_ESA_ORBITS at one (lisa-analysis-tools ships "
            "esa-trailing-orbits.h5)."
        )
    src = Path(src)
    if not src.exists():
        raise FileNotFoundError(
            f"orbits.kind='esa_trailing' needs {src}, which does not exist. "
            "Point SIMRETURN_ESA_ORBITS at an ESA orbit file."
        )
    with h5py.File(src, "r") as f:
        dt_src = float(f.attrs["dt"])
        size_src = int(f.attrs["size"])
        t_src = np.arange(size_src) * dt_src          # rebased: drops attrs['t0']
        x_src = f["tcb/x"][:]                          # (size, 3 sc, 3 coord) [m]
    return InterpolatedOrbits(
        t_src + float(t_init), x_src, t_init=float(t_init), interp_order=5,
    )


def resolve_t_arm_seconds(orbits_cfg: OrbitsConfig) -> float:
    """Resolve the scalar arm light-travel time T_arm = L/c [seconds] used by
    the equal-arm glitch transfer: `T_arm_override_seconds` when set, else the
    LISA L3 arm length over c, whatever the orbit kind. The link-12 family
    (`muratore_shapelet`, which requires `kind=equal_arm`) uses it in its
    closed form; the general-link family reads the full transfer instead."""
    if orbits_cfg.T_arm_override_seconds is not None:
        return float(orbits_cfg.T_arm_override_seconds)
    return LISA_ARM_LENGTH_M / C_LIGHT_M_PER_S


def compute_tm_link_transfer_xyz_on_grid(
    freqs: np.ndarray,
    ltt: Any,
    t0_seconds: float,
    tdi_gen: str = "2.0",
) -> np.ndarray:
    """``(6, 3, nf)`` complex TM single-link → **XYZ** transfer on an explicit grid.

    Grid-explicit core of `compute_tm_link_transfer_xyz` (see that function for
    the conventions). Needed because the reference likelihoods build their
    `models` on the COARSE grid but must evaluate the glitch non-centrality on
    the simulator's FINE grid: `M_cg` sums `|g(f)|² T(f)T(f)†` over the fine bins
    inside each coarse bin, exactly as the simulator injected it.

    `ltt` is the light-travel-time interpolant dict (`models.noise_tm.ltt` or
    any `backgrounds.core.Response.ltt`); `t0_seconds` must be the epoch the
    noise/signal responses used (`models.t0_seconds`, which already carries the
    `_BACKGROUNDS_T0_OFFSET_SECONDS` shift).
    """
    from backgrounds import tdi

    freqs = np.asarray(freqs, dtype=np.float64)
    tf = np.asarray(
        tdi.compute_tdi_tf_tm(freqs, ltt, float(t0_seconds), gen=str(tdi_gen))
    )
    if tf.shape != (freqs.shape[0], 3, 6):
        raise RuntimeError(
            f"compute_tdi_tf_tm returned {tf.shape}, expected "
            f"{(freqs.shape[0], 3, 6)} — backgrounds API change?"
        )
    # (nf, 3, 6) -> (6, 3, nf): MOSA-major so consumers gather a contiguous
    # (3, nf) slab per MOSA.
    return np.ascontiguousarray(np.transpose(tf, (2, 1, 0))).astype(np.complex128)


def compute_tm_link_transfer_xyz(
    models: SimulatorModels,
    tdi_gen: str = "2.0",
) -> np.ndarray:
    """``(6, 3, nf)`` complex TM single-link → **XYZ** transfer on `models.freqs`.

    This is `backgrounds.tdi.compute_tdi_tf_tm`, the general unequal-arm,
    time-dependent transfer from the six single-link test-mass noises to the
    three Michelson combinations. It is the *same* matrix `models.noise_tm`
    already builds internally (`GeneralNoiseModel.compute_transfer_matrix`), so
    a glitch injected through this array and the TM noise it rides on cannot
    disagree about the constellation geometry.

    Consumed by `glitch_general_link.GeneralLinkShapeletInjector` (family
    `muratore_shapelet_general`). Column order is `backgrounds.tdi.mosa_order`
    = ('12','23','31','13','21','32'), mirrored by
    `glitch_general_link.MOSA_ORDER` and cross-checked by `assert_mosa_order()`.

    Always XYZ, independent of the run's `channels`: the injector applies its
    own `channel_basis_mat` (identity for X/XYZ, `tdi.aet_mat` for A/AET),
    exactly as the link-12 path does. Feeding it `compute_aet_tf_tm` instead
    would double-rotate.

    Evaluated at `models.t0_seconds`, which already carries the
    `_BACKGROUNDS_T0_OFFSET_SECONDS` shift, so the glitch transfer sits at the
    same epoch as the noise and signal responses.

    Cost: one `compute_tdi_tf_tm` call; the returned array is 6·3·nf
    complex128 (8.3 MB at nf = 28970).
    """
    return compute_tm_link_transfer_xyz_on_grid(
        models.freqs, models.noise_tm.ltt, models.t0_seconds, tdi_gen=tdi_gen,
    )


def build_reference_psd_funcs(
    fine_freqs: np.ndarray,
    t0: float,
    orbits_path: str,
    tdi_gen: str,
    channels: ChannelSet,
) -> tuple:
    """Build `(oms_ref_psd_func, tm_ref_psd_func)` callables.

    Each callable maps frequency → single-link reference PSD. The spline
    noise model describes log-deviations from these reference functions.
    We use the analytic OMS/TM models at their fiducial scaling (0.0
    log10-deviation) so the "theta_noise = 0" case reproduces the LISA
    mission-spec PSD (see `LISA_OMS_ASD` / `LISA_TM_ASD` / `LISA_TM_FBREAK_HZ`
    above). NOT backgrounds' library defaults (7.9e-12 / 2.4e-15, no TM
    break): those are the Pathfinder values, not the L3 requirements.
    `channels` is unused (single-link PSDs do not depend on the TDI basis).
    """
    from backgrounds import noise as bgn

    noise_oms_ref = bgn.AnalyticOMSNoiseModel(
        fine_freqs, t0, orbits_path, orbit_interp_order=1, gen=tdi_gen,
        oms_isi_carrier_asds=LISA_OMS_ASD,
    )
    noise_tm_ref = bgn.AnalyticTMNoiseModel(
        fine_freqs, t0, orbits_path, orbit_interp_order=1, gen=tdi_gen,
        tm_isi_carrier_asds=LISA_TM_ASD, tm_fbreak=LISA_TM_FBREAK_HZ,
    )

    def oms_ref_psd(freq: np.ndarray) -> np.ndarray:
        return noise_oms_ref.compute_link_psd(0.0, freq=freq)

    def tm_ref_psd(freq: np.ndarray) -> np.ndarray:
        return noise_tm_ref.compute_link_psd(0.0, freq=freq)

    return oms_ref_psd, tm_ref_psd


def _default_knots_log(freq_fine: np.ndarray, n_coeffs: int) -> np.ndarray:
    """Log-spaced full knot vector (incl. end-points), interior subset used for fit."""
    full = freq_fine[0] * (freq_fine[-1] / freq_fine[0]) ** (
        np.arange(0, n_coeffs) / (n_coeffs - 1)
    )
    return full  # caller drops endpoints if needed


def make_noise_signal_models(
    metadata: SimulationMetadata,
    orbits_root: str | Path,
    skymap_nside: int = 8,
) -> SimulatorModels:
    """Build noise + signal models on the simulator's **fine** grid.

    Resolves `metadata.freq.n_fine` (deriving from T_obs if `None`; on
    `hybrid_fourier` the fine grid is the chunk's Fourier grid) and
    delegates to `make_noise_signal_models_on_grid(metadata, fine_freqs,
    ...)`. This is the canonical entry point for the simulator hot path.
    Reference-posterior callers that want models on the coarse grid (or
    any other grid) should call `make_noise_signal_models_on_grid` directly.
    """
    from .coarse_grain import derive_n_fine

    if metadata.freq.is_segmented_grid:
        # The fine grid IS the chunk's own Fourier grid; its size is derived,
        # and setting `n_fine` on that scheme is an error (see FreqGrid).
        freq = metadata.freq
    elif metadata.freq.n_fine is None:
        cg_freqs = metadata.freq.coarse_freqs()
        n_fine_eff = derive_n_fine(cg_freqs, metadata.freq.t_obs_seconds)
        from dataclasses import replace as _dc_replace
        freq = _dc_replace(metadata.freq, n_fine=n_fine_eff)
    else:
        freq = metadata.freq
    fine_freqs = freq.fine_freqs().astype(np.float64)
    return make_noise_signal_models_on_grid(
        metadata, fine_freqs, orbits_root=orbits_root, skymap_nside=skymap_nside,
    )


def make_noise_signal_models_on_grid(
    metadata: SimulationMetadata,
    freqs: np.ndarray,
    orbits_root: str | Path,
    skymap_nside: int = 8,
) -> SimulatorModels:
    """Instantiate the backgrounds noise + signal models on an explicit
    frequency grid `freqs`.

    Used by the simulator hot path (`make_noise_signal_models`) on the fine
    grid, and directly on explicit grids by the direct-Wishart draw (coarse),
    the writer and the reference likelihoods (`reference/bin_mean.py`: coarse,
    node and fine grids).

    Builds the spline / analytic OMS+TM noise models, the Cornish-Robson
    galaxy with α/fr2 from `metadata.galaxy` and the `GeneralSignalModel`
    carrying the TDI response, at `metadata.t0_seconds` plus the
    `_BACKGROUNDS_T0_OFFSET_SECONDS` orbit-singularity shift. Needs
    `jax_enable_x64`.
    """
    import jax
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError(
            "backgrounds' jit'd PSDs underflow in float32 (LISA PSDs ≈ 1e-40 "
            "hit the denormal range during `psd_hertz/central_freq²`). Enable "
            "x64 before calling this — the sim CLI (`simreturn.cli.simulate`) "
            "does it at module import; bare scripts should set "
            "`jax.config.update('jax_enable_x64', True)` or "
            "`JAX_ENABLE_X64=True` in the environment."
        )

    from backgrounds import noise as bgn
    from backgrounds import signal as bgs
    import healpy as hp

    freqs = np.asarray(freqs, dtype=np.float64)
    tdi_gen = metadata.tdi_gen
    # See _BACKGROUNDS_T0_OFFSET_SECONDS at the top of this module for the
    # reason: backgrounds' orbit interpolator has a singularity at the orbit
    # file's t0 sample. The offset is constant and stationary under the
    # Gaussian-stationary background assumption.
    t0 = float(metadata.t0_seconds) + _BACKGROUNDS_T0_OFFSET_SECONDS
    _logger.info(
        "make_noise_signal_models: t0=%.3fs (metadata.t0_seconds=%.3fs + "
        "%.0fs backgrounds-singularity offset)",
        t0, float(metadata.t0_seconds), _BACKGROUNDS_T0_OFFSET_SECONDS,
    )
    channels = metadata.channels

    orbits_kind = metadata.orbits.kind
    orbits_filename = "orbits.h5" if orbits_kind == "keplerian" else f"orbits_{orbits_kind}.h5"
    orbits_path = ensure_orbits_file(
        Path(orbits_root) / orbits_filename,
        duration_years=metadata.orbits.duration_years,
        dt=metadata.orbits.dt_seconds,
        kind=orbits_kind,
    )

    noise_cfg = metadata.noise
    tdi_tf_oms = tdi_tf_func_for(channels)
    tdi_tf_tm = tdi_tf_func_tm_for(channels)

    ####################################################################
    ###  PER-LINK NOISE                                              ###
    ###  When the schema carries a per-link group, both noise models  ###
    ###  are built with backgrounds' `per_link=True`, which keeps the ###
    ###  UNSUMMED (nf, 6, 3, 3) TDI kernel so that                    ###
    ###      C(f) = sum_k S_k(f) T[f,:,k] T[f,:,k]^H                  ###
    ###  can be formed from six independent single-link PSDs. With    ###
    ###  per_link=False (the default) the models are unchanged.       ###
    ###                                                              ###
    ###  Cost at nf ~ 29k: one extra (nf, 6, 3, 3) complex array per  ###
    ###  component, i.e. ~25 MB each. `models.freqs` is the fine grid,###
    ###  so this is the only place the memory shows up.               ###
    ####################################################################
    from ..core.parameters import has_perlink_group

    per_link = has_perlink_group(metadata.schema)
    ####################################################################

    if noise_cfg.kind == "spline":
        # Spline mode: each component has `n_coeffs` log-deviation knots that
        # modulate a fixed analytic reference PSD. Need the reference PSD as
        # a callable so backgrounds can evaluate the spline-modulated PSD.
        oms_ref_psd, tm_ref_psd = build_reference_psd_funcs(
            freqs, t0, orbits_path, tdi_gen, channels
        )
        n_coeffs = noise_cfg.n_coeffs
        fixed_knots = noise_cfg.fixed_knots
        spline_type = noise_cfg.spline_type

        # Per-component interior knots. `knots_for` falls back to the shared
        # `knots_hz` (then to backgrounds' own placement), so a config without
        # the per-component keys uses the shared knots for both components.
        def _knots(component: str) -> np.ndarray | None:
            kk = noise_cfg.knots_for(component)
            return None if kk is None else np.asarray(kk, dtype=np.float64)

        noise_oms = bgn.SplineNoiseModel(
            freqs, t0, orbits_path,
            tdi_tf_func=tdi_tf_oms, gen=tdi_gen,
            ref_psd_func=oms_ref_psd, average=True, ltt=None,
            n_coeffs=n_coeffs, fixed_knots=fixed_knots,
            f_knots=_knots("oms"), spline_type=spline_type,
            #### PER-LINK NOISE ####
            per_link=per_link,
        )
        noise_tm = bgn.SplineNoiseModel(
            freqs, t0, orbits_path,
            tdi_tf_func=tdi_tf_tm, gen=tdi_gen,
            ref_psd_func=tm_ref_psd, average=True, ltt=None,
            n_coeffs=n_coeffs, fixed_knots=fixed_knots,
            f_knots=_knots("tm"), spline_type=spline_type,
            #### PER-LINK NOISE ####
            per_link=per_link,
        )
    elif noise_cfg.kind == "analytic":
        # Analytic mode: each component's backgrounds theta is a log10 PSD
        # multiplier, shape (1,) (or (6,) per link under Model A), converted
        # from the schema's linear amplitude by `noise.schema_to_bg_noise_thetas`.
        # theta_bg=0 → LISA-spec PSD (see LISA_OMS_ASD / LISA_TM_ASD). The
        # schema must match: see core/parameters.py::default_schema(noise_kind=...).
        noise_oms = bgn.AnalyticOMSNoiseModel(
            freqs, t0, orbits_path, orbit_interp_order=1,
            tdi_tf_func=tdi_tf_oms, gen=tdi_gen,
            oms_isi_carrier_asds=LISA_OMS_ASD,
            average=True, ltt=None,
            #### PER-LINK NOISE (Model A) ####
            per_link=per_link,
        )
        noise_tm = bgn.AnalyticTMNoiseModel(
            freqs, t0, orbits_path, orbit_interp_order=1,
            tdi_tf_func=tdi_tf_tm, gen=tdi_gen,
            tm_isi_carrier_asds=LISA_TM_ASD, tm_fbreak=LISA_TM_FBREAK_HZ,
            average=True, ltt=None,
            #### PER-LINK NOISE (Model A) ####
            per_link=per_link,
        )
    else:
        raise ValueError(
            f"Unknown noise.kind {noise_cfg.kind!r} — expected 'spline' or 'analytic'"
        )

    # Isotropic skymap (sqrt-of-power normalisation per backgrounds tutorial).
    npix = hp.nside2npix(skymap_nside)
    skymap = np.full(npix, np.sqrt(1.0 / (2.0 * npix)), dtype=np.float64)
    # Start from backgrounds' default Galaxy for the chosen (snr, tobs_yrs),
    # then override α and fr2 from GalaxyConfig so our JAX CR (which uses
    # metadata.galaxy.alpha / metadata.galaxy.fr2) AND the backgrounds Galaxy
    # use identical shape params. `noise.precompute_signal_response` reads
    # this Galaxy only for its vestigial `galaxy_psd_ref` and for the fallback
    # ratio when the model has no `g_mat`.
    galaxy = bgs.Galaxy(
        tobs_yrs=metadata.galaxy.tobs_yrs,
        snr=metadata.galaxy.snr_thresh,
        nside=skymap_nside,
    )
    # backgrounds.Galaxy stores (Ampl, alpha, fr2, af1, bf1, afk, bfk) from a
    # lookup table; we override α and fr2 to match GalaxyConfig without
    # changing the SNR-derived amplitude / tobs-derived (fr1, frk).
    galaxy.alpha = float(metadata.galaxy.alpha)
    galaxy.fr2 = float(metadata.galaxy.fr2)

    # GeneralSignalModel calls gw_psd(freq, params, **sgwb_kwargs). We want to
    # use galaxy.psd(freq) which ignores params; wrap it so the signature matches.
    def _galaxy_gw_psd(freq, params):  # noqa: ARG001
        return galaxy.psd(freq)

    signal_model = bgs.GeneralSignalModel(
        skymap=skymap,
        freq=freqs,
        time=t0,
        orbits=orbits_path,
        gw_psd=_galaxy_gw_psd,   # wrapper that discards amplitude param
        ndim=1,                   # amplitude slot (zero-valued when we call it)
        tdi_tf_func=tdi_tf_oms,   # XYZ or AET via channels
        tdi_var=tdi_var_for(channels),
        gen=tdi_gen,
    )
    # Stash the Galaxy object on the model for `noise.precompute_signal_response`
    # (its `galaxy_psd_ref` and the fallback ratio).
    signal_model._simreturn_galaxy = galaxy

    return SimulatorModels(
        noise_oms=noise_oms,
        noise_tm=noise_tm,
        signal_model=signal_model,
        freqs=freqs,
        orbits_path=orbits_path,
        t0_seconds=t0,
        channels=channels,
    )


# ---------------------------------------------------------------------------
# Reference log-PSD for preprocessing whitening
# ---------------------------------------------------------------------------

def compute_reference_log_psd_coarse(
    models: SimulatorModels,
    freq: FreqGrid,
    channels: ChannelSet,
    theta_noise_ref: np.ndarray | None = None,
) -> np.ndarray:
    """Reference instrumental-noise log10 PSD on the COARSE grid.

    Used by PreprocessConfig(ref_log_psd=...) to subtract the fiducial
    instrumental spectrum from each observation's log-periodogram.

    `theta_noise_ref`: noise theta vector in BACKGROUNDS convention
    (NOT schema convention), i.e. log10-multiplier for analytic models
    and spline coefficients for spline models, NOT the linear-amplitude
    schema values. When `None` (default), the reference PSD is computed
    at `theta = 0`-vector. In BOTH parametrisations this maps to the
    LISA mission-spec PSD because:

      - Spline: spline coefficients = 0 → PSD = `ref_psd_func` =
        AnalyticNoiseModel at θ_bg=0 built with `LISA_*_ASD` kwargs.
      - Analytic: log10 multiplier = 0 → `10**0` = 1×
        multiplier on AnalyticNoiseModel's `LISA_*_ASD` (i.e. fiducial
        linear amplitude `a_oms = LISA_OMS_FIDUCIAL_LINEAR = 15`,
        `a_tm = LISA_TM_FIDUCIAL_LINEAR = 3`).

    The two modes therefore produce identical `ref_log_psd.npy` arrays.
    To compute the reference at a non-fiducial schema (linear) value,
    convert to backgrounds-θ first via
    `simulator/noise.py::schema_to_bg_noise_thetas`.

    Returns (n_cg,) float32.
    """
    if theta_noise_ref is None:
        n_oms = int(models.noise_oms.ndim)
        n_tm = int(models.noise_tm.ndim)
        theta_oms = np.zeros(n_oms, dtype=np.float64)
        theta_tm = np.zeros(n_tm, dtype=np.float64)
    else:
        n_oms = int(models.noise_oms.ndim)
        theta_oms = np.asarray(theta_noise_ref[:n_oms], dtype=np.float64)
        theta_tm = np.asarray(theta_noise_ref[n_oms:], dtype=np.float64)

    cov_oms = np.asarray(models.noise_oms.compute_covariances(theta_oms))  # (nf, 3, 3) complex
    cov_tm = np.asarray(models.noise_tm.compute_covariances(theta_tm))
    cov_total = cov_oms + cov_tm  # (nf, 3, 3)

    idx = 0  # single-channel view for "X" / "A"
    diag_fine = np.real(cov_total[:, idx, idx])
    diag_fine = np.maximum(diag_fine, 1e-100)

    from .coarse_grain import coarse_grain_linear

    cg_freqs = freq.coarse_freqs()
    diag_cg = coarse_grain_linear(models.freqs, diag_fine, cg_freqs)
    return np.log10(diag_cg).astype(np.float32)


def compute_reference_C_noise_coarse(
    models: SimulatorModels,
    freq: FreqGrid,
    channels: ChannelSet,
    theta_noise_ref: np.ndarray | None = None,
) -> np.ndarray:
    """Reference instrumental-noise covariance on the COARSE grid.

    Multi-channel sibling of `compute_reference_log_psd_coarse`. Called by
    `compute_reference_C_whitening_coarse` for the noise-only default; the
    writer wraps the result in `data.whitening.MatrixWhitening.from_C_noise_ref`.

    `theta_noise_ref` semantics are identical to
    `compute_reference_log_psd_coarse`: backgrounds-θ convention,
    `None` → 0-vector → canonical LISA mission-spec OMS+TM ASD propagated
    through the TDI response and coarse-grained. The two functions are
    written so that for the X-channel `idx=0` slice they produce the same
    diagonal values bit-for-bit, modulo `log10` and dtype, so X and XYZ
    runs share the same physical fiducial.

    `channels` is accepted for API symmetry with `compute_reference_log_psd_coarse`
    but does NOT change the math: the noise covariance is always built in
    the underlying TDI basis the `models` were instantiated against.
    Single-channel (X / A) runs subtract `compute_reference_log_psd_coarse`
    instead.

    Returns (n_cg, 3, 3) complex128.
    """
    del channels  # accepted only for API symmetry (see docstring)

    if theta_noise_ref is None:
        n_oms = int(models.noise_oms.ndim)
        n_tm = int(models.noise_tm.ndim)
        theta_oms = np.zeros(n_oms, dtype=np.float64)
        theta_tm = np.zeros(n_tm, dtype=np.float64)
    else:
        n_oms = int(models.noise_oms.ndim)
        theta_oms = np.asarray(theta_noise_ref[:n_oms], dtype=np.float64)
        theta_tm = np.asarray(theta_noise_ref[n_oms:], dtype=np.float64)

    cov_oms = np.asarray(models.noise_oms.compute_covariances(theta_oms))  # (nf, 3, 3) complex
    cov_tm = np.asarray(models.noise_tm.compute_covariances(theta_tm))
    cov_total = cov_oms + cov_tm  # (nf, 3, 3)

    from .coarse_grain import coarse_grain_linear

    cg_freqs = freq.coarse_freqs()
    fine_freqs = np.asarray(models.freqs)

    # Coarse-grain each of the 9 components independently. Real/imag are
    # linear combinations so this commutes with the average; the result
    # remains Hermitian (Re-symmetric, Im-antisymmetric) bin-for-bin.
    out = np.empty((cg_freqs.shape[0], 3, 3), dtype=np.complex128)
    for i in range(3):
        for j in range(3):
            re = coarse_grain_linear(fine_freqs, np.real(cov_total[:, i, j]), cg_freqs)
            im = coarse_grain_linear(fine_freqs, np.imag(cov_total[:, i, j]), cg_freqs)
            out[:, i, j] = re + 1j * im
    return out


#: Default reference point for a `galaxy` whitening component: the PRIOR MEDIAN of
#: the default galactic box (`core.parameters.cornish_robson_galactic`: `log_A` in
#: [-44, -41], `log_fr1`/`log_frk` in [-3.5, -2.0]). A median reference keeps the
#: whitened diagonal near unity across the prior (it minimises the worst-case
#: `|log M|`); the fiducial galaxy (`log_A = -41.8`, louder than a median draw)
#: would over-subtract.
GALAXY_WHITENING_REFERENCE: dict[str, float] = {
    "log_A": -42.5, "log_fr1": -2.75, "log_frk": -2.75,
}


def whitening_reference_theta(
    metadata: Any,
    schema: Any,
) -> tuple[np.ndarray, dict]:
    """Full-theta reference point for the whitening covariance + a provenance dict.

    Builds the theta vector implied by `metadata.preprocessing.whitening_components`
    and `.whitening_values`:

      * `noise`  : every noise coordinate at its natural reference (below): spline
                   coefficients 0 (the LISA mission-spec OMS+TM ASD), linear
                   amplitudes at the fiducial or their `loc`. ALWAYS included,
                   see `PreprocessingConfig`.
      * `galaxy` : `GALAXY_WHITENING_REFERENCE` unless overridden. When the galaxy
                   is NOT a requested component its amplitude is pushed to a
                   numerically-dead value so the component vanishes exactly rather
                   than being approximately small.
      * `cosmo`  : same pattern; off by default.

    Returns `(theta_ref, provenance)`. The provenance dict is stored next to the
    whitener so a reader can re-derive the exact reference covariance.
    """
    pp = metadata.preprocessing
    comps = tuple(pp.whitening_components)
    vals = dict(pp.whitening_values or {})
    names = [s.name for s in schema.specs]

    # Start every coordinate at its OWN natural reference, not at zero.
    #
    # For a uniform spec zero IS the reference: a spline coefficient of 0 means
    # "the LISA mission-spec ASD", and log_Agal / log10_omega_cosmo are
    # overwritten below anyway.
    #
    # For a `normal` spec the reference is `loc`, and this is LOAD-BEARING for the
    # per-link analytic schema (Model A, arXiv:2303.15929): there the noise
    # parameters are LINEAR amplitudes with loc = 15.0 (OMS) and 3.0 (TM), and
    # `a = 0` does not mean "nominal", it means NO NOISE. It would be clipped to
    # `noise._AMP_FLOOR = 1e-3` and yield theta_bg = 2*log10(1e-3/15) = -8.35,
    # i.e. a reference covariance 8.35 DECADES below nominal, built almost
    # entirely from the galaxy and near-singular wherever the galaxy has died.
    # Silent, and catastrophic for the whitener.
    #
    # The other `normal` specs (block levels, Model B per-link offsets) have
    # loc = 0.0. Covered by tests/test_perlink_whitening_reference.py.
    #
    # The plain 2-parameter analytic model (`inst_oms_analytic` /
    # `inst_tm_analytic`) parameterises the noise by LINEAR amplitudes exactly as
    # Model A does, but its specs are UNIFORM, so the rule above would start them
    # at 0 = NO NOISE. Their natural reference is the LISA mission-spec FIDUCIAL
    # (a_oms = 15, a_tm = 3), which is the same physical point a spline
    # coefficient of 0 denotes.
    _ANALYTIC_AMP_REFERENCE = {
        "inst_oms_analytic": float(LISA_OMS_FIDUCIAL_LINEAR),
        "inst_tm_analytic": float(LISA_TM_FIDUCIAL_LINEAR),
    }

    def _natural_reference(s: Any) -> float:
        if getattr(s, "prior", "uniform") in ("normal", "truncnormal", "truncated_normal"):
            return float(getattr(s, "loc", 0.0))
        grp = str(getattr(s, "group", ""))
        if grp in _ANALYTIC_AMP_REFERENCE:
            return _ANALYTIC_AMP_REFERENCE[grp]
        return 0.0

    theta = np.array([_natural_reference(s) for s in schema.specs], dtype=np.float64)

    #: An amplitude this far below the band's noise contributes < 1e-40 relative,
    #: i.e. exactly nothing in float64, without introducing a special code path.
    _OFF_LOG10_AMPLITUDE = -99.0

    def _set(name: str, value: float) -> None:
        if name in names:
            theta[names.index(name)] = float(value)

    gal_on = "galaxy" in comps
    gal = dict(GALAXY_WHITENING_REFERENCE)
    gal.update({k: float(v) for k, v in (vals.get("galaxy") or {}).items()})
    _set("log_Agal", gal["log_A"] if gal_on else _OFF_LOG10_AMPLITUDE)
    _set("log_fr1", gal["log_fr1"])
    _set("log_frk", gal["log_frk"])

    cosmo_on = "cosmo" in comps
    cos = {"log10_omega": -10.5, "n_t": 0.0}
    cos.update({k: float(v) for k, v in (vals.get("cosmo") or {}).items()})
    _set("log10_omega_cosmo", cos["log10_omega"] if cosmo_on else _OFF_LOG10_AMPLITUDE)
    _set("n_t_cosmo", cos["n_t"])

    for k, v in (vals.get("noise") or {}).items():
        _set(str(k), float(v))

    provenance = {
        "components": list(comps),
        "galaxy": gal if gal_on else None,
        "cosmo": cos if cosmo_on else None,
        "theta_ref": theta.tolist(),
        "theta_names": names,
    }
    return theta, provenance


def compute_reference_C_whitening_coarse(
    models: Any,
    metadata: Any,
    schema: Any,
) -> tuple[np.ndarray, dict]:
    """`(n_cg, 3, 3)` whitening reference covariance over the requested components.

    Sibling of `compute_reference_C_noise_coarse`, which it returns directly for
    the defaults (`whitening_components == ("noise",)`, no `whitening_values`;
    pinned by `tests/test_whitening_components.py`): the OMS+TM models on the
    fine grid at theta=0, coarse-grained.

    With `galaxy` (and/or `cosmo`) in the component list, or explicit values,
    the fine-grid covariance comes from `noise.compute_total_covariance` at the
    reference theta (`whitening_reference_theta`), so the galactic and
    cosmological response enter through exactly the assembler the simulator
    uses.
    """
    from .coarse_grain import coarse_grain_linear
    from .noise import compute_total_covariance
    from .noise import precompute_signal_response

    pp = metadata.preprocessing
    comps = tuple(pp.whitening_components)
    theta_ref, provenance = whitening_reference_theta(metadata, schema)

    if tuple(sorted(comps)) == ("noise",) and not (pp.whitening_values or {}):
        # Noise-only default: never route it through the total-covariance
        # builder, so whiteners built from it are reproduced bit for bit.
        out = compute_reference_C_noise_coarse(models, metadata.freq, metadata.channels)
        provenance["path"] = "legacy_noise_only"
        return out, provenance

    signal_response_ref, galaxy_psd_ref = precompute_signal_response(models)
    cov_fine = np.asarray(
        compute_total_covariance(
            models, theta_ref, signal_response_ref, galaxy_psd_ref, schema,
            alpha=metadata.galaxy.alpha, fr2=metadata.galaxy.fr2,
            cosmo_f_ref=metadata.cosmo.f_ref, jax_mode=False,
        )
    )
    cg_freqs = metadata.freq.coarse_freqs()
    fine_freqs = np.asarray(models.freqs)
    out = np.empty((cg_freqs.shape[0], 3, 3), dtype=np.complex128)
    for i in range(3):
        for j in range(3):
            re = coarse_grain_linear(fine_freqs, np.real(cov_fine[:, i, j]), cg_freqs)
            im = coarse_grain_linear(fine_freqs, np.imag(cov_fine[:, i, j]), cg_freqs)
            out[:, i, j] = re + 1j * im
    provenance["path"] = "total_covariance"
    return out, provenance


def save_reference_log_psd(path: str | Path, ref_log_psd: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, ref_log_psd.astype(np.float32))


def load_reference_log_psd(path: str | Path) -> np.ndarray:
    return np.asarray(np.load(path), dtype=np.float32)
