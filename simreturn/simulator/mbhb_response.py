"""MBHB response stages: polarisations -> 6 link responses -> frequency-domain TDI -> delta_z.

Stages 2 and 3 of the MBHB injection (stage 1, the waveform, is `mbhb_waveform`).
Two response tiers share one spectral back end:

* **tier A** (`exact_links`, default): the full time-domain one-way link response,
  carrying the Doppler modulation and the antenna-pattern rotation across the
  record, then one rfft per link, then the frequency-domain TDI contraction.
* **tier B** (`frozen_kernel`): skip the time domain entirely and use backgrounds'
  own single-link frequency kernel evaluated at ONE anchor epoch. Much cheaper.

WHY TDI IS DONE IN THE FREQUENCY DOMAIN (both tiers)
-----------------------------------------------------
1. Exactness: the ~8.3 s arm delays become exact `exp(-2 pi i f D)` factors instead
   of sub-sample interpolations on the record grid, where a Catmull-Rom kernel errs
   most at the ringdown.
2. Cost: the 16-term second-generation delay chain collapses to one `(3,6)` complex
   matvec per frequency bin. This is the single biggest memory saving available.
3. Consistency: `backgrounds.tdi.compute_tdi_tf` is ALREADY how the instrument
   noise and the galactic-foreground responses are built in this simulator, at the
   same `t0` and from the same `ltt` interpolants. Using it for the MBHB means the
   transient and the noise it rides on cannot disagree about the constellation
   geometry (the one-geometry rule of `noise.compute_total_covariance`, applied to
   a new source).

THE LINK-ORDER TRAP
-------------------
There are two incompatible six-link orderings in play:

    lisaconstants.indexing.LINKS   = [12, 23, 31, 13, 32, 21]
    backgrounds.tdi.mosa_order     = ['12','23','31','13','21','32']

They differ by a swap of the LAST TWO entries. `backgrounds.tdi` ships the
permutation for exactly this reason (`convert = [0,1,2,3,5,4]`), and
`backgrounds.core.StochasticPointSourceResponse.compute_tdi_kernel` builds its
single-link kernels in LINKS order and then applies `tdi_mat[..., convert]`.

We do the SAME: every per-link array in this module is in **LINKS order**, and the
TDI matrix is permuted with `convert` on the way in. That makes the MBHB response
provably consistent with the galactic-foreground response computed in the same
run. `assert_link_order()` guards it.

Getting this wrong swaps links 32 and 21 in the TDI combination, which does not
crash and does not look obviously wrong: it produces a plausible but incorrect
XYZ triplet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .mbhb_waveform import interp_uniform_cubic

#: Six one-way links in `lisaconstants.indexing.LINKS` order. `ij` means the photon
#: is RECEIVED at spacecraft `i` and EMITTED at spacecraft `j` (backgrounds'
#: convention: `receiver = int(str(link)[0])`, `emitter = int(str(link)[1])`).
LINK_ORDER: tuple[int, ...] = (12, 23, 31, 13, 32, 21)

#: `backgrounds.tdi.mosa_order`, the column order of `compute_tdi_tf`'s output.
MOSA_ORDER: tuple[int, ...] = (12, 23, 31, 13, 21, 32)

C_LIGHT_M_PER_S: float = 299792458.0


def receiver_groups() -> tuple[tuple[int, ...], ...]:
    """Link indices grouped by RECEIVING spacecraft, in LINK_ORDER.

    `((0, 3), (1, 5), (2, 4))` for the current order, i.e. links 12/13 are both
    received at spacecraft 1, 23/21 at 2, 31/32 at 3.

    DERIVED from `LINK_ORDER` with the same `int(str(link)[0])` rule that
    `build_orbital_quantities` uses to fill `position_receiver`, so the two cannot
    drift apart, and `assert_link_order()` guards `LINK_ORDER` itself. Never
    hardcode this tuple: the module docstring's LINK-ORDER TRAP applies here in
    full, and a wrong grouping produces a plausible, non-crashing, incorrect XYZ.
    """
    by_receiver: dict[int, list[int]] = {}
    for li, link in enumerate(LINK_ORDER):
        by_receiver.setdefault(int(str(link)[0]), []).append(li)
    return tuple(tuple(v) for v in by_receiver.values())


def receiver_dedup_is_exact(oq: OrbitalQuantities) -> bool:
    """True when links sharing a receiver really do share `position_receiver`.

    The precondition for `links_time_domain(..., dedup_receivers=True)`. It holds
    BY CONSTRUCTION for anything `build_orbital_quantities` produced (it evaluates
    the same `response.x/y/z[receiver]` interpolant at the same `t` for both links,
    so the rows are bit-identical), but `links_time_domain` accepts an
    `OrbitalQuantities` from anywhere, so this is checked rather than assumed.

    Cold path: a few MB of host comparison, once per run.
    """
    pos = np.asarray(oq.position_receiver)
    for grp in receiver_groups():
        for li in grp[1:]:
            if not np.array_equal(pos[:, grp[0], :], pos[:, li, :]):
                return False
    return True


def assert_link_order() -> None:
    """Fail loudly if either upstream ordering has changed under us."""
    from lisaconstants.indexing import LINKS
    import backgrounds.tdi as bg_tdi

    got_links = tuple(int(x) for x in LINKS)
    if got_links != LINK_ORDER:
        raise RuntimeError(
            f"lisaconstants.indexing.LINKS is {got_links}, expected {LINK_ORDER}. "
            "Every per-link array in mbhb_response.py assumes this order; a change "
            "silently permutes the TDI combination."
        )
    got_mosa = tuple(int(x) for x in bg_tdi.mosa_order)
    if got_mosa != MOSA_ORDER:
        raise RuntimeError(
            f"backgrounds.tdi.mosa_order is {got_mosa}, expected {MOSA_ORDER}. "
            "The `convert` permutation applied to compute_tdi_tf assumes it."
        )
    expect_convert = np.array([LINK_ORDER.index(m) for m in MOSA_ORDER])
    # `convert` maps mosa-order columns -> LINKS order, i.e. tdi[..., convert] is
    # indexed by LINKS. Cross-check against backgrounds' own array.
    got_convert = np.asarray(bg_tdi.convert)
    want = np.array([MOSA_ORDER.index(l) for l in LINK_ORDER])
    if not np.array_equal(got_convert, want):
        raise RuntimeError(
            f"backgrounds.tdi.convert is {got_convert.tolist()}, but mapping "
            f"mosa_order -> LINKS requires {want.tolist()}. Refusing to guess."
        )
    del expect_convert


# ---------------------------------------------------------------------------
# Cold path: orbital quantities on the record grid
# ---------------------------------------------------------------------------

@dataclass
class OrbitalQuantities:
    """Constellation geometry sampled on the record time grid, in LINK_ORDER.

    Built once per run from the SAME `backgrounds.core.Response` object the noise
    models use, so the MBHB, the instrument noise and the galactic foreground all
    see one constellation.

    Attributes:
        time_reception: `(n_t,)` absolute SSB reception times [s].
        time_emission: `(n_t, 6)` absolute SSB emission times [s]
            (`t_rec - ltt_link(t_rec)`).
        position_receiver: `(n_t, 6, 3)` receiver spacecraft positions [m].
        position_emitter: `(n_t, 6, 3)` emitter spacecraft positions [m].
        unit_link_vector: `(n_t, 6, 3)` unit vector from emitter to receiver.
    """

    time_reception: np.ndarray
    time_emission: np.ndarray
    position_receiver: np.ndarray
    position_emitter: np.ndarray
    unit_link_vector: np.ndarray

    def as_jax(self) -> "OrbitalQuantities":
        import jax.numpy as jnp

        return OrbitalQuantities(
            time_reception=jnp.asarray(self.time_reception),
            time_emission=jnp.asarray(self.time_emission),
            position_receiver=jnp.asarray(self.position_receiver),
            position_emitter=jnp.asarray(self.position_emitter),
            unit_link_vector=jnp.asarray(self.unit_link_vector),
        )


def build_orbital_quantities(
    response: Any,
    abs_times: np.ndarray,
) -> OrbitalQuantities:
    """Sample the constellation geometry on `abs_times` [s, absolute SSB].

    `response` is any `backgrounds.core.Response` (in practice
    `models.noise_tm`), which carries `.x/.y/.z` spacecraft-position interpolants
    keyed by spacecraft index and `.ltt` light-travel-time interpolants keyed by
    link. This is a direct transcription of the geometry half of
    `backgrounds.core.StochasticPointSourceResponse.compute_kernel`
    (core.py:291-317), so the two cannot drift apart.

    Cold path, numpy. `n_t` is the record length (1e5 at dt=10 s, T=1e6 s), so
    the arrays are `(1e5, 6, 3)` float64 = 14 MB each: fine to hold, and shared by
    every sample in the run.
    """
    t = np.asarray(abs_times, dtype=np.float64)
    n_t = t.shape[0]
    n_l = len(LINK_ORDER)

    t_emit = np.empty((n_t, n_l), dtype=np.float64)
    x_rec = np.empty((n_t, n_l, 3), dtype=np.float64)
    x_emit = np.empty((n_t, n_l, 3), dtype=np.float64)

    for li, link in enumerate(LINK_ORDER):
        receiver = int(str(link)[0])
        emitter = int(str(link)[1])
        # Emission time at the far spacecraft for a photon received at t.
        te = t - np.asarray(response.ltt[link](t), dtype=np.float64)
        t_emit[:, li] = te
        x_rec[:, li, 0] = response.x[receiver](t)
        x_rec[:, li, 1] = response.y[receiver](t)
        x_rec[:, li, 2] = response.z[receiver](t)
        x_emit[:, li, 0] = response.x[emitter](te)
        x_emit[:, li, 1] = response.y[emitter](te)
        x_emit[:, li, 2] = response.z[emitter](te)

    n_vec = x_rec - x_emit
    norm = np.linalg.norm(n_vec, axis=-1, keepdims=True)
    if not np.all(norm > 0.0):
        raise RuntimeError("degenerate link vector (zero length) in the orbit file")
    n_vec = n_vec / norm

    return OrbitalQuantities(
        time_reception=t,
        time_emission=t_emit,
        position_receiver=x_rec,
        position_emitter=x_emit,
        unit_link_vector=n_vec,
    )


def sky_basis(ra: Any, dec: Any) -> tuple[Any, Any, Any]:
    """`(khat, u, v)` for a source at `(ra, dec)`, JAX-traceable.

    IDENTICAL to `backgrounds.core.Response.set_position` (core.py:242-256) and to
    `jaxmbhb.jax_links._compute_doppler_shifts_jax`, which agree with each other:

        khat = -(cos d cos a, cos d sin a, sin d)     GW propagation direction
        u    =  (sin a, -cos a, 0)
        v    = -(sin d cos a, sin d sin a, -cos d)

    Taken from both sources rather than re-derived: a handedness slip here
    flips the sign of the cross-polarisation response, which is invisible in the
    auto-spectra and wrong in the cross-spectra.
    """
    import jax.numpy as jnp

    ca, sa = jnp.cos(ra), jnp.sin(ra)
    cd, sd = jnp.cos(dec), jnp.sin(dec)
    khat = jnp.stack([-cd * ca, -cd * sa, -sd])
    u = jnp.stack([sa, -ca, jnp.zeros_like(sa)])
    v = jnp.stack([-sd * ca, -sd * sa, cd])
    return khat, u, v


# ---------------------------------------------------------------------------
# Tier A: time-domain link response
# ---------------------------------------------------------------------------

def links_time_domain(
    hp_src: Any,
    hc_src: Any,
    t0_src: Any,
    dt: float,
    ra: Any,
    dec: Any,
    oq: OrbitalQuantities,
    links_axis: int = -1,
    dedup_receivers: bool = False,
) -> Any:
    """`(n_t, 6)` one-way fractional-frequency link responses, LINK_ORDER.

    With `links_axis=0` the result is `(6, n_t)` instead, TIME-MAJOR PER LINK.
    Same numbers, different layout: `delta_z_from_links` then rffts along the
    MINOR axis instead of a strided middle one, so XLA does not materialise full
    transposes of the multi-GB link array (and of the output) around the
    transform. That saves memory traffic, not wall-clock time; do not cite it as
    a speed-up. The default `-1` keeps the original layout.

    `dedup_receivers=True` computes the RECEPTION-side interpolation once per
    receiving spacecraft (3) instead of once per link (6). `t_rec_sun` is
    `time_reception - (x_rec . khat)/c` and `x_rec` depends only on which
    spacecraft receives, so `h(t_rec)` is literally the same array for the two
    links that share one: 6 of the 24 cubic interpolations in this function
    recompute a value already in hand. It is an EXACT saving, not an
    approximation, but only while the `position_receiver` rows really do agree,
    so it is off by default and the caller must have checked
    `receiver_dedup_is_exact(oq)` first.

    Physics (`backgrounds.core.compute_kernel`, and its time-domain equivalent in
    `jaxmbhb.jax_links._compute_links_scan`):

        y_l(t) = [E+_l (h+(t_em,sun) - h+(t_rec,sun))
                + Ex_l (hx(t_em,sun) - hx(t_rec,sun))] / [2 (1 - k.n_l)]

    with the SSB-projected times `t_sun = t - (x . khat)/c`, and
    `E+ = (n.u)^2 - (n.v)^2`, `Ex = 2 (n.u)(n.v)`.

    `hp_src`/`hc_src` are uniform with origin `t0_src` and spacing `dt`. The
    projected times are absolute, so `t0_src` must be absolute too: the injector
    passes the record-grid polarisations of `mbhb_waveform.PhentaxPolarizations`
    (merger already placed at `t_merger`) with `t0_src` the absolute record start.

    The six links are accumulated in a PYTHON loop over a static index, following
    `jaxmbhb`'s `_compute_links_scan`: with `l` a compile-time constant XLA uses
    static slices (zero-copy) and can alias the output buffer in place, keeping
    intermediates at `(n_t,)` instead of `(n_t, 6)`. Under `vmap` that is roughly
    a 6x cut in peak memory, and it is what makes tier A affordable at all.
    """
    import jax.numpy as jnp

    khat, u, v = sky_basis(ra, dec)
    n_steps = hp_src.shape[0]
    umax = float(n_steps - 1)
    t_end = t0_src + umax * dt
    c = C_LIGHT_M_PER_S

    # Groups of links that share a RECEIVER, so the reception-side interpolation
    # is done once per group instead of once per link. With `dedup_receivers`
    # False each link is its own group and the work is exactly what it always was:
    # the ops are the same ops on the same inputs, only re-ordered, and
    # `test_receiver_dedup_is_bit_identical` pins both directions.
    groups = receiver_groups() if dedup_receivers else tuple(
        (li,) for li in range(len(LINK_ORDER))
    )

    cols: list[Any] = [None] * len(LINK_ORDER)
    for grp in groups:
        # -- reception side: a function of the RECEIVING spacecraft alone -----
        pos_r = oq.position_receiver[:, grp[0], :]
        t_rec_sun = oq.time_reception - (pos_r @ khat) / c
        hp_r = interp_uniform_cubic(hp_src, t_rec_sun, t0_src, dt, umax)
        hc_r = interp_uniform_cubic(hc_src, t_rec_sun, t0_src, dt, umax)
        # The interpolation CLAMPS outside the source grid, so mask to zero: a
        # clamped edge value held constant over the (long) out-of-range stretch
        # would inject a spurious DC step of size h(edge).
        in_r = (t_rec_sun >= t0_src) & (t_rec_sun <= t_end)
        hp_r = jnp.where(in_r, hp_r, 0.0)
        hc_r = jnp.where(in_r, hc_r, 0.0)

        for li in grp:
            # -- emission side: per link, the light travel time differs -------
            pos_e = oq.position_emitter[:, li, :]
            n_l = oq.unit_link_vector[:, li, :]
            t_emit_sun = oq.time_emission[:, li] - (pos_e @ khat) / c

            nu = n_l @ u
            nv = n_l @ v
            e_plus = nu * nu - nv * nv
            e_cross = 2.0 * nu * nv

            hp_e = interp_uniform_cubic(hp_src, t_emit_sun, t0_src, dt, umax)
            hc_e = interp_uniform_cubic(hc_src, t_emit_sun, t0_src, dt, umax)
            in_e = (t_emit_sun >= t0_src) & (t_emit_sun <= t_end)
            hp_e = jnp.where(in_e, hp_e, 0.0)
            hc_e = jnp.where(in_e, hc_e, 0.0)

            kdotn = n_l @ khat
            cols[li] = (
                0.5 * (e_plus * (hp_e - hp_r) + e_cross * (hc_e - hc_r))
                / (1.0 - kdotn)
            )

    return jnp.stack(cols, axis=int(links_axis))


# ---------------------------------------------------------------------------
# Tier B: frozen single-link frequency kernel
# ---------------------------------------------------------------------------

def frozen_link_kernel(
    freqs: Any,
    ra: Any,
    dec: Any,
    t_anchor_index: Any,
    oq: OrbitalQuantities,
) -> tuple[Any, Any]:
    """`(6, nf)` single-link kernels `(g_plus, g_cross)` at ONE anchor epoch.

    Direct JAX transcription of `backgrounds.core.Response.compute_kernel` with
    `t_shift=False` and a single time sample:

        g_l(f) = exp(2 pi i f dt_emit) - exp(2 pi i f dt_rec)
        dt_emit = t_emit,sun - t,   dt_rec = t_rec,sun - t
        g_plus  = g_l * xi_plus_l  / (2 (1 - k.n_l))
        g_cross = g_l * xi_cross_l / (2 (1 - k.n_l))

    so that `y~_l(f) = g_plus_l(f) h~+(f) + g_cross_l(f) h~x(f)`.

    `t_anchor_index` selects the record sample whose geometry is frozen. It MUST
    be the merger sample, not the record centre. The SSB projection `(x.khat)/c`
    drifts by up to ~100 s over a 1e6 s record (orbital speed ~30 km/s), i.e.
    `2 pi f dt` of order a radian at 1e-3 Hz if anchored at the record centre.
    Anchored at merger, the chirp's anti-correlation between frequency and
    time-from-merger keeps the error small across the whole signal.

    Still an approximation: it drops the antenna-pattern amplitude modulation over
    the record (the constellation rotates ~1 deg per day). The tiers agree on a
    frozen constellation (`tests/test_mbhb_response.py`); the mismatch on a moving
    one must be measured before this tier is used in production.
    """
    import jax.numpy as jnp

    khat, u, v = sky_basis(ra, dec)
    c = C_LIGHT_M_PER_S
    i = t_anchor_index

    t = oq.time_reception[i]
    pos_r = oq.position_receiver[i]          # (6, 3)
    pos_e = oq.position_emitter[i]           # (6, 3)
    n_l = oq.unit_link_vector[i]             # (6, 3)
    t_em = oq.time_emission[i]               # (6,)

    dt_rec = (t - (pos_r @ khat) / c) - t    # (6,)
    dt_em = (t_em - (pos_e @ khat) / c) - t  # (6,)

    nu = n_l @ u
    nv = n_l @ v
    xi_plus = nu * nu - nv * nv
    xi_cross = 2.0 * nu * nv
    denom = 2.0 * (1.0 - n_l @ khat)         # (6,)

    two_pi_f = 2.0j * jnp.pi * jnp.asarray(freqs)[None, :]   # (1, nf)
    g = jnp.exp(two_pi_f * dt_em[:, None]) - jnp.exp(two_pi_f * dt_rec[:, None])
    return (
        g * (xi_plus / denom)[:, None],
        g * (xi_cross / denom)[:, None],
    )


# ---------------------------------------------------------------------------
# Stage 3: the chunked spectral back end
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChunkSpectralSpec:
    """How the record time series is turned into per-chunk Fourier increments.

    Deliberately generic in `n_chunks` so the SEGMENTED layout is the same code
    path with a different descriptor, not a rewrite: explicit MBHB parameter
    estimation stays compatible with segmented data, whose per-chunk phases carry
    time information. (Only `n_chunks = 1` is wired: `validate_mbhb` keeps MBHB
    runs unsegmented.)

        n_chunks = 1      -> single-chunk run: one rfft over the whole record
        n_chunks = n_seg  -> segmented: n_seg independent chunk Fourier grids

    The band slice `[k_min, k_max]` is in units of the CHUNK's own Fourier
    resolution `1/T_chunk`, matching `core.segment_grid.chunk_fourier_grid`, so on
    a `hybrid_fourier` grid the slice lands exactly on the simulator's fine grid
    with no interpolation.
    """

    n_chunks: int
    samples_per_chunk: int
    dt_seconds: float
    k_min: int
    k_max: int

    @property
    def t_chunk_seconds(self) -> float:
        return self.samples_per_chunk * self.dt_seconds

    @property
    def df_hz(self) -> float:
        return 1.0 / self.t_chunk_seconds

    @property
    def n_fine(self) -> int:
        return self.k_max - self.k_min + 1

    @property
    def n_samples_total(self) -> int:
        return self.n_chunks * self.samples_per_chunk

    def fine_freqs(self) -> np.ndarray:
        return np.arange(self.k_min, self.k_max + 1, dtype=np.float64) * self.df_hz

    def validate(self) -> None:
        if self.k_min < 1:
            raise ValueError(
                f"k_min={self.k_min} < 1: DC is not a usable bin and the simulator's "
                "fine grid never includes it."
            )
        n_ny = self.samples_per_chunk // 2
        if self.k_max > n_ny:
            raise ValueError(
                f"k_max={self.k_max} exceeds the chunk Nyquist index {n_ny} "
                f"(samples_per_chunk={self.samples_per_chunk}, dt={self.dt_seconds}). "
                f"The MBHB time grid cannot represent {self.k_max * self.df_hz:.4g} Hz; "
                f"lower mbhb.dt_seconds to at most "
                f"{0.5 / (self.k_max * self.df_hz):.4g} s."
            )

    @classmethod
    def from_metadata(cls, metadata: Any, dt_seconds: float) -> "ChunkSpectralSpec":
        """Build the descriptor from a `SimulationMetadata` plus the MBHB `dt`.

        Requires `freq.cg_scheme == 'hybrid_fourier'`: only then is the simulator's
        fine grid the chunk's own Fourier grid, which is what makes the rfft band
        slice exact. On a geomspace grid there is no correct mapping (its fine-bin
        density departs from the Fourier density by large factors at both ends of
        the band), so we refuse rather than approximate.
        """
        freq = metadata.freq
        if not freq.is_segmented_grid:
            raise ValueError(
                "MBHB injection requires freq.cg_scheme='hybrid_fourier'. The legacy "
                f"'{freq.cg_scheme}' scheme uses a GEOMSPACE fine grid whose bin "
                "density is 42x the physical Fourier density at 1e-4 Hz and 7x too "
                "sparse at 2.9e-2 Hz, so a deterministic transient injected on it "
                "would have its matched-filter SNR misallocated across the band by "
                "those factors."
            )
        part = freq.hybrid_partition()
        t_chunk = float(freq.t_obs_seconds)
        n_per_chunk = t_chunk / float(dt_seconds)
        if abs(n_per_chunk - round(n_per_chunk)) > 1e-9:
            raise ValueError(
                f"mbhb.dt_seconds={dt_seconds!r} does not divide the chunk length "
                f"{t_chunk!r} s into a whole number of samples ({n_per_chunk!r})."
            )
        spec = cls(
            n_chunks=int(metadata.segments.n_seg),
            samples_per_chunk=int(round(n_per_chunk)),
            dt_seconds=float(dt_seconds),
            k_min=int(part.k_min),
            k_max=int(part.k_max),
        )
        spec.validate()
        if spec.n_fine != part.n_fine:
            raise RuntimeError(
                f"band slice gives {spec.n_fine} bins but the partition has "
                f"{part.n_fine}; the two must agree exactly."
            )
        return spec


def tdi_transfer_links_to_xyz(
    freqs: np.ndarray,
    response: Any,
    t0_seconds: float,
    tdi_gen: str = "2.0",
) -> np.ndarray:
    """`(nf, 3, 6)` TDI transfer from one-way link measurements to XYZ, LINK_ORDER.

    Wraps `backgrounds.tdi.compute_tdi_tf` and applies the `convert` permutation so
    the column order is LINK_ORDER rather than `mosa_order`. This mirrors
    `backgrounds.core.StochasticPointSourceResponse.compute_tdi_kernel` exactly
    (which does `tdi_mat = tdi_mat[..., convert]` for the same reason), so the MBHB
    and the galactic foreground share one TDI convention.

    Cold path, numpy. Evaluated at the scalar epoch `t0_seconds`, which must be
    `models.t0_seconds` (already carrying the `_BACKGROUNDS_T0_OFFSET_SECONDS`
    shift) so the MBHB TDI sits at the same epoch as the noise TDI.
    """
    from backgrounds import tdi as bg_tdi

    assert_link_order()
    freqs = np.asarray(freqs, dtype=np.float64)
    mat = np.asarray(
        bg_tdi.compute_tdi_tf(freqs, response.ltt, float(t0_seconds), gen=str(tdi_gen))
    )
    if mat.shape != (freqs.shape[0], 3, 6):
        raise RuntimeError(
            f"compute_tdi_tf returned {mat.shape}, expected {(freqs.shape[0], 3, 6)} "
            "— backgrounds API change?"
        )
    return np.ascontiguousarray(mat[..., np.asarray(bg_tdi.convert)]).astype(
        np.complex128
    )


def delta_z_from_links(
    ys: Any,
    spec: ChunkSpectralSpec,
    tdi_tf: Any,
    links_axis: int = -1,
) -> Any:
    """`(n_chunks, 3, n_fine)` Fourier increment from `(n_samples_total, 6)` links.

    `links_axis=0` takes `(6, n_samples_total)` instead and rffts along the minor
    axis, which removes the two transposes XLA otherwise wraps around the strided
    transform (see `links_time_domain`). The two layouts are
    the same transform of the same numbers; they can differ in the last bits
    because the FFT plan differs, exactly like any other fusion change.

    NORMALISATION CONTRACT (read before changing anything here):

        delta_z(f_k) = sqrt(2 / T_chunk) * dt * rfft(y)[k]

    The simulator's noise draw `z` satisfies `<z_i z_j*> = C_ij(f)` with `C` a
    ONE-SIDED cross-PSD in backgrounds' own periodogram convention
    (`backgrounds/psd.py:178`: `x_tf = fft(wd*x) * sqrt(2/(k2*fs))`, which for a
    boxcar window reduces to `rfft(x) * dt * sqrt(2/T)`). A deterministic transient
    on the SAME footing must therefore enter with exactly this factor.

    This is `sqrt(2)` ABOVE the convention in `simulator/glitch.py`, which uses
    `X(f)/sqrt(t_obs)` and is documented there as deliberately 1/sqrt(2) low (the
    offset is folded into the glitch `log_dv` prior so existing glitch shards stay
    reproducible). The MBHB has no such constraint, and folding an amplitude offset
    into a DISTANCE prior would be actively misleading, so it uses the correct
    factor. The two conventions coexisting is intentional; `validate_mbhb` forbids
    enabling both sources in one run so they can never be compared implicitly.
    """
    import jax.numpy as jnp

    ys = jnp.asarray(ys)
    link_major = int(links_axis) == 0
    n_l, n_tot = (ys.shape[-2], ys.shape[-1]) if link_major \
        else (ys.shape[-1], ys.shape[-2])
    if n_l != 6:
        raise ValueError(f"expected 6 links, got {n_l}")
    if n_tot != spec.n_samples_total:
        raise ValueError(
            f"links have {n_tot} samples but the spec expects "
            f"{spec.n_samples_total} ({spec.n_chunks} x {spec.samples_per_chunk})"
        )

    scale = np.sqrt(2.0 / spec.t_chunk_seconds) * spec.dt_seconds
    if link_major:
        # (6, n_chunks, samples_per_chunk) -> rfft along the MINOR axis, no transpose
        chunked = ys.reshape(6, spec.n_chunks, spec.samples_per_chunk)
        spectra = jnp.fft.rfft(chunked, axis=-1)[..., spec.k_min : spec.k_max + 1]
        # (6, n_chunks, nf) x (nf, 3, 6) -> (n_chunks, 3, nf)
        return scale * jnp.einsum("lcf,fkl->ckf", spectra, jnp.asarray(tdi_tf))

    # (n_chunks, samples_per_chunk, 6) -> rfft along the sample axis
    chunked = ys.reshape(spec.n_chunks, spec.samples_per_chunk, 6)
    spectra = jnp.fft.rfft(chunked, axis=1)[:, spec.k_min : spec.k_max + 1, :]
    # (n_chunks, nf, 6) x (nf, 3, 6) -> (n_chunks, 3, nf)
    return scale * jnp.einsum("cfl,fkl->ckf", spectra, jnp.asarray(tdi_tf))


def delta_z_from_polarizations_frozen(
    hp: Any,
    hc: Any,
    spec: ChunkSpectralSpec,
    tdi_tf: Any,
    ra: Any,
    dec: Any,
    t_anchor_index: Any,
    oq: OrbitalQuantities,
) -> Any:
    """Tier B: `(n_chunks, 3, n_fine)` straight from record-grid polarisations.

    Same normalisation contract as `delta_z_from_links`. The frozen kernel is
    evaluated on each chunk's own Fourier frequencies.
    """
    import jax.numpy as jnp

    hp = jnp.asarray(hp)
    hc = jnp.asarray(hc)
    if hp.shape[-1] != spec.n_samples_total:
        raise ValueError(
            f"polarisations have {hp.shape[-1]} samples but the spec expects "
            f"{spec.n_samples_total}"
        )
    hp_c = hp.reshape(spec.n_chunks, spec.samples_per_chunk)
    hc_c = hc.reshape(spec.n_chunks, spec.samples_per_chunk)
    sl = slice(spec.k_min, spec.k_max + 1)
    hp_f = jnp.fft.rfft(hp_c, axis=1)[:, sl]        # (n_chunks, nf)
    hc_f = jnp.fft.rfft(hc_c, axis=1)[:, sl]

    g_plus, g_cross = frozen_link_kernel(
        jnp.asarray(spec.fine_freqs()), ra, dec, t_anchor_index, oq
    )                                               # (6, nf) each
    # link spectra: (n_chunks, 6, nf)
    ys_f = hp_f[:, None, :] * g_plus[None, :, :] + hc_f[:, None, :] * g_cross[None, :, :]
    scale = np.sqrt(2.0 / spec.t_chunk_seconds) * spec.dt_seconds
    return scale * jnp.einsum("clf,fkl->ckf", ys_f, jnp.asarray(tdi_tf))
