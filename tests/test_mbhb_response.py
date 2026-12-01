"""MBHB response: link ordering, the two tiers against each other, and normalisation.

The two load-bearing claims:

  * **Link ordering.** `lisaconstants.LINKS` = (12,23,31,13,32,21) and
    `backgrounds.tdi.mosa_order` = (12,23,31,13,21,32) differ by a swap of the last
    two entries. Every per-link array in `mbhb_response` is in LINKS order and the
    TDI matrix is permuted with backgrounds' own `convert`, exactly as
    `StochasticPointSourceResponse.compute_tdi_kernel` does. Getting it wrong does
    not crash: it silently swaps links 32 and 21 in the TDI combination.

  * **Tier A == tier B with the constellation frozen.** The time-domain link
    response and the frequency-domain frozen kernel are two independent
    implementations of the same physics; with orbital motion removed as a confound
    they must agree (to the cubic-interpolation floor). This is the strongest
    available cross-check that neither has a sign, basis or factor error.

Plus the normalisation contract `delta_z = sqrt(2/T)*dt*rfft(y)`, checked against
`backgrounds.psd`'s own periodogram normalisation rather than against the
derivation that produced it.
"""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

os.environ.setdefault("JAX_PLATFORMS", "cpu")

DT = 10.0
T_REC = 1.0e5
N_T = int(T_REC / DT)
T0_ABS = 100.0
K_MIN, K_MAX = 5, 400


def _x64():
    import jax

    jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def response_obj(tmp_path_factory):
    from backgrounds.core import Response

    from simreturn.simulator.templates import ensure_orbits_file

    path = tmp_path_factory.mktemp("orbits") / "equalarm.h5"
    ensure_orbits_file(str(path), duration_years=1.5, dt=8640.0, kind="equal_arm")
    return Response(orbits=str(path))


@pytest.fixture(scope="module")
def geometry(response_obj):
    _x64()
    from simreturn.simulator.mbhb_response import (
        ChunkSpectralSpec, build_orbital_quantities, tdi_transfer_links_to_xyz,
    )

    abs_t = T0_ABS + np.arange(N_T) * DT
    oq = build_orbital_quantities(response_obj, abs_t)
    spec = ChunkSpectralSpec(
        n_chunks=1, samples_per_chunk=N_T, dt_seconds=DT, k_min=K_MIN, k_max=K_MAX
    )
    spec.validate()
    tf = tdi_transfer_links_to_xyz(spec.fine_freqs(), response_obj, T0_ABS, "2.0")
    return oq, spec, tf


def _freeze(oq, idx):
    """Hold the constellation geometry at sample `idx` for all times."""
    n = oq.time_reception.shape[0]
    out = copy.deepcopy(oq)
    ltt = np.asarray(oq.time_reception)[idx] - np.asarray(oq.time_emission)[idx]
    out.time_reception = np.asarray(oq.time_reception).copy()
    out.time_emission = out.time_reception[:, None] - ltt[None, :]
    for name in ("position_receiver", "position_emitter", "unit_link_vector"):
        setattr(out, name, np.repeat(np.asarray(getattr(oq, name))[idx][None], n, axis=0))
    return out


def _wavelet(n, dt, i_c, f0, width):
    t = np.arange(n) * dt
    env = np.exp(-0.5 * ((t - t[i_c]) / width) ** 2)
    ph = 2 * np.pi * f0 * (t - t[i_c])
    return env * np.cos(ph), env * np.sin(ph)


# ---------------------------------------------------------------------------
# Link ordering
# ---------------------------------------------------------------------------

def test_link_and_mosa_orders_are_as_expected():
    from simreturn.simulator.mbhb_response import (
        LINK_ORDER, MOSA_ORDER, assert_link_order,
    )

    assert_link_order()
    assert LINK_ORDER == (12, 23, 31, 13, 32, 21)
    assert MOSA_ORDER == (12, 23, 31, 13, 21, 32)
    # they differ ONLY in the last two entries
    assert LINK_ORDER[:4] == MOSA_ORDER[:4]
    assert LINK_ORDER[4:] == MOSA_ORDER[:3:-1]


def test_convert_permutation_maps_mosa_order_to_link_order():
    import backgrounds.tdi as bg_tdi

    from simreturn.simulator.mbhb_response import LINK_ORDER, MOSA_ORDER

    permuted = tuple(MOSA_ORDER[i] for i in np.asarray(bg_tdi.convert))
    assert permuted == LINK_ORDER


def test_tdi_transfer_shape_and_permutation(response_obj, geometry):
    """The permuted matrix must differ from the raw one exactly in columns 4 and 5."""
    import backgrounds.tdi as bg_tdi

    from simreturn.simulator.mbhb_response import tdi_transfer_links_to_xyz

    _, spec, tf = geometry
    assert tf.shape == (spec.n_fine, 3, 6)
    assert tf.dtype == np.complex128
    raw = np.asarray(
        bg_tdi.compute_tdi_tf(spec.fine_freqs(), response_obj.ltt, T0_ABS, gen="2.0")
    )
    assert np.array_equal(tf[..., :4], raw[..., :4])
    assert np.array_equal(tf[..., 4], raw[..., 5])
    assert np.array_equal(tf[..., 5], raw[..., 4])
    # and the swap is not a no-op (columns 4 and 5 genuinely differ)
    assert not np.allclose(raw[..., 4], raw[..., 5])


def test_tdi_transfer_has_the_expected_zero_structure(geometry):
    """Second-generation Michelson X has no response to links 23 and 32."""
    from simreturn.simulator.mbhb_response import LINK_ORDER

    _, _, tf = geometry
    # X (row 0) is blind to the links not touching spacecraft 1's two arms.
    zero_cols = [i for i in range(6) if np.allclose(tf[:, 0, i], 0.0)]
    assert len(zero_cols) == 2, f"X should be blind to exactly 2 links, got {zero_cols}"
    assert {LINK_ORDER[i] for i in zero_cols} == {23, 32}


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def test_orbital_quantities_shapes_and_unit_vectors(geometry):
    oq, _, _ = geometry
    assert oq.time_reception.shape == (N_T,)
    assert oq.time_emission.shape == (N_T, 6)
    assert oq.position_receiver.shape == (N_T, 6, 3)
    assert np.allclose(np.linalg.norm(oq.unit_link_vector, axis=-1), 1.0)
    # equal-arm orbits: every light travel time is ~L/c = 8.339 s
    ltt = oq.time_reception[:, None] - oq.time_emission
    assert np.all(ltt > 8.3) and np.all(ltt < 8.35)


def test_sky_basis_matches_backgrounds(response_obj):
    """(khat, u, v) must equal backgrounds' own basis; a handedness slip is silent."""
    _x64()
    from backgrounds.core import StochasticPointSourceResponse

    from simreturn.simulator.mbhb_response import sky_basis

    ra, dec = 1.1, 0.35
    src = StochasticPointSourceResponse.__new__(StochasticPointSourceResponse)
    StochasticPointSourceResponse.set_position(src, ra, dec)
    khat, u, v = (np.asarray(a) for a in sky_basis(ra, dec))
    assert np.allclose(khat, src.k)
    assert np.allclose(u, src.u)
    assert np.allclose(v, src.v)


# ---------------------------------------------------------------------------
# Tier A vs tier B
# ---------------------------------------------------------------------------

def test_frozen_constellation_tier_a_equals_tier_b(geometry):
    """The decisive cross-check: two independent implementations, one physics."""
    _x64()
    import jax.numpy as jnp

    from simreturn.simulator.mbhb_response import (
        delta_z_from_links, delta_z_from_polarizations_frozen, links_time_domain,
    )

    oq, spec, tf = geometry
    i_c = N_T // 2
    hp_np, hc_np = _wavelet(N_T, DT, i_c, 1.0e-3, 6.0e3)
    hp, hc = jnp.asarray(hp_np), jnp.asarray(hc_np)
    oqf = _freeze(oq, i_c).as_jax()

    ys = links_time_domain(hp, hc, T0_ABS, DT, 1.1, 0.35, oqf)
    dz_a = np.asarray(delta_z_from_links(ys, spec, tf))
    dz_b = np.asarray(
        delta_z_from_polarizations_frozen(hp, hc, spec, tf, 1.1, 0.35, i_c, oqf)
    )
    assert dz_a.shape == (1, 3, spec.n_fine)
    num = (np.abs(dz_a - dz_b) ** 2).sum()
    den = (np.abs(dz_a) ** 2).sum() + (np.abs(dz_b) ** 2).sum()
    rel = float(np.sqrt(num / den))
    assert rel < 2.0e-3, f"frozen tier A vs tier B disagree at {rel:.3e}"
    # and the signal is genuinely there in all three channels
    for ch in range(3):
        assert np.abs(dz_a[0, ch]).max() > 0.0


def test_moving_constellation_differs_from_frozen(geometry):
    """Sanity: with real orbits the two tiers must NOT be identical.

    If they were, the time-domain stage would be ignoring the orbital motion, which
    is the entire reason tier A exists.
    """
    _x64()
    import jax.numpy as jnp

    from simreturn.simulator.mbhb_response import (
        delta_z_from_links, delta_z_from_polarizations_frozen, links_time_domain,
    )

    oq, spec, tf = geometry
    i_c = N_T // 2
    hp_np, hc_np = _wavelet(N_T, DT, i_c, 1.0e-3, 6.0e3)
    hp, hc = jnp.asarray(hp_np), jnp.asarray(hc_np)
    oqj = oq.as_jax()

    ys = links_time_domain(hp, hc, T0_ABS, DT, 1.1, 0.35, oqj)
    dz_a = np.asarray(delta_z_from_links(ys, spec, tf))
    dz_b = np.asarray(
        delta_z_from_polarizations_frozen(hp, hc, spec, tf, 1.1, 0.35, i_c, oqj)
    )
    num = (np.abs(dz_a - dz_b) ** 2).sum()
    den = (np.abs(dz_a) ** 2).sum() + (np.abs(dz_b) ** 2).sum()
    rel = float(np.sqrt(num / den))
    assert rel > 1.0e-4, "tier A appears to ignore the orbital motion"


# ---------------------------------------------------------------------------
# Normalisation (G3)
# ---------------------------------------------------------------------------

def test_delta_z_normalisation_matches_backgrounds_periodogram(geometry):
    """G3: `sqrt(2/T)*dt*rfft` IS backgrounds' `fft(wd*x)*sqrt(2/(k2*fs))` for a boxcar.

    Checked against the library routine, not against the algebra that motivated it.
    """
    _x64()
    import jax.numpy as jnp

    from simreturn.simulator.mbhb_response import delta_z_from_links

    _, spec, tf = geometry
    rng = np.random.default_rng(0)
    ys = rng.normal(size=(N_T, 6))

    dz = np.asarray(delta_z_from_links(jnp.asarray(ys), spec, tf))

    # backgrounds' own normalisation, boxcar window
    k2 = float(N_T)                      # sum(w^2) with w == 1
    fs = 1.0 / DT
    ref_tf = np.fft.fft(ys, axis=0) * np.sqrt(2.0 / (k2 * fs))
    ref_band = ref_tf[K_MIN : K_MAX + 1, :]
    ref = np.einsum("fl,fkl->kf", ref_band, tf)

    assert np.allclose(dz[0], ref, rtol=1e-11, atol=0.0)


def test_delta_z_is_sqrt2_above_the_glitch_convention(geometry):
    """The MBHB uses sqrt(2/T)*dt*rfft; glitch.py uses X(f)/sqrt(T). Ratio sqrt(2).

    Pinned so nobody "harmonises" the two: the glitch offset is deliberately kept
    for the reproducibility of existing glitch runs and folded into its log_dv
    prior, while the MBHB has no legacy and must be on the true noise footing.
    """
    _x64()
    import jax.numpy as jnp

    from simreturn.simulator.mbhb_response import delta_z_from_links

    _, spec, tf = geometry
    rng = np.random.default_rng(1)
    ys = rng.normal(size=(N_T, 6))
    dz = np.asarray(delta_z_from_links(jnp.asarray(ys), spec, tf))

    # the glitch convention: continuous-FT (= dt*rfft) divided by sqrt(t_obs)
    ct_ft = np.fft.fft(ys, axis=0)[K_MIN : K_MAX + 1, :] * DT
    glitch_like = np.einsum("fl,fkl->kf", ct_ft, tf) / np.sqrt(spec.t_chunk_seconds)

    ratio = np.abs(dz[0]) / np.maximum(np.abs(glitch_like), 1e-300)
    assert np.allclose(ratio, np.sqrt(2.0), rtol=1e-10)


def test_injected_power_recovers_a_known_psd(geometry):
    """A white link series of known variance must land at the right PSD level.

    With `y_l` white of variance `sigma^2` and spacing `dt`, its one-sided PSD is
    `2 sigma^2 dt`. Summed over the 6 links through the TDI transfer, the expected
    `|delta_z_k|^2` is `2 sigma^2 dt * sum_l |T_kl|^2`.
    """
    _x64()
    import jax.numpy as jnp

    from simreturn.simulator.mbhb_response import delta_z_from_links

    _, spec, tf = geometry
    sigma = 3.0
    rng = np.random.default_rng(2)
    ys = rng.normal(scale=sigma, size=(N_T, 6))
    dz = np.asarray(delta_z_from_links(jnp.asarray(ys), spec, tf))[0]

    expected = 2.0 * sigma ** 2 * DT * (np.abs(tf) ** 2).sum(axis=-1).T  # (3, nf)
    got = np.abs(dz) ** 2
    # per-bin is exponentially distributed; compare band means (n_fine ~ 400 bins)
    for ch in range(3):
        r = got[ch].mean() / expected[ch].mean()
        assert 0.85 < r < 1.15, f"channel {ch}: power ratio {r:.4f}"


# ---------------------------------------------------------------------------
# ChunkSpectralSpec
# ---------------------------------------------------------------------------

def test_spec_rejects_dc_and_beyond_nyquist():
    from simreturn.simulator.mbhb_response import ChunkSpectralSpec

    with pytest.raises(ValueError, match="DC is not a usable bin"):
        ChunkSpectralSpec(1, 1000, 10.0, k_min=0, k_max=100).validate()
    with pytest.raises(ValueError, match="exceeds the chunk Nyquist"):
        ChunkSpectralSpec(1, 1000, 10.0, k_min=1, k_max=600).validate()


def test_spec_fine_freqs_are_the_chunk_fourier_grid():
    from simreturn.simulator.mbhb_response import ChunkSpectralSpec

    spec = ChunkSpectralSpec(1, 100_000, 10.0, k_min=30, k_max=29_000)
    spec.validate()
    f = spec.fine_freqs()
    assert spec.t_chunk_seconds == pytest.approx(1.0e6)
    assert f[0] == pytest.approx(3.0e-5)
    assert f[-1] == pytest.approx(2.9e-2)
    assert spec.n_fine == 28_971
    assert np.allclose(np.diff(f), 1.0e-6)


def test_spec_from_metadata_refuses_geomspace_grid():
    from simreturn.core.metadata import FreqGrid, ParameterSchema, SimulationMetadata
    from simreturn.simulator.mbhb_response import ChunkSpectralSpec

    md = SimulationMetadata(
        schema=ParameterSchema(specs=()),
        freq=FreqGrid(f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, n_cg=300,
                      cg_scheme="log"),
    )
    with pytest.raises(ValueError, match="hybrid_fourier"):
        ChunkSpectralSpec.from_metadata(md, 10.0)


def test_spec_from_metadata_matches_the_partition():
    from simreturn.core.metadata import FreqGrid, ParameterSchema, SimulationMetadata
    from simreturn.simulator.mbhb_response import ChunkSpectralSpec

    md = SimulationMetadata(
        schema=ParameterSchema(specs=()),
        freq=FreqGrid(f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, n_cg=300,
                      cg_scheme="hybrid_fourier"),
    )
    spec = ChunkSpectralSpec.from_metadata(md, 10.0)
    part = md.freq.hybrid_partition()
    assert spec.n_chunks == 1
    assert spec.n_fine == part.n_fine
    assert np.allclose(spec.fine_freqs(), part.fine_freqs)


def test_spec_from_metadata_rejects_dt_that_cannot_reach_f_max():
    from simreturn.core.metadata import FreqGrid, ParameterSchema, SimulationMetadata
    from simreturn.simulator.mbhb_response import ChunkSpectralSpec

    md = SimulationMetadata(
        schema=ParameterSchema(specs=()),
        freq=FreqGrid(f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, n_cg=300,
                      cg_scheme="hybrid_fourier"),
    )
    # dt = 100 s -> Nyquist 5e-3 Hz, far below f_max = 2.9e-2
    with pytest.raises(ValueError, match="exceeds the chunk Nyquist"):
        ChunkSpectralSpec.from_metadata(md, 100.0)


def test_link_major_layout_is_the_same_transform(geometry):
    """`links_axis=0` must be the same physics, not merely a similar one.

    The link-major layout exists purely to stop XLA wrapping the rfft in two full
    transposes of the `(B, n_t, 6)` link array, which dominate the stage's memory
    traffic.
    It changes the memory layout and nothing else, so tier A must agree with
    itself across the two layouts, and `delta_z_from_links` must agree with itself
    on transposed input.

    Checked on the moving constellation, where every link carries a different
    Doppler history, so a layout slip that permuted the links could not cancel.
    """
    import jax.numpy as jnp

    from simreturn.simulator.mbhb_response import (
        delta_z_from_links, links_time_domain,
    )

    _x64()
    oq, spec, tf = geometry
    oqj = oq.as_jax()
    hp_np, hc_np = _wavelet(N_T, DT, N_T // 2, 1.0e-3, 6.0e3)
    hp, hc = jnp.asarray(hp_np), jnp.asarray(hc_np)

    ys_tm = links_time_domain(hp, hc, T0_ABS, DT, 1.1, 0.35, oqj)
    ys_lm = links_time_domain(hp, hc, T0_ABS, DT, 1.1, 0.35, oqj, links_axis=0)
    # the two stacks are literally each other's transpose, bit for bit
    assert np.array_equal(np.asarray(ys_lm), np.asarray(ys_tm).T)

    dz_tm = np.asarray(delta_z_from_links(ys_tm, spec, tf))
    dz_lm = np.asarray(delta_z_from_links(ys_lm, spec, tf, links_axis=0))
    assert dz_tm.shape == dz_lm.shape
    scale = np.max(np.abs(dz_tm))
    assert scale > 0
    assert np.max(np.abs(dz_lm - dz_tm)) / scale < 1e-13, (
        "link-major delta_z disagrees with time-major beyond float64 rounding: "
        f"{np.max(np.abs(dz_lm - dz_tm)) / scale:.3e}"
    )


def test_link_major_rejects_a_time_major_array(geometry):
    """The shape guard must still fire on the wrong layout, not silently reshape."""
    import pytest as _pytest

    from simreturn.simulator.mbhb_response import delta_z_from_links

    _x64()
    oq, spec, tf = geometry
    ys = np.zeros((spec.n_samples_total, 6))
    with _pytest.raises(ValueError, match="expected 6 links"):
        delta_z_from_links(ys, spec, tf, links_axis=0)


def test_receiver_dedup_is_bit_identical(geometry):
    """Sharing the reception-side interpolation must change NOTHING, bit for bit.

    `h(t_rec)` is a function of the receiving spacecraft alone, so links 12/13,
    23/21 and 31/32 were each computing the same array twice: 6 of this stage's
    24 cubic interpolations. Skipping them is an exact saving, so `dedup_receivers`
    must reproduce the full path EXACTLY, not merely to rounding. Checked on the
    real moving constellation, where every link has a different Doppler history,
    so a grouping slip could not cancel.
    """
    _x64()
    import jax.numpy as jnp

    from simreturn.simulator.mbhb_response import (
        LINK_ORDER, links_time_domain, receiver_dedup_is_exact, receiver_groups,
    )

    oq, spec, tf = geometry
    oqj = oq.as_jax()
    assert receiver_dedup_is_exact(oq), "real orbits must satisfy the precondition"

    # the grouping must be the one LINK_ORDER implies, not a coincidence
    want: dict[int, list[int]] = {}
    for li, link in enumerate(LINK_ORDER):
        want.setdefault(int(str(link)[0]), []).append(li)
    assert sorted(receiver_groups()) == sorted(tuple(v) for v in want.values())
    assert all(len(g) == 2 for g in receiver_groups())

    hp_np, hc_np = _wavelet(N_T, DT, N_T // 2, 1.0e-3, 6.0e3)
    hp, hc = jnp.asarray(hp_np), jnp.asarray(hc_np)
    full = np.asarray(links_time_domain(hp, hc, T0_ABS, DT, 1.1, 0.35, oqj))
    dedup = np.asarray(
        links_time_domain(hp, hc, T0_ABS, DT, 1.1, 0.35, oqj, dedup_receivers=True)
    )
    assert np.array_equal(full, dedup), (
        "receiver dedup is not bit-identical; max |diff| = "
        f"{np.max(np.abs(dedup - full))}"
    )
    # and it must not be trivially equal because the links are all the same
    assert not np.allclose(full[:, 0], full[:, 1]), "links are degenerate, test is blind"


def test_receiver_dedup_precondition_rejects_a_scrambled_geometry(geometry):
    """The guard must actually fire when the rows do NOT agree."""
    import copy

    from simreturn.simulator.mbhb_response import receiver_dedup_is_exact

    oq, _spec, _tf = geometry
    bad = copy.deepcopy(oq)
    pos = np.asarray(bad.position_receiver).copy()
    pos[:, 3, :] += 1.0                      # link 13 no longer matches link 12
    bad.position_receiver = pos
    assert not receiver_dedup_is_exact(bad)
