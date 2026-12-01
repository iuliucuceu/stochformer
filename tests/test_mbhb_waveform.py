"""MBHB waveform stage: grid anchoring, taper, and the duration budget.

The load-bearing claims pinned here, all of which come from measuring phentax
rather than from derivation:

  * phentax pads the START of its time array with the scalar `tmin`, so the
    jaxmbhb-style origin `times[0]` is off by `n_pad*dt`; the END-anchored origin
    is exact. Getting this wrong time-shifts the waveform by ~3e5 s.
  * the PN duration formula bounds the pre-merger span at zero spin but NOT at
    aligned spin (hang-up: 1.35x at chi=0.99), and phentax always emits exactly
    500*M_sec after merger of which only ~120 M_sec (zero spin) / ~303 M_sec
    (chi=0.99) is non-negligible.
  * `mc_min_for_budget` must divide by `pre_safety`, else the t_merger window is
    empty at the light edge of the mass prior.
  * the onset taper suppresses out-of-band step leakage by ~5e4 and saturates at
    5000 s.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

# Imports phentax + jax at run time -> backgrounds env only.
pytestmark = pytest.mark.backgrounds

os.environ.setdefault("JAX_PLATFORMS", "cpu")

T_OBS = 1.0e6
DT = 10.0
F_LOW = 1.0e-4


def _x64():
    import jax

    jax.config.update("jax_enable_x64", True)


def _theta(mc, t_merger, q=1.0, chi=0.0, dl=1.0e4, psi=0.4):
    from simreturn.simulator.mbhb_waveform import N_MBHB_PARAMS, P

    th = np.zeros((1, N_MBHB_PARAMS))
    th[0, P["log10_Mc"]] = np.log10(mc)
    th[0, P["log10_q"]] = np.log10(q)
    th[0, P["chi1"]] = chi
    th[0, P["chi2"]] = chi
    th[0, P["log10_DL"]] = np.log10(dl)
    th[0, P["cos_inc"]] = 0.5
    th[0, P["phi_ref"]] = 0.3
    th[0, P["psi"]] = psi
    th[0, P["ra"]] = 1.1
    th[0, P["sin_dec"]] = 0.3
    th[0, P["t_merger"]] = t_merger
    return th


def _gen(taper=None):
    from simreturn.simulator.mbhb_waveform import (
        DEFAULT_TAPER_SECONDS, PhentaxPolarizations, WaveformGridSpec,
    )

    grid = WaveformGridSpec(dt_seconds=DT, t_obs_seconds=T_OBS)
    return PhentaxPolarizations(
        grid, f_low_hz=F_LOW, modes=None,
        taper_seconds=DEFAULT_TAPER_SECONDS if taper is None else taper,
        tail_taper_seconds=0.0,
    )


# ---------------------------------------------------------------------------
# Grid spec
# ---------------------------------------------------------------------------

def test_grid_spec_requires_dt_to_divide_t_obs():
    from simreturn.simulator.mbhb_waveform import WaveformGridSpec

    WaveformGridSpec(dt_seconds=10.0, t_obs_seconds=1.0e6).validate()
    with pytest.raises(ValueError, match="does not divide"):
        WaveformGridSpec(dt_seconds=7.0, t_obs_seconds=1.0e6).validate()


def test_grid_spec_n_t_and_nyquist():
    from simreturn.simulator.mbhb_waveform import WaveformGridSpec

    g = WaveformGridSpec(dt_seconds=10.0, t_obs_seconds=1.0e6)
    assert g.n_t == 100_000
    assert g.nyquist_hz() == pytest.approx(0.05)
    assert g.record_rel_times()[-1] == pytest.approx(T_OBS - DT)


# ---------------------------------------------------------------------------
# Planck ramp
# ---------------------------------------------------------------------------

def test_planck_ramp_endpoints_monotone_and_symmetric():
    _x64()
    import jax.numpy as jnp

    from simreturn.simulator.mbhb_waveform import planck_ramp

    x = jnp.linspace(-0.5, 1.5, 401)
    w = np.asarray(planck_ramp(x))
    assert np.all(np.isfinite(w))
    assert w[x <= 0.0].max() == 0.0
    assert w[x >= 1.0].min() == 1.0
    assert np.all(np.diff(w) >= -1e-12)
    # w(1/2) = 1/2 because the exponent 1/x + 1/(x-1) is odd about x = 1/2
    assert float(planck_ramp(jnp.array(0.5))) == pytest.approx(0.5, abs=1e-12)


# ---------------------------------------------------------------------------
# THE padded-grid trap
# ---------------------------------------------------------------------------

def test_end_anchored_grid_is_exact():
    """END-anchored origin reproduces every valid sample; `times[0]` does not.

    This is the trap that would silently displace the waveform by n_pad*dt.
    """
    _x64()
    import jax.numpy as jnp

    gen = _gen()
    phys = gen.physical_params(_theta(2.4e6, 0.0))
    times, mask, hp, hc = gen._imr.compute_polarizations_at_once(
        m1=phys["m1"], m2=phys["m2"], chi1z=phys["chi1"], chi2z=phys["chi2"],
        distance=phys["distance_mpc"], phi_ref=phys["phi_ref"],
        inclination=phys["inclination"], psi=np.zeros(1),
        delta_t=DT, f_min=F_LOW, f_ref=F_LOW, T=T_OBS,
    )
    t = np.asarray(times)[0]
    m = np.asarray(mask)[0].astype(bool)
    n = t.size
    n_pad = int((~m).sum())
    assert n_pad > 1000, "expected substantial padding for T_obs >> waveform length"
    # padding sits at the START and is a CONSTANT, not a ramp
    assert not m[0] and m[-1]
    assert np.all(np.diff(m.astype(int)) >= 0)
    assert np.ptp(t[:n_pad]) == 0.0

    t0_end = t[-1] - (n - 1) * DT
    err_end = np.abs((t0_end + np.arange(n) * DT) - t)[m].max()
    err_first = np.abs((t[0] + np.arange(n) * DT) - t)[m].max()
    assert err_end < 1e-6, f"end-anchored origin not exact: {err_end}"
    assert err_first == pytest.approx(n_pad * DT, rel=1e-3)


def test_waveform_peak_lands_at_t_merger():
    _x64()
    gen = _gen()
    t_m = 7.5e5
    hp, hc = gen(_theta(2.4e6, t_m))
    amp = np.hypot(np.asarray(hp)[0], np.asarray(hc)[0])
    t_pk = float(np.argmax(amp)) * DT
    # the intrinsic |h| peak sits ~90 s before phentax's t=0 reference
    assert abs(t_pk - t_m) < 500.0, f"peak at {t_pk}, expected ~{t_m}"
    nz = np.flatnonzero(amp > 0)
    assert nz[0] > 0, "waveform should start strictly inside the record"
    assert nz[-1] < gen.grid.n_t - 1, "waveform should end strictly inside the record"


def test_psi_rotation_is_a_rotation():
    """Changing psi must rotate (h+, hx) without changing h+^2 + hx^2."""
    _x64()
    gen = _gen()
    a = gen(_theta(3.0e6, 8.0e5, psi=0.0))
    b = gen(_theta(3.0e6, 8.0e5, psi=0.7))
    pa = np.asarray(a[0])[0] ** 2 + np.asarray(a[1])[0] ** 2
    pb = np.asarray(b[0])[0] ** 2 + np.asarray(b[1])[0] ** 2
    scale = max(pa.max(), 1e-300)
    assert np.abs(pa - pb).max() / scale < 1e-10


# ---------------------------------------------------------------------------
# Duration budget
# ---------------------------------------------------------------------------

def test_pn_duration_scales_as_mc_to_the_minus_five_thirds():
    from simreturn.simulator.mbhb_waveform import pn_duration_seconds

    d1 = float(pn_duration_seconds(3.0e6, F_LOW))
    d2 = float(pn_duration_seconds(6.0e6, F_LOW))
    assert d1 / d2 == pytest.approx(2.0 ** (5.0 / 3.0), rel=1e-12)


def test_mc_min_for_budget_divides_by_pre_safety():
    """Not dividing by pre_safety yields an empty t_merger window."""
    from simreturn.simulator.mbhb_waveform import (
        mc_min_for_budget, mc_min_for_duration, pn_duration_seconds,
    )

    cap, safety = 8.0 * 86400.0, 1.4
    mc_naive = mc_min_for_duration(cap, F_LOW)
    mc_ok = mc_min_for_budget(cap, F_LOW, safety)
    assert mc_ok > mc_naive
    # the budgeted span at the correct Mc_min fits the cap; at the naive one it does not
    assert float(pn_duration_seconds(mc_ok, F_LOW)) * safety == pytest.approx(cap, rel=1e-9)
    assert float(pn_duration_seconds(mc_naive, F_LOW)) * safety > cap


def test_t_merger_bounds_widen_with_mass():
    from simreturn.simulator.mbhb_waveform import mc_q_to_m1_m2, t_merger_bounds

    widths = []
    for mc in (3.0e6, 5.0e6, 1.0e7):
        m1, m2 = mc_q_to_m1_m2(mc, 1.0)
        lo, hi = t_merger_bounds(mc, m1 + m2, T_OBS, F_LOW)
        widths.append(float(hi - lo))
        assert float(lo) > 0.0 and float(hi) < T_OBS
    assert widths == sorted(widths), f"window should widen with mass, got {widths}"


def test_post_merger_support_is_proportional_to_total_mass():
    from simreturn.simulator.mbhb_waveform import post_merger_support_seconds

    a = float(post_merger_support_seconds(1.0e7))
    b = float(post_merger_support_seconds(2.0e7))
    assert b / a == pytest.approx(2.0, rel=1e-12)


def test_calibrate_duration_model_passes_at_defaults():
    """The shipped (pre_safety, post_factor_m) must cover |chi| <= 0.99."""
    _x64()
    from simreturn.simulator.mbhb_waveform import calibrate_duration_model, mc_min_for_budget

    gen = _gen()
    mc_min = mc_min_for_budget(8.0 * 86400.0, F_LOW)
    cal = calibrate_duration_model(
        gen, mc_low=mc_min, mc_high=1.0e7, q_low=0.1, chi_abs_max=0.99, n_probe=3,
    )
    assert cal["worst_pre_margin_seconds"] >= 0.0
    assert cal["worst_post_margin_seconds"] >= 0.0
    # the measured requirements that set the defaults; allow drift but catch a jump
    assert 1.0 < cal["required_pre_safety"] < 1.40
    assert 100.0 < cal["required_post_factor_m"] < 350.0


def test_calibrate_duration_model_raises_when_budget_too_small():
    _x64()
    from simreturn.simulator.mbhb_waveform import calibrate_duration_model, mc_min_for_budget

    gen = _gen()
    mc_min = mc_min_for_budget(8.0 * 86400.0, F_LOW)
    with pytest.raises(ValueError, match="pre-merger budget too small"):
        calibrate_duration_model(
            gen, mc_low=mc_min, mc_high=1.0e7, q_low=0.1, chi_abs_max=0.99,
            pre_safety=1.0, n_probe=2,
        )


# ---------------------------------------------------------------------------
# Taper (G2)
# ---------------------------------------------------------------------------

def test_onset_taper_suppresses_out_of_band_leakage():
    """G2: the turn-on step leaks |H|^2 ~ f^-2 into the HIGH band; the taper kills it.

    Sub-f_low power is deliberately NOT the metric: it is dominated by the finite
    chirp's own physical low-frequency tail, which the taper also eats, so it falls
    monotonically with taper length and says nothing about the artifact.
    """
    _x64()
    mc, t_m = 3.0e6, 8.0e5
    h_off = np.asarray(_gen(taper=0.0)(_theta(mc, t_m))[0])[0]
    h_on = np.asarray(_gen(taper=5.0e3)(_theta(mc, t_m))[0])[0]

    freqs = np.fft.rfftfreq(h_off.size, DT)
    p_off = np.abs(np.fft.rfft(h_off) * DT) ** 2
    p_on = np.abs(np.fft.rfft(h_on) * DT) ** 2

    hi = (freqs > 1.0e-2) & (freqs <= 2.9e-2)
    inband = (freqs >= F_LOW) & (freqs <= 4.0e-3)

    suppression = p_off[hi].sum() / max(p_on[hi].sum(), 1e-300)
    retained = p_on[inband].sum() / p_off[inband].sum()
    assert suppression > 1.0e3, f"taper only suppressed high-band by {suppression:.3g}"
    assert retained > 0.99, f"taper ate {(1-retained)*100:.2f}% of the in-band signal"


def test_taper_saturates_so_longer_is_pure_loss():
    """Out-of-band suppression is unchanged from 5e3 to 5e4; in-band loss grows."""
    _x64()
    mc, t_m = 3.0e6, 8.0e5
    out = {}
    for taper in (5.0e3, 5.0e4):
        h = np.asarray(_gen(taper=taper)(_theta(mc, t_m))[0])[0]
        freqs = np.fft.rfftfreq(h.size, DT)
        p = np.abs(np.fft.rfft(h) * DT) ** 2
        hi = (freqs > 1.0e-2) & (freqs <= 2.9e-2)
        inband = (freqs >= F_LOW) & (freqs <= 4.0e-3)
        out[taper] = (p[hi].sum(), p[inband].sum())
    assert out[5.0e4][0] == pytest.approx(out[5.0e3][0], rel=1e-6)
    assert out[5.0e4][1] < out[5.0e3][1]
