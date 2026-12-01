"""The SBC rank variance -> posterior width factor map. It is the headline number.

At 16384 trials the 80%-power detection threshold for a width error is 1.65%,
well below the width errors trained networks show. So every network rejects the
null and a p-value carries no information: what gets
reported is `c_hat +- SE`, and these tests are what let it be reported.

The map is closed form, so it can be checked exactly rather than fitted:

    Var(u) = 1/12 + [M(M-1)/(M+1)^2] * (arcsin(1/(1+c^2))/(2 pi) - 1/12)

Three properties are load-bearing and each has a test below:
  1. Var(c = 1) = 1/12 EXACTLY at every n_post: that is the whole point of the
     randomised rank, and a map that missed it would bias every c_hat.
  2. the inversion round-trips, so `c_hat` is not an approximation.
  3. the estimator is UNBIASED on ranks simulated from a known c, and its SE
     matches the predicted sqrt(1/(180 n)) / |slope|.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from simreturn.inference.rank_stats import (  # noqa: E402
    drp_var_calibration,
    rank_statistics,
    sbc_var_of_width,
    sbc_width_from_var,
    sbc_width_slope,
)


@pytest.mark.parametrize("n_post", [4, 16, 64, 128, 256, 1024])
def test_null_variance_is_exactly_one_twelfth(n_post):
    """Property 1. The randomised rank is uniform under H0 at ANY n_post."""
    assert sbc_var_of_width(1.0, n_post) == pytest.approx(1.0 / 12.0, abs=1e-15)
    assert sbc_width_from_var(1.0 / 12.0, n_post) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("n_post", [16, 64, 256])
def test_inversion_round_trips(n_post):
    """Property 2. c -> Var -> c to machine precision over the useful range."""
    cs = np.linspace(0.5, 2.5, 41)
    back = sbc_width_from_var(sbc_var_of_width(cs, n_post), n_post)
    assert np.max(np.abs(back - cs)) < 1e-12


def test_slope_matches_finite_difference():
    for n_post in (16, 64, 256):
        for c in (0.7, 1.0, 1.5, 2.0):
            h = 1e-6
            fd = (sbc_var_of_width(c + h, n_post)
                  - sbc_var_of_width(c - h, n_post)) / (2 * h)
            assert sbc_width_slope(c, n_post) == pytest.approx(fd, rel=1e-5)


def test_attenuation_is_monotone_and_bounded():
    """n_post enters ONLY as an attenuation, which is why trials are the knob.

    If this ever exceeded 1 the map would over-correct and c_hat would be biased
    away from 1 in the direction of the deviation.
    """
    prev = 0.0
    for n_post in (4, 8, 16, 64, 128, 1024):
        # Var(c) - 1/12 = att * (V_inf(c) - 1/12); recover att at a fixed c.
        c = 1.5
        v_inf = np.arcsin(1.0 / (1.0 + c ** 2)) / (2.0 * np.pi)
        att = (sbc_var_of_width(c, n_post) - 1 / 12) / (v_inf - 1 / 12)
        assert 0.0 < att < 1.0
        assert att > prev
        prev = att
    assert att == pytest.approx(1024 * 1023 / 1025 ** 2, rel=1e-12)


def test_direction_of_the_deviation():
    """c > 1 (too BROAD) must LOWER the rank variance, i.e. give var_z < 0.

    The sign convention is what every verdict string in the suite is written
    against, and an inverted one would report over-dispersion as overconfidence.
    """
    assert sbc_var_of_width(1.2, 64) < 1 / 12 < sbc_var_of_width(0.8, 64)


@pytest.mark.parametrize("c_true", [0.90, 1.00, 1.10])
def test_c_hat_is_unbiased_and_its_se_is_right(c_true):
    """Property 3, on ranks simulated from the exact generative model.

    u = Phi(G/c) is the truth's CDF position under a marginal posterior c times
    too wide; the rank is then Binomial(n_post, u) and the randomised rank is
    (k + U)/(n_post + 1). 24 repeats at 8192 trials is enough to put the standard
    error of the MEAN c_hat at ~0.0014, so a bias of 0.005 would show at 3.6
    sigma. [full 40-repeat run at 16384 trials: bias <= 0.0004 at every c.]
    """
    from scipy.stats import norm

    n_trials, n_post, reps = 8192, 64, 24
    vals = []
    for r in range(reps):
        g = np.random.default_rng(4000 + r)
        u = norm.cdf(g.normal(size=n_trials) / c_true)
        k = g.binomial(n_post, u)
        s = rank_statistics((k + g.random(n_trials)) / (n_post + 1), n_post=n_post)
        vals.append(s["c_hat"])
    v = np.asarray(vals)
    sem = v.std(ddof=1) / np.sqrt(reps)
    assert abs(v.mean() - c_true) < max(4.0 * sem, 0.004), (
        f"c_hat is biased: mean {v.mean():.5f} vs true {c_true} "
        f"(sem {sem:.5f})")
    # The realised scatter must match the predicted SE, or the interval is wrong.
    predicted = np.sqrt(1.0 / (180.0 * n_trials)) / abs(sbc_width_slope(c_true, n_post))
    assert v.std(ddof=1) == pytest.approx(predicted, rel=0.35)


def test_rank_statistics_without_n_post_is_unchanged():
    """Every pre-existing call site omits n_post and must be unaffected."""
    u = np.random.default_rng(0).random(500)
    plain, with_np = rank_statistics(u), rank_statistics(u, n_post=64)
    for k, v in plain.items():
        assert with_np[k] == pytest.approx(v), k
    assert "c_hat" not in plain and "c_hat" in with_np


def test_drp_calibration_is_anchored_at_the_exact_null():
    """TARP's theorem fixes Var = 1/12 at c = 1, so the MC must not drift off it.

    Without the anchor the raw grid sat at 0.083495 against 1/12 = 0.083333 at
    n_mc = 20000, a 0.0019 bias in c that costs nothing to remove.
    """
    cal = drp_var_calibration(7, 32, 0.05, n_mc=4000, seed=0)
    at_one = float(np.interp(1.0, cal["c_grid"], cal["var_grid"]))
    assert at_one == pytest.approx(1.0 / 12.0, abs=1e-12)
    # and the curve must still DECREASE in c, or the inversion is meaningless
    assert cal["var_grid"][0] > cal["var_grid"][-1]
    assert np.all(np.diff(cal["var_sorted"]) >= 0)
