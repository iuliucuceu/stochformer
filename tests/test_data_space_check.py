"""The reference-free, simulator-based calibration test in data space.

Every test here is about the test NOT lying. Three ways it could:

1. reject a correct posterior (checked as a RATE over seeds, never one p-value);
2. accept a wrong one (checked with a known injected over-dispersion);
3. report a confident science claim when the HARNESS is broken: the case where a
   `simulate` that reproduces `x_obs` at the truth makes the truth rank lowest
   every time. The self-null is blind to that, so a separate `mean_u`
   guard has to catch it, and `test_leak_is_reported_as_a_harness_fault` pins it.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.inference.data_space_check import (
    data_space_check,
    data_space_ranks,
    self_test,
    summary_l2,
)


def _surrogate(n_trials=200, n_post=32, p=6, scale=1.0, seed=0):
    """Linear-Gaussian model with a known exact posterior."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(12, p))
    Sigma = np.linalg.inv(A.T @ A + np.eye(p))
    L = np.linalg.cholesky(Sigma)
    th = rng.normal(size=(n_trials, p))
    xs = [A @ th[i] + rng.normal(size=12) for i in range(n_trials)]
    mus = [Sigma @ (A.T @ xs[i]) for i in range(n_trials)]
    draws = np.stack([mus[i] + scale * (rng.normal(size=(n_post, p)) @ L.T)
                      for i in range(n_trials)])

    def simulate(theta, noise_seed):
        r = np.random.default_rng(int(noise_seed))
        return A @ np.asarray(theta) + r.normal(size=12)

    return th, draws, xs, simulate


# ----------------------------------------------------------------- the summary


def test_summary_l2_basic():
    a = np.zeros((4, 3))
    b = np.ones((4, 3))
    assert summary_l2(a, b) == pytest.approx(1.0)
    assert summary_l2(a, a) == pytest.approx(0.0)


def test_summary_l2_excludes_absent_segments():
    """Absent chunks are zero in BOTH arrays. Counting them as a perfect match
    would dilute the statistic in proportion to the gap length and make a gapped
    observation look better calibrated than a complete one."""
    a = np.zeros((4, 3))
    b = np.zeros((4, 3))
    b[:2] = 1.0                      # only the two PRESENT chunks differ
    pres = np.array([True, True, False, False])
    assert summary_l2(a, b) == pytest.approx(0.5)          # diluted by the zeros
    assert summary_l2(a, b, pres) == pytest.approx(1.0)    # undiluted


def test_summary_l2_shape_and_presence_errors():
    with pytest.raises(ValueError, match="must match"):
        summary_l2(np.zeros((2, 3)), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="presence must be per-segment"):
        summary_l2(np.zeros((4, 3)), np.zeros((4, 3)), np.array([True, False]))
    with pytest.raises(ValueError, match="excludes every segment"):
        summary_l2(np.zeros((2, 3)), np.zeros((2, 3)), np.array([False, False]))


# ------------------------------------------------------------------ the null


def test_null_rejection_rate_is_not_inflated():
    """A RATE over seeds, not one p-value: a 0.05 threshold on one realisation
    fires 5% of the time by construction."""
    res = self_test(n_trials=200, n_post=24, scale=1.0, n_seeds=12, verbose=False)
    assert res["frac_flag_over_dispersed"] <= 0.25
    assert res["frac_flag_under_dispersed"] <= 0.25
    assert res["frac_self_null_failed"] == 0.0
    assert abs(res["mean_u"] - 0.5) < 0.05


def test_shared_noise_seed_is_harmless():
    """Sharing ONE seed across evaluations within a trial reduces variance but
    preserves exchangeability. Pinned because the intuitive assumption is the
    opposite, and acting on that assumption would add cost for nothing."""
    res = self_test(n_trials=200, n_post=24, scale=1.0, n_seeds=10,
                    shared_seed=True, verbose=False)
    assert res["frac_flag_over_dispersed"] <= 0.25
    assert abs(res["mean_u"] - 0.5) < 0.05


# ------------------------------------------------------------------- the power


def test_detects_over_dispersion_with_the_right_sign():
    res = self_test(n_trials=200, n_post=24, scale=1.6, n_seeds=10, verbose=False)
    assert res["frac_flag_over_dispersed"] >= 0.8
    assert res["mean_u"] < 0.42, (
        "an over-dispersed posterior must push the truth's data-space discrepancy "
        "DOWN among the draws'"
    )


def test_detects_under_dispersion_with_the_right_sign():
    res = self_test(n_trials=200, n_post=24, scale=0.5, n_seeds=10, verbose=False)
    assert res["frac_flag_under_dispersed"] >= 0.6
    assert res["mean_u"] > 0.55


def test_direction_comes_from_the_mean_not_the_variance():
    """`T` is a DISTANCE, so both defects concentrate u at one END and therefore
    both REDUCE Var(u). Reading the direction off `var_z` gives the wrong answer
    for an under-dispersed posterior; the mean is unambiguous. Pinned because the
    variance statistic IS the right direction indicator in theta-space SBC, so
    copying it here is the natural mistake."""
    th, draws, xs, simulate = _surrogate(n_trials=300, n_post=24, scale=0.5, seed=11)
    out = data_space_check(th, draws, xs, simulate, seed=1)
    assert out["stats"]["mean_z"] > 3.0, "an overconfident q must push mean_u UP"
    assert "UNDER-dispersed" in out["verdict"], out["verdict"]
    # and the variance statistic points the WRONG way here, which is the point
    assert out["stats"]["var_z"] < 0, (
        "if var_z is now positive for an under-dispersed posterior, re-derive the "
        "note in data_space_check -- the reason the mean is used would be gone"
    )


def test_power_grows_with_the_defect():
    lo = self_test(n_trials=200, n_post=24, scale=1.15, n_seeds=10, verbose=False)
    hi = self_test(n_trials=200, n_post=24, scale=1.6, n_seeds=10, verbose=False)
    assert lo["mean_u"] > hi["mean_u"], "a bigger defect must push mean_u lower"
    assert hi["frac_flag_over_dispersed"] >= lo["frac_flag_over_dispersed"]


# ------------------------------------------------------- the harness guards


def test_leak_is_reported_as_a_harness_fault():
    """A `simulate` that reproduces x_obs at the truth is the one bug that would
    silently certify any posterior. The self-null does NOT catch it, so the
    mean_u guard must, and it must say 'harness', not 'over-dispersed'."""
    th, draws, xs, simulate = _surrogate(n_trials=150, n_post=24, seed=3)
    out = data_space_check(th, draws, xs, simulate, seed=1, leak_truth=True)
    assert out["stats"]["mean_u"] < 0.05
    assert "IMPLAUSIBLE" in out["verdict"] and "harness" in out["verdict"]
    # and confirm the blind spot is real, so the docstring is not overclaiming
    assert out["self_null_ok"] is True, (
        "if the self-null now catches a leak, update the module docstring, which "
        "states that it does not"
    )


def test_clean_case_is_called_clean():
    th, draws, xs, simulate = _surrogate(n_trials=200, n_post=24, seed=4)
    out = data_space_check(th, draws, xs, simulate, seed=1)
    assert out["self_null_ok"] is True
    assert out["verdict"].startswith("clean"), out["verdict"]


def test_self_null_is_uniform_whatever_the_posterior_does():
    """The self-null must not react to a real defect: that is what makes it a
    test of the STATISTIC rather than of the posterior."""
    from scipy.stats import kstest

    th, draws, xs, simulate = _surrogate(n_trials=250, n_post=24, scale=2.0, seed=5)
    u, u_null = data_space_ranks(th, draws, xs, simulate, seed=2)
    assert u.mean() < 0.35, "the defect should be visible in u"
    assert kstest(u_null, "uniform").pvalue > 0.005, "the self-null reacted; it must not"


def test_presence_is_threaded_through():
    th, draws, xs, simulate = _surrogate(n_trials=40, n_post=8, seed=6)
    xs2 = [np.tile(x[:, None], (1, 3)) for x in xs]        # (12, 3), 12 "segments"

    def sim2(theta, s):
        return np.tile(simulate(theta, s)[:, None], (1, 3))

    pres = [np.array([True] * 6 + [False] * 6) for _ in xs2]
    u, un = data_space_ranks(th, draws, xs2, sim2, seed=3, presence=pres)
    assert u.shape == (40,) and np.isfinite(u).all()
    assert un.shape == (40,) and np.isfinite(un).all()


def test_shape_validation():
    th, draws, xs, simulate = _surrogate(n_trials=20, n_post=8, seed=7)
    with pytest.raises(ValueError, match=r"must be \(n_trials, n_post, p\)"):
        data_space_ranks(th, draws[:, 0], xs, simulate)
    with pytest.raises(ValueError, match="theta_true must be"):
        data_space_ranks(th[:, :3], draws, xs, simulate)
    with pytest.raises(ValueError, match="x_obs has"):
        data_space_ranks(th, draws, xs[:5], simulate)
    with pytest.raises(ValueError, match="n_post >= 3"):
        data_space_ranks(th, draws[:, :2], xs, simulate)
