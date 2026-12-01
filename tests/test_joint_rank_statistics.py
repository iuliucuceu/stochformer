"""The three JOINT rank orderings, their self-nulls, and the effect size.

`radius_ranks` alone reports p-values only, and at 16384 trials those p-values go
to ~1e-300 on every arm and carry no information, so the reportable quantity is
an effect size. Three things have to hold for one to be trustworthy:

1. **Every ordering's SELF-NULL is uniform.** Rank a held-out DRAW instead of the
   truth and the result is uniform by exchangeability. This is not decoration: a radius
   statistic whose metric the draws define while the truth does not rejects the null
   most of the time, and the self-null is the only thing that separates "the posterior
   is miscalibrated" from "the statistic is biased".

2. **The effect size comes from the MEAN, not the variance.** A marginal rank
   deforms symmetrically under a width error so its mean is pinned at 1/2
   (Talts et al. 2018's U / inverted-U shapes); a joint radius/density rank is
   one-sided, so the mean moves at first order. Same convention as Hermans et al.
   2021, who call a coverage curve above the diagonal conservative.

3. **`c_hat` is unbiased.** A degree-3 polynomial fit over c in [0.6, 2.0] is not
   (it reads 1.140 where the truth is 1.100), because mean(u) falls steeply near
   c = 1 and then saturates. The calibration uses common random numbers across a
   fine grid with no smoothing, and `test_c_hat_unbiased` guards it.

Everything is CPU-cheap: these are pure reductions of synthetic draws, no model.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from simreturn.inference.rank_stats import (  # noqa: E402
    JOINT_KINDS, joint_mean_calibration, joint_ranks, radius_ranks,
)

P, N_POST = 6, 64


def sbc_joint(n, p=P, m=N_POST, s=0.05, c=1.0, seed=0):
    """The CORRECT joint: truth drawn from its own posterior, draws c times wide.

    Getting this wrong is the classic error: centring the posterior on the TRUTH
    instead of on mu makes the null a completely different distribution.
    """
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=(n, p)) * np.sqrt(max(1 - s * s, 0.0))
    truth = mu + rng.normal(size=(n, p)) * s
    draws = mu[:, None, :] + rng.normal(size=(n, m, p)) * (s * c)
    return truth, draws


@pytest.mark.parametrize("kind", JOINT_KINDS)
def test_self_null_is_uniform(kind):
    """Property 1, on every ordering. A failing self-null invalidates its `u`."""
    from scipy.stats import kstest

    t, d = sbc_joint(3000, seed=1)
    _u, un = joint_ranks(t, d, kind=kind, rng=np.random.default_rng(3))
    assert kstest(un, "uniform").pvalue > 0.01, (
        f"{kind} self-null is not uniform: the statistic is biased and its "
        "ranks must be discarded, not interpreted")
    assert un.min() >= 0.0 and un.max() <= 1.0


@pytest.mark.parametrize("kind", JOINT_KINDS)
def test_u_is_uniform_under_the_null(kind):
    from scipy.stats import kstest

    t, d = sbc_joint(3000, c=1.0, seed=2)
    u, _un = joint_ranks(t, d, kind=kind, rng=np.random.default_rng(4))
    assert kstest(u, "uniform").pvalue > 0.01


@pytest.mark.parametrize("kind", JOINT_KINDS)
@pytest.mark.parametrize("chunk", [7, 512, 100_000])
def test_chunking_does_not_change_the_answer(kind, chunk):
    """The vectorised path is chunked for memory; the chunk must not be a knob.

    A per-trial Python loop would turn the merge into most of an hour per run at
    16384 trials.
    """
    t, d = sbc_joint(400, seed=5)
    a, an = joint_ranks(t, d, kind=kind, rng=np.random.default_rng(9), chunk=chunk)
    b, bn = joint_ranks(t, d, kind=kind, rng=np.random.default_rng(9), chunk=1024)
    assert np.array_equal(a, b)
    assert np.array_equal(an, bn)


def test_radius_ranks_is_still_the_pooled_ordering():
    """Back-compat: older callers and bundles read this key."""
    t, d = sbc_joint(200, seed=6)
    a, an = radius_ranks(t, d, rng=np.random.default_rng(11))
    b, bn = joint_ranks(t, d, kind="pooled", rng=np.random.default_rng(11))
    assert np.array_equal(a, b) and np.array_equal(an, bn)


@pytest.mark.parametrize("kind", JOINT_KINDS)
def test_the_mean_beats_the_variance_on_a_width_error(kind):
    """Property 2, which is why the effect size is built on the mean.

    Both summaries are computed on the SAME ranks, so this is a like-for-like
    comparison of sensitivity, not of budget.
    """
    n = 3000
    t0, d0 = sbc_joint(n, c=1.0, seed=20)
    t1, d1 = sbc_joint(n, c=1.15, seed=21)
    u0, _ = joint_ranks(t0, d0, kind=kind, rng=np.random.default_rng(30))
    u1, _ = joint_ranks(t1, d1, kind=kind, rng=np.random.default_rng(31))
    # null sds: mean 1/sqrt(12n); variance sqrt(1/(180n))
    z_mean = abs(u1.mean() - u0.mean()) / np.sqrt(1.0 / (12.0 * n))
    z_var = abs(u1.var() - u0.var()) / np.sqrt(1.0 / (180.0 * n))
    assert z_mean > z_var, (
        f"{kind}: the mean moved {z_mean:.1f} null-sd and the variance "
        f"{z_var:.1f}; the effect size is built on the mean and assumes it is "
        "the more sensitive summary")
    assert u1.mean() < u0.mean(), "a too-BROAD posterior must LOWER the joint rank"


def test_calibration_is_monotone_and_anchored():
    cal = joint_mean_calibration(P, N_POST, 0.05, kind="pooled", n_mc=600, seed=0)
    at_one = float(np.interp(1.0, cal["c_grid"], cal["mean_grid"]))
    assert at_one == pytest.approx(0.5, abs=1e-12), "must be anchored at the exact null"
    assert np.all(np.diff(cal["mean_grid"]) <= 1e-12), "mean(u) must fall with c"
    assert np.all(np.diff(cal["mean_sorted"]) >= 0), "np.interp needs sorted x"


@pytest.mark.parametrize("c_true", [1.00, 1.15])
def test_c_hat_unbiased(c_true):
    """Property 3. The regression test for the +0.04 polynomial-smoothing bias.

    Calibrated and evaluated at INDEPENDENT seeds, so this measures the map and
    not a shared Monte-Carlo fluctuation.
    """
    cal = joint_mean_calibration(P, N_POST, 0.05, kind="pooled", n_mc=3000, seed=0)
    t, d = sbc_joint(6000, c=c_true, seed=77)
    u, _ = joint_ranks(t, d, kind="pooled", rng=np.random.default_rng(78))
    c_hat = float(np.interp(u.mean(), cal["mean_sorted"], cal["c_sorted"]))
    assert c_hat == pytest.approx(c_true, abs=0.02), (
        f"c_hat={c_hat:.4f} against c_true={c_true}; the calibration is biased")


@pytest.mark.parametrize("kind", JOINT_KINDS)
def test_numpy_and_jitted_paths_agree(kind):
    """The jitted path is the production one; numpy is the portable reference.

    It guards a real failure mode: a jax kNN branch that drops the outer negation
    orders by density ASCENDING and returns `1 - u`, an inverted statistic
    invisible in any single-path test because both paths are internally
    consistent.

    The bar is NOT exact equality. jax runs float32 by default (x64 is deliberately left
    off: flipping it breaks the haiku convolutions elsewhere in this codebase), and the
    kNN distance uses the `|q|^2 + |r|^2 - 2 q.r` identity, which cancels. So a
    comparison between two nearly-equal neighbour distances can flip.

    Disagreements are a fraction of a percent of trials and ALWAYS exactly one
    rank step, so `mean(u)` moves by far less than its own SE at 16384 trials,
    1/sqrt(12 * 16384) = 0.00226. `per_trial` shows it too, so it is a float32
    property and not a kNN one.

    Both halves of the bar are load-bearing: a sign bug moves EVERY rank by up
    to ~1, which fails both the fraction and the step-size assertions.
    """
    t, d = sbc_joint(4000, seed=41)
    a, an = joint_ranks(t, d, kind=kind, rng=np.random.default_rng(42), use_jax=False)
    b, bn = joint_ranks(t, d, kind=kind, rng=np.random.default_rng(42), use_jax=True)
    step = 1.0 / (N_POST // 2)          # one rank step of the comparison set
    for lab, x, y in (("u", a, b), ("self_null", an, bn)):
        frac = float(np.mean(x != y))
        worst = float(np.abs(x - y).max()) if frac else 0.0
        assert frac < 0.01, (
            f"{kind} {lab}: numpy and jitted disagree on {frac:.3%} of trials "
            "-- that is far beyond float32 tie-flipping, look for a real defect")
        assert worst <= step + 1e-9, (
            f"{kind} {lab}: a disagreement of {worst:.4f} exceeds one rank step "
            f"({step:.4f}); tie-flipping cannot do that")
        # And the thing actually reported must be unmoved at its own resolution.
        assert abs(x.mean() - y.mean()) < 0.1 * np.sqrt(1.0 / (12.0 * len(x))), (
            f"{kind} {lab}: mean(u) moved by more than 10% of its own SE")
