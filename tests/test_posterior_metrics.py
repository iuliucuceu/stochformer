"""Posterior-comparison metrics: Wasserstein, Mahalanobis, PSIS.

Each test pins a property that makes the number READABLE, not just computable:
the null is where it should be, the statistic responds to a known defect in the
right direction, and the IS helpers refuse to overstate what the weights carry.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.inference.posterior_metrics import (
    ess_from_log_weights,
    mahalanobis_rank,
    mahalanobis_truth,
    pareto_k,
    resample_capped_at_ess,
    sliced_wasserstein,
    wasserstein_per_param,
    wasserstein_self_null,
)


def _cov(d, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d))
    S = A @ A.T / d
    D = np.sqrt(np.diag(S))
    return S / np.outer(D, D)


def _draw(n, d, c=1.0, seed=0, cov=None):
    rng = np.random.default_rng(seed)
    C = _cov(d) if cov is None else cov
    L = np.linalg.cholesky(C)
    return (rng.normal(size=(n, d)) @ L.T) * c


# --- Wasserstein -----------------------------------------------------------

def test_w1_scaled_null_is_small_and_grows_with_a_width_error():
    d = 7
    ref = _draw(4000, d, seed=1)
    same = _draw(4000, d, seed=2)
    wide = _draw(4000, d, c=1.20, seed=3)
    null = wasserstein_per_param(same, ref)["w1_scaled"]
    got = wasserstein_per_param(wide, ref)["w1_scaled"]
    assert null.max() < 0.06, f"self-null too large: {null}"
    assert got.mean() > 3 * null.mean(), f"null {null.mean():.4f} vs wide {got.mean():.4f}"


def test_sliced_w1_sees_a_correlation_only_difference_that_marginals_miss():
    """The whole reason the sliced statistic is here."""
    d = 4
    rng = np.random.default_rng(0)
    C1 = np.eye(d) + 0.8 * (np.ones((d, d)) - np.eye(d))
    C2 = np.eye(d) - 0.25 * (np.ones((d, d)) - np.eye(d))
    a = rng.normal(size=(6000, d)) @ np.linalg.cholesky(C1).T
    b = rng.normal(size=(6000, d)) @ np.linalg.cholesky(C2).T
    # Identical marginals by construction (both correlation matrices, unit diag).
    marg = wasserstein_per_param(a, b)["w1_scaled"]
    sw = sliced_wasserstein(a, b, n_proj=200, seed=0)["sliced_w1"]
    sw_null = sliced_wasserstein(a, _draw(6000, d, seed=9, cov=C1), n_proj=200, seed=0)["sliced_w1"]
    assert marg.max() < 0.08, f"marginals should be near-identical, got {marg}"
    assert sw > 4 * sw_null, f"sliced {sw:.4f} should dwarf its null {sw_null:.4f}"


def test_wasserstein_weights_recover_an_unweighted_subsample():
    """Weight support is what lets the IS posterior be scored without resampling."""
    d = 5
    ref = _draw(3000, d, seed=4)
    a = _draw(3000, d, seed=5)
    w = np.zeros(len(a))
    w[:1500] = 1.0                      # a hard 0/1 weight == taking that subset
    got = wasserstein_per_param(a, ref, samples_weights=w)["w1_scaled"]
    want = wasserstein_per_param(a[:1500], ref)["w1_scaled"]
    assert np.allclose(got, want, atol=1e-12)


def test_self_null_helper_reports_a_positive_finite_scale():
    ref = _draw(2000, 6, seed=7)
    null = wasserstein_self_null(ref, n_rep=6, n_proj=50, seed=0)
    assert np.all(null["w1_scaled_null_median"] > 0)
    assert null["sliced_w1_null_p95"] >= null["sliced_w1_null_median"] > 0


# --- Mahalanobis -----------------------------------------------------------

def test_mahalanobis_r2_follows_chi2_when_calibrated():
    d, N = 7, 3000
    rng = np.random.default_rng(0)
    C = _cov(d)
    L = np.linalg.cholesky(C)
    r2 = []
    for i in range(N):
        truth = rng.normal(size=d) @ L.T
        post = _draw(600, d, seed=1000 + i, cov=C)
        r2.append(mahalanobis_truth(post, truth)["r2"])
    r2 = np.asarray(r2)
    # chi^2_7 has mean 7; allow for the finite-sample covariance estimate.
    assert abs(r2.mean() - d) < 0.6, f"mean r2 {r2.mean():.3f} vs {d}"


def test_mahalanobis_detects_an_over_broad_posterior_in_the_right_direction():
    d, N, c = 7, 1500, 1.25
    rng = np.random.default_rng(1)
    C = _cov(d)
    L = np.linalg.cholesky(C)
    r2 = []
    for i in range(N):
        truth = rng.normal(size=d) @ L.T
        post = _draw(600, d, c=c, seed=2000 + i, cov=C)     # too BROAD
        r2.append(mahalanobis_truth(post, truth)["r2"])
    r2 = np.asarray(r2)
    # Too broad => r2 too SMALL => implied width ratio > 1.
    assert r2.mean() < d, f"over-broad posterior must lower r2: {r2.mean():.3f}"
    implied = np.sqrt(d / r2.mean())
    assert abs(implied - c) < 0.06, f"implied width {implied:.3f} vs true {c}"


def test_mahalanobis_rank_is_uniform_when_calibrated():
    d, N = 5, 1200
    rng = np.random.default_rng(2)
    C = _cov(d)
    L = np.linalg.cholesky(C)
    u = []
    for i in range(N):
        truth = rng.normal(size=d) @ L.T
        post = _draw(400, d, seed=3000 + i, cov=C)
        u.append(mahalanobis_rank(post, truth, seed=i)["u"])
    u = np.asarray(u)
    from scipy.stats import kstest

    p = kstest(u, "uniform").pvalue
    assert p > 0.01, f"held-out radius rank should be uniform under calibration, p={p:.4f}"


# --- PSIS ------------------------------------------------------------------

@pytest.mark.parametrize("alpha", [0.7, 1.2, 2.5])
def test_pareto_k_recovers_the_known_tail_index(alpha):
    """For weights with a Pareto(alpha) tail the GPD shape is k = 1/alpha.

    This is a correctness test of the Zhang & Stephens estimator itself, not a
    threshold check: getting 1/alpha back across a range that straddles every
    decision boundary (k = 0.5 and k = 0.7) is what makes the reported k
    trustworthy as a verdict.
    """
    rng = np.random.default_rng(0)
    w = (1.0 - rng.random(200000)) ** (-1.0 / alpha)       # Pareto(alpha), x_m = 1
    k = pareto_k(np.log(w))["k"]
    assert abs(k - 1.0 / alpha) < 0.12, f"alpha={alpha}: k={k:.3f} vs 1/alpha={1/alpha:.3f}"


def test_pareto_k_is_small_for_light_tailed_weights():
    rng = np.random.default_rng(0)
    k = pareto_k(rng.normal(scale=0.3, size=20000))["k"]
    assert k < 0.5, f"log-normal weights should give k < 0.5, got {k:.3f}"


def test_ess_and_pareto_k_are_not_monotone_in_each_other():
    """The reason Pareto-k is reported ALONGSIDE ESS rather than instead of it.

    The two disagree in BOTH directions, so neither substitutes for the other:

      * a small heavy-tailed contamination leaves the Kish ESS at ~80% of n
        (which looks excellent) while k crosses 0.7 and the estimate is in fact
        dominated by its tail;
      * a broad but LIGHT-tailed weight distribution drives ESS down to ~3%,
        which looks alarming, while k stays below 0.7 and the estimate is fine,
        just noisy.

    Reporting ESS alone would call the first case healthy and the second sick,
    and be wrong about both.
    """
    n = 20000
    rng = np.random.default_rng(0)

    # High ESS, UNRELIABLE tail: 5% of draws from Pareto(alpha=2) => k ~ 1/2,
    # pushed over 0.7 by the contamination fraction.
    lw_heavy = rng.normal(scale=0.3, size=n)
    m = rng.random(n) < 0.05
    lw_heavy[m] = np.log((1.0 - rng.random(int(m.sum()))) ** (-1.0 / 2.0))
    ess_heavy = ess_from_log_weights(lw_heavy)
    k_heavy = pareto_k(lw_heavy)

    # Low ESS, RELIABLE tail: wide lognormal weights, no power-law tail.
    lw_light = rng.normal(scale=2.0, size=n)
    ess_light = ess_from_log_weights(lw_light)
    k_light = pareto_k(lw_light)

    assert ess_heavy["ess_frac"] > 0.5, f"{ess_heavy['ess_frac']:.3f}"
    assert k_heavy["k"] > 0.7, f"{k_heavy['k']:.3f}"
    assert "NOT RELIABLE" in k_heavy["verdict"]

    assert ess_light["ess_frac"] < 0.10, f"{ess_light['ess_frac']:.3f}"
    assert k_light["k"] < 0.7, f"{k_light['k']:.3f}"

    # The point, stated as an assertion: ESS ranks them one way, k the other.
    assert ess_heavy["ess"] > ess_light["ess"]
    assert k_heavy["k"] > k_light["k"]


def test_resample_is_capped_at_the_ess():
    rng = np.random.default_rng(4)
    th = rng.normal(size=(5000, 3))
    lw = rng.normal(scale=2.5, size=5000)
    ess = ess_from_log_weights(lw)["ess"]
    out = resample_capped_at_ess(th, lw, seed=0)
    assert out["n"] <= np.ceil(ess), f"resampled {out['n']} > ESS {ess:.1f}"
    assert out["theta"].shape == (out["n"], 3)


# --------------------------------------------------------------------------
# The vectorised column-wise W1 (instead of one scipy call per projection in a
# Python loop). It is an IDENTITY for equal-size unweighted samples, so it is
# pinned against scipy directly.
# --------------------------------------------------------------------------

def test_w1_columns_matches_scipy_exactly():
    from scipy.stats import wasserstein_distance

    from simreturn.inference.posterior_metrics import _w1_columns

    rng = np.random.default_rng(0)
    pa = rng.normal(size=(400, 12))
    pb = rng.normal(loc=0.3, scale=1.4, size=(400, 12))
    got = _w1_columns(pa, pb)
    want = np.array([wasserstein_distance(pa[:, k], pb[:, k]) for k in range(12)])
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_w1_columns_falls_back_when_weighted_or_ragged():
    from scipy.stats import wasserstein_distance

    from simreturn.inference.posterior_metrics import _w1_columns

    rng = np.random.default_rng(1)
    pa, pb = rng.normal(size=(200, 5)), rng.normal(size=(350, 5))
    np.testing.assert_allclose(
        _w1_columns(pa, pb),
        [wasserstein_distance(pa[:, k], pb[:, k]) for k in range(5)], atol=1e-12)

    wa = rng.random(200); wa /= wa.sum()
    wb = rng.random(200); wb /= wb.sum()
    pb2 = rng.normal(size=(200, 5))
    np.testing.assert_allclose(
        _w1_columns(pa, pb2, wa, wb),
        [wasserstein_distance(pa[:, k], pb2[:, k], u_weights=wa, v_weights=wb)
         for k in range(5)], atol=1e-12)


def test_self_null_honours_n_sub_and_grows_as_the_sample_shrinks():
    """The W1 finite-sample floor falls like n^(-1/2); `n_sub` must control it.

    A null computed at a different sample size from the value is
    uninterpretable: two large halves give a floor many times smaller than a
    small-vs-large comparison has, purely from sample size.
    """
    from simreturn.inference.posterior_metrics import wasserstein_self_null

    ref = np.random.default_rng(3).normal(size=(40000, 3))
    big = wasserstein_self_null(ref, n_rep=6, n_proj=16, seed=0, n_sub=8000)
    small = wasserstein_self_null(ref, n_rep=6, n_proj=16, seed=0, n_sub=500)
    assert small["sliced_w1_null_median"] > big["sliced_w1_null_median"]
    ratio = small["sliced_w1_null_median"] / big["sliced_w1_null_median"]
    assert 2.0 < ratio < 6.0, f"expected ~sqrt(16)=4, got {ratio:.2f}"
