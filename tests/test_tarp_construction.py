"""TARP's two credibility values must be calibrated under H0.

Two independent defects in a naive construction can together make TARP
contradict the marginal SBC with a confident "overconfident posterior" verdict
that is entirely artefact:

1. **Self-reference.** The centred variant took the posterior MEAN from the draws
   and then ranked the truth against those SAME draws. The draws are deflated
   toward a centre they helped define; the truth is not. The truth ranks outward,
   coverage reads low, by ~1/n_post.

2. **Discreteness.** `f = count / n_post` is a lattice of `n_post + 1` values, and
   KS-testing it against a CONTINUOUS uniform rejects once the KS critical value
   drops below the lattice step. At 6144 trials and 64 draws that is 0.0174
   against 1/64 = 0.0156, so a perfectly calibrated posterior is GUARANTEED to
   fail. Same defect class as `rank / n_post` in SBC.

The fix is split-half for the centre and `(count + U) / (n_post + 1)` for the value.
These tests are the guard, and they assert RATES over seeds, never one p-value.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kstest


def _calibrated(n_trials, n_post, p, seed):
    """Truth and draws exchangeable given x: the exact H0 for any coverage test."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=(n_trials, p))
    th = mu + rng.normal(size=(n_trials, p))
    dr = mu[:, None, :] + rng.normal(size=(n_trials, n_post, p))
    return th, dr, rng


def _centred(th, dr, rng, *, split_half: bool, randomise: bool):
    n, n_post, _ = dr.shape
    if split_half:
        h = max(n_post // 2, 1)
        mean = dr[:, :h].mean(1)
        comp = np.linalg.norm(dr[:, h:] - mean[:, None, :], axis=2)
    else:
        mean = dr.mean(1)
        comp = np.linalg.norm(dr - mean[:, None, :], axis=2)
    dt = np.linalg.norm(th - mean, axis=1)
    cnt = (comp < dt[:, None]).sum(1)
    m = comp.shape[1]
    return ((cnt + rng.random(n)) / (m + 1.0)) if randomise else (cnt / m)


def _randref(th, dr, rng, *, randomise: bool):
    n, n_post, _ = dr.shape
    ref = th[rng.permutation(n)]
    dp = np.linalg.norm(dr - ref[:, None, :], axis=2)
    dt = np.linalg.norm(th - ref, axis=1)
    cnt = (dp < dt[:, None]).sum(1)
    return ((cnt + rng.random(n)) / (n_post + 1.0)) if randomise else (cnt / n_post)


def _reject_rate(fn, n_seeds=10, n_trials=4000, n_post=64, p=10, alpha=0.05):
    hits = 0
    for s in range(n_seeds):
        th, dr, rng = _calibrated(n_trials, n_post, p, 100 + s)
        hits += kstest(fn(th, dr, rng), "uniform").pvalue < alpha
    return hits / n_seeds


# ------------------------------------------------------------- the fixed form


def test_centred_split_half_randomised_is_calibrated():
    r = _reject_rate(lambda t, d, g: _centred(t, d, g, split_half=True, randomise=True))
    assert r <= 0.25, f"the FIXED centred TARP rejects the null {r:.2f} of the time"


def test_random_reference_randomised_is_calibrated():
    r = _reject_rate(lambda t, d, g: _randref(t, d, g, randomise=True))
    assert r <= 0.25, f"the FIXED random-ref TARP rejects the null {r:.2f} of the time"


def test_fixed_centred_excess_is_near_zero_under_the_null():
    th, dr, rng = _calibrated(6000, 64, 10, 7)
    f = _centred(th, dr, rng, split_half=True, randomise=True)
    assert abs(float((f < 0.5).mean() - 0.5)) < 0.02


# ------------------------------------- the defects, so nobody reverts the fix


def test_discreteness_alone_breaks_the_ks_test():
    """The raw lattice-valued f must fail KS at a trial count where the critical
    value is below the lattice step, even though the posterior is perfect."""
    r = _reject_rate(lambda t, d, g: _centred(t, d, g, split_half=True, randomise=False),
                     n_trials=6000, n_post=64)
    assert r >= 0.8, (
        "expected the DISCRETE credibility value to fail KS at 6000 trials with "
        "n_post=64 (critical value 0.0176 < lattice step 0.0156). If this now "
        "passes, re-derive the argument before relaxing the randomisation."
    )


def test_self_reference_biases_the_centred_coverage_low():
    """Ranking the truth against the same draws that defined the mean pushes the
    coverage down by ~1/n_post."""
    th, dr, rng = _calibrated(6000, 64, 10, 11)
    f_self = _centred(th, dr, rng, split_half=False, randomise=True)
    f_split = _centred(th, dr, rng, split_half=True, randomise=True)
    e_self = float((f_self < 0.5).mean() - 0.5)
    e_split = float((f_split < 0.5).mean() - 0.5)
    assert e_self < -0.005, f"self-referenced excess should be biased LOW; got {e_self:+.4f}"
    assert abs(e_split) < abs(e_self), (
        f"split-half ({e_split:+.4f}) must be closer to zero than self-referenced "
        f"({e_self:+.4f})"
    )


def test_bias_scales_like_one_over_n_post():
    """The self-reference bias is ~1/n_post, so it shrinks when n_post grows. This
    is why it shows far more weakly at n_post = 300 than at n_post = 64."""
    es = {}
    for n_post in (16, 128):
        th, dr, rng = _calibrated(4000, n_post, 10, 13)
        f = _centred(th, dr, rng, split_half=False, randomise=True)
        es[n_post] = abs(float((f < 0.5).mean() - 0.5))
    assert es[16] > 2 * es[128], (
        f"expected the bias to shrink with n_post; got {es}"
    )


# ------------------------------------------------------ the source still fixed


def test_diagnostics_tarp_uses_split_half_and_randomises():
    """Guard the source itself, since both defects are invisible in the output.

    `_tarp_cached` is split into three pieces so a CHUNKED sweep can reproduce
    it bit-for-bit (`cli/diag_chunk.py`); the guard checks each piece for the
    property it owns (which localises a failure) and checks that
    the single-job entry point still routes through all three rather than having
    grown a second copy of the reduction.
    """
    import inspect

    from simreturn.cli import diagnostics as d

    counts = inspect.getsource(d._tarp_trial_counts)
    assert "post[:half].mean(axis=0)" in counts, "centred TARP is no longer split-half"
    assert "post[half:]" in counts, "centred TARP ranks against the mean's own draws"

    red = inspect.getsource(d._tarp_reduce)
    assert "jitter_random_ref" in red and "(int(n_post) + 1.0)" in red, (
        "the random-reference credibility value is no longer randomised"
    )
    assert "jitter_centred" in red and "(c_size + 1.0)" in red, (
        "the centred credibility value is no longer randomised"
    )
    assert "centred_ranks" in red, "the centred credibility values are not exposed"

    refs = inspect.getsource(d._tarp_refs_and_jitter)
    assert "default_rng(seed + 999)" in refs, (
        "the TARP rng stream moved; `cli/diag_chunk` slices full-length draws "
        "from exactly this stream and its parity test depends on the seed"
    )

    entry = inspect.getsource(d._tarp_cached)
    for fn in ("_tarp_refs_and_jitter(", "_tarp_trial_counts(", "_tarp_reduce("):
        assert fn in entry, (
            f"the single-job TARP path no longer calls {fn}; a second copy of the "
            "construction is exactly how the two defects above came back"
        )


def test_probe_mini_tarp_randomises():
    import inspect

    from simreturn.training import probes

    src = inspect.getsource(probes.mini_sbc_tarp_probe)
    assert "rng.random()) / (int(n_post) + 1.0)" in src, (
        "the in-training mini-TARP no longer randomises its credibility value"
    )


# ---------------------------------------------------------------------------
# The scheduled gate's STATISTIC. The signed DRP coverage area has no power to
# stop on.
# ---------------------------------------------------------------------------

def _informative(c, n_trials, n_post, p, s, seed, rho=0.0):
    """Exactly-valid DRP/SBC null at c = 1, with an INFORMATIVE posterior.

    `s` is the posterior sigma as a fraction of the prior scale. The shipped
    `_model_ranks` calibration is the s = 1 corner of this family (posterior as
    wide as the prior, centred at zero); real runs sit near s = 0.05.
    """
    rng = np.random.default_rng(seed)
    C = np.full((p, p), rho) + (1 - rho) * np.eye(p)
    L = np.linalg.cholesky(C) * s
    mu = rng.normal(size=(n_trials, p)) * np.sqrt(max(0.0, 1 - s * s))
    th = mu + rng.normal(size=(n_trials, p)) @ L.T
    dr = mu[:, None, :] + (c * rng.normal(size=(n_trials, n_post, p))) @ L.T
    return th, dr, rng


def test_the_var_calibration_is_exact_at_c_one_for_any_n_post():
    """`Var(u) = 1/12` at c = 1 is not a fit, it is the closed form, so it must
    hold to machine precision at every draw count."""
    from simreturn.training.tarp_probe import _var_of_c

    for n_post in (8, 16, 64, 256, 1024):
        assert abs(_var_of_c(1.0, n_post) - 1.0 / 12.0) < 1e-9, n_post


def test_the_var_calibration_round_trips():
    from simreturn.training.tarp_probe import (
        _var_of_c, build_var_calibration, c_from_var,
    )

    cal = build_var_calibration(64)
    for c in (0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6, 2.0, 2.5):
        assert abs(c_from_var(_var_of_c(c, 64), cal) - c) < 1e-3, c


def test_the_signed_area_is_blind_to_width_on_an_informative_posterior():
    """The signed area's blindness to width, as a regression guard.

    In the informative limit the DRP rank is `Phi(G/c)`, symmetric about 1/2 for
    EVERY c, so the signed area (= 1/2 - mean rank) vanishes at leading order.
    The sensitivity therefore collapses as the posterior sharpens, and the
    calibration map (built at s = 1) reports a 2x-too-broad posterior as
    `c_hat ~ 1.05`, well inside its own noise.
    """
    from simreturn.training.tarp_probe import (
        build_c_calibration, c_from_area, coverage_area, drp_ranks,
    )

    p, n_post, N = 7, 64, 60_000
    slopes = {}
    for s in (1.0, 0.05):
        areas = []
        for c in (0.85, 1.15):
            th, dr, rng = _informative(c, N, n_post, p, s, seed=int(100 * s) + 3)
            ref = rng.normal(size=th.shape) if s == 1.0 else \
                rng.uniform(-1, 1, size=th.shape)
            areas.append(coverage_area(drp_ranks(th, dr, ref)))
        slopes[s] = (areas[1] - areas[0]) / 0.30

    assert slopes[1.0] > 0.5, "the s = 1 corner is where the shipped map is fitted"
    assert slopes[0.05] < 0.10, (
        f"the area still has slope {slopes[0.05]:.3f} at s = 0.05; the run55 "
        "collapse is supposed to be reproduced here")
    assert slopes[1.0] / slopes[0.05] > 8, (
        f"expected an order-of-magnitude collapse, got "
        f"{slopes[1.0]/slopes[0.05]:.1f}x")

    # And the practical consequence: a 2x-too-broad posterior reads ~1.05.
    cal = build_c_calibration(p, n_post)
    th, dr, rng = _informative(2.0, N, n_post, p, 0.05, seed=11)
    ref = rng.uniform(-1, 1, size=th.shape)
    c_hat = c_from_area(coverage_area(drp_ranks(th, dr, ref)), cal)
    assert c_hat < 1.10, f"expected the map to compress 2.0 -> ~1.05, got {c_hat:.3f}"


def test_the_rank_variance_recovers_the_width_where_the_area_cannot():
    """Same draws, same budget, at the geometry the runs actually have."""
    from simreturn.training.tarp_probe import (
        build_var_calibration, sbc_uniforms, var_statistic,
    )

    p, n_post, N = 7, 64, 60_000
    cal = build_var_calibration(n_post)
    for rho in (0.0, 0.5, 0.9):
        for c in (0.7, 0.85, 1.0, 1.15, 1.3):
            th, dr, rng = _informative(c, N, n_post, p, 0.05,
                                       seed=int(1000 * rho) + int(100 * c), rho=rho)
            st = var_statistic(sbc_uniforms(th, dr, rng), n_post, cal)
            assert abs(st["c_hat"] - c) < 0.03, (
                f"rho={rho} c={c}: recovered {st['c_hat']:.4f}")


def test_the_reported_var_se_matches_the_actual_scatter():
    """The SE is EMPIRICAL and must track the truth as the cross-parameter
    correlation grows: that is the whole reason it is not the null formula."""
    from simreturn.training.tarp_probe import (
        build_var_calibration, sbc_uniforms, var_statistic,
    )

    p, n_post, n_trials = 7, 64, 64
    cal = build_var_calibration(n_post)
    prev = 0.0
    for rho in (0.0, 0.5, 0.9):
        rep, act = [], []
        for k in range(150):
            th, dr, rng = _informative(1.0, n_trials, n_post, p, 0.05,
                                       seed=10_000 * int(10 * rho) + k, rho=rho)
            st = var_statistic(sbc_uniforms(th, dr, rng), n_post, cal)
            rep.append(st["se_c"]); act.append(st["c_hat"])
        reported, actual = float(np.mean(rep)), float(np.std(act, ddof=1))
        assert 0.80 < reported / actual < 1.25, (
            f"rho={rho}: reported SE {reported:.4f} vs actual {actual:.4f}")
        assert reported > prev, "the SE must GROW with correlation"
        prev = reported


def test_the_probe_dispatches_away_from_the_batched_sampler_for_fm():
    """The probe resolves the checkpoint's sampler family before choosing a path
    rather than assuming the batched one serves it, and a failing probe is
    printed: a probe that fails silently leaves a run with no calibration gate."""
    import inspect

    from simreturn.training import tarp_probe

    src = inspect.getsource(tarp_probe._draw_posteriors)
    assert "_effective_sampler_kind" in src, (
        "the probe must resolve the checkpoint's sampler family before choosing "
        "a path, not assume the batched one exists")
    assert "sample_posterior_batched" in src and "sample_posterior(" in src, (
        "both paths must be reachable")
    assert "run_tarp" in dir(tarp_probe)
    # and the caller must SAY SO when a probe fails, not only write a column
    loop_src = inspect.getsource(
        __import__("simreturn.training.loop", fromlist=["x"]))
    i = loop_src.find('row["tarp_err"]')
    assert i > 0 and "TARP FAILED" in loop_src[i:i + 400], (
        "a scheduled TARP failure must be printed, not buried in the JSONL")
