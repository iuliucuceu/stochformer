"""Tests for `simreturn.inference.rank_stats`.

The point of these tests is calibration, not plumbing: a rank statistic that
rejects a CORRECT posterior is worse than no statistic at all, because it turns
into a false alarm that costs a run. Every test below either checks the null or
checks that a known defect is detected in the right DIRECTION.

The trap this module exists to avoid: mapping ranks to uniforms as
`rank / n_post` gives a lattice of `n_post + 1` points rather than [0, 1]. At 256
trials x 300 draws the resulting KS bias is 2% of the critical value and
invisible; at 4096 trials x 64 draws it is 37% of it.
`test_rank_to_uniform_is_exactly_uniform`
and `test_old_rank_over_npost_map_is_biased` pin both halves of that.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kstest

from simreturn.inference.rank_stats import (
    OUTER_Q,
    STATISTICS,
    combine_pvalues_fisher,
    family_statistics,
    radius_ranks,
    rank_statistics,
    rank_to_uniform,
    self_test,
)


def _calibrated_ranks(n_trials, n_post, p, seed=0):
    """Ranks from an EXACTLY calibrated setup: truth and draws iid from the same
    distribution, so every rank statistic must be uniform under H0."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=(n_trials, p))
    draws = rng.normal(size=(n_trials, n_post, p))
    return theta, draws, (draws < theta[:, None, :]).sum(1)


# --------------------------------------------------------------- the map


@pytest.mark.parametrize("n_post", [8, 32, 64, 300])
def test_rank_to_uniform_is_exactly_uniform(n_post):
    """The randomised map is uniform at ANY n_post, which is the whole point."""
    rng = np.random.default_rng(1)
    # ranks uniform on {0..n_post} is exactly the H0 distribution
    ranks = rng.integers(0, n_post + 1, size=40000)
    u = rank_to_uniform(ranks, n_post, rng=rng)
    assert u.min() > 0.0 and u.max() < 1.0
    assert kstest(u, "uniform").pvalue > 0.01, (
        f"randomised rank map is not uniform at n_post={n_post}"
    )
    assert abs(u.mean() - 0.5) < 0.01
    assert abs(u.std() - 1 / np.sqrt(12)) < 0.01


def test_old_rank_over_npost_map_is_biased():
    """The `rank / n_post` map, and why it is not used.

    Not a test of our code: a test that the REASON for the change is real, so
    nobody reverts it as cosmetic.
    """
    rng = np.random.default_rng(2)
    n_post, n_trials = 64, 4096
    ranks = rng.integers(0, n_post + 1, size=n_trials)
    p_old = kstest(ranks / float(n_post), "uniform").pvalue
    p_new = kstest(rank_to_uniform(ranks, n_post, rng=rng), "uniform").pvalue
    assert p_old < 0.01, (
        "expected the rank/n_post map to be detectably non-uniform at "
        "n_trials=4096, n_post=64; if this now passes, re-derive the bias before "
        "relaxing anything"
    )
    assert p_new > 0.01


def test_rank_to_uniform_rejects_out_of_range():
    with pytest.raises(ValueError, match="ranks must lie in"):
        rank_to_uniform(np.array([0, 5, 70]), 64)
    with pytest.raises(ValueError, match="n_post must be positive"):
        rank_to_uniform(np.array([0, 1]), 0)


# --------------------------------------------------- the per-parameter stats


def test_all_statistics_are_calibrated_under_the_null():
    """Every statistic must have ~5% rejection on a correct posterior."""
    _, _, ranks = _calibrated_ranks(2000, 64, 40, seed=3)
    u = rank_to_uniform(ranks, 64, rng=np.random.default_rng(3))
    for stat in STATISTICS:
        pv = np.array([rank_statistics(u[:, j])[stat] for j in range(u.shape[1])])
        frac = float((pv < 0.05).mean())
        assert frac < 0.25, f"{stat} rejects the null {frac:.2f} of the time (40 params)"


def test_variance_statistic_direction_over_dispersed():
    """An over-dispersed posterior must give var_z < 0 and a small one-sided p."""
    rng = np.random.default_rng(4)
    n_trials, n_post = 4000, 64
    theta = rng.normal(size=n_trials)
    draws = rng.normal(scale=1.3, size=(n_trials, n_post))
    ranks = (draws < theta[:, None]).sum(1)
    st = rank_statistics(rank_to_uniform(ranks, n_post, rng=rng))
    assert st["var_z"] < -3.0, f"expected var_z << 0, got {st['var_z']}"
    assert st["var"] < 1e-3
    assert st["sd_u"] < 1 / np.sqrt(12), "over-dispersed q must CONCENTRATE the ranks"


def test_variance_statistic_direction_under_dispersed():
    """And an under-dispersed (overconfident) posterior the other way."""
    rng = np.random.default_rng(5)
    n_trials, n_post = 4000, 64
    theta = rng.normal(size=n_trials)
    draws = rng.normal(scale=0.75, size=(n_trials, n_post))
    ranks = (draws < theta[:, None]).sum(1)
    st = rank_statistics(rank_to_uniform(ranks, n_post, rng=rng))
    assert st["var_z"] > 3.0, f"expected var_z >> 0, got {st['var_z']}"
    assert st["var"] > 0.999, "the one-sided-LOW p must be large for under-dispersion"
    assert st["var_p_two_sided"] < 1e-3
    assert st["sd_u"] > 1 / np.sqrt(12)


def test_variance_beats_ks_on_a_dispersion_defect():
    """The reason for the variance test: at the same budget it
    detects a modest over-dispersion where KS does not."""
    rng = np.random.default_rng(6)
    n_trials, n_post, n_rep = 256, 300, 120
    ks_hits = var_hits = 0
    for _ in range(n_rep):
        theta = rng.normal(size=n_trials)
        draws = rng.normal(scale=1.10, size=(n_trials, n_post))
        u = rank_to_uniform((draws < theta[:, None]).sum(1), n_post, rng=rng)
        st = rank_statistics(u)
        ks_hits += st["ks"] < 0.05
        var_hits += st["var"] < 0.05
    assert var_hits > 2 * ks_hits + 5, (
        f"expected the variance test to dominate KS on a scale defect; got "
        f"var {var_hits}/{n_rep} vs ks {ks_hits}/{n_rep}"
    )


def test_outer_mass_is_nominal_under_the_null():
    _, _, ranks = _calibrated_ranks(6000, 64, 1, seed=7)
    st = rank_statistics(rank_to_uniform(ranks[:, 0], 64, rng=np.random.default_rng(7)))
    assert abs(st["outer_mass"] - 2 * OUTER_Q) < 0.02


def test_rank_statistics_refuses_one_trial():
    with pytest.raises(ValueError, match="at least 2 trials"):
        rank_statistics(np.array([0.5]))


# ------------------------------------------------------------- combination


def test_fisher_combination_is_uniform_under_the_null():
    rng = np.random.default_rng(8)
    combined = [combine_pvalues_fisher(rng.random(6)) for _ in range(4000)]
    assert kstest(combined, "uniform").pvalue > 0.01


def test_fisher_combination_handles_zeros_and_empty():
    assert combine_pvalues_fisher([0.0, 0.5]) < 1e-6
    assert np.isnan(combine_pvalues_fisher([]))


def test_family_statistics_shape_and_keys():
    _, _, ranks = _calibrated_ranks(500, 64, 6, seed=9)
    u = rank_to_uniform(ranks, 64, rng=np.random.default_rng(9))
    names = [f"p{i}" for i in range(6)]
    per = {n: rank_statistics(u[:, i]) for i, n in enumerate(names)}
    fam = family_statistics(per, {"a": names[:3], "b": names[3:], "absent": ["zz"]})
    assert set(fam) == {"a", "b"}, "a family with no present parameters must be dropped"
    for rec in fam.values():
        assert rec["n_params"] == 3.0
        for stat in STATISTICS:
            assert 0.0 <= rec[stat] <= 1.0
        assert "mean_var_z" in rec and "mean_outer_z" in rec


# ------------------------------------------------------------- the radius


def _radius_rejection_rates(n_seeds=12, n_trials=300, n_post=64, p=27, base=100):
    """Rejection RATE of the radius KS test over many seeds.

    Calibration has to be tested as a rate, not as one p-value: a single-seed
    assertion `p > 0.01` fails ~1% of the time by construction, and picking the
    seed that does is how a correct statistic gets deleted.
    """
    pt, pn = [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(base + s)
        theta = rng.normal(size=(n_trials, p))
        draws = rng.normal(size=(n_trials, n_post, p))
        u, u_null = radius_ranks(theta, draws, rng=rng)
        pt.append(kstest(u, "uniform").pvalue)
        pn.append(kstest(u_null, "uniform").pvalue)
    return np.array(pt), np.array(pn)


def test_radius_null_rejection_rate_is_not_inflated():
    """Both the truth rank and the self-null must reject at roughly alpha.

    A construction that uses the per-trial sample covariance and ranks the truth
    against the same draws that defined it rejects the null most of the time.
    This test catches that; a single-seed test would not.
    """
    pt, pn = _radius_rejection_rates()
    # 12 seeds at alpha=0.05: P(>= 4 rejections | calibrated) < 0.02, so 4/12 is
    # a real signal and anything at or below 3/12 is consistent with the null.
    assert (pt < 0.05).mean() <= 0.25, (
        f"radius TRUTH rank rejects {(pt < 0.05).mean():.2f} of seeds; "
        "the construction is biased"
    )
    assert (pn < 0.05).mean() <= 0.25, (
        f"radius SELF-NULL rejects {(pn < 0.05).mean():.2f} of seeds; "
        "the construction is biased"
    )


def test_radius_mean_is_one_half_under_the_null():
    """The mean is the sharpest single number: it has sd 0.2887/sqrt(n_seeds *
    n_trials) under the null, so pooling seeds makes it a tight check."""
    means_t, means_n = [], []
    for s in range(12):
        rng = np.random.default_rng(500 + s)
        theta = rng.normal(size=(300, 27))
        draws = rng.normal(size=(300, 64, 27))
        u, u_null = radius_ranks(theta, draws, rng=rng)
        means_t.append(u.mean())
        means_n.append(u_null.mean())
    se = (1 / np.sqrt(12)) / np.sqrt(12 * 300)
    assert abs(np.mean(means_t) - 0.5) < 5 * se, (
        f"radius TRUTH mean {np.mean(means_t):.4f} is more than 5 se from 0.5"
    )
    assert abs(np.mean(means_n) - 0.5) < 5 * se, (
        f"radius SELF-NULL mean {np.mean(means_n):.4f} is more than 5 se from 0.5"
    )


def test_radius_detects_over_dispersion():
    """A uniformly over-dispersed posterior must push the truth's radius rank DOWN
    (the truth sits nearer the centre than the draws do)."""
    rng = np.random.default_rng(12)
    n_trials, n_post, p = 400, 64, 27
    theta = rng.normal(size=(n_trials, p))
    draws = rng.normal(scale=1.25, size=(n_trials, n_post, p))
    u, u_null = radius_ranks(theta, draws, rng=rng)
    assert u.mean() < 0.42, f"expected the truth's radius rank to fall; got {u.mean():.3f}"
    assert kstest(u, "uniform").pvalue < 1e-3
    # and the self-null must STILL be uniform: it does not know about the defect
    assert kstest(u_null, "uniform").pvalue > 0.01


def test_radius_detects_under_dispersion():
    rng = np.random.default_rng(13)
    n_trials, n_post, p = 400, 64, 27
    theta = rng.normal(size=(n_trials, p))
    draws = rng.normal(scale=0.8, size=(n_trials, n_post, p))
    u, _ = radius_ranks(theta, draws, rng=rng)
    assert u.mean() > 0.58, f"expected the truth's radius rank to rise; got {u.mean():.3f}"


def test_radius_is_invariant_to_a_global_rescale_of_the_metric():
    """Ranks are scale-free, so a mis-specified metric SCALE cannot bias the
    statistic. This is why the pooled covariance is safe to use even when it is
    inflated by between-trial posterior-mean scatter."""
    theta, draws, _ = _calibrated_ranks(200, 64, 8, seed=14)
    u1, _ = radius_ranks(theta, draws, rng=np.random.default_rng(0))
    u2, _ = radius_ranks(theta * 3.0, draws * 3.0, rng=np.random.default_rng(0))
    np.testing.assert_allclose(u1, u2, atol=1e-12)


def test_radius_rejects_bad_shapes():
    rng = np.random.default_rng(15)
    with pytest.raises(ValueError, match="must be \\(n_trials, n_post, p\\)"):
        radius_ranks(rng.normal(size=(10, 3)), rng.normal(size=(10, 3)))
    with pytest.raises(ValueError, match="theta_true must be"):
        radius_ranks(rng.normal(size=(10, 4)), rng.normal(size=(10, 8, 3)))
    with pytest.raises(ValueError, match="n_post >= 4"):
        radius_ranks(rng.normal(size=(10, 3)), rng.normal(size=(10, 2, 3)))


# ------------------------------------------------------------- the self test


def test_self_test_reports_a_calibrated_null():
    """`self_test` is the in-CI smoke check, so this asserts on the quantities
    that are tight at one seed (the pooled uniformity of u, and the means) and
    NOT on the single-seed radius KS p-value, which is a ~1%-per-seed coin flip
    by construction; seed 16 happens to land on it. The rate-based radius
    checks live in their own tests above."""
    res = self_test(n_trials=1500, n_post=64, p=20, seed=16, verbose=False)
    assert res["u_uniformity_ks_p"] > 0.01, "pooled u over 20 params is not uniform"
    assert abs(res["u_mean"] - 0.5) < 0.01
    assert abs(res["u_sd"] - 1 / np.sqrt(12)) < 0.01
    assert abs(res["radius_mean"] - 0.5) < 0.05
    assert abs(res["radius_self_null_mean"] - 0.5) < 0.05
    for stat in STATISTICS:
        assert res[f"{stat}_frac_below_0.05"] < 0.30
