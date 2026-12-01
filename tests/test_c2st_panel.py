"""The C2ST panel: three classifiers, each with its own null.

The property under test is not "AUROC is large" but "the reported `z` is
calibrated": ~0 when the two clouds are the same distribution, and growing with
a known width error. Without a null an AUROC is uninterpretable.

KEPT DELIBERATELY SMALL. At n = 2000 per class and 5 folds one fit-set costs
seconds for quad_logreg and random_forest and up to minutes for a (64, 64) MLP,
and the per-observation null multiplies that by `null_reps`. Sizes here are the smallest
that still resolve the properties; the MLP is exercised on the cheap paths only
and excluded from the heavy comparisons, which is also why `c2st_null_pool`
exists for production.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.inference.sample_compare import (
    C2ST_CLASSIFIERS,
    c2st_auroc,
    c2st_null_pool,
    c2st_panel,
    make_c2st_classifier,
)

FAST = ("quad_logreg", "random_forest")   # the MLP is 10-30x these; see the docstring


def _chol(d):
    """ONE fixed covariance per dimension, independent of the draw seed.

    Deriving the covariance from the same generator as the samples would give a
    different DISTRIBUTION per `seed`, so the "null" comparison would really
    compare two unequal correlation structures: |z| far from 0 under the null,
    and a width-error test saturated for every c.
    """
    rng = np.random.default_rng(20260821)
    A = rng.normal(size=(d, d))
    S = A @ A.T / d
    D = np.sqrt(np.diag(S))
    return np.linalg.cholesky(S / np.outer(D, D))


def _draw(n, d, c=1.0, seed=0):
    """`n` draws from N(0, c^2 Sigma_d): same Sigma for every seed."""
    return (np.random.default_rng(seed).normal(size=(n, d)) @ _chol(d).T) * c


def test_all_three_classifiers_build():
    for name in C2ST_CLASSIFIERS:
        assert make_c2st_classifier(name, seed=0) is not None
    with pytest.raises(ValueError):
        make_c2st_classifier("lbfgs_mlp")


def test_default_classifier_is_unchanged_random_forest():
    """run<=53 numbers must stay reproducible: the default path is untouched."""
    a, b = _draw(400, 5, seed=1), _draw(400, 5, seed=2)
    assert c2st_auroc(a, b, seed=7)["auroc"] == c2st_auroc(
        a, b, seed=7, classifier="random_forest")["auroc"]


def test_z_is_near_zero_when_the_two_clouds_are_the_same():
    a, b = _draw(1200, 5, seed=10), _draw(1200, 5, seed=11)
    out = c2st_panel(a, b, classifiers=FAST, n_folds=3, seed=0, null_reps=4)
    for name in FAST:
        assert abs(out[name]["z"]) < 4.0, f"{name}: |z| = {abs(out[name]['z']):.2f}"


def test_z_grows_with_a_known_width_error():
    ref = _draw(1200, 5, seed=20)
    small = _draw(1200, 5, c=1.10, seed=21)
    big = _draw(1200, 5, c=1.50, seed=22)
    o_s = c2st_panel(small, ref, classifiers=FAST, n_folds=3, seed=0, null_reps=4)
    o_b = c2st_panel(big, ref, classifiers=FAST, n_folds=3, seed=0, null_reps=4)
    for name in FAST:
        assert o_b[name]["auroc"] > o_s[name]["auroc"], name
        assert o_b[name]["z"] > 3.0, f"{name}: a 50% width error must be seen"


def test_quad_logreg_beats_random_forest_on_a_pure_scale_difference():
    """The reason quad_logreg is in the panel at all.

    For two Gaussians differing in SCALE the Bayes rule is a function of the
    quadratic form z^T Sigma^-1 z, which polynomial features represent exactly
    and axis-aligned trees approximate badly.
    """
    ref = _draw(3000, 7, seed=30)
    wide = _draw(3000, 7, c=1.25, seed=31)
    q = c2st_auroc(wide, ref, n_folds=3, seed=0, classifier="quad_logreg")["auroc"]
    r = c2st_auroc(wide, ref, n_folds=3, seed=0, classifier="random_forest")["auroc"]
    assert q > r, f"quad {q:.4f} vs RF {r:.4f}"


def test_panel_reports_a_null_for_every_classifier():
    a, b = _draw(800, 4, seed=40), _draw(800, 4, seed=41)
    out = c2st_panel(a, b, classifiers=FAST, n_folds=3, seed=0, null_reps=4)
    for name in FAST:
        r = out[name]
        assert np.isfinite(r["null_mean"]) and r["null_sd"] > 0
        assert abs(r["null_mean"] - 0.5) < 0.06, f"{name} null at {r['null_mean']:.3f}"
        assert r["null_pooled"] is False
    assert out["most_sensitive"] in FAST


def test_pooled_null_matches_the_per_observation_null_and_is_used():
    """Pooling is what makes the production cost tractable, so it must agree."""
    refs = [_draw(800, 4, seed=50 + i) for i in range(4)]
    pool = c2st_null_pool(refs, classifiers=FAST, n_folds=3, seed=0,
                          reps_per_reference=2)
    for name in FAST:
        assert pool[name]["null_reps"] == 8
        assert abs(pool[name]["null_mean"] - 0.5) < 0.06

    a = _draw(800, 4, seed=99)
    out = c2st_panel(a, refs[0], classifiers=FAST, n_folds=3, seed=0, null=pool)
    for name in FAST:
        assert out[name]["null_pooled"] is True
        assert out[name]["null_mean"] == pytest.approx(pool[name]["null_mean"])
        assert out[name]["null_reps"] == 8


@pytest.mark.gpu   # not GPU-needing, but "run on the roomy node": the MLP is 3x the others
def test_mlp_is_wired_and_returns_a_finite_auroc():
    """Exercised on the cheapest possible input: the MLP is 10-30x the others."""
    a, b = _draw(400, 4, seed=60), _draw(400, 4, c=1.6, seed=61)
    out = c2st_auroc(a, b, n_folds=3, seed=0, classifier="mlp")
    assert np.isfinite(out["auroc"]) and out["auroc"] > 0.5
