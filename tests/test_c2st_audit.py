"""Sample-comparison diagnostics: C2ST + L-C2ST + KL/JSD (array-only core).

These tests target `simreturn.inference.sample_compare` (and the checkpoint-free
helpers in `embedding_extract`), which consume plain numpy arrays. They never
load a checkpoint or an embedder, so a future embedder/architecture change
cannot break them: the science (the statistic + its calibration) is decoupled
from the network by construction.

Covers:
  - the C2ST self-consistency guardrail (~0.5) and the random subsample
    (a clustered/chain-ordered reference cannot fake AUROC ~1);
  - the coordinate-parity audit (catches normalised-vs-physical mixups);
  - kNN KL + per-param JSD sanity (zero on identical, positive + monotone on
    separated, symmetric KL non-negative, JSD bounded);
  - L-C2ST returns "calibrated" (high p) on a faithful q and "miscalibrated"
    (low p) on a biased q;
  - the embedder-agnostic adapter helpers (band-moment summary shape +
    determinism; param-subtree match/mismatch).
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from simreturn.inference.sample_compare import (  # noqa: E402
    c2st_auroc,
    c2st_self_consistency,
    coordinate_parity_report,
    divergence_matrix,
    jsd_per_param,
    kl_divergence_knn,
    lc2st_local,
    posterior_divergences,
    symmetric_kl_knn,
)


# ---------------------------------------------------------------------------
# C2ST: guardrail + the random-subsample fix
# ---------------------------------------------------------------------------

def test_c2st_guardrail_identical_returns_half():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(3000, 6))
    out = c2st_self_consistency(s, seed=1)
    assert abs(out["auroc"] - 0.5) < 0.06, out


def test_c2st_separated_returns_high():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, size=(2000, 4))
    b = rng.normal(3, 1, size=(2000, 4))
    out = c2st_auroc(a, b, seed=2)
    assert out["auroc"] > 0.95, out


def test_c2st_random_subsample_defeats_chain_order_artifact():
    """Taking the HEAD of a chain-ordered (sorted/clustered) reference fakes a
    high AUROC. A random balanced subsample returns
    ~0.5 when the two sets are genuinely the same distribution, regardless of
    ordering or length imbalance."""
    rng = np.random.default_rng(2)
    a = rng.normal(size=(2000, 5))
    big = rng.normal(size=(200_000, 5))
    # Sort `big` so its head is a clustered, unrepresentative slice.
    big_sorted = big[np.argsort(big[:, 0])]
    out = c2st_auroc(a, big_sorted, seed=3)
    assert abs(out["auroc"] - 0.5) < 0.06, out
    assert out["n"] == 2000  # balanced to the smaller set


def test_c2st_nan_when_too_few():
    a = np.random.default_rng(0).normal(size=(10, 3))
    out = c2st_auroc(a, a, n_folds=5)
    assert np.isnan(out["auroc"])


# ---------------------------------------------------------------------------
# Coordinate-parity audit
# ---------------------------------------------------------------------------

def test_parity_ok_same_scale():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, size=(1000, 4))
    b = rng.normal(0.2, 1.1, size=(1000, 4))  # mild, real shift
    rep = coordinate_parity_report(a, b)
    assert rep["parity_ok"], rep["message"]


def test_parity_flags_normalised_vs_physical():
    """One set in physical units (~1e-41), the other normalised to [-1, 1]:
    an order-of-magnitude scale/location mismatch the audit must catch."""
    rng = np.random.default_rng(0)
    physical = rng.normal(-41.8, 0.01, size=(1000, 1))
    normalised = rng.uniform(-1, 1, size=(1000, 1))
    rep = coordinate_parity_report(physical, normalised)
    assert not rep["parity_ok"], rep


# ---------------------------------------------------------------------------
# kNN KL + per-param JSD
# ---------------------------------------------------------------------------

def test_kl_zero_on_identical_distribution():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4000, 4))
    b = rng.normal(size=(4000, 4))
    assert abs(symmetric_kl_knn(a, b)) < 0.3


def test_kl_positive_and_monotone_in_separation():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, size=(4000, 3))
    near = rng.normal(1, 1, size=(4000, 3))
    far = rng.normal(3, 1, size=(4000, 3))
    k_near = symmetric_kl_knn(a, near)
    k_far = symmetric_kl_knn(a, far)
    assert 0.0 <= k_near < k_far


def test_jsd_bounded_and_zero_on_identical():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3000, 5))
    b = rng.normal(size=(3000, 5))
    c = rng.normal(2, 1, size=(3000, 5))
    jab = jsd_per_param(a, b)
    jac = jsd_per_param(a, c)
    assert np.all((jab >= 0) & (jab <= 1.0 + 1e-9))
    assert jab.mean() < 0.05 < jac.mean()


def test_posterior_divergences_bundle_keys():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(2000, 3))
    b = rng.normal(size=(2000, 3))
    out = posterior_divergences(a, b, names=["x", "y", "z"])
    assert set(out) >= {"sym_kl_knn", "jsd_mean", "jsd_per_param", "param_names"}
    assert out["jsd_per_param"].shape == (3,)


def test_divergence_matrix_symmetric_zero_diag():
    rng = np.random.default_rng(0)
    sets = [rng.normal(m, 1, size=(1500, 3)) for m in (0.0, 1.0, 4.0)]
    M = divergence_matrix(sets)
    assert np.allclose(np.diag(M), 0.0)
    assert np.allclose(M, M.T)
    assert M[0, 2] > M[0, 1]  # farther sets => larger divergence


# ---------------------------------------------------------------------------
# L-C2ST core: calibrated vs miscalibrated
# ---------------------------------------------------------------------------

def _lc2st_case(rng, q_scale=1.0, q_shift=0.0, n=350):
    """1-D theta whose true posterior given x is N(0.7*x0, 1)."""
    x = rng.normal(0, 1, size=(n, 2))
    mu = x[:, :1] * 0.7
    z_joint = mu + rng.normal(0, 1, size=(n, 1))             # true posterior draw
    z_q = mu + q_shift + q_scale * rng.normal(0, 1, size=(n, 1))  # estimator draw
    return x, z_joint, z_q


def test_lc2st_distinguishes_calibrated_from_miscalibrated():
    """The discriminative property L-C2ST must have: a faithful q is NOT flagged
    (high p, small statistic) while a strongly biased q IS (low p, larger
    statistic). Asserted relatively (mis is more significant than cal) so the
    test is robust to the coarse p-value granularity of a small permutation null;
    the absolute n_null default for real use is 100."""
    rng = np.random.default_rng(0)
    xo = np.zeros((1, 2))

    # Calibrated: q == true posterior. Evaluate at the true posterior N(0, 1).
    x, zj, zq = _lc2st_case(rng)
    z_obs_cal = rng.normal(0, 1, size=(250, 1))
    cal = lc2st_local(zj, x, zq, x, z_obs_cal, xo, n_null=15, seed=1)

    # Strongly miscalibrated: q over-dispersed (scale 2.5) and shifted (+1.5).
    x2, zj2, zq2 = _lc2st_case(rng, q_scale=2.5, q_shift=1.5)
    z_obs_mis = 1.5 + 2.5 * rng.normal(0, 1, size=(250, 1))
    mis = lc2st_local(zj2, x2, zq2, x2, z_obs_mis, xo, n_null=15, seed=2)

    assert cal["probs_at_obs"].shape == (250,)
    assert mis["stat"] > cal["stat"]                 # larger deviation from 0.5
    # NOTE: no single-seed P-VALUE claim here, and none should be added. With
    # n_null=15 the p-value floor is 1/16 = 0.0625, so under H0 a single seed
    # lands at or below 0.1 about 12% of the time BY CONSTRUCTION.
    #
    # What is asserted is the comparison of the STATISTIC, which is continuous
    # rather than quantised into n_null + 1 levels and is therefore stable. The
    # p-value behaviour is asserted as rates in the two tests below.


def test_lc2st_power_on_a_large_defect_is_a_rate():
    """The power claim, as a RATE (never one seed's p-value).

    The threshold is loose enough to absorb the occasional unlucky small-n draw
    and still fail loudly if power collapses.
    """
    n_seeds, n_null = 12, 15
    xo = np.zeros((1, 2))
    hits = 0
    for s in range(n_seeds):
        rng = np.random.default_rng(500 + s)      # fresh per seed, not shared
        x, zj, zq = _lc2st_case(rng, q_scale=2.5, q_shift=1.5)
        z_obs = 1.5 + 2.5 * rng.normal(0, 1, size=(250, 1))
        out = lc2st_local(zj, x, zq, x, z_obs, xo, n_null=n_null, seed=s)
        hits += int(out["p_value"] <= 1.0 / (n_null + 1))
    assert hits >= 10, f"detected a gross defect only {hits}/{n_seeds} times"


def test_lc2st_type_I_error_is_controlled():
    """The faithful-q claim, asserted as a RATE over seeds (never one p-value).

    This version is sized to stay cheap, so it only catches a GROSSLY broken
    classifier.
    """
    n_seeds, n_null, alpha = 12, 9, 0.1     # floor = 1/10, so alpha must be 0.1
    rng = np.random.default_rng(7)
    xo = np.zeros((1, 2))
    hits = 0
    for s in range(n_seeds):
        x, zj, zq = _lc2st_case(rng)                 # q == p: the null is TRUE
        z_obs = rng.normal(0, 1, size=(200, 1))
        out = lc2st_local(zj, x, zq, x, z_obs, xo, n_null=n_null, seed=s)
        hits += int(out["p_value"] <= alpha)
    # Under H0, hits ~ Binomial(12, 0.1): P(hits >= 5) = 0.003, so 4 is a safe
    # non-flaky ceiling that still fails loudly if the classifier starts
    # rejecting a faithful posterior most of the time.
    assert hits <= 4, f"rejected a faithful q {hits}/{n_seeds} times at {alpha}"


def test_lc2st_probability_map_points_the_right_way():
    """Pin the SIGN of `probs_at_obs`. Documented backwards, it turns an
    over-confident posterior into a diagnosis of over-dispersion: the exact
    inversion of the failure that matters.

    Class 1 is the TRUE JOINT, so d = p / (p + q), and therefore
        d > 0.5  <=>  p > q  =>  q UNDER-populates,
        d < 0.5  <=>  q > p  =>  q OVER-populates.
    Here q is shifted to HIGH theta, so q has excess mass at high theta (d must
    be LOW there) and is missing mass at low theta (d must be HIGH there).
    """
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=(n, 1))
    z_joint = rng.normal(0.0, 1.0, size=(n, 1))   # true posterior N(0, 1)
    z_q = rng.normal(1.0, 1.0, size=(n, 1))       # estimator N(+1, 1)

    grid = np.linspace(-2.5, 3.5, 25).reshape(-1, 1)
    out = lc2st_local(z_joint, x, z_q, x, grid, np.zeros(1), n_null=3, seed=1)
    d = out["probs_at_obs"]

    d_low = d[grid.ravel() < -0.5].mean()    # region where p > q
    d_high = d[grid.ravel() > 1.5].mean()    # region where q > p
    assert d_low > 0.5, f"d must exceed 0.5 where p > q; got {d_low:.3f}"
    assert d_high < 0.5, f"d must fall below 0.5 where q > p; got {d_high:.3f}"
    assert d_low > d_high


def _memorising_classifier(seed: int):
    """An UNREGULARISED MLP with no early stopping, on purpose.

    The test below pins the GUARD, so it supplies its own broken classifier
    rather than lean on the shipped default being broken (it is not).
    """
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(hidden_layer_sizes=(64,), activation="relu",
                         solver="lbfgs", alpha=1e-6, max_iter=400,
                         random_state=seed)


def test_lc2st_flags_a_saturated_classifier_as_powerless():
    """A memorising classifier saturates the observed statistic AND its null, so
    the p-value stays uniform and a non-rejection means nothing. That must be
    reported, not silently passed off as calibration (n_cal=128 against 31
    features gives in-sample AUROC 1.0)."""
    rng = np.random.default_rng(0)
    n, m, dx = 64, 15, 16                # deliberately starved: 128 rows, 31 feats
    x = rng.normal(size=(n, dx))
    z_joint = rng.normal(size=(n, m))
    z_q = rng.normal(size=(n, m))        # q == p, so ONLY the classifier can fail
    obs = rng.normal(size=(200, m))

    with pytest.warns(RuntimeWarning, match="little or no statistical power"):
        out = lc2st_local(z_joint, x, z_q, x, obs, np.zeros(dx), n_null=5, seed=0,
                          clf_factory=_memorising_classifier)
    assert out["saturated"] is True
    assert out["null_median"] > 0.125       # half the 0.25 ceiling
    assert out["auroc_train"] > 0.95        # memorisation, not signal


def test_lc2st_default_classifier_is_not_saturated_on_the_real_geometry():
    """The counterpart: why the default classifier is regularised.

    A realistic feature geometry (theta 15 + x 16 = 31 features) with a
    FAITHFUL q, at a realistic n_cal. The shipped default must leave the null far
    below the flag line, or every future run reports NO POWER and the diagnostic
    is decorative. Marked slow-ish but kept cheap by a modest n_null.
    """
    rng = np.random.default_rng(0)
    n, m, dx = 1024, 15, 16
    x = rng.normal(size=(n, dx))
    mu = x[:, :1] * 0.7
    z_joint = mu + rng.normal(size=(n, m))
    z_q = mu + rng.normal(size=(n, m))      # q == p
    obs = rng.normal(size=(200, m))

    out = lc2st_local(z_joint, x, z_q, x, obs, np.zeros(dx), n_null=5, seed=0)
    assert out["saturated"] is False, out["null_median"]
    assert out["null_median"] < 0.125
    assert out["auroc_train"] < 0.95, "the default classifier is memorising again"


# ---------------------------------------------------------------------------
# Embedder-agnostic adapter helpers (no checkpoint, no embedder)
# ---------------------------------------------------------------------------

def test_band_moment_summary_shape_and_determinism():
    from simreturn.inference.embedding_extract import _band_moment_summary

    rng = np.random.default_rng(0)
    flats = rng.normal(size=(8, 30)).astype(np.float32)
    data_nid = np.repeat(np.array([13, 14, 15]), 10)  # 3 bands of 10
    a = _band_moment_summary(flats, data_nid)
    b = _band_moment_summary(flats, data_nid)
    assert a.shape == (8, 3 * 5)  # 3 bands * 5 moments
    assert np.allclose(a, b)


def test_extract_embedder_params_match_and_mismatch():
    from simreturn.inference.embedding_extract import _extract_embedder_params

    skeleton = {"emb/lin": {"w": np.zeros((2, 2)), "b": np.zeros((2,))}}
    full = {
        "emb/lin": {"w": np.ones((2, 2)), "b": np.ones((2,))},
        "other/lin": {"w": np.ones((3, 3))},
    }
    got = _extract_embedder_params(skeleton, full)
    assert got is not None and np.allclose(got["emb/lin"]["w"], 1.0)
    # missing module -> None
    assert _extract_embedder_params({"absent/lin": {"w": np.zeros((2, 2))}}, full) is None
    # shape mismatch -> None
    bad = {"emb/lin": {"w": np.zeros((4, 4)), "b": np.zeros((2,))}}
    assert _extract_embedder_params(bad, full) is None
