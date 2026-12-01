"""`lc2st_local` must give the SAME answer batched as it does one at a time.

The classifier's training data does not depend on the observation (only the
evaluation features do), so one set of `n_null` permutation fits serves every
observation. Running them per observation multiplies the cost by the number of
observations for nothing.

The saving is only legitimate if the batched path is numerically identical to the
per-observation path at a matched seed, so that is the first test here.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.inference.sample_compare import lc2st_local


def _fast_clf(seed: int):
    """A cheap classifier, on purpose.

    These tests pin the BATCHING logic (one set of permutation fits serves every
    observation and gives bit-identical answers), not sklearn's MLP. With the
    default 64-unit MLP the file is too slow for the routine sweep, and a path
    that nothing cheap tests is how a batching bug survives.
    """
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=200, random_state=seed)


def _toy(n=200, dz=2, dx=3, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x_j = rng.normal(size=(n, dx))
    z_j = rng.normal(size=(n, dz))
    x_q = rng.normal(size=(n, dx))
    z_q = rng.normal(size=(n, dz)) + shift
    obs = [(rng.normal(size=(40, dz)), rng.normal(size=dx)) for _ in range(3)]
    return z_j, x_j, z_q, x_q, obs


def test_batched_matches_one_at_a_time_exactly():
    z_j, x_j, z_q, x_q, obs = _toy()
    single = [lc2st_local(z_j, x_j, z_q, x_q, zo, xo, n_null=8, seed=5, clf_factory=_fast_clf)
              for zo, xo in obs]
    batch = lc2st_local(z_j, x_j, z_q, x_q, [o[0] for o in obs],
                        [o[1] for o in obs], n_null=8, seed=5, clf_factory=_fast_clf)
    for k, s in enumerate(single):
        assert batch["stat"][k] == pytest.approx(s["stat"], rel=1e-12)
        assert batch["p_value"][k] == pytest.approx(s["p_value"], rel=1e-12)
        np.testing.assert_allclose(batch["null_stats"][:, k], s["null_stats"],
                                   rtol=1e-12)
        np.testing.assert_allclose(batch["probs_at_obs"][:, k], s["probs_at_obs"],
                                   rtol=1e-12)


def test_single_observation_return_shape_is_unchanged():
    """Every existing caller passes one observation and reads scalars."""
    z_j, x_j, z_q, x_q, obs = _toy()
    out = lc2st_local(z_j, x_j, z_q, x_q, obs[0][0], obs[0][1], n_null=6, seed=1, clf_factory=_fast_clf)
    assert isinstance(out["stat"], float)
    assert isinstance(out["p_value"], float)
    assert out["null_stats"].shape == (6,)
    assert out["probs_at_obs"].shape == (40,)


def test_batched_shapes():
    z_j, x_j, z_q, x_q, obs = _toy()
    out = lc2st_local(z_j, x_j, z_q, x_q, [o[0] for o in obs],
                      [o[1] for o in obs], n_null=6, seed=1, clf_factory=_fast_clf)
    assert out["stat"].shape == (3,)
    assert out["p_value"].shape == (3,)
    assert out["null_stats"].shape == (6, 3)
    assert out["probs_at_obs"].shape == (40, 3)


def test_unequal_draw_counts_are_rejected():
    """The statistic is a mean over draws, so unequal counts give the null a
    different variance per observation and the p-values stop being comparable.
    Fail loudly rather than return a table that invites a cross-observation
    ranking it cannot support."""
    z_j, x_j, z_q, x_q, obs = _toy()
    zs = [obs[0][0], obs[1][0][:20]]
    with pytest.raises(ValueError, match="same number of q-draws"):
        lc2st_local(z_j, x_j, z_q, x_q, zs, [obs[0][1], obs[1][1]], n_null=4, clf_factory=_fast_clf)


def test_mismatched_list_lengths_are_rejected():
    z_j, x_j, z_q, x_q, obs = _toy()
    with pytest.raises(ValueError, match="observations but x_obs_summary"):
        lc2st_local(z_j, x_j, z_q, x_q, [o[0] for o in obs],
                    [obs[0][1]], n_null=4, clf_factory=_fast_clf)


def test_still_detects_a_real_local_defect():
    """The speed-up must not cost power: a shifted q has to be rejected."""
    z_j, x_j, z_q, x_q, obs = _toy(n=400, shift=1.5, seed=3)
    out = lc2st_local(z_j, x_j, z_q, x_q, [o[0] for o in obs],
                      [o[1] for o in obs], n_null=20, seed=2, clf_factory=_fast_clf)
    assert (out["p_value"] < 0.10).all(), out["p_value"]


def test_calibrated_case_is_not_flagged():
    """A RATE over seeds, not one p-value."""
    hits = n = 0
    for s in range(8):
        z_j, x_j, z_q, x_q, obs = _toy(n=300, shift=0.0, seed=20 + s)
        out = lc2st_local(z_j, x_j, z_q, x_q, [o[0] for o in obs],
                          [o[1] for o in obs], n_null=20, seed=s, clf_factory=_fast_clf)
        hits += int((out["p_value"] < 0.05).sum())
        n += out["p_value"].size
    assert hits / n <= 0.25, f"rejected the null {hits}/{n} of the time"
