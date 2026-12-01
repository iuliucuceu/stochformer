"""Feature assembly for L-C2ST v2: the parts that need no checkpoint.

`build_features` itself needs a network (the inverse map and `mu_hat`), so the
end-to-end path is exercised by stand-alone drivers. What is pinned here is the
logic that decides WHICH DRAWS PLAY WHICH ROLE, because that is where it fails
badly: building the conditioning summary from draws that also supply class Q
breaks exchangeability and inflates the type I error far above nominal.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.inference.lc2st2 import Lc2st2Config, _standardise_blocks, eval_draw_indices
from simreturn.inference.sweep_draws import draw_slices


def test_eval_indices_are_disjoint_from_every_other_role():
    sl = draw_slices(256, seed=0, n_summary=64, n_slots=15)
    ev = eval_draw_indices(256, sl, 200)
    assert ev.size == 176, "256 - 64 summary - 1 class_q - 15 slots"
    for name, other in (("summary", sl.summary), ("slots", sl.slots),
                        ("class_q", np.array([sl.class_q]))):
        assert np.intersect1d(ev, other).size == 0, f"evaluation overlaps {name}"
    assert len(np.unique(ev)) == ev.size


def test_eval_indices_respect_the_requested_count():
    sl = draw_slices(256, seed=1, n_summary=64, n_slots=15)
    assert eval_draw_indices(256, sl, 32).size == 32
    assert eval_draw_indices(256, sl, 10_000).size == 176, "capped by what is free"


def test_eval_indices_refuse_when_too_little_is_left():
    """A small n_post must fail loudly rather than quietly reuse summary draws."""
    sl = draw_slices(80, seed=0, n_summary=64, n_slots=10)
    with pytest.raises(ValueError, match="only 5 draws left"):
        eval_draw_indices(80, sl, 200)


def test_eval_indices_follow_the_seed():
    a = eval_draw_indices(256, draw_slices(256, seed=0), 200)
    b = eval_draw_indices(256, draw_slices(256, seed=1), 200)
    assert not np.array_equal(a, b)
    assert np.array_equal(a, eval_draw_indices(256, draw_slices(256, seed=0), 200))


# ---------------------------------------------------------------------------
# summary standardisation
# ---------------------------------------------------------------------------

def test_standardise_fits_on_calibration_and_applies_at_the_observation():
    """The transform must be FITTED on the calibration x's and APPLIED at x_o.
    Re-fitting at x_o would make `s` a different function at the two places,
    which is the one thing the summary is required not to be."""
    rng = np.random.default_rng(0)
    a_cal = rng.normal(5.0, 3.0, size=(500, 2))
    b_cal = rng.normal(-2.0, 0.5, size=(500, 3))
    a_obs = a_cal[:7] + 10.0            # deliberately off-distribution
    b_obs = b_cal[:7]
    s_cal, s_obs = _standardise_blocks([a_cal, b_cal], [a_obs, b_obs])
    assert s_cal.shape == (500, 5) and s_obs.shape == (7, 5)
    np.testing.assert_allclose(s_cal.mean(0), 0.0, atol=1e-5)
    np.testing.assert_allclose(s_cal.std(0), 1.0, atol=1e-5)
    # the observation block keeps its offset: it is NOT re-standardised
    assert s_obs[:, :2].mean() > 2.0


def test_standardise_survives_a_constant_block():
    """`use_coords` / `grid_constants` inject quantities that are constant across
    observations, so a zero-variance column is a real case, not a hypothetical."""
    cal = np.concatenate([np.ones((50, 1)), np.arange(50).reshape(-1, 1)], 1)
    obs = cal[:3]
    s_cal, s_obs = _standardise_blocks([cal], [obs])
    assert np.all(np.isfinite(s_cal)) and np.all(np.isfinite(s_obs))
    assert np.allclose(s_cal[:, 0], 0.0), "a constant column standardises to 0"


def test_config_defaults_match_the_plan():
    cfg = Lc2st2Config()
    assert cfg.n_cal == 16384, "the test shard is the ceiling"
    assert cfg.n_summary == 64, "log sd_k64: ~9% width error vs ~100% for 1 draw"
    assert cfg.n_slots == 15, "the appendix arm is M=15"
    assert cfg.pca_dim == 8, "the x-ONLY block"
    # 64 + 1 + 15 = 80 of 256 spoken for, leaving 176 for the evaluation set
    assert cfg.n_summary + 1 + cfg.n_slots < 256
