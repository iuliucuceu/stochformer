"""TARP with a null, not just a coverage curve and a PNG.

A curve is not a measurement, and at the informativeness these posteriors have it
is not even a weak one: the signed coverage AREA is first-order blind to a width
error once the posterior is much narrower than the prior, while the rank VARIANCE
is not.

`_tarp_reduce` already randomises both credibility arrays, so they are exactly
uniform under H0 and `Var` has the exact null 1/12 with sd sqrt(1/(180 n)). These
tests pin that null, the direction of the deviation, and the area's own null,
and they pin the trap that made the randomisation necessary in the first place:
the RAW lattice k/M has variance 1/12 + 1/(6M), not 1/12, so a variance test
against 1/12 on un-randomised ranks would reject the null by construction.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from simreturn.cli.diagnostics import _area_null_sd, tarp_statistics  # noqa: E402


def _tarp_dict(u_rr: np.ndarray, u_c: np.ndarray) -> dict:
    alphas = np.linspace(0.0, 1.0, 21)
    return {
        "alphas": alphas,
        "coverage_random_ref": np.array([(u_rr <= a).mean() for a in alphas]),
        "coverage_centred": np.array([(u_c < a).mean() for a in alphas]),
        "random_ref_ranks": u_rr, "centred_ranks": u_c,
    }


def test_uniform_ranks_read_as_calibrated():
    g = np.random.default_rng(5)
    n = 20000
    st = tarp_statistics(_tarp_dict(g.random(n), g.random(n)),
                         n_post=64, theta_dim=7, sigma_frac=None)
    for label in ("random_ref", "centred"):
        rec = st[label]
        assert abs(rec["var_z"]) < 3.0
        assert rec["ks"] > 0.01
        assert rec["var_null"] == pytest.approx(1.0 / 12.0)
        assert rec["var_null_sd"] == pytest.approx(np.sqrt(1.0 / (180.0 * n)))
        assert "c_hat_drp" not in rec          # no sigma_frac -> no width factor
        assert abs(rec["area_z"]) < 3.0


def test_the_raw_lattice_null_is_NOT_one_twelfth():
    """Why `_tarp_reduce` randomises. k/M has Var = 1/12 + 1/(6M) under H0.

    At M = 64 that is 0.08594 against 0.08333, a +3.1% offset, so a variance
    test on un-randomised DRP ranks rejects a perfectly calibrated posterior, and
    it does so more confidently the more trials it is given.
    """
    g = np.random.default_rng(11)
    n, M = 200000, 64
    F = g.random(n)
    raw = g.binomial(M, F) / M
    jittered = (g.binomial(M, F) + g.random(n)) / (M + 1)
    assert raw.var() == pytest.approx(1 / 12 + 1 / (6 * M), rel=0.02)
    assert jittered.var() == pytest.approx(1 / 12, rel=0.02)
    assert raw.var() > jittered.var()


@pytest.mark.parametrize("c_true,expect_sign", [(1.25, -1), (0.8, +1)])
def test_a_width_error_moves_var_z_in_the_right_direction(c_true, expect_sign):
    """c > 1 (too BROAD) must give var_z < 0, matching the SBC convention.

    Simulated from the CORRECT joint. Getting this joint wrong is not academic:
    centring the posterior on the TRUTH instead of on the posterior mean gives a
    null Var of 0.0039 rather than 1/12, i.e. a different statistic entirely.
    """
    g = np.random.default_rng(3)
    n, M, p, s = 8000, 64, 17, 0.05
    mu = g.normal(size=(n, p)) * np.sqrt(1 - s * s)
    truth = mu + g.normal(size=(n, p)) * s
    draws = mu[:, None, :] + g.normal(size=(n, M, p)) * (s * c_true)
    ref = g.normal(size=(n, p))
    d_true = np.linalg.norm(truth - ref, axis=-1)
    d_post = np.linalg.norm(draws - ref[:, None, :], axis=-1)
    u = ((d_post < d_true[:, None]).sum(1) + g.random(n)) / (M + 1)

    st = tarp_statistics(_tarp_dict(u, g.random(n)), n_post=M, theta_dim=p,
                         sigma_frac=None)
    z = st["random_ref"]["var_z"]
    assert np.sign(z) == expect_sign and abs(z) > 3.0, (
        f"c_true={c_true} gave var_z={z:+.2f}; expected sign {expect_sign:+d} "
        "and a clear detection")


def test_area_null_sd_matches_simulation():
    """area = 1/2 - mean(u) exactly, so its null sd is 1/sqrt(12 n)."""
    n = 4000
    areas = []
    for r in range(400):
        g = np.random.default_rng(900 + r)
        u = g.random(n)
        d = _tarp_dict(u, u)
        a = d["coverage_random_ref"] - d["alphas"]
        areas.append(float(np.sum(0.5 * (a[1:] + a[:-1]) * np.diff(d["alphas"]))))
    assert np.std(areas, ddof=1) == pytest.approx(_area_null_sd(None, n), rel=0.12)


def test_width_factor_when_sigma_frac_is_supplied_and_json_round_trips():
    g = np.random.default_rng(17)
    n = 4000
    st = tarp_statistics(_tarp_dict(g.random(n), g.random(n)),
                         n_post=32, theta_dim=7, sigma_frac=0.05, seed=0)
    rec = st["random_ref"]
    assert "c_hat_drp" in rec and np.isfinite(rec["c_hat_drp"])
    assert rec["c_hat_drp"] == pytest.approx(1.0, abs=0.12)
    assert rec["c_hat_drp_se"] > 0
    # The calibration travels with the number, so the map can be audited later.
    assert "calibration" in st and "var_grid_raw" in st["calibration"]
    assert st["calibration"]["null_anchor_shift"] is not None
    json.dumps(st)      # the driver writes this to tarp_statistics.json
