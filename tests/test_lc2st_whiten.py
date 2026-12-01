"""The inverse PF-ODE map: shapes, conventions, and the pieces testable on CPU.

The map's real gates (forward parity against the production sampler, the round
trip, the map audit on cached q-draws) need a checkpoint and a GPU and run
outside the unit tests. What is pinned HERE is everything that can be
pinned without a network, plus the two conventions that are easy to get wrong and
expensive to get wrong:

  * the base Gaussian differs by family (FM `N(0,1)`; DSM VESDE `N(0, 10.0)` at
    sigma_max 10: exactly sigma_max, because
    `_build_scoresbibm_model` seeds the SDE with a dummy zeros array so `p0`
    adds no variance), and
  * the inverse grid is the forward grid REVERSED, with the step convention
    `z_next = z + (t - t_next) * u` shared with `guided_flow`.

`map_audit` is pure numpy/scipy, so it is fully testable here and is worth
testing: it is what sets the approximation floor, i.e. the n_cal beyond which
L-C2ST would start detecting the solver rather than the posterior.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.inference.lc2st_whiten import _WhitenSpec, map_audit


# ---------------------------------------------------------------------------
# the compile-cache key
# ---------------------------------------------------------------------------

def test_spec_is_hashable_and_carries_no_arrays():
    """`_WhitenSpec` is the compile-cache key. An array in it would be
    unhashable AND would fragment the cache: one XLA compile per call."""
    a = _WhitenSpec(direction="inverse", steps=200, sampler_map="heun",
                    n_draws=1, obs_chunk=32)
    b = _WhitenSpec(direction="inverse", steps=200, sampler_map="heun",
                    n_draws=1, obs_chunk=32)
    c = _WhitenSpec(direction="forward", steps=200, sampler_map="heun",
                    n_draws=1, obs_chunk=32)
    assert hash(a) == hash(b) and a == b
    assert a != c
    assert {a: 1}[b] == 1
    for v in vars(a).values():
        assert isinstance(v, (str, int)), "no arrays in the cache key"


# ---------------------------------------------------------------------------
# map_audit: pure numpy, and it is the approximation-floor measurement
# ---------------------------------------------------------------------------

def test_map_audit_passes_a_perfect_gaussian():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((200, 16, 5))
    out = map_audit(z, param_names=list("abcde"))
    assert out["theta_dim"] == 5 and out["n_obs"] == 200 and out["n_draws"] == 16
    assert out["mean_absmax"] < 0.05
    assert 0.95 < out["std_min"] and out["std_max"] < 1.05
    assert out["ks_p_min"] > 1e-3
    assert out["radial_ks_p"] > 1e-3
    # ||z||^2 ~ chi2_d, so its mean is d
    assert abs(out["radial_mean"] - 5.0) < 0.25
    assert 0.9 < out["cov_eig_min"] and out["cov_eig_max"] < 1.1


def test_map_audit_catches_a_width_error():
    """A 5% width error is the scale the sigma_min terminal blur sits at, so the
    audit has to see it: that is the whole point of measuring the floor."""
    rng = np.random.default_rng(1)
    z = rng.standard_normal((400, 16, 5)) * 1.05
    out = map_audit(z)
    assert out["radial_mean"] > 5.0 * 1.05 ** 2 * 0.95
    assert out["radial_ks_p"] < 1e-3
    assert out["std_max"] > 1.02


def test_map_audit_catches_a_location_error():
    rng = np.random.default_rng(2)
    z = rng.standard_normal((400, 16, 5))
    z[:, :, 2] += 0.2
    out = map_audit(z, param_names=list("abcde"))
    assert out["mean_absmax"] > 0.15
    assert out["ks_p_min"] < 1e-3
    assert out["ks_p_min_param"] == "c", "must name the offending parameter"


def test_map_audit_catches_a_correlation_error():
    """The failure every marginal diagnostic is blind to: perfect marginals, wrong
    covariance. The eigenvalue spectrum is what sees it."""
    rng = np.random.default_rng(3)
    base = rng.standard_normal((400, 16, 2))
    z = np.stack([base[..., 0], 0.8 * base[..., 0] + 0.6 * base[..., 1]], axis=-1)
    out = map_audit(z)
    assert out["std_min"] > 0.95 and out["std_max"] < 1.05, "marginals are fine"
    assert out["ks_p_min"] > 1e-3, "and so are the per-coordinate KS tests"
    assert out["cov_eig_max"] > 1.5 or out["cov_eig_min"] < 0.5, (
        "but the covariance spectrum must show it"
    )


def test_map_audit_refuses_the_wrong_rank():
    with pytest.raises(ValueError, match=r"\(n_obs, n_draws, d\)"):
        map_audit(np.zeros((10, 3)))


def test_map_audit_radial_statistic_is_exact_not_calibrated():
    """`||z||^2 ~ chi2_m` needs no null draws and no classifier, which is why it
    is the cheapest honest floor measurement available."""
    rng = np.random.default_rng(4)
    for d in (3, 17, 27):
        out = map_audit(rng.standard_normal((300, 8, d)))
        assert out["radial_mean_expected"] == float(d)
        assert abs(out["radial_mean"] - d) < 0.5 * np.sqrt(2 * d)
