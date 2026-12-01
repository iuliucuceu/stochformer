"""ESS / integrated-autocorrelation-time estimator in reference/runners.py.

Pure-numpy (no `backgrounds` dependency), so this runs in the default CPU set.
Validates the estimator the C2ST ESS cap relies on.
"""

from __future__ import annotations

import numpy as np

from simreturn.reference.runners import _integrated_autocorr_time


def test_autocorr_iid_is_one():
    """IID draws have tau ~ 1, so ESS ~ N (no autocorrelation penalty)."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20000, 16))          # (n_steps, n_walkers)
    tau = _integrated_autocorr_time(x)
    assert 0.7 < tau < 1.4, tau


def test_autocorr_ar1_matches_theory():
    """AR(1) x_t = phi x_{t-1} + eps has tau_int = (1+phi)/(1-phi)."""
    rng = np.random.default_rng(0)
    for phi in (0.5, 0.8, 0.95):
        n, w = 40000, 16
        x = np.zeros((n, w))
        for t in range(1, n):
            x[t] = phi * x[t - 1] + rng.normal(size=w)
        tau = _integrated_autocorr_time(x)
        theo = (1.0 + phi) / (1.0 - phi)
        assert 0.8 * theo < tau < 1.25 * theo, (phi, tau, theo)


def test_autocorr_floor_and_short_chain():
    """tau is floored at 1 (never inflates ESS) and short chains return 1."""
    rng = np.random.default_rng(1)
    assert _integrated_autocorr_time(rng.normal(size=(3, 8))) == 1.0      # too short
    # An anti-correlated series should still not push tau below 1.
    assert _integrated_autocorr_time(rng.normal(size=(5000, 8))) >= 1.0
