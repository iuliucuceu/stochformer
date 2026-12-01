"""The eryn convergence gate + thermodynamic-integration log Z.

The gate exists because one chain among many run at identical settings can come
out ~20x worse in autocorrelation time and ESS with nothing in the pipeline saying
so, while C2ST at n=10000 compares it using draws it does not have.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.reference.runners import (
    GATE_MIN_ESS,
    GATE_MIN_TAU_RATIO,
    _convergence_gate,
    _thermodynamic_log_evidence,
)


def test_a_healthy_run52_style_chain_passes():
    # a healthy chain: n_steps 10000, tau_max 5.9, ESS 217676.
    g = _convergence_gate(10_000, 5.9, 217_676.0)
    assert g["converged"] is True
    assert g["gate_reasons"] == []
    assert g["gate_tau_ratio"] == pytest.approx(10_000 / 5.9)


def test_the_run52_obs8_chain_is_caught():
    """A chain like the one that motivated the gate.

    Worth pinning WHICH criterion catches it: its tau ratio is
    10000 / 124.4 = 80, comfortably above the >= 50 rule of thumb, so the
    autocorrelation criterion alone would PASS it. It is the ESS criterion
    (tied to the largest consumer, C2ST at n_samples 10000) that rejects it.
    That is the load-bearing half of the gate.
    """
    g = _convergence_gate(10_000, 124.4, 10_290.0)
    assert g["converged"] is False
    assert g["gate_tau_ratio"] == pytest.approx(80.4, abs=0.2)
    assert g["gate_reasons"] == [r for r in g["gate_reasons"] if "ESS" in r], (
        f"ESS must be the criterion that fires here, got {g['gate_reasons']}")
    assert len(g["gate_reasons"]) == 1


def test_each_criterion_can_fail_alone():
    # Enough ESS, but too few autocorrelation times.
    g = _convergence_gate(1000, 100.0, 1e6)
    assert not g["converged"] and len(g["gate_reasons"]) == 1
    # Plenty of tau ratio, but too little ESS.
    g = _convergence_gate(10_000, 1.0, 100.0)
    assert not g["converged"] and len(g["gate_reasons"]) == 1


def test_unestimable_tau_is_a_failure_not_a_pass():
    g = _convergence_gate(10_000, float("nan"), 1e6)
    assert not g["converged"]
    assert any("tau_max" in r for r in g["gate_reasons"])


def test_thresholds_are_tied_to_the_largest_consumer():
    """C2ST at n_samples 10000 needs >= 2x that in near-independent draws."""
    assert GATE_MIN_ESS >= 2 * 10_000
    assert GATE_MIN_TAU_RATIO >= 50


# --- thermodynamic integration --------------------------------------------

class _FakeSampler:
    """Minimal stand-in exposing what `_thermodynamic_log_evidence` reads."""

    def __init__(self, betas, logl):
        self._b, self._l = betas, logl

    def get_betas(self):
        return self._b

    def get_log_like(self):
        return self._l


def test_ti_recovers_a_known_log_evidence():
    """For a Gaussian likelihood with a flat prior the TI integral is analytic.

    <logL>_beta for logL(x) = -x^2/(2 s^2) under p_beta ~ exp(beta logL) on a
    flat prior is -1/(2 beta), so log Z = int_0^1 <logL> dbeta diverges, so use
    instead a bounded model: <logL>_beta = A / (1 + beta), whose integral over
    [0, 1] is A log 2. That is enough to prove the quadrature is wired to the
    right axis and the right ordering.
    """
    A = -30.0

    def run(n):
        betas = np.linspace(1e-6, 1.0, n)
        m = A / (1.0 + betas)
        logl = np.repeat(np.repeat(m[None, :, None], 40, axis=0), 8, axis=2)
        return _thermodynamic_log_evidence(_FakeSampler(betas, logl), n)

    out = run(64)
    assert out["logz_ti"] == pytest.approx(A * np.log(2.0), rel=2e-3)
    # The error field must behave like a resolution estimate: it SHRINKS as the
    # ladder densifies, and it is what tells you when the ladder, not the chain,
    # is the limiting factor.
    assert run(256)["logz_ti_err"] < run(64)["logz_ti_err"] < run(16)["logz_ti_err"]


def test_ti_error_flags_a_thin_ladder_like_run54s_twelve_rungs():
    """n_temps 12 is a THIN ladder for TI.

    The point of reporting `logz_ti_err` is that the reader can see this rather
    than take log Z at face value: at 12 rungs the quadrature error on a steep
    <logL>(beta) is a substantial fraction of a nat, so the eryn TI value is a
    cross-check on the IS log Z, not a gold standard.
    """
    A = -30.0

    def run(n):
        betas = np.linspace(1e-6, 1.0, n)
        m = A / (1.0 + betas)
        logl = np.repeat(np.repeat(m[None, :, None], 20, axis=0), 4, axis=2)
        return _thermodynamic_log_evidence(_FakeSampler(betas, logl), n)

    thin, dense = run(12), run(256)
    assert thin["logz_ti_err"] > 10 * dense["logz_ti_err"]
    assert abs(thin["logz_ti"] - A * np.log(2.0)) > abs(dense["logz_ti"] - A * np.log(2.0))


def test_ti_is_order_insensitive():
    """eryn hands the ladder back hottest-first or coldest-first depending on
    version; the integral must not care."""
    A = -12.0
    betas = np.linspace(1e-6, 1.0, 32)
    mean = A / (1.0 + betas)
    mk = lambda b, m: _FakeSampler(b, np.repeat(np.repeat(m[None, :, None], 10, 0), 4, 2))
    up = _thermodynamic_log_evidence(mk(betas, mean), 32)["logz_ti"]
    dn = _thermodynamic_log_evidence(mk(betas[::-1], mean[::-1]), 32)["logz_ti"]
    assert up == pytest.approx(dn, rel=1e-12)


def test_ti_degrades_gracefully_and_never_raises():
    assert np.isnan(_thermodynamic_log_evidence(_FakeSampler(np.array([1.0]), None), 1)["logz_ti"])

    class _Broken:
        def get_betas(self):
            raise RuntimeError("eryn version mismatch")

    out = _thermodynamic_log_evidence(_Broken(), 12)
    assert np.isnan(out["logz_ti"])
    assert "RuntimeError" in out["logz_ti_note"]
