"""L-C2ST v2: the null must be exchangeable, and the test must have power.

These are the properties the whole overhaul rests on, so they are pinned here
rather than measured once and trusted:

1. THE MECHANISM, deterministically. Each conditioning summary `s_i` appears
   exactly once in each class by construction, so under the TRUE labels and under
   the paired swap any function of `s` alone has AUROC exactly 0.5. A global
   shuffle puts both copies of an `s_i` into the same class half the time, which
   manufactures a signal the true labelling does not have: it inflates the null,
   so the test turns over-conservative and loses power. This file checks the
   property by COUNTING tied pairs instead of fitting a classifier to rediscover
   it, so it is exact and instant.

2. A REJECTION RATE OVER >= 12 SEEDS, never a single p-value. Type I error on a
   synthetic H0 arm, power on a known width defect, both from one 12-seed sweep.

3. The step budget is honoured. At fixed EPOCHS a larger n_cal silently means
   more gradient steps and more overfitting, which makes any n_cal comparison
   meaningless.

WHAT THIS FILE IS NOT. The production type I measurement runs on real cached
draws at production n_cal; the sizes here are cut to keep the routine CPU sweep
light, so the classifier is deliberately in the small-n, mildly-overfitting
regime. These assertions are wide on purpose: they exist to catch the DISASTERS
(a disjointness violation, a dead classifier, a non-exchangeable null), not to
certify a production power curve.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.inference.lc2st_clf import (
    ClfConfig,
    _binary_labels,
    binary_test,
    s_only_label_balance,
    slot_test,
)


# Sizes chosen to keep this file light on CPU while still resolving a
# rejection at alpha = 0.05: with n_null = 24 the only achievable rejection is
# p = 1/25 = 0.04, so the nominal type I error IS 0.04 and a gross inflation is
# unmissable.
N_CAL, N_NULL, K_OBS, M_DRAWS, STEPS, WIDTH, N_SEEDS = 300, 24, 4, 48, 50, 24, 12
P_DIM = 3


def _cfg(seed: int, **kw) -> ClfConfig:
    base = dict(arch="resnet", depth=2, width=WIDTH, steps=STEPS, batch=256,
                n_null=N_NULL, n_replicas=1, fit_chunk=N_NULL + 1, seed=seed)
    base.update(kw)
    return ClfConfig(**base)


def _problem(seed: int, c: float | None):
    """A CONDITIONAL synthetic problem, because s must matter or this is not L-C2ST.

        u ~ N(0, 1)                          a scalar latent observation
        p(theta | u) = N(u, sigma(u)^2),     sigma(u) = 0.5 + 0.25 |u|
        s(u) = [u, log sigma(u), u^2]        a legal x-derived summary

    `c is None` is the H0 arm: the "true" theta is another draw from q, so q == p
    by construction and the returned rejection rate IS the type I error. `c` is a
    self-consistent width error applied at the calibration points AND at the
    evaluation observations, because q is one object.

    The theta side is standardised by the KNOWN conditional law, which is what the
    production path does with the analytic base Gaussian of the PF-ODE.
    """
    rng = np.random.default_rng(1000 + seed)

    def block(n):
        u = rng.standard_normal(n)
        sd = 0.5 + 0.25 * np.abs(u)
        mu = u[:, None] * np.ones((1, P_DIM))
        sdm = sd[:, None] * np.ones((1, P_DIM))
        s = np.stack([u, np.log(sd), u ** 2], 1).astype(np.float32)
        return mu, sdm, s

    mu_c, sd_c, s_cal = block(N_CAL)
    cc = 1.0 if c is None else float(c)
    th_true = mu_c + sd_c * rng.standard_normal((N_CAL, P_DIM))
    th_q = mu_c + cc * sd_c * rng.standard_normal((N_CAL, P_DIM))
    mu_o, sd_o, s_obs = block(K_OBS)
    th_o = mu_o[:, None, :] + cc * sd_o[:, None, :] * rng.standard_normal(
        (K_OBS, M_DRAWS, P_DIM))

    sm, ss = s_cal.mean(0), s_cal.std(0)
    return (
        ((th_true - mu_c) / sd_c).astype(np.float32),
        ((th_q - mu_c) / sd_c).astype(np.float32),
        ((s_cal - sm) / ss).astype(np.float32),
        ((th_o - mu_o[:, None, :]) / sd_o[:, None, :]).astype(np.float32),
        ((s_obs - sm) / ss).astype(np.float32),
    )


# ---------------------------------------------------------------------------
# 1. the mechanism, exactly
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind,want_tied", [("paired", 0.0), ("analytic", 0.0)])
def test_exchangeable_nulls_leave_the_summary_uninformative(kind, want_tied):
    """Every `s_i` still carries exactly one label-1 row, so any function of `s`
    alone has AUROC exactly 0.5. This is what makes the null exchangeable."""
    import jax

    n = 2048
    Y = _binary_labels(jax.random.PRNGKey(0), n, kind, 32)
    for row in np.asarray(Y):
        bal = s_only_label_balance(n, row)
        assert bal["tied_fraction"] == want_tied
        assert bal["s_only_auroc_is_exactly_half"]


def test_global_shuffle_manufactures_a_summary_signal():
    """v1's null. Both copies of an `s_i` land in the same class half the time,
    and that is the 71% null-median inflation, at its source."""
    import jax

    n = 2048
    Y = np.asarray(_binary_labels(jax.random.PRNGKey(0), n, "global", 32))
    assert s_only_label_balance(n, Y[0])["tied_fraction"] == 0.0, "row 0 is the truth"
    tied = [s_only_label_balance(n, row)["tied_fraction"] for row in Y[1:]]
    assert 0.45 < float(np.mean(tied)) < 0.55
    assert all(t > 0.0 for t in tied)


def test_label_balance_rejects_a_wrong_length():
    with pytest.raises(ValueError, match="expected"):
        s_only_label_balance(10, np.ones(19))


# ---------------------------------------------------------------------------
# 2. type I and power, as rates over >= 12 seeds
# ---------------------------------------------------------------------------

def test_type_i_and_power_over_seeds():
    """One sweep, three assertions: type I, power, and the null-median direction.

    Sharing the sweep across the three keeps the file at ~2 min instead of ~6.
    """
    rej = {("paired", "H0"): [], ("paired", "def"): [],
           ("global", "H0"): [], ("global", "def"): []}
    med = {k: [] for k in rej}
    for seed in range(N_SEEDS):
        for arm, c in (("H0", None), ("def", 0.6)):
            zj, zq, sc, zo, so = _problem(seed, c)
            for null in ("paired", "global"):
                out = binary_test(zj, zq, sc, zo, so, cfg=_cfg(seed), null=null)
                rej[(null, arm)].append(float(np.mean(out["p_value"] < 0.05)))
                med[(null, arm)].append(float(np.median(out["null_median"])))

    type_i = float(np.mean(rej[("paired", "H0")]))
    power = float(np.mean(rej[("paired", "def")]))
    m_paired = float(np.mean(med[("paired", "H0")]))
    m_global = float(np.mean(med[("global", "H0")]))

    # Type I. Nominal is 1/(n_null+1) = 0.04 here. The bound is wide because
    # N_SEEDS x K_OBS = 48 correlated tests cannot resolve 0.04 from 0.10; it is
    # sized to catch the failures that actually happened (0.41 and 0.64 from a
    # non-disjoint summary, and anything that breaks exchangeability).
    assert type_i <= 0.25, (
        f"type I error {type_i:.3f} at nominal 0.04 over {N_SEEDS} seeds. The "
        "paired-swap null is supposed to be exactly exchangeable; check that "
        "class JOINT and class Q are row-aligned on a shared summary."
    )
    # Power. A 40% width error is gross; failing here means the classifier is
    # dead, which the `saturated` guard cannot see (it only catches over-fitting).
    assert power >= 0.60, (
        f"power {power:.3f} against a c=0.6 width error. Both the statistic and "
        "its null going to zero looks exactly like a calibrated posterior."
    )
    # Direction of the v1 conservatism. Magnitude is geometry-dependent (71% at
    # n_cal 4096 with 33 features); only the sign is asserted.
    assert m_global > m_paired, (
        f"global-shuffle null median {m_global:.5f} is not above the paired-swap "
        f"median {m_paired:.5f}; the spurious s-signal should inflate it."
    )


# ---------------------------------------------------------------------------
# 3. the step budget, and misuse
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_cal", [128, 512])
def test_total_steps_is_honoured_regardless_of_n_cal(n_cal):
    """Fixed STEPS, never fixed epochs. At fixed epochs a larger n_cal silently
    trains longer and overfits more, which makes an n_cal comparison
    meaningless."""
    rng = np.random.default_rng(0)
    zj = rng.standard_normal((n_cal, 2)).astype(np.float32)
    zq = rng.standard_normal((n_cal, 2)).astype(np.float32)
    sc = rng.standard_normal((n_cal, 2)).astype(np.float32)
    zo = rng.standard_normal((2, 8, 2)).astype(np.float32)
    so = rng.standard_normal((2, 2)).astype(np.float32)
    out = binary_test(zj, zq, sc, zo, so,
                      cfg=_cfg(0, steps=60, batch=64, n_null=2), null="paired")
    assert out["meta"]["steps_actual"] == 60


def test_observed_statistic_does_not_depend_on_the_null_kind():
    """The null must not leak into the observed fit. Realisation 0 sees the true
    labels and the true data under every null kind, so its statistic is one
    number; a difference here means a null draw contaminated it."""
    zj, zq, sc, zo, so = _problem(0, None)
    stats = [binary_test(zj, zq, sc, zo, so, cfg=_cfg(0, n_null=2), null=nk)["stat"]
             for nk in ("paired", "global", "analytic")]
    for s in stats[1:]:
        np.testing.assert_allclose(s, stats[0], rtol=1e-5, atol=1e-7)


def test_misaligned_classes_refuse():
    rng = np.random.default_rng(0)
    zj = rng.standard_normal((20, 2)).astype(np.float32)
    zq = rng.standard_normal((19, 2)).astype(np.float32)
    sc = rng.standard_normal((20, 2)).astype(np.float32)
    zo = rng.standard_normal((1, 4, 2)).astype(np.float32)
    so = rng.standard_normal((1, 2)).astype(np.float32)
    with pytest.raises(ValueError, match="row-aligned"):
        binary_test(zj, zq, sc, zo, so, cfg=_cfg(0, n_null=1))


def test_slot_test_shapes_and_ceiling():
    """The slot statistic's ceiling is (S-1)/S, not the binary 0.25; reading it
    against the wrong ceiling would mis-fire the saturation guard."""
    rng = np.random.default_rng(0)
    n, M, p, K, T = 60, 3, 2, 2, 4
    zj = rng.standard_normal((n, p)).astype(np.float32)
    zqs = rng.standard_normal((n, M, p)).astype(np.float32)
    sc = rng.standard_normal((n, 2)).astype(np.float32)
    zot = rng.standard_normal((K, T, M + 1, p)).astype(np.float32)
    so = rng.standard_normal((K, 2)).astype(np.float32)
    out = slot_test(zj, zqs, sc, zot, so, cfg=_cfg(0, n_null=3))
    assert out["stat"].shape == (K,) and out["p_value"].shape == (K,)
    assert out["meta"]["stat_ceiling"] == pytest.approx(0.75)
    assert out["meta"]["n_slots"] == M + 1


def test_slot_test_refuses_a_slot_count_mismatch():
    rng = np.random.default_rng(0)
    zj = rng.standard_normal((20, 2)).astype(np.float32)
    zqs = rng.standard_normal((20, 3, 2)).astype(np.float32)
    sc = rng.standard_normal((20, 2)).astype(np.float32)
    zot = rng.standard_normal((1, 2, 3, 2)).astype(np.float32)   # 3 slots, want 4
    so = rng.standard_normal((1, 2)).astype(np.float32)
    with pytest.raises(ValueError, match="softmax dimension"):
        slot_test(zj, zqs, sc, zot, so, cfg=_cfg(0, n_null=1))
