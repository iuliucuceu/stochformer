"""Two regressions in the end-of-training diagnostics.

1. `np.savez(..., ks_pvalues=sbc_ks, **extra["arrays"])` crashed with
   `TypeError: numpy.savez() got multiple values for keyword argument
   'ks_pvalues'`, because adding the rank-statistic family made
   `_sbc_extra_statistics` emit `ks_pvalues` too, which kills a diagnostics job
   AFTER the SBC sweep has been paid for.

2. L-C2ST defaults ON and rides on the SBC pass's draws. When those draws do not
   exist it must SKIP, not fall back to sampling `n_cal` (2048 by default) FRESH
   q-draws: that costs more than the entire rest of the suite, silently, because
   SBC happened to be disabled.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from simreturn.cli import diagnostics as D


# ----------------------------------------------------- 1. the savez collision


class _Spec:
    def __init__(self, name, group):
        self.name, self.group = name, group


class _Schema:
    def __init__(self, p=4):
        self.names = [f"p{j}" for j in range(p)]
        self.specs = [_Spec(f"p{j}", "g0" if j < 2 else "g1") for j in range(p)]
        self.theta_dim = p


def _extra(p=4, n=64, n_post=16, seed=0):
    rng = np.random.default_rng(seed)
    ranks = rng.integers(0, n_post + 1, size=(n, p))
    return ranks, D._sbc_extra_statistics(
        ranks, n_post, [f"p{j}" for j in range(p)], schema=_Schema(p), seed=seed,
    )


def test_extra_statistics_really_does_emit_ks_pvalues():
    """The premise of the bug. If this ever stops being true the filter below is
    dead code and should go, not be kept as cargo."""
    _, extra = _extra()
    assert "ks_pvalues" in extra["arrays"]


def test_savez_filters_the_keys_it_passes_explicitly():
    """Reproduces the crash, then shows the fix's filter prevents it."""
    _, extra = _extra()
    explicit = {"ranks", "ks_pvalues", "param_names", "n_post"}

    with pytest.raises(TypeError, match="multiple values"):
        np.savez("/dev/null", ranks=np.zeros(2), ks_pvalues=np.zeros(2),
                 **extra["arrays"])

    filtered = {k: v for k, v in extra["arrays"].items() if k not in explicit}
    assert "ks_pvalues" not in filtered
    assert "u_randomised" in filtered and "var_z_values" in filtered


def test_source_still_filters_and_still_cross_checks():
    src = inspect.getsource(D)
    i = src.index('np.savez(diag_dir / "sbc_ranks.npz"')
    body = src[i - 1400:i + 400]
    assert "if k not in _explicit" in body, "the duplicate-key filter is gone"
    assert "disagree by" in body, (
        "the cross-check between the two KS computations is gone; without it the "
        "explicit value could silently diverge from the one in the arrays"
    )


def test_the_two_ks_computations_agree():
    """They read the same ranks and both randomise with `seed + 1`, so they must
    agree exactly, which is what makes dropping one of them safe."""
    from simreturn.inference.rank_stats import rank_statistics, rank_to_uniform

    ranks, extra = _extra(seed=3)
    u = rank_to_uniform(ranks, 16, rng=np.random.default_rng(3 + 1))
    ks = np.array([rank_statistics(u[:, j])["ks"] for j in range(ranks.shape[1])])
    np.testing.assert_allclose(extra["arrays"]["ks_pvalues"], ks, rtol=1e-12)


# ------------------------------------------------- 2. the L-C2ST skip contract


def test_lc2st_skips_rather_than_falling_back():
    src = inspect.getsource(D)
    i = src.index("_reuse = bool(getattr(cfg.lc2st")
    body = src[i:i + 1800]
    assert 'skipped.append("lc2st")' in body, "the skip is not recorded"
    assert "n_lc = 0" in body, "the batched call is not suppressed"
    assert "falling back to fresh q-sampling" not in body, (
        "the silent expensive fallback is back"
    )
    assert "reuse_sbc_draws: false" in body, (
        "the skip message must name the knob that opts in to fresh sampling, or "
        "the user is told what went wrong but not how to get the diagnostic"
    )


def test_lc2st_defaults_on_and_reuses():
    cfg = D.parse_diagnostics_config({"enabled": True})
    assert cfg.lc2st.enabled is True
    assert cfg.lc2st.reuse_sbc_draws is True


def test_sbc_keeps_draws_when_lc2st_wants_them():
    """The reuse only works if the SBC pass retains draw 0 of every trial."""
    src = inspect.getsource(D)
    assert "_want_lc2st_reuse" in src
    i = src.index("_want_lc2st_reuse")
    assert "_keep = _want_radius or _want_lc2st_reuse" in src[i:i + 400]
