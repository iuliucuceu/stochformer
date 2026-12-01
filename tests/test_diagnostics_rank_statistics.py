"""The post-training SBC reports more than KS. These tests pin the contract.

Three things must hold, and the third is the one that matters most:

1. **`ks_pvalues` keeps its key and its meaning**, because `CalibTracker` with
   `calib_metric: sbc`, `viz.history` and three existing reports read it.
2. The extra statistics are computed from the SAME ranks, with no extra sampling.
3. **The joint radius statistic's SELF-NULL is reported**, and a biased
   construction is caught rather than interpreted. A construction in which the
   draws define the metric while the truth does not rejects a correct posterior
   most of the time; the self-null is what makes that visible instead of silent.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.cli.diagnostics import (
    _print_sbc_verdict,
    _sbc_extra_statistics,
    parse_diagnostics_config,
)


class _Spec:
    def __init__(self, name, group):
        self.name = name
        self.group = group


class _Schema:
    """Minimal stand-in: `_sbc_extra_statistics` only reads `specs[*].name/.group`."""

    def __init__(self, groups):
        self.specs = [_Spec(n, g) for g, names in groups.items() for n in names]

    @property
    def names(self):
        return [s.name for s in self.specs]


GROUPS = {
    "galactic": ["log_Agal", "log_fr1", "log_frk"],
    "cosmo": ["log10_omega_cosmo", "n_t_cosmo"],
    "block_level_oms": [f"d_oms_blk{i}" for i in range(5)],
}


def _make(n_trials=800, n_post=64, scale=None, seed=0):
    """Ranks (and draws) from a controlled setup. `scale` is a per-parameter
    width ratio; None means exactly calibrated."""
    schema = _Schema(GROUPS)
    names = schema.names
    p = len(names)
    rng = np.random.default_rng(seed)
    sc = np.ones(p) if scale is None else np.asarray(scale, float)
    theta = rng.normal(size=(n_trials, p))
    draws = rng.normal(size=(n_trials, n_post, p)) * sc[None, None, :]
    ranks = (draws < theta[:, None, :]).sum(1)
    return schema, names, theta, draws, ranks, n_post


# ------------------------------------------------------------------ contract


def test_extra_statistics_arrays_and_json_shape():
    schema, names, theta, draws, ranks, n_post = _make()
    out = _sbc_extra_statistics(ranks, n_post, names, schema=schema, seed=0,
                               theta_true=theta, draws=draws)
    arrays, js = out["arrays"], out["json"]
    for stat in ("ks", "var", "chi2", "outer"):
        assert arrays[f"{stat}_pvalues"].shape == (len(names),)
    assert arrays["var_z_values"].shape == (len(names),)
    assert arrays["u_randomised"].shape == (ranks.shape[0], len(names))
    assert js["n_trials"] == ranks.shape[0] and js["n_post"] == n_post
    assert set(js["per_param"]) == set(names)
    assert set(js["per_family"]) == set(GROUPS)
    for rec in js["per_family"].values():
        assert "mean_var_z" in rec


def test_families_default_to_the_schema_groups():
    schema, names, theta, draws, ranks, n_post = _make()
    js = _sbc_extra_statistics(ranks, n_post, names, schema=schema)["json"]
    assert js["per_family"]["galactic"]["n_params"] == 3.0
    assert js["per_family"]["cosmo"]["n_params"] == 2.0
    assert js["per_family"]["block_level_oms"]["n_params"] == 5.0


def test_explicit_families_override_the_schema():
    schema, names, theta, draws, ranks, n_post = _make()
    js = _sbc_extra_statistics(
        ranks, n_post, names, schema=schema,
        families={"science": ["log_Agal", "log10_omega_cosmo"]},
    )["json"]
    assert set(js["per_family"]) == {"science"}
    assert js["per_family"]["science"]["n_params"] == 2.0


def test_ks_from_extra_statistics_matches_a_direct_computation():
    """The extra statistics must not be a second, drifting implementation."""
    from simreturn.inference.rank_stats import rank_statistics, rank_to_uniform

    schema, names, theta, draws, ranks, n_post = _make(seed=1)
    out = _sbc_extra_statistics(ranks, n_post, names, schema=schema, seed=7)
    u = rank_to_uniform(ranks, n_post, rng=np.random.default_rng(7 + 1))
    for j, n in enumerate(names):
        assert out["json"]["per_param"][n]["ks"] == pytest.approx(
            rank_statistics(u[:, j])["ks"], rel=1e-12
        )


# --------------------------------------------------------------- calibration


def test_null_is_not_flagged():
    """A correct posterior must not be flagged by any family-level statistic."""
    schema, names, theta, draws, ranks, n_post = _make(n_trials=1500, seed=2)
    js = _sbc_extra_statistics(ranks, n_post, names, schema=schema, seed=2,
                              theta_true=theta, draws=draws)["json"]
    for fam, rec in js["per_family"].items():
        assert rec["var"] > 0.005, f"{fam} flagged on a correct posterior (var)"
    assert js["radius_self_null"]["ks"] > 0.005
    assert abs(js["radius"]["mean_u"] - 0.5) < 0.06


def test_over_dispersed_family_is_flagged_with_the_right_sign():
    """Inflate ONLY the cosmological pair and check the verdict localises there.

    That is the shape of a typical defect: a coherent effect in a minority of the
    parameters, which is why the family-level combination exists.
    """
    schema = _Schema(GROUPS)
    names = schema.names
    scale = np.array([1.4 if "cosmo" in n else 1.0 for n in names])
    _, _, theta, draws, ranks, n_post = _make(n_trials=1500, scale=scale, seed=3)
    js = _sbc_extra_statistics(ranks, n_post, names, schema=schema, seed=3,
                              theta_true=theta, draws=draws)["json"]
    cosmo = js["per_family"]["cosmo"]
    assert cosmo["var"] < 0.01, "the inflated family was not flagged"
    assert cosmo["mean_var_z"] < -2.0, "the DIRECTION is wrong: expected over-dispersed"
    for fam in ("galactic", "block_level_oms"):
        assert js["per_family"][fam]["var"] > 0.005, f"{fam} is a false positive"


def test_radius_self_null_stays_clean_when_the_posterior_is_wrong():
    """The self-null must not react to a real defect: that is what makes it a
    test OF THE STATISTIC rather than of the posterior."""
    schema, names, theta, draws, ranks, n_post = _make(
        n_trials=800, scale=np.full(len(_Schema(GROUPS).names), 1.3), seed=4)
    js = _sbc_extra_statistics(ranks, n_post, names, schema=schema, seed=4,
                              theta_true=theta, draws=draws)["json"]
    assert js["radius"]["mean_u"] < 0.44, "the radius did not react to over-dispersion"
    assert js["radius_self_null"]["ks"] > 0.005, "the self-null reacted; it must not"


def test_radius_absent_without_draws_and_records_its_error():
    schema, names, theta, draws, ranks, n_post = _make()
    js = _sbc_extra_statistics(ranks, n_post, names, schema=schema)["json"]
    assert "radius" not in js and "radius_error" not in js
    # n_post too small for a split-half -> a recorded error, never a crash
    schema2, names2, th2, dr2, rk2, _ = _make(n_trials=50, n_post=2, seed=5)
    js2 = _sbc_extra_statistics(rk2, 2, names2, schema=schema2,
                                theta_true=th2, draws=dr2)["json"]
    assert "radius_error" in js2 and "n_post >= 4" in js2["radius_error"]


# ---------------------------------------------------------------- reporting


def test_print_verdict_runs_and_names_the_direction(capsys):
    schema = _Schema(GROUPS)
    names = schema.names
    scale = np.array([1.4 if "cosmo" in n else 1.0 for n in names])
    _, _, theta, draws, ranks, n_post = _make(n_trials=1200, scale=scale, seed=6)
    js = _sbc_extra_statistics(ranks, n_post, names, schema=schema, seed=6,
                              theta_true=theta, draws=draws)["json"]
    _print_sbc_verdict(js, names)
    out = capsys.readouterr().out
    assert "OVER-dispersed" in out
    assert "cosmo" in out
    # The JOINT block has three orderings (pooled / per_trial / knn) and each
    # prints its OWN self-null verdict. What is checked: a verdict is never
    # printed without the self-null that says whether it may be read at all.
    assert "self-null" in out.lower()
    for kind in ("pooled", "per_trial", "knn"):
        assert kind in out, f"the joint verdict is missing the {kind} ordering"
    # and each ordering must carry an effect size, not just a p-value
    assert out.count("+-") >= 3


def test_print_verdict_tolerates_a_missing_family_block(capsys):
    _print_sbc_verdict({"n_trials": 10, "n_post": 4}, [])
    assert capsys.readouterr().out == ""


# -------------------------------------------------------------------- config


def test_config_defaults_and_overrides():
    d = parse_diagnostics_config({"enabled": True})
    assert d.sbc.statistic == ("var", "ks", "chi2", "outer")
    assert d.sbc.radius_statistic is True
    assert d.sbc.n_post == 300, "changing the n_post default would move every run"
    d2 = parse_diagnostics_config(
        {"enabled": True,
         "sbc": {"n_trials": 4096, "n_post": 64, "statistic": ["var"],
                 "radius_statistic": False}}
    )
    assert d2.sbc.n_trials == 4096 and d2.sbc.n_post == 64
    assert d2.sbc.radius_statistic is False
