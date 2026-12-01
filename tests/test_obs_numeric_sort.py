"""Reference-obs selection must be NUMERIC, not lexicographic.

`sorted(ref_dir.glob("obs[0-9]*.npz"))[:n_obs]` orders obs10 before obs2, so an
eryn pass would run on obs{0,1,10,11,12} instead of the intended obs{0..4}
(the five hand-designed fiducial presets). Selection uses the pure helper pair
`obs_index_from_path` / `sort_obs_files_numeric` in `simreturn.cli.diagnostics`
(an import-light module: stdlib + numpy only at module scope, so this test
stays CPU-cheap and pulls in no simulator/JAX graph).

Also covers the `parse_diagnostics_config` skip switches (sbc.enabled,
tarp.enabled, c2st.vs_reference, divergences enabled/bare-bool): defaults must
keep the behaviour without the switches.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from simreturn.cli.diagnostics import (
    obs_index_from_path,
    parse_diagnostics_config,
    sort_obs_files_numeric,
)


# ---------------------------------------------------------------------------
# obs_index_from_path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name, expected",
    [
        ("obs0.npz", 0),
        ("obs5.npz", 5),
        ("obs12.npz", 12),
        ("obs007.npz", 7),
        ("posterior_mcmc_obs0.npz", 0),
        ("posterior_mcmc_obs14.npz", 14),
        (Path("/some/run/reference/obs10.npz"), 10),
    ],
)
def test_obs_index_from_path(name, expected):
    assert obs_index_from_path(name) == expected


@pytest.mark.parametrize(
    "bad",
    ["observation1.npz", "obs.npz", "obs1b.npz", "posterior_mcmc_l2_obs1.npz",
     "theta_obs1.npz", "obs-1.npz"],
)
def test_obs_index_from_path_rejects_non_obs_names(bad):
    with pytest.raises(ValueError):
        obs_index_from_path(bad)


# ---------------------------------------------------------------------------
# sort_obs_files_numeric
# ---------------------------------------------------------------------------

def test_numeric_sort_beats_lexicographic():
    names = [f"obs{i}.npz" for i in range(15)]
    lex = sorted(names)  # obs0, obs1, obs10, obs11, ..., obs2, ...
    out = sort_obs_files_numeric(lex)
    assert [p.name for p in out] == [f"obs{i}.npz" for i in range(15)]


def test_b8_regression_first_five_are_the_fiducial_presets():
    """The failure mode: [:5] of the lexicographic order picks
    obs{0,1,10,11,12}; the numeric order must pick obs{0..4}."""
    lex = sorted(f"obs{i}.npz" for i in range(15))
    assert [Path(p).stem for p in lex[:5]] == ["obs0", "obs1", "obs10", "obs11", "obs12"]
    out = sort_obs_files_numeric(lex)[:5]
    assert [p.stem for p in out] == ["obs0", "obs1", "obs2", "obs3", "obs4"]


def test_numeric_sort_with_full_paths_and_posteriors(tmp_path):
    ref = tmp_path / "reference"
    ref.mkdir()
    for i in (0, 1, 2, 10, 11):
        (ref / f"obs{i}.npz").touch()
        (ref / f"posterior_mcmc_obs{i}.npz").touch()
    obs = sort_obs_files_numeric(ref.glob("obs[0-9]*.npz"))
    assert [p.name for p in obs] == ["obs0.npz", "obs1.npz", "obs2.npz",
                                     "obs10.npz", "obs11.npz"]
    post = sort_obs_files_numeric(ref.glob("posterior_mcmc_obs[0-9]*.npz"))
    assert [obs_index_from_path(p) for p in post] == [0, 1, 2, 10, 11]


# ---------------------------------------------------------------------------
# parse_diagnostics_config skip switches
# ---------------------------------------------------------------------------

def test_parse_defaults_keep_everything_enabled():
    cfg = parse_diagnostics_config({"enabled": True})
    assert cfg.sbc.enabled is True
    assert cfg.tarp.enabled is True
    assert cfg.c2st.vs_reference is True
    assert cfg.divergences.enabled is True
    # Untouched knobs keep their defaults.
    assert cfg.sbc.n_trials == 500
    assert cfg.c2st.n_folds == 5


def test_parse_sub_block_switches():
    cfg = parse_diagnostics_config({
        "enabled": True,
        "sbc": {"enabled": False, "n_trials": 123},
        "tarp": {"enabled": False},
        "c2st": {"vs_reference": False, "n_samples": 777},
        "divergences": {"enabled": False},
    })
    assert cfg.sbc.enabled is False
    assert cfg.sbc.n_trials == 123
    assert cfg.tarp.enabled is False
    assert cfg.c2st.vs_reference is False
    assert cfg.c2st.n_samples == 777
    assert cfg.divergences.enabled is False


def test_parse_bare_bool_divergences():
    cfg = parse_diagnostics_config({"enabled": True, "divergences": False})
    assert cfg.divergences.enabled is False
    cfg = parse_diagnostics_config({"enabled": True, "divergences": True})
    assert cfg.divergences.enabled is True
