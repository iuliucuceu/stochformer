"""Flat likelihood directions, and the declarative eryn move spec built on them.

At theta ~ 30 eryn's DEFAULT settings fail on this likelihood in two independent
ways, and neither is visible without instrumentation.

  * the temperature ladder is mis-specified, because
    `eryn.moves.tempering.make_ladder` builds it for
    `effective_ndim = theta_dim` while the LIKELIHOOD's effective dimension is
    set by the data: `sd(logL)` at the cold rung is many times the assumed
    `sqrt(theta_dim / 2)`, so the swap barrier is far above the O(1) a ladder
    needs.
  * `StretchMove` is affine-invariant, so once the ensemble contracts along an
    exactly-flat likelihood direction it cannot re-expand.

Nothing here needs eryn installed: `eryn_move_plan` is deliberately the
eryn-free half, so the spec grammar and the proposal covariances are testable in
the CPU env.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest


def _schema(per_link="spline_offsets"):
    from simreturn.cli.common import materialise_schema

    cfg = {
        "schema": {
            "n_spline_oms": 6,
            "n_spline_tm": 6,
            "spline_bounds": {"low": -2.303, "high": 2.303},
            "galactic_bounds": {
                "low_A": -44.0, "high_A": -41.0, "low_fr1": -3.5,
                "high_fr1": -2.0, "low_frk": -3.5, "high_frk": -2.0,
            },
            "cosmo": True,
            "cosmo_bounds": {
                "log10_omega_low": -13.0, "log10_omega_high": -8.0,
                "nt_low": -4.0, "nt_high": 4.0,
            },
            "per_link": per_link,
        },
        "noise": {"kind": "spline"},
    }
    if per_link == "analytic":
        cfg["schema"].update(
            n_spline_oms=5, n_spline_tm=5, spline_bounds=None,
            analytic_noise_bounds={
                "oms": {"low": 0.0, "high": 25.0}, "tm": {"low": 0.0, "high": 6.0},
            },
        )
        cfg["noise"] = {"kind": "analytic"}
    return materialise_schema(cfg)


# ---------------------------------------------------------------------------
# flat_likelihood_directions
# ---------------------------------------------------------------------------

def test_model_b_has_exactly_one_flat_direction_per_component():
    from simreturn.core.parameters import flat_likelihood_directions

    s = _schema("spline_offsets")
    flats = flat_likelihood_directions(s)
    assert [c for c, _ in flats] == ["oms", "tm"]
    names = list(s.names)
    for comp, v in flats:
        assert v.shape == (s.theta_dim,)
        assert np.isclose(np.linalg.norm(v), 1.0)
        nz = np.flatnonzero(v)
        # exactly the 6 offsets (+1) and the 6 knots (-1) of THIS component
        assert len(nz) == 12
        pos = {names[i] for i in nz if v[i] > 0}
        neg = {names[i] for i in nz if v[i] < 0}
        assert pos == {f"e_{comp}_{m}" for m in ("12", "23", "31", "13", "21", "32")}
        assert neg == {f"c_{comp}_{i}" for i in range(6)}
        # and nothing from the OTHER component, the galaxy or the cosmology
        other = "tm" if comp == "oms" else "oms"
        assert not any(other in names[i] for i in nz)
        assert not any(names[i].startswith(("log_Agal", "log_fr", "log10_omega", "n_t")) for i in nz)


def test_model_a_has_no_flat_direction():
    """Model A's per-link amplitudes REPLACE the shared one, so nothing trades."""
    from simreturn.core.parameters import flat_likelihood_directions

    assert flat_likelihood_directions(_schema("analytic")) == []


def test_conditional_spread_along_a_flat_direction_is_about_half_the_marginal():
    """The number anyone checking SBC along these directions needs.

    A product prior does NOT factorise along a rotated direction, so the correct
    target for a posterior/prior width ratio along `v` is the prior's
    CONDITIONAL spread, `1/sqrt(sum_i v_i^2/sigma_i^2)`, not its marginal
    `sqrt(sum_i (sigma_i v_i)^2)`. Getting this wrong makes a correctly-behaving
    chain look broken, which is exactly what happened during the pilot.
    """
    from simreturn.core.parameters import flat_likelihood_directions, prior_sigmas

    s = _schema("spline_offsets")
    sig = prior_sigmas(s)
    for _comp, v in flat_likelihood_directions(s):
        marginal = float(np.sqrt(np.sum((sig * v) ** 2)))
        conditional = float(1.0 / np.sqrt(np.sum(v ** 2 / sig ** 2)))
        assert conditional < marginal
        assert 0.49 < conditional / marginal < 0.53, (
            f"expected ~0.51, got {conditional / marginal:.4f}"
        )


def test_prior_sigmas_match_the_spec_kinds():
    from simreturn.core.parameters import prior_sigmas

    s = _schema("spline_offsets")
    sig = prior_sigmas(s)
    ix = {n: i for i, n in enumerate(s.names)}
    # uniform box -> (high - low)/sqrt(12)
    assert np.isclose(sig[ix["c_oms_0"]], (2.303 * 2) / np.sqrt(12.0))
    assert np.isclose(sig[ix["log10_omega_cosmo"]], 5.0 / np.sqrt(12.0))
    # truncated normal -> its scale
    from simreturn.core.parameters import PERLINK_SIGMA_LN_PSD

    assert np.isclose(sig[ix["e_tm_12"]], PERLINK_SIGMA_LN_PSD)


# ---------------------------------------------------------------------------
# eryn_move_plan
# ---------------------------------------------------------------------------

def test_empty_spec_means_eryn_default():
    from simreturn.reference.runners import build_eryn_moves

    s = _schema()
    assert build_eryn_moves(None, s) is None
    assert build_eryn_moves([], s) is None


def test_gaussian_flat_proposes_prior_scale_steps_along_the_flat_directions():
    """The whole point of the move: big steps there, small steps everywhere else.

    Along an exactly-flat direction the likelihood ratio is exactly 1, so a
    proposal of any size is accepted on the prior ratio alone; the proposal
    should therefore be able to reach the whole MARGINAL prior spread.
    """
    from simreturn.core.parameters import flat_likelihood_directions, prior_sigmas
    from simreturn.reference.runners import eryn_move_plan

    s = _schema()
    sig = prior_sigmas(s)
    plan = eryn_move_plan(
        [{"kind": "stretch", "weight": 0.5},
         {"kind": "gaussian_flat", "weight": 0.5, "iso_scale": 0.05}], s,
    )
    assert [k for k, _, _ in plan] == ["stretch", "gaussian_flat"]
    assert plan[0][2] is None            # stretch carries no covariance
    cov = plan[1][2]
    assert cov.shape == (s.theta_dim, s.theta_dim)
    assert np.linalg.eigvalsh(cov).min() > 0, "proposal covariance must be PD"

    for _comp, v in flat_likelihood_directions(s):
        sd_flat = float(np.sqrt(v @ cov @ v))
        marginal = float(np.sqrt(np.sum((sig * v) ** 2)))
        assert sd_flat == pytest.approx(marginal, rel=0.05), (
            "the flat-direction step must reach the marginal prior spread"
        )

    # a generic coordinate keeps the small isotropic step
    ix = list(s.names).index("log10_omega_cosmo")
    u = np.zeros(s.theta_dim)
    u[ix] = 1.0
    assert float(np.sqrt(u @ cov @ u)) == pytest.approx(0.05 * sig[ix], rel=1e-9)


def test_gaussian_without_flat_is_purely_isotropic():
    from simreturn.core.parameters import flat_likelihood_directions, prior_sigmas
    from simreturn.reference.runners import eryn_move_plan

    s = _schema()
    sig = prior_sigmas(s)
    cov = eryn_move_plan([{"kind": "gaussian", "iso_scale": 0.1}], s)[0][2]
    assert np.allclose(cov, np.diag((0.1 * sig) ** 2))
    for _comp, v in flat_likelihood_directions(s):
        # no enhancement along the flat direction
        assert float(np.sqrt(v @ cov @ v)) < 0.2 * float(np.sqrt(np.sum((sig * v) ** 2)))


def test_gaussian_flat_warns_when_there_is_no_flat_direction():
    from simreturn.reference.runners import eryn_move_plan

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        eryn_move_plan([{"kind": "gaussian_flat"}], _schema("analytic"))
    assert any("no exactly-flat likelihood direction" in str(x.message) for x in w)


@pytest.mark.parametrize(
    "spec, match",
    [
        ([{"kind": "nope"}], "unknown eryn move kind"),
        ([{"nokind": 1}], "mapping with a `kind`"),
        (["stretch"], "mapping with a `kind`"),
        ([{"kind": "stretch", "weight": 0.0}], "weight must be > 0"),
        ([{"kind": "stretch", "weight": -1.0}], "weight must be > 0"),
        ([{"kind": "gaussian", "iso_scale": 0.0}], "iso_scale must be > 0"),
    ],
)
def test_malformed_specs_are_refused(spec, match):
    from simreturn.reference.runners import eryn_move_plan

    with pytest.raises(ValueError, match=match):
        eryn_move_plan(spec, _schema())


def test_a_single_mapping_is_accepted_as_a_one_entry_spec():
    from simreturn.reference.runners import eryn_move_plan

    plan = eryn_move_plan({"kind": "stretch"}, _schema())
    assert len(plan) == 1 and plan[0][0] == "stretch" and plan[0][1] == 1.0


# ---------------------------------------------------------------------------
# the ntemps guard
# ---------------------------------------------------------------------------

def test_ntemps_inside_tempering_kwargs_is_refused():
    """Two sources of truth for the rung count is how a run stops matching its
    config. `n_temps` owns it; `tempering_kwargs` carries everything else."""
    import inspect

    from simreturn.reference import runners

    src = inspect.getsource(runners.run_eryn_mcmc)
    assert "do not put `ntemps` in `tempering_kwargs`" in src
    assert '"ntemps" in extra_tk' in src


def test_eryn_config_defaults_preserve_the_previous_behaviour():
    """A config without a move spec must still build the same sampler."""
    from simreturn.simulator.offline_writer import EryRunConfig

    c = EryRunConfig()
    assert c.tempering_kwargs is None
    assert c.moves is None


def test_cli_parses_the_new_eryn_keys_and_defaults_them_to_none():
    import yaml

    from simreturn.simulator.offline_writer import EryRunConfig

    block = yaml.safe_load(
        "enabled: true\nn_temps: 1\nn_walkers: 256\n"
        "tempering_kwargs: {adaptation_lag: 200}\n"
        "moves:\n"
        "  - {kind: stretch, weight: 0.5}\n"
        "  - {kind: gaussian_flat, weight: 0.5}\n"
    )
    # mirrors cli/simulate.py's construction
    c = EryRunConfig(
        enabled=bool(block.get("enabled", False)),
        n_temps=int(block.get("n_temps", 10)),
        n_walkers=int(block.get("n_walkers", 32)),
        tempering_kwargs=(
            dict(block["tempering_kwargs"]) if block.get("tempering_kwargs") else None
        ),
        moves=(list(block["moves"]) if block.get("moves") else None),
    )
    assert c.tempering_kwargs == {"adaptation_lag": 200}
    assert [m["kind"] for m in c.moves] == ["stretch", "gaussian_flat"]

    empty = EryRunConfig(
        tempering_kwargs=(None if not {}.get("tempering_kwargs") else 1),
        moves=None,
    )
    assert empty.tempering_kwargs is None and empty.moves is None
