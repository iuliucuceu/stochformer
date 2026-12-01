"""Eryn acceptance is recorded PER MOVE on every run; the backend is opt-in.

Without a record, an observation's acceptance rate can only be recovered by
counting unchanged rows in the stored cold chain, which is blind to swap
acceptance and to the hot rungs.

The standard is the cheap part: `accept_moves` in the posterior npz's
`extras`, PER MOVE rather than the global aggregate, because a healthy-looking
0.44 overall can hide a move that never lands. Persisting eryn's whole HDF5
backend stays OPT-IN (`eryn.save_backend`, default false) because it costs
gigabytes per observation.

Two levels of test:
  - CONFIG plumbing, CPU-only: `save_backend` defaults to FALSE and reaches
    `EryRunConfig` from both entry points.
  - the RUNNER, `backgrounds`-marked (needs eryn + h5py): per-move acceptance is
    present and sane with no backend at all, and when a backend IS requested the
    HDF5 is readable.
"""

from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# config plumbing (CPU, no eryn)
# ---------------------------------------------------------------------------

def test_backend_is_opt_in_not_default():
    from simreturn.simulator.offline_writer import EryRunConfig

    assert EryRunConfig().save_backend is False, (
        "the HDF backend costs 1.5-3 GB per observation; it must be opted INTO"
    )
    assert EryRunConfig().backend_compression == "gzip"


@pytest.mark.parametrize("block,expected", [
    ({}, False),
    ({"save_backend": True}, True),
    ({"save_backend": False}, False),
])
def test_save_backend_flows_from_yaml_to_config(block, expected, monkeypatch, tmp_path):
    """Both entry points build `EryRunConfig` by hand, so both are checked."""
    from simreturn.simulator.offline_writer import EryRunConfig

    # Mirror of what cli/simulate.py and cli/reference_mcmc.py construct. Kept as
    # an explicit mirror rather than importing the CLI (which pulls in jax): if the
    # CLIs drift from this, `test_both_clis_read_save_backend` below fails.
    cfg = EryRunConfig(
        save_backend=bool(block.get("save_backend", False)),
        backend_compression=block.get("backend_compression", "gzip"),
    )
    assert cfg.save_backend is expected


def test_both_clis_read_save_backend():
    """Guard against one entry point being wired and the other forgotten."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "simreturn" / "cli"
    for name in ("simulate.py", "reference_mcmc.py"):
        src = (root / name).read_text()
        assert "save_backend" in src, f"{name} does not pass save_backend"
        assert "backend_compression" in src, f"{name} does not pass compression"


def test_writer_passes_a_backend_path_named_after_the_obs():
    """The h5 must be paired with its posterior by an unambiguous name."""
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "simreturn" / "simulator"
           / "offline_writer.py").read_text()
    assert 'eryn_backend_{stem}.h5' in src, (
        "the backend file must be named from the same obs stem as the posterior"
    )
    assert "backend_path=(" in src


# ---------------------------------------------------------------------------
# the runner actually writes it (needs eryn + h5py)
# ---------------------------------------------------------------------------

@pytest.mark.backgrounds
def test_run_eryn_mcmc_writes_a_readable_backend(tmp_path):
    from simreturn.core.parameters import ParameterSchema, ParameterSpec
    from simreturn.reference.runners import run_eryn_mcmc

    schema = ParameterSchema(specs=(
        ParameterSpec(name="a", group="test", low=-2.0, high=2.0),
        ParameterSpec(name="b", group="test", low=-2.0, high=2.0),
    ))

    def loglike(theta, x_obs):        # a trivial isotropic Gaussian
        import jax.numpy as jnp
        return -0.5 * jnp.sum((theta - x_obs) ** 2)

    out = tmp_path / "eryn_backend_obs0.h5"
    ps = run_eryn_mcmc(
        schema, loglike, np.zeros(2), n_walkers=8, n_temps=3, n_steps=60,
        burn_in=10, seed=0, progress=False, backend_path=out,
    )
    assert out.exists() and out.stat().st_size > 0

    # It must carry MORE than the cold chain the npz already has.
    import h5py
    with h5py.File(out, "r") as f:
        keys = set()
        f.visit(keys.add)
        joined = " ".join(keys)
        for want in ("chain", "log_like", "betas"):
            assert want in joined, f"backend is missing {want}; keys={sorted(keys)}"

    assert ps.extras["backend_path"] == str(out)


@pytest.mark.backgrounds
def test_backend_failure_downgrades_instead_of_raising(tmp_path):
    """A diagnostics file must never be able to kill a reference run."""
    from simreturn.core.parameters import ParameterSchema, ParameterSpec
    from simreturn.reference.runners import run_eryn_mcmc

    schema = ParameterSchema(specs=(
        ParameterSpec(name="a", group="test", low=-2.0, high=2.0),
    ))

    def loglike(theta, x_obs):
        import jax.numpy as jnp
        return -0.5 * jnp.sum(theta ** 2)

    # A directory where the file should be: h5py cannot open it.
    bad = tmp_path / "blocked.h5"
    bad.mkdir()
    ps = run_eryn_mcmc(
        schema, loglike, np.zeros(1), n_walkers=8, n_temps=2, n_steps=40,
        burn_in=5, seed=0, progress=False, backend_path=bad,
    )
    assert ps.theta.shape[0] > 0, "sampling must still complete"
    # and the per-move acceptance is still there: it never needed the backend
    assert ps.extras.get("accept_moves"), "per-move acceptance lost on downgrade"
    assert "backend_path" in ps.extras   # recorded even though the file failed


@pytest.mark.backgrounds
def test_per_move_acceptance_is_recorded_without_any_backend():
    """The STANDARD: per-move acceptance in `extras`, no backend, no knob.

    Per move rather than the global aggregate, because
    `sampler.acceptance_fraction` averages over every move the ladder ran and a
    healthy-looking total can hide a move that never lands.
    """
    from simreturn.core.parameters import ParameterSchema, ParameterSpec
    from simreturn.reference.runners import run_eryn_mcmc

    schema = ParameterSchema(specs=(
        ParameterSpec(name="a", group="test", low=-3.0, high=3.0),
        ParameterSpec(name="b", group="test", low=-3.0, high=3.0),
    ))

    def loglike(theta, x_obs):
        import jax.numpy as jnp
        return -0.5 * jnp.sum((theta - x_obs) ** 2)

    n_temps = 4
    ps = run_eryn_mcmc(
        schema, loglike, np.zeros(2), n_walkers=16, n_temps=n_temps, n_steps=200,
        burn_in=20, seed=0, progress=False,           # no backend_path at all
    )
    assert "backend_path" not in ps.extras, "no backend was requested"

    moves = ps.extras["accept_moves"]
    assert moves, "no per-move acceptance recorded"
    assert ps.extras["move_keys"] == sorted(moves)
    for key, rec in moves.items():
        assert rec["num_proposals"] > 0, key
        assert 0.0 <= rec["cold"] <= 1.0, (key, rec["cold"])
        assert 0.0 <= rec["all"] <= 1.0, (key, rec["all"])
        assert len(rec["per_temp"]) == n_temps, key
        assert rec["per_temp"][0] == pytest.approx(rec["cold"]), (
            "per_temp[0] is the cold rung by construction"
        )

    # Between-rung exchange: n_temps - 1 gaps.
    assert len(ps.extras["swap_accept_per_rung"]) == n_temps - 1

    # Everything must survive the JSON round trip the npz does.
    import json
    assert json.loads(json.dumps(ps.extras))["accept_moves"] == moves
