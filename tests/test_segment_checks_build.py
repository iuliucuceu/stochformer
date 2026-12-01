"""The cold-path gate end to end against live `backgrounds` models.

`@pytest.mark.backgrounds`. The policy and the arithmetic are covered CPU-fast in
`test_segment_checks.py`; what needs the real physics is that the gate PASSES on
a correctly-built run and FAILS on a deliberately broken one: a gate that has
never been seen to fail is not a gate.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

ORBITS_ROOT = "tests/fixtures/orbits"


@pytest.fixture(scope="module")
def env():
    import jax
    import yaml

    jax.config.update("jax_enable_x64", True)
    from simreturn.cli.common import materialise_metadata
    from simreturn.simulator.physics_channels import build_segmented_channel_bases
    from simreturn.simulator.simulate_segmented import (
        build_segmented_simulator_context,
    )
    from simreturn.simulator.templates import make_noise_signal_models

    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
    cfg["glitch"]["rate_hz"] = 0.0
    cfg["glitch"]["n_max"] = 0
    cfg["glitch"]["family"] = None
    meta = materialise_metadata(cfg)
    models = make_noise_signal_models(meta, orbits_root=ORBITS_ROOT)
    ctx = build_segmented_simulator_context(models, meta)
    bases = build_segmented_channel_bases(models, meta)
    return dict(cfg=cfg, meta=meta, models=models, ctx=ctx, bases=bases)


def _packed(env, n=3, seed=0):
    """A small packed `(n, n_seg, 22, n_cg)` block through the real pipeline."""
    import jax

    from simreturn.core.priors import sample_prior
    from simreturn.data.physics_channels import to_22channel
    from simreturn.simulator.simulate_segmented import simulate_batch_segmented_jax

    meta, ctx = env["meta"], env["ctx"]
    wc, bc = env["bases"]["coarse"]
    th = sample_prior(meta.schema, n, np.random.default_rng(seed)).astype(np.float64)
    S = np.asarray(simulate_batch_segmented_jax(jax.random.PRNGKey(seed), th, ctx))
    flat = S.reshape(-1, ctx.n_cg, 3, 3)
    x = to_22channel(wc.whiten(flat), wc, bc)
    return x.reshape(n, ctx.n_seg, 22, ctx.n_cg).astype(np.float32)


# ---------------------------------------------------------------------------


class TestThresholdsFromTheRunConfig:
    def test_the_run45_yaml_parses(self, env):
        from simreturn.simulator.segment_checks import SegmentCheckThresholds

        block = env["cfg"]["checks"]["thresholds"]
        thr = SegmentCheckThresholds.from_dict(block)
        assert thr.nan_inf_max == 0
        assert thr.z_abs_max == 24
        assert thr.effective_dof_ratio_max > 1.081
        assert env["cfg"]["checks"]["on_failure"] == "block_structural_warn_statistical"


class TestGatePassesOnAGoodRun:
    @pytest.fixture(scope="class")
    def outcome(self, env):
        from simreturn.simulator.segment_checks import run_segment_checks

        wc, bc = env["bases"]["coarse"]
        return run_segment_checks(
            env["meta"], env["ctx"], wc, bc, env["bases"]["C_noise_coarse"],
            n_prior_draws=24, packed_x=_packed(env), seed=0,
        )

    def test_no_structural_failure(self, outcome):
        results, summary = outcome
        bad = [r.name for r in results if r.kind == "structural" and not r.passed]
        assert not bad, f"structural failures on a good run: {bad}"
        assert summary["n_structural_failed"] == 0


    def test_the_amplitude_block_gets_its_OWN_g5_results(self, env):
        """Wiring, not algebra: `packed_amplitude` must actually reach
        `check_channels` and come back under distinct names, otherwise the
        offline writer's new `with_amplitudes=with_amp` gate batch is packed and
        silently dropped."""
        from simreturn.simulator.segment_checks import run_segment_checks

        wc, bc = env["bases"]["coarse"]
        za = (np.random.default_rng(0).normal(size=(4, 2, 6, 32)) * 2.0
              ).astype(np.float16)
        results, summary = run_segment_checks(
            env["meta"], env["ctx"], wc, bc, env["bases"]["C_noise_coarse"],
            n_prior_draws=8, packed_x=_packed(env), packed_amplitude=za, seed=0,
        )
        names = {r.name for r in results}
        assert {"g5_amp_nan_inf", "g5_amp_dtype_saturation",
                "g5_amp_z_abs_max"} <= names
        assert {"g5_nan_inf", "g5_dtype_saturation"} <= names
        got = {r.name for r in results if not r.passed and r.kind == "structural"}
        assert not got, got
        # and WITHOUT it the amplitude checks are absent, not vacuously passing
        results2, _ = run_segment_checks(
            env["meta"], env["ctx"], wc, bc, env["bases"]["C_noise_coarse"],
            n_prior_draws=8, packed_x=_packed(env), seed=0,
        )
        assert not any(r.name.startswith("g5_amp_") for r in results2)

    def test_enforce_does_not_raise(self, outcome):
        import warnings

        from simreturn.simulator.segment_checks import enforce

        results, _ = outcome
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            enforce(results)                       # must not raise

    def test_cbar_is_deterministic_and_the_exact_bin_mean(self, outcome):
        """G2, split into the two claims that are separately testable.

        Bit-equality holds for DETERMINISM (same function, same inputs). It does
        NOT hold against an independent numpy segment mean, because `segment_sum`
        and `np.add.at` accumulate in different orders: asserting it there would
        test float associativity, not the design.
        """
        results, _ = outcome
        by = {x.name: x for x in results}
        assert by["g2_cbar_deterministic"].passed
        assert by["g2_cbar_deterministic"].kind == "structural"
        r = by["g2_cbar_is_the_exact_bin_mean"]
        assert r.passed and r.value < 1e-12

    def test_effective_dof_is_within_budget_and_reported(self, outcome):
        results, _ = outcome
        by = {x.name: x for x in results}
        ratio = by["a5b_effective_dof_ratio_max"]
        band = by["a5b_effective_dof_band_excess"]
        assert ratio.kind == "statistical" and band.kind == "statistical"
        # the locked n_cg = 162 measurement
        assert 1.0 <= ratio.value < 1.15
        assert band.value < 0.01
        assert ratio.passed and band.passed

    def test_regulariser_flags_the_known_low_f_bins(self, outcome):
        """4 of 834 fine bins exceed the null eigenvalue; on the coarse grid a
        similar handful does. Reported, not blocking."""
        results, _ = outcome
        r = {x.name: x for x in results}["g5_reg_floor_over_null_eig"]
        assert r.kind == "statistical"
        assert r.value > 1.0, "the low-f bins should be flagged at all"
        assert "above 1" in r.detail

    def test_mkk_envelope_spans_decades(self, outcome):
        """The measurement that killed the `M = I` idealisation."""
        results, _ = outcome
        r = {x.name: x for x in results}["g5_mkk_envelope"]
        lo, med, hi = r.value
        assert hi / lo > 1e2, "M_kk should span orders of magnitude over the prior"
        assert lo > 0

    def test_null_validity_is_recorded(self, outcome):
        results, _ = outcome
        r = {x.name: x for x in results}["null_channel_validity"]
        assert 0 < r.value < env_n_cg(results)
        assert "lambda_min/lambda_max" in r.detail

    def test_channels_are_clean(self, outcome):
        results, _ = outcome
        by = {x.name: x for x in results}
        assert by["g5_nan_inf"].passed and by["g5_nan_inf"].value == 0
        assert by["g5_dtype_saturation"].passed
        assert by["g5_z_abs_max"].passed, f"z reached {by['g5_z_abs_max'].value}"

    def test_summary_is_json_serialisable_and_complete(self, outcome, tmp_path):
        from simreturn.simulator.segment_checks import write_summary

        _, summary = outcome
        p = write_summary(tmp_path / "checks" / "summary.json", summary)
        loaded = json.loads(p.read_text())
        assert loaded["policy"] == "block_structural_warn_statistical"
        assert loaded["dof_profile"]["n_cg"] == 162
        assert loaded["dof_profile"]["n_fine"] == 834
        names = {r["name"] for r in loaded["results"]}
        for required in (
            "g1_partition_exact", "g1_information_budget",
            "g2_cbar_deterministic", "g2_cbar_is_the_exact_bin_mean",
            "a5b_effective_dof_ratio_max", "g5_reg_floor_over_null_eig",
            "g5_mkk_envelope", "g5_nan_inf", "g5_dtype_saturation",
            "null_channel_validity",
        ):
            assert required in names, f"summary.json is missing {required}"


def env_n_cg(results):
    return 162


class TestGateCatchesRealBreakage:
    """A gate that has never been seen to fail is not a gate."""

    def test_a_nan_in_the_packed_block_blocks(self, env):
        from simreturn.simulator.segment_checks import (
            StructuralCheckFailure,
            enforce,
            run_segment_checks,
        )

        wc, bc = env["bases"]["coarse"]
        x = _packed(env, n=2, seed=1)
        x[0, 3, 7, 11] = np.nan
        results, summary = run_segment_checks(
            env["meta"], env["ctx"], wc, bc, env["bases"]["C_noise_coarse"],
            n_prior_draws=4, packed_x=x, seed=1,
        )
        assert summary["n_structural_failed"] >= 1
        with pytest.raises(StructuralCheckFailure, match="g5_nan_inf"):
            enforce(results)

    def test_a_broken_f_rep_blocks(self, env):
        """The `sqrt(lo*hi)` convention error, caught by the gate rather than by
        an SBC failure on `c_oms_0` after a full training run."""
        import dataclasses

        from simreturn.simulator.segment_checks import (
            SegmentCheckThresholds,
            StructuralCheckFailure,
            check_partition,
            enforce,
        )

        p = env["ctx"].partition
        f_geo = np.sqrt(p.edges[:-1] * p.edges[1:])
        bad = dataclasses.replace(p, f_rep=f_geo)
        results = check_partition(bad, env["meta"].segments.n_seg, SegmentCheckThresholds())
        with pytest.raises(StructuralCheckFailure, match="f_rep"):
            enforce(results)

    def test_a_tightened_effective_dof_budget_warns(self, env):
        """Proves the statistical path is live: tighten below the measured value
        and the gate must warn without blocking."""
        import warnings

        from simreturn.simulator.segment_checks import (
            SegmentCheckThresholds,
            enforce,
            run_segment_checks,
        )

        wc, bc = env["bases"]["coarse"]
        thr = SegmentCheckThresholds(effective_dof_ratio_max=1.0001)
        results, summary = run_segment_checks(
            env["meta"], env["ctx"], wc, bc, env["bases"]["C_noise_coarse"],
            thresholds=thr, n_prior_draws=4, seed=2,
        )
        assert summary["n_statistical_failed"] >= 1
        assert summary["n_structural_failed"] == 0
        with pytest.warns(UserWarning, match="STATISTICAL"):
            enforce(results)                       # warns, does NOT raise
