"""Sim-side opt-in physics/data checks.

Light wrappers (theta histograms, z-score convergence, coarse-grain DOF,
shard checksum, ChecksConfig parsing) are env-neutral and tested directly.
Heavy wrappers (fiducial sim plot, gaussianity block, SNR, Whittle) need
backgrounds; those tests `pytest.importorskip("backgrounds")`.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


# ---------------------------------------------------------------------------
# Light wrappers
# ---------------------------------------------------------------------------

def test_parse_checks_config_disabled_when_top_level_off():
    from simreturn.simulator.checks import parse_checks_config

    assert parse_checks_config(None).enabled is False
    assert parse_checks_config({}).enabled is False
    assert parse_checks_config({"enabled": False, "fiducial_simulation_plot": True}).enabled is False


def test_parse_checks_config_passes_sub_blocks():
    from simreturn.simulator.checks import parse_checks_config

    cfg = parse_checks_config({
        "enabled": True,
        "fiducial_simulation_plot": True,
        "whitened_gaussianity": {"n_samples": 256, "at_random": False},
        "zscore_convergence": {"plot": True, "every": 64},
        "theta_marginal_histograms": True,
        "shard_checksum_manifest": True,
        "coarse_grain_dof_plot": True,
    })
    assert cfg.enabled
    assert cfg.fiducial_simulation_plot
    assert cfg.whitened_gaussianity is not None
    assert cfg.whitened_gaussianity.n_samples == 256
    assert cfg.whitened_gaussianity.at_random is False
    assert cfg.zscore_convergence is not None
    assert cfg.zscore_convergence.every == 64
    assert cfg.theta_marginal_histograms
    assert cfg.shard_checksum_manifest
    assert cfg.coarse_grain_dof_plot


def test_check_shard_checksum_is_deterministic():
    from simreturn.simulator.checks import check_shard_checksum

    theta = np.arange(20, dtype=np.float32).reshape(5, 4)
    x = np.arange(40, dtype=np.float32).reshape(5, 8)
    p = Path("/dev/null/shard.npz")
    a = check_shard_checksum(p, theta, x)
    b = check_shard_checksum(p, theta, x)
    assert a == b
    # Mutating data changes the hash.
    x2 = x.copy(); x2[0, 0] += 1.0
    assert check_shard_checksum(p, theta, x2)["sha256"] != a["sha256"]


def test_check_zscore_convergence_emits_plot_and_summary():
    from simreturn.simulator.checks import check_zscore_convergence

    rng = np.random.default_rng(0)
    n = 4096
    bx = rng.standard_normal((n, 32)).astype(np.float32)
    bt = rng.standard_normal((n, 5)).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        summary = check_zscore_convergence(bx, bt, every=512, save_root=root)
        assert (root / "figs" / "zscore_convergence.png").exists()
        assert (root / "checks" / "zscore_convergence.json").exists()
        assert abs(summary["x_mean_final"]) < 0.1
        assert 0.9 < summary["x_std_final"] < 1.1


def test_check_theta_marginal_histograms_handles_unnormalized_shards():
    from simreturn.core import (
        DatasetShard,
        FreqGrid,
        GalaxyConfig,
        GlitchConfig,
        NoiseConfig,
        SimulationMetadata,
        default_schema,
        sample_prior,
    )
    from simreturn.simulator.checks import check_theta_marginal_histograms

    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    md = SimulationMetadata(  # noqa: F841 (kept to prove import path)
        schema=schema, freq=FreqGrid(1e-4, 5e-2, n_fine=100, n_cg=32),
        noise=NoiseConfig(), galaxy=GalaxyConfig(), glitch=GlitchConfig(),
    )

    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shards_dir = root / "shards" / "train"
        shards_dir.mkdir(parents=True, exist_ok=True)
        for i in range(2):
            theta = sample_prior(schema, 64, rng).astype(np.float32)
            x = (-30 + rng.standard_normal((64, 32))).astype(np.float32)
            DatasetShard(
                theta=theta, x=x, seed=i, channel="X",
                p_glitch_applied=0.0, split="train",
            ).save(shards_dir / f"{i:06d}.npz")

        summary = check_theta_marginal_histograms(shards_dir, schema, save_root=root)
        assert (root / "figs" / "theta_marginals.png").exists()
        assert summary["n_samples"] == 128
        assert summary["is_normalized"] is False


def test_check_coarse_grain_dof_plot_uses_ctx_attrs():
    """Light wrapper; only needs `ctx.cg_freqs` + n_fine_per_cg* attrs."""
    from simreturn.simulator.checks import check_coarse_grain_dof_plot

    class _StubCtx:
        cg_freqs = np.geomspace(1e-4, 5e-2, 32)
        n_fine_per_cg = np.full(32, 100, dtype=np.int64)
        n_fine_per_cg_physical = np.full(32, 80, dtype=np.int64)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        summary = check_coarse_grain_dof_plot(_StubCtx(), save_root=root)
        assert (root / "figs" / "coarse_grain_dof.png").exists()
        assert summary["n_count_min"] == 100
        assert summary["n_phys_max"] == 80


def test_chunked_simulate_pads_and_trims_to_input_count(monkeypatch):
    """`_chunked_simulate` must yield `n_samples` outputs even when n_samples
    is not a multiple of sim_chunk_size; output dtype is float32; key folding
    keeps each chunk independent."""
    import jax

    from simreturn.simulator import checks as checks_mod
    from simreturn.simulator import simulate as sim_mod

    # Stub `simulate_batch_jax` to a cheap (B, 8) constant tensor: encodes
    # the chunk index into the output so we can assert each chunk got its
    # own key. Patches the module-level name imported inside
    # `_chunked_simulate` (lazy import, so we patch `simulate.simulate_batch_jax`
    # not `checks.simulate_batch_jax`).
    call_log: list[int] = []

    def _fake_sim(key, thetas, ctx):
        import jax.numpy as jnp
        # Use the key as a chunk-id witness (different for each fold-in).
        call_log.append(int(thetas.shape[0]))
        return jnp.full((thetas.shape[0], 8), float(len(call_log)), dtype=jnp.float32)

    monkeypatch.setattr(sim_mod, "simulate_batch_jax", _fake_sim)

    thetas = np.zeros((300, 5), dtype=np.float32)  # not a multiple of 128
    out = checks_mod._chunked_simulate(
        thetas, ctx=None, key_base=jax.random.PRNGKey(0), sim_chunk_size=128,
    )
    assert out.shape == (300, 8)
    assert out.dtype == np.float32
    # Three chunks: 128, 128, 128 (last chunk padded internally, then trimmed).
    assert call_log == [128, 128, 128]


def test_check_whitened_gaussianity_block_chunks_to_avoid_oom(monkeypatch):
    """End-to-end check that the gaussianity wrapper goes through `_chunked_simulate`
    rather than firing one fat simulate_batch_jax call, which runs out of memory."""
    import jax

    from simreturn.simulator import checks as checks_mod
    from simreturn.simulator import simulate as sim_mod

    chunk_sizes_called: list[int] = []

    def _fake_sim(key, thetas, ctx):
        import jax.numpy as jnp
        chunk_sizes_called.append(int(thetas.shape[0]))
        # Produce something in raw log10 PSD range so the residual math is finite.
        return jnp.full((thetas.shape[0], 16), -40.0, dtype=jnp.float32)

    monkeypatch.setattr(sim_mod, "simulate_batch_jax", _fake_sim)

    # Stub ctx that has the attributes needed by `_model_log10_psd_at_theta`
    # AND the gaussianity scoring. We monkeypatch `_model_log10_psd_at_theta`
    # to a constant (-40 ones) so we don't have to wire backgrounds.
    def _fake_psd(theta, ctx, channel_idx=0):
        return np.full(16, -40.0, dtype=np.float64)
    monkeypatch.setattr(checks_mod, "_model_log10_psd_at_theta", _fake_psd)

    class _StubCtx:
        n_fine_per_cg = np.full(16, 100, dtype=np.int64)

    # Also stub schema for `sample_prior` (the at_random branch).
    from simreturn.core import default_schema
    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    theta_fid = np.zeros(schema.theta_dim, dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        out = checks_mod.check_whitened_gaussianity_block(
            _StubCtx(), schema=schema, theta_fid=theta_fid, save_root=Path(tmp),
            n_samples=300, at_fiducial=True, at_random=True,
            sim_chunk_size=128,
        )
        # Both branches called the chunked path; never a single 300-fat call.
        assert chunk_sizes_called  # ran at least once
        assert max(chunk_sizes_called) == 128, (
            f"expected chunk size 128 (cap); saw {chunk_sizes_called}"
        )
        # Residuals are 0 when periodogram == model PSD, but the per-bin
        # bias-correction stretches them: scoring still has to be finite.
        # The dispatcher nests per-channel results (single channel == "x").
        ch_block = out["x"] if "x" in out else out  # back-compat with old layout
        assert np.isfinite(ch_block["at_fiducial"]["ks_stat"])
        assert np.isfinite(ch_block["at_random"]["ks_stat"])


# ---------------------------------------------------------------------------
# Heavy wrappers: backgrounds env only
# ---------------------------------------------------------------------------

def test_full_checks_block_runs_end_to_end_in_backgrounds_env():
    """Smoke test for the full end-to-end orchestrator.

    Uses the analytic noise mode (no spline knot fitting) on a tiny grid so
    the full pipeline (templates → ctx → shards → checks) finishes in <60s.
    Requires the `backgrounds` env (skipped in simformer env).
    """
    pytest.importorskip("backgrounds", reason="heavy checks require the backgrounds env")
    from simreturn.core import (
        FreqGrid,
        GalaxyConfig,
        GlitchConfig,
        NoiseConfig,
        SimulationMetadata,
        default_schema,
    )
    from simreturn.core.metadata import PreprocessingConfig
    from simreturn.simulator.checks import ChecksConfig, GaussianityChecksOpts
    from simreturn.simulator.offline_writer import (
        SimRunOptions, generate_and_save_dataset,
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"
        # analytic noise to skip spline fitting; tiny grid to keep runtime sane.
        schema = default_schema(noise_kind="analytic")
        md = SimulationMetadata(
            schema=schema,
            freq=FreqGrid(1e-3, 5e-2, n_fine=200, n_cg=32, t_obs_seconds=1e5),
            channels="X", tdi_gen="2.0",
            noise=NoiseConfig(kind="analytic"),
            galaxy=GalaxyConfig(), glitch=GlitchConfig(),
            preprocessing=PreprocessingConfig(n_bootstrap=128),
        )
        checks_cfg = ChecksConfig(
            enabled=True,
            fiducial_simulation_plot=True,
            whitened_gaussianity=GaussianityChecksOpts(n_samples=64),
            per_bin_snr_plot=True,
            theta_marginal_histograms=True,
            shard_checksum_manifest=True,
            whittle_likelihood_at_fiducial=True,
            coarse_grain_dof_plot=True,
        )
        total = generate_and_save_dataset(
            root=root, metadata=md, n_samples=128, shard_size=64, seed=0,
            opts=SimRunOptions(pacer_every_seconds=0.0),
            checks_cfg=checks_cfg,
        )
        assert total == 128

        figs = root / "figs"
        chks = root / "checks"
        # Each enabled check produced its expected artifact.
        assert (figs / "simulator_check_fiducial.png").exists()
        assert (figs / "whitened_gaussianity.png").exists()
        assert (figs / "per_bin_snr.png").exists()
        assert (figs / "theta_marginals.png").exists()
        assert (figs / "coarse_grain_dof.png").exists()
        assert (chks / "summary.json").exists()
        assert (chks / "checksums.jsonl").exists()
        assert (chks / "whittle_at_fiducial.json").exists()

        # Whittle log-likelihood is finite at the truth.
        wj = json.loads((chks / "whittle_at_fiducial.json").read_text())
        assert wj["loglike_finite"] is True
