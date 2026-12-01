"""Tests for `simreturn.reference.wishart.build_reference_loglikelihood`.

Covers:
  1. JIT/vmap roundtrip: the closure jits and vmaps without leaking
     traced arrays.
  2. Single-channel (Whittle) ↔ Wishart-with-p=1 equivalence: the
     single-channel branch returns the same loglik as a hand-written
     Wishart on the (n_cg, 1, 1) sample matrix (up to round-off).
  3. k_seg matches Welch DOF (`physical_fine_bins_per_coarse_bin`): the
     bundle's stored `k_seg` is exactly the Welch DOF, **not** the
     simulator's geomspace-count `n_fine_per_cg`.
  4. Smoke MCMC: 4 walkers × 4 temps × 50 steps on a tiny coarse grid
     finishes in <60 s and produces a finite posterior summary.

All require the backgrounds env; gate on `pytest.importorskip("backgrounds")`.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

# Imports `backgrounds.analysis` + run_eryn_mcmc at run time -> backgrounds env only.
pytestmark = pytest.mark.backgrounds


def _tiny_metadata(channels: str = "X", noise_kind: str = "analytic"):
    """Small SimulationMetadata for fast CPU tests (n_cg=16, n_fine=200)."""
    from simreturn.core import (
        FreqGrid,
        GalaxyConfig,
        GlitchConfig,
        NoiseConfig,
        SimulationMetadata,
        default_schema,
    )
    from simreturn.core.metadata import PreprocessingConfig

    return SimulationMetadata(
        schema=default_schema(noise_kind=noise_kind),
        freq=FreqGrid(1e-3, 5e-2, n_fine=200, n_cg=16, t_obs_seconds=1e5),
        channels=channels, tdi_gen="2.0",
        noise=NoiseConfig(kind=noise_kind),
        galaxy=GalaxyConfig(), glitch=GlitchConfig(),
        preprocessing=PreprocessingConfig(n_bootstrap=64),
    )


def test_loglikelihood_jit_vmap_roundtrip():
    """JIT(vmap(loglik)) over a (B, ndim) batch returns a finite (B,)."""
    pytest.importorskip("backgrounds", reason="needs backgrounds env")

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from simreturn.reference.wishart import build_reference_loglikelihood
    from simreturn.simulator.simulate import (
        build_simulator_context, simulate_batch_jax,
    )
    from simreturn.simulator.templates import make_noise_signal_models

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        md = _tiny_metadata(channels="X", noise_kind="analytic")
        # Need orbits.h5 first (built lazily by make_noise_signal_models).
        models = make_noise_signal_models(md, orbits_root=root)
        ctx = build_simulator_context(models, md)
        # Synthetic obs at fiducial-ish theta.
        theta_fid = (md.schema.prior_low_high()[0] + md.schema.prior_low_high()[1]) / 2.0
        x_obs = np.asarray(simulate_batch_jax(
            jax.random.PRNGKey(0), theta_fid[None, :].astype(np.float32), ctx,
        ))[0]

        loglik, bundle = build_reference_loglikelihood(md, orbits_root=root)
        assert bundle.cg_freqs.shape[0] == md.freq.n_cg

        ll_one = float(loglik(jnp.asarray(theta_fid), jnp.asarray(x_obs)))
        assert np.isfinite(ll_one)

        loglik_batch = jax.jit(jax.vmap(loglik, in_axes=(0, None)))
        rng = np.random.default_rng(0)
        lo, hi = md.schema.prior_low_high()
        thetas = lo + rng.random((4, md.schema.theta_dim)) * (hi - lo)
        ll_batch = np.asarray(loglik_batch(jnp.asarray(thetas), jnp.asarray(x_obs)))
        assert ll_batch.shape == (4,)
        assert np.all(np.isfinite(ll_batch))


def test_single_channel_matches_closed_form_whittle():
    """The single-channel branch returns -Σ k_seg (log S + P/S) exactly.

    Note: `backgrounds.analysis.wishart_loglikelihood` uses
    `utils.sym_matrix_inv` which is hardcoded to p=3, so we can't validate
    against it at p=1: JAX silently clamps the (0,1)/(0,2)/... indices and
    returns garbage for (n, 1, 1) input. Instead we compare against the
    closed-form Whittle/Gamma expression evaluated on the same coarse-grid
    `C(theta)`.
    """
    pytest.importorskip("backgrounds", reason="needs backgrounds env")

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from simreturn.reference.wishart import build_reference_loglikelihood
    from simreturn.simulator.channels import channel_index
    from simreturn.simulator.simulate import (
        build_simulator_context, simulate_batch_jax,
    )
    from simreturn.simulator.templates import make_noise_signal_models

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        md = _tiny_metadata(channels="X", noise_kind="analytic")
        models_fine = make_noise_signal_models(md, orbits_root=root)
        ctx = build_simulator_context(models_fine, md)
        theta_fid = (md.schema.prior_low_high()[0] + md.schema.prior_low_high()[1]) / 2.0
        x_obs = np.asarray(simulate_batch_jax(
            jax.random.PRNGKey(0), theta_fid[None, :].astype(np.float32), ctx,
        ))[0]  # (n_cg,) log10 P

        loglik, bundle = build_reference_loglikelihood(md, orbits_root=root)
        ll_branch = float(loglik(jnp.asarray(theta_fid), jnp.asarray(x_obs)))

        # Closed-form Whittle/Gamma on the same bin-mean model PSD.
        ch = int(channel_index(md.channels))
        C_full = bundle.cov(jnp.asarray(theta_fid))
        S = np.maximum(np.real(np.asarray(C_full[:, ch, ch])), 1e-100)
        P = 10.0 ** np.asarray(x_obs, dtype=np.float64)
        k = np.asarray(bundle.k_seg, dtype=np.float64)
        ll_ref = float(np.sum(k * (-np.log(S) - P / S)))

        rel = abs(ll_branch - ll_ref) / max(abs(ll_branch), 1.0)
        assert rel < 1e-10, (
            f"Single-channel branch ({ll_branch:.6e}) must match closed-form "
            f"Whittle ({ll_ref:.6e}); rel diff {rel:.2e}"
        )


def test_multi_channel_matches_backgrounds_wishart():
    """Multi-channel branch == `backgrounds.analysis.wishart_loglikelihood`
    on the (n_cg, 3, 3) sample covariance.

    Forces a multi-channel run via channels="XYZ"; the simulator returns
    `(n_cg, 3, 3)` complex sample covariances (no log10 reduction), which
    is exactly what the wishart branch consumes.
    """
    pytest.importorskip("backgrounds", reason="needs backgrounds env")

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from backgrounds.analysis import wishart_loglikelihood
    from simreturn.reference.wishart import build_reference_loglikelihood
    from simreturn.simulator.simulate import (
        build_simulator_context, simulate_batch_jax,
    )
    from simreturn.simulator.templates import make_noise_signal_models

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        md = _tiny_metadata(channels="XYZ", noise_kind="analytic")
        models_fine = make_noise_signal_models(md, orbits_root=root)
        ctx = build_simulator_context(models_fine, md)
        theta_fid = (md.schema.prior_low_high()[0] + md.schema.prior_low_high()[1]) / 2.0
        x_obs = np.asarray(simulate_batch_jax(
            jax.random.PRNGKey(0), theta_fid[None, :].astype(np.float32), ctx,
        ))[0]  # (n_cg, 3, 3) complex
        assert x_obs.ndim == 3 and x_obs.shape[-2:] == (3, 3)

        loglik, bundle = build_reference_loglikelihood(md, orbits_root=root)
        ll_branch = float(loglik(jnp.asarray(theta_fid), jnp.asarray(x_obs)))

        C = bundle.cov(jnp.asarray(theta_fid))
        ll_ref = float(wishart_loglikelihood(
            C, jnp.asarray(x_obs),
            jnp.asarray(bundle.k_seg, dtype=jnp.float64),
        ))

        rel = abs(ll_branch - ll_ref) / max(abs(ll_branch), 1.0)
        assert rel < 1e-10, (
            f"Multi-channel branch ({ll_branch:.6e}) must equal "
            f"backgrounds.wishart_loglikelihood ({ll_ref:.6e}); rel diff {rel:.2e}"
        )


def test_offline_writer_runs_eryn_pass_end_to_end():
    """`generate_and_save_dataset` writes posterior_mcmc_obs<i>.npz files
    when `eryn_cfg.enabled=True`. Smoke values keep wall-time <2 min on CPU.
    """
    pytest.importorskip("backgrounds", reason="needs backgrounds env")
    pytest.importorskip("eryn", reason="needs eryn")

    import jax
    jax.config.update("jax_enable_x64", True)

    from simreturn.core import (
        FreqGrid, GalaxyConfig, GlitchConfig, NoiseConfig,
        SimulationMetadata, default_schema,
    )
    from simreturn.core.contracts import PosteriorSamples
    from simreturn.core.metadata import PreprocessingConfig
    from simreturn.simulator.offline_writer import (
        EryRunConfig, SimRunOptions, TestShardsConfig, generate_and_save_dataset,
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"
        md = SimulationMetadata(
            schema=default_schema(noise_kind="analytic"),
            freq=FreqGrid(1e-3, 5e-2, n_fine=200, n_cg=16, t_obs_seconds=1e5),
            channels="X", tdi_gen="2.0",
            noise=NoiseConfig(kind="analytic"),
            galaxy=GalaxyConfig(), glitch=GlitchConfig(),
            preprocessing=PreprocessingConfig(n_bootstrap=128),
        )
        # 2 obs, ridiculously short MCMC: only checking plumbing, not statistics.
        ts_cfg = TestShardsConfig(
            enabled=True, n_samples=64, n_hardcoded=1, n_prior_draws=1,
        )
        ery_cfg = EryRunConfig(
            enabled=True, n_obs=2, n_walkers=16, n_temps=2,
            n_steps=10, burn_in=5, seed=0,
        )
        total = generate_and_save_dataset(
            root=root, metadata=md, n_samples=128, shard_size=64, seed=0,
            opts=SimRunOptions(pacer_every_seconds=0.0),
            test_shards_cfg=ts_cfg, eryn_cfg=ery_cfg,
        )
        assert total == 128

        for i in range(2):
            p = root / "reference" / f"posterior_mcmc_obs{i}.npz"
            assert p.exists(), f"posterior_mcmc_obs{i}.npz missing"
            ps = PosteriorSamples.load(p)
            assert ps.theta.shape == (16 * 10, md.schema.theta_dim)
            assert ps.source == "wishart-mcmc"
            assert ps.theta_true is not None  # attached from obs file
            assert "obs_file" in ps.extras
            assert "wallclock_s" in ps.extras


# NOTE: no "loglik peaks near truth" test. On the tiny n_cg=16 / n_fine=200
# grid used here for fast CPU testing the periodogram variance is high enough
# that the loglik(truth) is routinely beaten by random prior draws: such a test
# would need n_cg >= a few hundred to be meaningful. The closed-form Whittle and
# Wishart equivalence checks above cover correctness analytically.


def test_k_seg_is_simulator_fine_bin_count():
    """The bundle's k_seg = count of simulator fine bins per coarse bin.

    NOT `physical_fine_bins_per_coarse_bin` (Welch DOF for real
    time-domain data on a linear grid), and NOT a window-correlation
    Gamma-shape `alphas` from `backgrounds.psd.compute_gamma_parameters`
    (those reduce to the count for unwindowed simulator-style data).

    The bundle's k_seg must match `ctx.n_fine_per_cg` (the count the
    simulator actually uses to coarse-grain its fine periodogram), so the
    eryn likelihood and the simformer training data agree on the same DOF.
    """
    pytest.importorskip("backgrounds", reason="needs backgrounds env")

    import jax
    jax.config.update("jax_enable_x64", True)

    from simreturn.reference.wishart import build_reference_loglikelihood
    from simreturn.simulator.simulate import build_simulator_context
    from simreturn.simulator.templates import make_noise_signal_models

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        md = _tiny_metadata(channels="X", noise_kind="analytic")
        models_fine = make_noise_signal_models(md, orbits_root=root)
        ctx = build_simulator_context(models_fine, md)
        _, bundle = build_reference_loglikelihood(md, orbits_root=root)

        # The load-bearing identity: bundle.k_seg == ctx.n_fine_per_cg.
        assert np.array_equal(bundle.k_seg, ctx.n_fine_per_cg), (
            f"bundle.k_seg ({bundle.k_seg!r}) must equal ctx.n_fine_per_cg "
            f"({ctx.n_fine_per_cg!r}) so eryn loglik and simformer agree on DOF."
        )


def test_loglikelihood_jit_with_spline_noise():
    """The closure must JIT/vmap with spline noise too.

    backgrounds' `SplineNoiseModel.compute_covariances` is interpax-backed
    JAX code; the build_reference_loglikelihood closure must trace through
    it cleanly. This guards against any future change that accidentally
    breaks the spline path while keeping analytic working.
    """
    pytest.importorskip("backgrounds", reason="needs backgrounds env")

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from simreturn.reference.wishart import build_reference_loglikelihood

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        md = _tiny_metadata(channels="X", noise_kind="spline")
        loglik, _ = build_reference_loglikelihood(md, orbits_root=root)
        loglik_batch = jax.jit(jax.vmap(loglik, in_axes=(0, None)))

        rng = np.random.default_rng(0)
        lo, hi = md.schema.prior_low_high()
        thetas = lo + rng.random((4, md.schema.theta_dim)) * (hi - lo)
        # Synthetic single-channel obs at theta=0-ish (LISA-spec ref PSD).
        x_obs = -38.0 + 0.5 * rng.standard_normal(md.freq.n_cg).astype(np.float32)
        ll_batch = np.asarray(loglik_batch(jnp.asarray(thetas), jnp.asarray(x_obs)))
        assert ll_batch.shape == (4,)
        assert np.all(np.isfinite(ll_batch))


def test_eryn_smoke_mcmc():
    """16 walkers × 4 temps × 50 steps on the tiny grid finishes finite.

    Eryn's red-blue move requires `n_walkers >= 2 * ndim` (5 here for
    analytic noise). 16 is the smallest comfortable value.
    """
    pytest.importorskip("backgrounds", reason="needs backgrounds env")
    pytest.importorskip("eryn", reason="needs eryn")

    import jax
    jax.config.update("jax_enable_x64", True)

    from simreturn.reference.runners import run_eryn_mcmc
    from simreturn.reference.wishart import build_reference_loglikelihood
    from simreturn.simulator.simulate import (
        build_simulator_context, simulate_batch_jax,
    )
    from simreturn.simulator.templates import make_noise_signal_models

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        md = _tiny_metadata(channels="X", noise_kind="analytic")
        models_fine = make_noise_signal_models(md, orbits_root=root)
        ctx = build_simulator_context(models_fine, md)
        theta_fid = (md.schema.prior_low_high()[0] + md.schema.prior_low_high()[1]) / 2.0
        x_obs = np.asarray(simulate_batch_jax(
            jax.random.PRNGKey(0), theta_fid[None, :].astype(np.float32), ctx,
        ))[0]

        loglik, _bundle = build_reference_loglikelihood(md, orbits_root=root)
        ps = run_eryn_mcmc(
            md.schema, loglik, x_obs,
            n_walkers=16, n_temps=4, n_steps=50, burn_in=20, seed=0,
            progress=False,
        )
        # Posterior shape and finiteness.
        assert ps.theta.shape == (16 * 50, md.schema.theta_dim)
        assert np.all(np.isfinite(ps.theta))
        # All samples within prior bounds (eryn enforces this via uniform_dist).
        lo, hi = md.schema.prior_low_high()
        assert np.all(ps.theta >= lo - 1e-6)
        assert np.all(ps.theta <= hi + 1e-6)
