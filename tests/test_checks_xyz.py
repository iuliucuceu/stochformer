"""Channel-aware post-sim checks: backward compat + XYZ end-to-end.

Two strata:

1. **X-channel backward compat**: a tiny X-channel run with a pre-existing
   checks YAML still produces the same set of output files (figs/*.png +
   checks/*.json).

2. **XYZ end-to-end**: a tiny XYZ direct-Wishart run with the same checks
   set produces channel-aware variants of every output:
     - per_bin_snr.json reports per-channel SNR (`XX`, `YY`, `ZZ`).
     - whitened_gaussianity.json reports per-channel KS results.
     - fiducial_simulation_plot.png is the 3x3 panel.
     - zscore_convergence.json carries `data_layout="matrix9_xyz"`.
     - whittle_at_fiducial.json reports `channels="XYZ"`.

Both run through the actual `generate_and_save_dataset` so we exercise the
real orchestrator dispatch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

# Imports `backgrounds` (physics models) at run time -> backgrounds env only.
pytestmark = pytest.mark.backgrounds


_ORBITS_ROOT = Path(__file__).resolve().parent / "fixtures" / "orbits_legacy"


def _enable_x64() -> None:
    import jax
    if not jax.config.read("jax_enable_x64"):
        jax.config.update("jax_enable_x64", True)


def _build_checks_cfg():
    from simreturn.simulator.checks import (
        ChecksConfig,
        GaussianityChecksOpts,
        ZscoreConvergenceOpts,
    )
    return ChecksConfig(
        enabled=True,
        coarse_grain_dof_plot=True,
        theta_marginal_histograms=True,
        zscore_convergence=ZscoreConvergenceOpts(every=8),
        fiducial_simulation_plot=True,
        per_bin_snr_plot=True,
        whitened_gaussianity=GaussianityChecksOpts(
            n_samples=24, at_fiducial=True, at_random=True,
        ),
        whittle_likelihood_at_fiducial=True,
        shard_checksum_manifest=False,
    )


def _run_x_with_checks(tmp_path):
    """Tiny X-channel sim end-to-end with all checks enabled."""
    _enable_x64()
    from simreturn.core import default_schema, SimulationMetadata, FreqGrid
    from simreturn.core.metadata import NoiseConfig, PreprocessingConfig
    from simreturn.simulator.offline_writer import (
        SimRunOptions, generate_and_save_dataset,
    )

    schema = default_schema()
    md = SimulationMetadata(
        schema=schema,
        freq=FreqGrid(f_min=1e-4, f_max=1e-2, t_obs_seconds=1e4, n_fine=None, n_cg=16),
        channels="X",
        noise=NoiseConfig(kind="spline", n_coeffs=5, fixed_knots=True, spline_type="akima"),
        preprocessing=PreprocessingConfig(n_bootstrap=64),
    )
    opts = SimRunOptions(print_jit_compile_time=False, free_disk_check=False)
    n = generate_and_save_dataset(
        tmp_path, md, n_samples=16, shard_size=8, seed=0,
        orbits_root=_ORBITS_ROOT, opts=opts,
        checks_cfg=_build_checks_cfg(),
    )
    return md, n


def _run_xyz_with_checks(tmp_path):
    """Tiny XYZ direct-Wishart sim end-to-end with all checks enabled."""
    _enable_x64()
    from simreturn.core import default_schema, SimulationMetadata, FreqGrid
    from simreturn.core.metadata import NoiseConfig, PreprocessingConfig
    from simreturn.simulator.offline_writer import (
        SimRunOptions, generate_and_save_dataset,
    )

    schema = default_schema()
    md = SimulationMetadata(
        schema=schema,
        freq=FreqGrid(f_min=1e-4, f_max=1e-2, t_obs_seconds=1e4, n_fine=None, n_cg=16),
        channels="XYZ",
        noise=NoiseConfig(kind="spline", n_coeffs=5, fixed_knots=True, spline_type="akima"),
        simulator_draw_method="direct_coarse_wishart",
        preprocessing=PreprocessingConfig(
            normalize_params=True, normalize_by_ref_psd=False,
            z_score_data=True, n_bootstrap=64,
        ),
    )
    opts = SimRunOptions(print_jit_compile_time=False, free_disk_check=False)
    n = generate_and_save_dataset(
        tmp_path, md, n_samples=16, shard_size=8, seed=0,
        orbits_root=_ORBITS_ROOT, opts=opts,
        checks_cfg=_build_checks_cfg(),
    )
    return md, n


# ---------------------------------------------------------------------------
# X-channel backward compat
# ---------------------------------------------------------------------------

def test_x_run_checks_produce_same_artifact_set(tmp_path):
    md, _ = _run_x_with_checks(tmp_path)
    figs = tmp_path / "figs"
    chks = tmp_path / "checks"

    assert (figs / "coarse_grain_dof.png").exists()
    assert (figs / "theta_marginals.png").exists()
    assert (figs / "zscore_convergence.png").exists()
    assert (figs / "simulator_check_fiducial.png").exists()
    assert (figs / "per_bin_snr.png").exists()
    assert (figs / "whitened_gaussianity.png").exists()

    assert (chks / "summary.json").exists()
    assert (chks / "coarse_grain_dof.json").exists()
    assert (chks / "zscore_convergence.json").exists()
    assert (chks / "per_bin_snr.json").exists()
    assert (chks / "whitened_gaussianity.json").exists()
    assert (chks / "whittle_at_fiducial.json").exists()

    # X-channel summaries must report single-channel layout.
    zsc = json.loads((chks / "zscore_convergence.json").read_text())
    assert zsc["data_layout"] == "periodogram_1ch"
    assert isinstance(zsc["x_mean_final"], float)

    snr = json.loads((chks / "per_bin_snr.json").read_text())
    assert snr["channel"] == "single"
    assert "snr_total" in snr

    gauss = json.loads((chks / "whitened_gaussianity.json").read_text())
    assert gauss["channels_tested"] == ["x"]
    assert "x" in gauss
    assert "off_diagonals" not in gauss

    whittle = json.loads((chks / "whittle_at_fiducial.json").read_text())
    assert whittle["channels"] == "X"
    assert whittle["loglike_finite"] is True
    # value-level: loglike_at_truth is a finite float, and the per-param
    # perturbation deltas (computed by the check) are all finite: a NaN there
    # would mean the loglike breaks under perturbation.
    assert isinstance(whittle["loglike_at_truth"], float)
    assert np.isfinite(whittle["loglike_at_truth"])
    assert len(whittle["perturb_logL_deltas"]) == md.schema.theta_dim
    assert np.all(np.isfinite(whittle["perturb_logL_deltas"]))


# ---------------------------------------------------------------------------
# XYZ end-to-end
# ---------------------------------------------------------------------------

def test_xyz_run_checks_produce_channel_aware_artifacts(tmp_path):
    md, _ = _run_xyz_with_checks(tmp_path)
    figs = tmp_path / "figs"
    chks = tmp_path / "checks"

    # Same files exist as X, but content is channel-aware.
    assert (figs / "coarse_grain_dof.png").exists()
    assert (figs / "theta_marginals.png").exists()
    assert (figs / "zscore_convergence.png").exists()
    assert (figs / "simulator_check_fiducial.png").exists()
    assert (figs / "per_bin_snr.png").exists()
    assert (figs / "whitened_gaussianity.png").exists()

    assert (chks / "summary.json").exists()
    assert (chks / "coarse_grain_dof.json").exists()

    zsc = json.loads((chks / "zscore_convergence.json").read_text())
    assert zsc["data_layout"] == "matrix9_xyz"
    assert isinstance(zsc["x_mean_final"], list) and len(zsc["x_mean_final"]) == 9
    assert isinstance(zsc["x_std_final"], list) and len(zsc["x_std_final"]) == 9

    snr = json.loads((chks / "per_bin_snr.json").read_text())
    assert snr["channel"] == "multi-channel"
    assert set(snr["per_channel"].keys()) == {"XX", "YY", "ZZ"}
    for ch in ("XX", "YY", "ZZ"):
        assert "snr_total" in snr["per_channel"][ch]

    gauss = json.loads((chks / "whitened_gaussianity.json").read_text())
    assert gauss["channels_tested"] == ["XX", "YY", "ZZ"]
    for ch in ("XX", "YY", "ZZ"):
        assert ch in gauss
        # at_fiducial was REQUESTED in the checks cfg, so it must be PRESENT (not
        # silently skipped) and carry a ks_pvalue. An `if "at_fiducial" in
        # gauss[ch]:` guard would let a dropped block pass the assert vacuously.
        assert "at_fiducial" in gauss[ch]
        assert "ks_pvalue" in gauss[ch]["at_fiducial"]
    # Multi-channel only: off-diagonals stats reported.
    assert "off_diagonals" in gauss
    assert set(gauss["off_diagonals"].keys()) == {"S_01", "S_02", "S_12"}

    whittle = json.loads((chks / "whittle_at_fiducial.json").read_text())
    assert whittle["channels"] == "XYZ"
    assert whittle["draw_method"] == "direct_coarse_wishart"
    assert whittle["loglike_finite"] is True
    # value-level (as for X): finite loglike_at_truth + all-finite perturb deltas.
    assert isinstance(whittle["loglike_at_truth"], float)
    assert np.isfinite(whittle["loglike_at_truth"])
    assert len(whittle["perturb_logL_deltas"]) == md.schema.theta_dim
    assert np.all(np.isfinite(whittle["perturb_logL_deltas"]))


# ---------------------------------------------------------------------------
# zscore_convergence: complex bootstrap_x without `whitening` raises
# ---------------------------------------------------------------------------

def test_zscore_convergence_complex_without_whitening_raises(tmp_path):
    from simreturn.simulator.checks import check_zscore_convergence

    n, n_cg = 32, 8
    rng = np.random.default_rng(0)
    bootstrap_x = (
        rng.standard_normal((n, n_cg, 3, 3))
        + 1j * rng.standard_normal((n, n_cg, 3, 3))
    )
    bootstrap_theta = rng.standard_normal((n, 5))

    with pytest.raises(ValueError, match="requires `whitening"):
        check_zscore_convergence(
            bootstrap_x, bootstrap_theta, every=8, save_root=tmp_path,
        )


# ---------------------------------------------------------------------------
# Context-type duck check
# ---------------------------------------------------------------------------

def test_is_direct_wishart_ctx_duck_check():
    from simreturn.simulator.checks import _is_direct_wishart_ctx

    class _FineCholeskyCtx:
        models = None
        fine_freqs = None
        signal_response_ref = None

    class _DirectWishartCtx:
        cg_models = None
        cg_signal_response_ref = None

    assert _is_direct_wishart_ctx(_DirectWishartCtx()) is True
    assert _is_direct_wishart_ctx(_FineCholeskyCtx()) is False
