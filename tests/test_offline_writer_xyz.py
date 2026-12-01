"""XYZ offline writer end to end + X-channel backward compat.

Two strata:

1. **Backward compat**: a tiny X-channel run (legacy defaults)
   still goes through `_generate_and_save_dataset_fine_cholesky`, produces
   shards with `data_layout="periodogram_1ch"`, and writes the legacy
   `ref_log_psd.npy`. No XYZ machinery touches it.

2. **XYZ end-to-end**: a tiny XYZ run with `simulator_draw_method =
   "direct_coarse_wishart"` produces:
   - `matrix_whitening.npz` (the per-bin Cholesky of `C_noise(theta=0)`)
   - `zscore_stats.npz` with `theta_dim + 6` entries (3 auto + 3 cross bands)
   - shards with `data_layout="matrix9_xyz"` and `x` of shape `(n, 9, n_cg)`
   - test shards with same layout
   - obs files with both `x_raw` (n_cg, 3, 3) complex AND `x` (9, n_cg) z-scored

Tests run in the backgrounds env (require physics models, JAX x64).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

# generate_and_save_dataset needs the backgrounds physics models -> backgrounds env only.
pytestmark = pytest.mark.backgrounds


_ORBITS_ROOT = Path(__file__).resolve().parent / "fixtures" / "orbits_legacy"


def _enable_x64() -> None:
    import jax
    if not jax.config.read("jax_enable_x64"):
        jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_xyz_sim(
    tmp_root: Path,
    *,
    n_samples: int = 16,
    shard_size: int = 8,
    n_cg: int = 16,
    enable_test_shards: bool = True,
):
    from simreturn.core import default_schema, SimulationMetadata, FreqGrid
    from simreturn.core.metadata import NoiseConfig, PreprocessingConfig
    from simreturn.simulator.offline_writer import (
        SimRunOptions,
        TestShardsConfig,
        generate_and_save_dataset,
    )

    schema = default_schema()
    md = SimulationMetadata(
        schema=schema,
        freq=FreqGrid(f_min=1e-4, f_max=1e-2, t_obs_seconds=1e4, n_fine=None, n_cg=n_cg),
        channels="XYZ",
        noise=NoiseConfig(kind="spline", n_coeffs=5, fixed_knots=True, spline_type="akima"),
        simulator_draw_method="direct_coarse_wishart",
        preprocessing=PreprocessingConfig(
            normalize_params=True,
            normalize_by_ref_psd=False,  # ignored by XYZ path; matrix_whitening drives prewhitening
            z_score_data=True,
            n_bootstrap=128,
        ),
    )
    opts = SimRunOptions(print_jit_compile_time=False, free_disk_check=False)
    test_cfg = (
        TestShardsConfig(enabled=True, n_samples=4, n_hardcoded=2, n_prior_draws=1)
        if enable_test_shards else None
    )
    n = generate_and_save_dataset(
        tmp_root, md, n_samples=n_samples, shard_size=shard_size, seed=0,
        orbits_root=_ORBITS_ROOT, opts=opts, test_shards_cfg=test_cfg,
    )
    return md, n


def _run_x_sim(
    tmp_root: Path,
    *,
    n_samples: int = 16,
    shard_size: int = 8,
    n_cg: int = 16,
):
    from simreturn.core import default_schema, SimulationMetadata, FreqGrid
    from simreturn.core.metadata import NoiseConfig, PreprocessingConfig
    from simreturn.simulator.offline_writer import (
        SimRunOptions,
        generate_and_save_dataset,
    )

    schema = default_schema()
    md = SimulationMetadata(
        schema=schema,
        freq=FreqGrid(f_min=1e-4, f_max=1e-2, t_obs_seconds=1e4, n_fine=None, n_cg=n_cg),
        channels="X",
        noise=NoiseConfig(kind="spline", n_coeffs=5, fixed_knots=True, spline_type="akima"),
        # simulator_draw_method defaults to "fine_cholesky_coarse_grain"
        preprocessing=PreprocessingConfig(
            normalize_params=True,
            normalize_by_ref_psd=True,
            z_score_data=True,
            n_bootstrap=128,
        ),
    )
    opts = SimRunOptions(print_jit_compile_time=False, free_disk_check=False)
    n = generate_and_save_dataset(
        tmp_root, md, n_samples=n_samples, shard_size=shard_size, seed=0,
        orbits_root=_ORBITS_ROOT, opts=opts, test_shards_cfg=None,
    )
    return md, n


# ---------------------------------------------------------------------------
# Run-21 backward compat
# ---------------------------------------------------------------------------

def test_x_channel_run_still_uses_fine_cholesky_path(tmp_path):
    """Run-21-style YAML defaults produce ref_log_psd.npy + (n, n_cg) shards."""
    _enable_x64()
    md, n = _run_x_sim(tmp_path, n_samples=16, shard_size=8, n_cg=16)
    assert n == 16

    # Legacy artifacts:
    assert (tmp_path / "ref_log_psd.npy").exists()
    assert (tmp_path / "zscore_stats.npz").exists()
    # Default data layout is preserved:
    assert md.simulator_draw_method == "fine_cholesky_coarse_grain"

    # Shard layout: (n, n_cg) with data_layout="periodogram_1ch".
    from simreturn.core import DatasetShard
    shard_files = sorted((tmp_path / "shards" / "train").glob("*.npz"))
    assert len(shard_files) == 2  # 16 samples / 8 per shard
    s = DatasetShard.load(shard_files[0])
    assert s.x.ndim == 2 and s.x.shape == (8, 16)
    assert s.data_layout == "periodogram_1ch"

    # Z-score has theta_dim + 1 entries (legacy single-shared-data layout).
    z = np.load(tmp_path / "zscore_stats.npz")
    assert z["mean"].shape[0] == md.schema.theta_dim + 1


# ---------------------------------------------------------------------------
# Run-22 XYZ end-to-end
# ---------------------------------------------------------------------------

def test_xyz_run_produces_matrix_whitening_artifact(tmp_path):
    _enable_x64()
    md, n = _run_xyz_sim(tmp_path, n_samples=16, shard_size=8, n_cg=16,
                         enable_test_shards=False)
    assert n == 16
    # XYZ-specific cold-path artifact:
    assert (tmp_path / "matrix_whitening.npz").exists()
    # Legacy X artifact must NOT be created on this path:
    assert not (tmp_path / "ref_log_psd.npy").exists()

    from simreturn.data import MatrixWhitening
    w = MatrixWhitening.load(tmp_path / "matrix_whitening.npz")
    assert w.L_ref.shape == (16, 3, 3)
    assert w.regularization_eps == pytest.approx(1e-6)


def test_xyz_run_zscore_has_six_data_bands(tmp_path):
    _enable_x64()
    md, _ = _run_xyz_sim(tmp_path, n_samples=16, shard_size=8, n_cg=16,
                         enable_test_shards=False)
    z = np.load(tmp_path / "zscore_stats.npz")
    expected_len = md.schema.theta_dim + 6  # 3 auto + 3 cross
    assert z["mean"].shape[0] == expected_len, z["mean"].shape
    assert z["std"].shape[0] == expected_len
    # Per-channel z-score sanity: after bootstrap on a tiny grid the data-block
    # std should be O(1): never zero, never NaN.
    data_std = z["std"][md.schema.theta_dim:]
    assert np.all(np.isfinite(data_std))
    assert np.all(data_std > 0)


def test_xyz_shards_have_matrix9_xyz_layout(tmp_path):
    _enable_x64()
    md, _ = _run_xyz_sim(tmp_path, n_samples=16, shard_size=8, n_cg=16,
                         enable_test_shards=False)
    from simreturn.core import DatasetShard
    shard_files = sorted((tmp_path / "shards" / "train").glob("*.npz"))
    assert len(shard_files) == 2
    s = DatasetShard.load(shard_files[0])
    assert s.data_layout == "matrix9_xyz"
    assert s.x.shape == (8, 9, 16), s.x.shape
    assert s.x.dtype == np.float32
    assert np.all(np.isfinite(s.x))
    # Validates without raising
    s.validate(md)


def test_xyz_test_shards_have_matrix9_xyz_layout(tmp_path):
    _enable_x64()
    _run_xyz_sim(tmp_path, n_samples=16, shard_size=8, n_cg=16,
                 enable_test_shards=True)
    from simreturn.core import DatasetShard
    test_files = sorted((tmp_path / "shards" / "test").glob("*.npz"))
    assert len(test_files) == 1
    s = DatasetShard.load(test_files[0])
    assert s.data_layout == "matrix9_xyz"
    assert s.x.shape == (4, 9, 16)


def test_xyz_obs_files_have_dual_storage(tmp_path):
    _enable_x64()
    md, _ = _run_xyz_sim(tmp_path, n_samples=16, shard_size=8, n_cg=16,
                        enable_test_shards=True)
    obs_files = sorted((tmp_path / "reference").glob("obs[0-9]*.npz"))
    assert len(obs_files) == 3  # 2 hardcoded + 1 prior draw
    for path in obs_files:
        with np.load(path, allow_pickle=False) as npz:
            keys = set(npz.files)
            # eryn input
            assert "x_raw" in keys
            x_raw = np.asarray(npz["x_raw"])
            assert x_raw.shape == (16, 3, 3)
            assert np.iscomplexobj(x_raw)
            assert np.all(np.isfinite(x_raw))
            # network input
            assert "x" in keys
            x = np.asarray(npz["x"])
            assert x.shape == (9, 16)
            assert x.dtype == np.float32
            assert np.all(np.isfinite(x))
            # discriminator
            assert str(npz["data_layout"].item()) == "matrix9_xyz"
            # bookkeeping
            assert "theta_true" in keys
            assert "obs_seed" in keys
            assert "preset" in keys


def test_xyz_run_resume_loads_existing_artifacts(tmp_path):
    """Running twice without changes is idempotent: matrix_whitening + zscore reused."""
    _enable_x64()
    _run_xyz_sim(tmp_path, n_samples=16, shard_size=8, n_cg=16,
                 enable_test_shards=False)
    mw_mtime_1 = (tmp_path / "matrix_whitening.npz").stat().st_mtime
    zs_mtime_1 = (tmp_path / "zscore_stats.npz").stat().st_mtime
    # Second call with same seed: should load existing artifacts (no rewrite).
    _run_xyz_sim(tmp_path, n_samples=16, shard_size=8, n_cg=16,
                 enable_test_shards=False)
    assert (tmp_path / "matrix_whitening.npz").stat().st_mtime == mw_mtime_1
    assert (tmp_path / "zscore_stats.npz").stat().st_mtime == zs_mtime_1


def test_xyz_metadata_roundtrip(tmp_path):
    """SimulationMetadata.simulator_draw_method survives JSON sidecar roundtrip."""
    _enable_x64()
    md, _ = _run_xyz_sim(tmp_path, n_samples=16, shard_size=8, n_cg=16,
                       enable_test_shards=False)
    from simreturn.core.contracts import read_metadata_sidecar
    md_loaded = read_metadata_sidecar(tmp_path)
    assert md_loaded.simulator_draw_method == "direct_coarse_wishart"
    assert md_loaded.channels == "XYZ"
