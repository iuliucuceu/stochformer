"""Two inference-rigor contracts.

These tests pin the band-shared (single-data-block) z-score on-disk
format and the sample_posterior raw-x_obs contract, both correctness-
critical and easy to silently re-break.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from simreturn.data.stats import ZScore
from simreturn.simulator.offline_writer import (
    _load_zscore_stats,
    _per_token_node_id,
    _save_zscore_stats,
    ZSCORE_STATS_FILENAME,
)

# Importing offline_writer flips jax x64 ON at import (the backgrounds simulator
# needs it). The helpers used here are x64-agnostic, and this is the inference
# (simformer) CPU sweep where x64 MUST stay OFF or the haiku / lax.cond training
# + inference tests collected alongside this un-marked module break with dtype
# TypeErrors. Reset it so merely COLLECTING this CPU module does not pollute the
# shared pytest process.
import jax as _jax
_jax.config.update("jax_enable_x64", False)


# ---------------------------------------------------------------------------
# Item #1: band-shared (single data-block) z-score
# ---------------------------------------------------------------------------


def test_per_token_node_id_is_band_shared_single_data_block():
    """`_per_token_node_id` must put a SINGLE shared id on every data bin."""
    theta_dim = 5
    n_cg = 20
    ids = _per_token_node_id(theta_dim, n_cg)
    assert ids.shape == (theta_dim + n_cg,)
    # Parameters get unique ids 0..theta_dim-1.
    np.testing.assert_array_equal(ids[:theta_dim], np.arange(theta_dim))
    # All data bins share one id == theta_dim.
    np.testing.assert_array_equal(ids[theta_dim:], np.full(n_cg, theta_dim))


def test_zscore_from_data_pools_data_block_with_band_shared_node_id():
    """ZScore stats length is theta_dim+1; data-block stat is pooled across bins."""
    theta_dim = 3
    n_cg = 10
    rng = np.random.default_rng(0)
    # Build a fake (B=64, theta_dim+n_cg) joint where data bins have different
    # per-bin distributions but pool to a known overall mean/std.
    B = 64
    data_block = rng.normal(loc=2.5, scale=0.7, size=(B, n_cg)).astype(np.float32)
    theta_block = rng.normal(loc=0.0, scale=1.0, size=(B, theta_dim)).astype(np.float32)
    joint = np.concatenate([theta_block, data_block], axis=-1)

    node_id = _per_token_node_id(theta_dim, n_cg)
    zs = ZScore.from_data(joint, node_id)

    assert zs.mean.shape == (theta_dim + 1,)
    assert zs.std.shape == (theta_dim + 1,)
    # Data-block stats pooled across all (B * n_cg) data values.
    expected_mean = float(np.mean(data_block))
    expected_std = float(np.std(data_block))
    np.testing.assert_allclose(zs.mean[theta_dim], expected_mean, rtol=1e-5)
    np.testing.assert_allclose(zs.std[theta_dim], expected_std, rtol=1e-5)


def test_load_zscore_stats_rejects_legacy_per_bin_format():
    """Legacy (theta_dim + n_cg unique ids) zscore_stats.npz must raise with a
    clear migration message when theta_dim is given."""
    theta_dim = 3
    n_cg = 10
    legacy_node_id = np.arange(theta_dim + n_cg, dtype=np.int64)
    legacy_mean = np.zeros(theta_dim + n_cg, dtype=np.float32)
    legacy_std = np.ones(theta_dim + n_cg, dtype=np.float32)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / ZSCORE_STATS_FILENAME
        np.savez(
            path,
            mean=legacy_mean,
            std=legacy_std,
            min_std=np.float32(1e-2),
            node_id=legacy_node_id,
        )
        with pytest.raises(RuntimeError, match=r"legacy per-bin format"):
            _load_zscore_stats(path, theta_dim=theta_dim)


def test_load_zscore_stats_accepts_new_band_shared_format():
    """New (theta_dim + 1 stats, single data-block id) format must load."""
    theta_dim = 3
    n_cg = 10
    node_id = _per_token_node_id(theta_dim, n_cg)
    mean = np.array([0.0, 1.0, -1.0, 2.5], dtype=np.float32)
    std = np.array([0.5, 1.0, 2.0, 0.7], dtype=np.float32)
    zs_in = ZScore(mean=mean, std=std)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / ZSCORE_STATS_FILENAME
        _save_zscore_stats(path, zs_in, node_id)
        zs_out, node_id_out = _load_zscore_stats(path, theta_dim=theta_dim)
    np.testing.assert_allclose(zs_out.mean, mean)
    np.testing.assert_allclose(zs_out.std, std)
    np.testing.assert_array_equal(node_id_out, node_id)


def test_load_zscore_stats_no_theta_dim_skips_validation():
    """Backwards-compat: omitting theta_dim loads anything (no validation)."""
    theta_dim = 3
    n_cg = 5
    legacy_node_id = np.arange(theta_dim + n_cg, dtype=np.int64)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / ZSCORE_STATS_FILENAME
        np.savez(
            path,
            mean=np.zeros(theta_dim + n_cg, dtype=np.float32),
            std=np.ones(theta_dim + n_cg, dtype=np.float32),
            min_std=np.float32(1e-2),
            node_id=legacy_node_id,
        )
        zs, ni = _load_zscore_stats(path)  # no theta_dim → no check
        assert ni.shape == (theta_dim + n_cg,)


# ---------------------------------------------------------------------------
# Item #2: sample_posterior raw-x_obs contract
# ---------------------------------------------------------------------------
# These tests touch `simreturn.inference.sampling` which imports haiku via
# the score-network module, only installed in the `simformer_gw_sgwb` env.
# A per-test importorskip lets them run there and skip cleanly in the
# `backgrounds` env (where data/simulator-side tests still run).


def test_sample_posterior_rejects_residual_x_obs():
    """Feeding a shard's preprocessed x (~[-3, 3] residual) must raise before
    any checkpoint access. The sanity range check fires at function entry."""
    pytest.importorskip("haiku", reason="inference module requires simformer env")
    from simreturn.inference.sampling import sample_posterior

    bad_x_obs = np.linspace(-2.0, 2.0, 16, dtype=np.float32)
    with pytest.raises(ValueError, match=r"raw log10\(PSD\) range"):
        sample_posterior(ckpt=None, x_obs=bad_x_obs, n_samples=4)  # type: ignore[arg-type]


def test_sample_posterior_rejects_zscored_x_obs():
    """Feeding a fully z-scored x (~[-5, 5]) must also raise."""
    pytest.importorskip("haiku", reason="inference module requires simformer env")
    from simreturn.inference.sampling import sample_posterior

    bad_x_obs = np.linspace(-4.5, 4.5, 16, dtype=np.float32)
    with pytest.raises(ValueError, match=r"raw log10\(PSD\) range"):
        sample_posterior(ckpt=None, x_obs=bad_x_obs, n_samples=4)  # type: ignore[arg-type]


def test_sample_posterior_accepts_raw_log10_psd_range():
    """Values in the LISA raw log10(PSD) range [-50, -25] must NOT raise on
    the contract check (they may raise later for unrelated reasons since we
    pass ckpt=None, but not from the contract check itself)."""
    pytest.importorskip("haiku", reason="inference module requires simformer env")
    from simreturn.inference.sampling import sample_posterior

    raw_x_obs = np.linspace(-43.0, -38.0, 16, dtype=np.float32)
    try:
        sample_posterior(ckpt=None, x_obs=raw_x_obs, n_samples=4)  # type: ignore[arg-type]
    except ValueError as e:
        if "raw log10(PSD) range" in str(e):
            pytest.fail(
                f"Contract check incorrectly rejected a raw log10(PSD) "
                f"x_obs in [-50, -25]: {e}"
            )
    except Exception:
        # Any non-ValueError downstream failure (e.g. AttributeError on None
        # ckpt) is fine: we only care that the contract check let us past.
        pass
