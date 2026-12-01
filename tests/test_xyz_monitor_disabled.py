"""Posterior monitor + probes + diagnostics on XYZ runs.

This file locks in the XYZ-enabled path:

  - `_resolve_monitor_obs` returns the obs's `x_raw` array WITHOUT
    casting complex to float32 (that cast crashes the monitor).
  - For XYZ, `x_raw` comes through as `(n_cg, 3, 3)` complex64; for X
    it stays `(n_cg,)` float32; sample_posterior dispatches per
    `ckpt.data_layout`.

The actual end-to-end posterior sampling on a finished checkpoint is
exercised by `test_sample_posterior_xyz.py`.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# _resolve_monitor_obs: channel-aware pass-through
# ---------------------------------------------------------------------------

def test_resolve_monitor_obs_x_channel_unchanged(tmp_path):
    """X-channel obs (1D real x_raw) loads as before: `(x_obs, theta_true, src)`."""
    from simreturn.training.loop import _resolve_monitor_obs

    ref_dir = tmp_path / "reference"
    ref_dir.mkdir()
    n_cg = 16
    np.savez(
        ref_dir / "obs0.npz",
        x_raw=np.linspace(-40.0, -38.0, n_cg).astype(np.float32),
        theta_true=np.zeros(13, dtype=np.float32),
    )

    x_obs, theta_true, src = _resolve_monitor_obs(tmp_path, 0)
    assert x_obs is not None
    assert x_obs.shape == (n_cg,)
    assert x_obs.dtype == np.float32
    assert theta_true is not None
    assert "obs0.npz" in src


def test_resolve_monitor_obs_xyz_returns_complex_x_raw(tmp_path):
    """XYZ obs (dual storage: complex `x_raw` + float32 `x` + data_layout key)
    must come through as the original complex `(n_cg, 3, 3)`: sample_posterior
    dispatches on dtype/shape downstream. NO ComplexWarning at any boundary."""
    from simreturn.training.loop import _resolve_monitor_obs

    ref_dir = tmp_path / "reference"
    ref_dir.mkdir()
    n_cg = 16
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n_cg, 3, 3)) + 1j * rng.standard_normal((n_cg, 3, 3))
    x_raw_complex = (A @ A.conj().swapaxes(-1, -2)).astype(np.complex64)
    np.savez(
        ref_dir / "obs0.npz",
        x_raw=x_raw_complex,
        x=rng.standard_normal((9, n_cg)).astype(np.float32),
        theta_true=np.zeros(13, dtype=np.float32),
        data_layout=np.array("matrix9_xyz", dtype="U32"),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", category=np.exceptions.ComplexWarning)
        x_obs, theta_true, src = _resolve_monitor_obs(tmp_path, 0)

    assert x_obs is not None
    assert np.iscomplexobj(x_obs)
    assert x_obs.shape == (n_cg, 3, 3)
    assert theta_true is not None
    assert theta_true.shape == (13,)


def test_resolve_monitor_obs_xyz_test_shard_returns_9channel(tmp_path):
    """XYZ test shard's `x` is `(n, 9, n_cg)` un-z-scored banded: the
    per-sample slice is `(9, n_cg)` float32, which sample_posterior_xyz
    accepts directly."""
    from simreturn.training.loop import _resolve_monitor_obs

    test_dir = tmp_path / "shards" / "test"
    test_dir.mkdir(parents=True)
    n, n_cg = 4, 16
    np.savez(
        test_dir / "test_000.npz",
        theta=np.zeros((n, 13), dtype=np.float32),
        x=np.zeros((n, 9, n_cg), dtype=np.float32),
        seed=np.int64(0),
        channel=np.array("XYZ", dtype="U8"),
        p_glitch_applied=np.float32(0.0),
        split=np.array("test", dtype="U8"),
        data_layout=np.array("matrix9_xyz", dtype="U32"),
    )

    x_obs, theta_true, src = _resolve_monitor_obs(tmp_path, 0)
    assert x_obs is not None
    assert x_obs.shape == (9, n_cg)
    assert x_obs.dtype == np.float32


def test_resolve_monitor_obs_no_files_returns_disabled(tmp_path):
    from simreturn.training.loop import _resolve_monitor_obs

    x_obs, theta_true, src = _resolve_monitor_obs(tmp_path, 0)
    assert x_obs is None
    assert theta_true is None
    assert src == "disabled"
