"""Tests for `simreturn.viz.xyz_periodogram`: the XYZ visualisation helpers.

Pure-numpy smoke tests: shape acceptance, no-crash on synthetic input, axis
ranges sane. No physics needed.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest


def _hpd_batch(n_cg: int, batch: int = 1, scale: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(42)
    A = (rng.standard_normal((batch, n_cg, 3, 3))
         + 1j * rng.standard_normal((batch, n_cg, 3, 3))) * scale
    M = np.einsum("bnij,bnkj->bnik", A, np.conjugate(A))
    return M + np.eye(3)[None, None] * 1e-3


def test_plot_xyz_periodogram_panel_single_sample():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simreturn.viz import plot_xyz_periodogram_panel

    n_cg = 32
    S = _hpd_batch(n_cg)[0]                      # (n_cg, 3, 3)
    freqs = np.geomspace(1e-4, 1e-2, n_cg)
    fig = plot_xyz_periodogram_panel(S, freqs)
    assert fig.axes[0].get_xscale() == "log"
    # Layout: 3 rows × 3 cols.
    assert len(fig.axes) == 9
    plt.close(fig)


def test_plot_xyz_periodogram_panel_batched_with_expected():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simreturn.viz import plot_xyz_periodogram_panel

    n_cg = 32
    S_batch = _hpd_batch(n_cg, batch=8)
    expected = _hpd_batch(n_cg)[0]
    freqs = np.geomspace(1e-4, 1e-2, n_cg)
    fig = plot_xyz_periodogram_panel(
        S_batch, freqs, expected=expected, title="batched test",
    )
    assert fig._suptitle is not None
    assert "batched" in fig._suptitle.get_text()
    plt.close(fig)


def test_plot_xyz_periodogram_panel_rejects_wrong_shape():
    from simreturn.viz import plot_xyz_periodogram_panel

    with pytest.raises(ValueError, match="3, 3"):
        plot_xyz_periodogram_panel(
            np.zeros((10, 4, 4)), np.zeros(10),
        )


def test_plot_whitened_9channel_single_sample():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simreturn.viz import plot_whitened_9channel

    n_cg = 32
    u = np.random.default_rng(0).standard_normal((9, n_cg)).astype(np.float32)
    freqs = np.geomspace(1e-4, 1e-2, n_cg)
    fig = plot_whitened_9channel(u, freqs)
    assert len(fig.axes) == 9
    plt.close(fig)


def test_plot_whitened_9channel_batched():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simreturn.viz import plot_whitened_9channel

    n_cg = 32
    u_batch = np.random.default_rng(1).standard_normal((4, 9, n_cg)).astype(np.float32)
    freqs = np.geomspace(1e-4, 1e-2, n_cg)
    fig = plot_whitened_9channel(u_batch, freqs)
    assert len(fig.axes) == 9
    plt.close(fig)


def test_plot_whitened_9channel_rejects_non9_channels():
    from simreturn.viz import plot_whitened_9channel

    with pytest.raises(ValueError, match="9, n_cg"):
        plot_whitened_9channel(np.zeros((6, 32)), np.zeros(32))


def test_plot_C_noise_ref_diagonal():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simreturn.viz import plot_C_noise_ref_diagonal

    n_cg = 32
    C = _hpd_batch(n_cg)[0] * 1e-40             # realistic LISA-PSD scale
    freqs = np.geomspace(1e-4, 1e-2, n_cg)
    fig = plot_C_noise_ref_diagonal(C, freqs, title="C_noise(theta=0)")
    ax = fig.axes[0]
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "log"
    plt.close(fig)


def test_plot_C_noise_ref_diagonal_rejects_wrong_shape():
    from simreturn.viz import plot_C_noise_ref_diagonal

    with pytest.raises(ValueError, match="n_cg, 3, 3"):
        plot_C_noise_ref_diagonal(np.zeros((32,)), np.zeros(32))
