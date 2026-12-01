"""The corner plot's observation overlay, for the SEGMENTED obs.

A segmented obs is `(n_seg, n_cg, 3, 3)` and `(n_seg, 22, n_cg)`. An overlay that
assumes `x_raw` is `(n_cg, 3, 3)` and `x` is `(9, n_cg)` hands `ax.plot` a 2-D
`y`, gets `n_seg` lines back, and the `ln, =` unpacking raises at the very END of
a diagnostics run, after SBC, TARP and the sampling have all succeeded.

Two properties are worth pinning rather than just "it does not raise":

  * the reduction is over PRESENT chunks only. An absent chunk is exactly zero
    in both arrays, so including it drags the mean toward zero and the shaded
    spread down to -100 in log10.
  * the across-chunk SPREAD is kept as a band, because that spread IS the
    per-block noise level, which is the quantity the segmented model exists to measure.
"""

from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from simreturn.viz.corner import build_obs_overlay_bundle  # noqa: E402
from simreturn.viz.corner import _draw_overlay  # noqa: E402

N_SEG, N_CG = 6, 12


def _seg_obs(n_absent: int = 0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    A = (rng.normal(size=(N_SEG, N_CG, 3, 3))
         + 1j * rng.normal(size=(N_SEG, N_CG, 3, 3)))
    x_raw = np.einsum("scij,sckj->scik", A, np.conjugate(A)) * 1e-42
    x = rng.normal(size=(N_SEG, 22, N_CG))
    presence = np.ones(N_SEG, dtype=bool)
    if n_absent:
        presence[1:1 + n_absent] = False
        x_raw[~presence] = 0.0
        x[~presence] = 0.0
    return {"x_raw": x_raw, "x": x, "presence": presence,
            "preset": np.array("seg_test", dtype="U64")}


def _render(bundle):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(4, 3))
    _draw_overlay(fig, (0.1, 0.1, 0.8, 0.8), bundle)
    ax = fig.axes[0]
    plt.close(fig)
    return ax


class TestSegmentedOverlay:
    def test_it_renders_at_all(self):
        b = build_obs_overlay_bundle(_seg_obs(), np.geomspace(1e-4, 3e-2, N_CG), 0)
        ax = _render(b)
        assert len(ax.lines) == 3, "one raw line per channel, chunk-reduced"

    def test_the_across_chunk_spread_is_drawn_as_a_band(self):
        b = build_obs_overlay_bundle(_seg_obs(), np.geomspace(1e-4, 3e-2, N_CG), 0)
        ax = _render(b)
        assert len(ax.collections) == 3, "one fill_between per channel"

    def test_absent_chunks_are_excluded_from_the_reduction(self):
        """An absent chunk is exactly zero, so log10 of it is the -100 floor.
        Including it would drag the mean down by ~n_absent/n_seg of 100 dex."""
        freqs = np.geomspace(1e-4, 3e-2, N_CG)
        full = _render(build_obs_overlay_bundle(_seg_obs(0), freqs, 0))
        gap = _render(build_obs_overlay_bundle(_seg_obs(2), freqs, 0))
        y_full = full.lines[0].get_ydata()
        y_gap = gap.lines[0].get_ydata()
        # same underlying draws for the present chunks -> same order of magnitude
        assert np.abs(y_gap - y_full).max() < 5.0, (
            f"absent chunks leaked into the mean: shifted by "
            f"{np.abs(y_gap - y_full).max():.1f} dex"
        )
        assert y_gap.min() > -60.0, "the -100 log10 floor reached the plot"

    def test_the_non_segmented_layout_is_untouched(self):
        """The XYZ `(n_cg, 3, 3)` + `(9, n_cg)` must render exactly as before."""
        rng = np.random.default_rng(1)
        A = rng.normal(size=(N_CG, 3, 3)) + 1j * rng.normal(size=(N_CG, 3, 3))
        b = build_obs_overlay_bundle(
            {"x_raw": np.einsum("cij,ckj->cik", A, np.conjugate(A)),
             "x": rng.normal(size=(9, N_CG))},
            np.geomspace(1e-4, 3e-2, N_CG), 0,
        )
        ax = _render(b)
        assert len(ax.lines) == 3 and len(ax.collections) == 0, "no band, no crash"
