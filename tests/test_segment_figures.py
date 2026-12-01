"""The block-stripe residual mosaic actually detects what it claims to.

CPU-fast, numpy + matplotlib(Agg).

The residual mosaic shows five wiring bugs by their visual signature. A picture
cannot gate a run, so `mosaic_residual_statistics` turns three of those
signatures into numbers, and this file injects each bug synthetically and asserts
the number fires. Without that, "the mosaic would have caught it" is a claim about
a human looking at a PNG.

The failures being simulated are invisible to marginal statistics and would need
thousands of samples for G3/G4 to find.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from simreturn.viz.segment_figures import (  # noqa: E402
    MOSAIC_ALERT_THRESHOLDS,
    block_model_mean,
    mosaic_alerts,
    fig01_dof_vs_f,
    fig02_mosaic,
    fig02b_residual_mosaic,
    fig03_envelope,
    fig03b_block_ladder,
    fig04_whitening_audit,
    fig05_glitch_overlay,
    mosaic_residual_statistics,
)

N_SEG, N_BLOCK, N_CH, N_CG = 35, 5, 22, 162   # the production grid
SEG_PER_BLOCK = N_SEG // N_BLOCK
BLOCK_OF = np.arange(N_SEG) // SEG_PER_BLOCK


def _clean(seed=0, level=None):
    """A CORRECT residual: white noise, plus a per-block model mean."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(N_SEG, N_CH, N_CG))
    lvl = np.zeros(N_BLOCK) if level is None else np.asarray(level)
    model = np.zeros((N_SEG, N_CH, N_CG))
    for c in range(N_SEG):
        model[c] = lvl[BLOCK_OF[c]]
    return noise + model, model


# ---------------------------------------------------------------------------


class TestCorrectPipelineLooksStructureless:
    def test_statistics_are_all_quiet(self):
        x, model = _clean(seed=1, level=[-0.3, -0.15, 0.0, 0.15, 0.3])
        s = mosaic_residual_statistics(x - model, BLOCK_OF)
        assert s["max_row_correlation"] < 0.5
        assert s["max_row_correlation_z"] < 6.0
        assert s["segment_mean_excess"] < 3.0      # expectation 1 under the null
        assert s["between_block_F"] < 5.0
        assert s["segment_trend_r2"] < 0.5
        assert abs(s["residual_mean"]) < 0.1
        assert 0.8 < s["residual_std"] < 1.2

    def test_a_correct_block_structure_is_removed_by_the_model_mean(self):
        """The raw mosaic HAS stripes; the residual must not."""
        x, model = _clean(seed=2, level=[-1.0, -0.5, 0.0, 0.5, 1.0])
        raw = mosaic_residual_statistics(x, BLOCK_OF)
        res = mosaic_residual_statistics(x - model, BLOCK_OF)
        assert raw["between_block_F"] > 50.0, "the raw image should show stripes"
        assert raw["segment_mean_excess"] > 50.0
        assert res["between_block_F"] < 5.0, "the residual should not"
        assert res["segment_mean_excess"] < 3.0


class TestDetectsTheFiveWiringBugs:
    """The signature table, one test each."""

    def test_reused_rng_key_gives_identical_rows(self):
        """`max_row_correlation` -> 1. Invisible to every marginal statistic."""
        x, model = _clean(seed=3)
        x[7] = x[6]                                    # two chunks share a draw
        s = mosaic_residual_statistics(x - model, BLOCK_OF)
        assert s["max_row_correlation"] > 0.99
        assert s["max_row_correlation_z"] > 50.0
        good = mosaic_residual_statistics(_clean(seed=3)[0] - model, BLOCK_OF)
        assert good["max_row_correlation"] < 0.5
        assert good["max_row_correlation_z"] < 6.0

    def test_all_rows_identical_is_caught(self):
        """The degenerate version: one key for every chunk."""
        rng = np.random.default_rng(4)
        row = rng.normal(size=(1, N_CH, N_CG))
        x = np.repeat(row, N_SEG, axis=0)
        s = mosaic_residual_statistics(x - block_model_mean(x, BLOCK_OF), BLOCK_OF)
        assert s["max_row_correlation"] > 0.99

    def test_block_to_chunk_map_bug_leaves_stripes(self):
        """Model mean subtracted with the WRONG block map -> residual stripes."""
        level = np.array([-0.8, -0.4, 0.0, 0.4, 0.8])
        x, model = _clean(seed=5, level=level)
        wrong_map = np.arange(N_SEG) // 5           # 7 blocks of 5, not 5 of 7
        wrong_model = np.zeros_like(x)
        for c in range(N_SEG):
            wrong_model[c] = level[min(wrong_map[c], N_BLOCK - 1)]
        s = mosaic_residual_statistics(x - wrong_model, BLOCK_OF)
        # F = 36.6, segment_mean_excess = 9.0 against a null of
        # 2.43 / 1.42. Both fire; F is the stronger.
        assert "between_block_F" in mosaic_alerts(s)
        assert s["between_block_F"] > 20.0
        assert s["segment_mean_excess"] > 5.0

    def test_theta_to_model_bug_leaves_a_coherent_gradient(self):
        """A ramp across the segment index -> `segment_trend_r2` -> 1."""
        x, model = _clean(seed=6)
        ramp = np.linspace(-1.0, 1.0, N_SEG)[:, None, None]
        s = mosaic_residual_statistics(x + ramp - model, BLOCK_OF)
        assert s["segment_trend_r2"] > 0.9
        assert mosaic_residual_statistics(x - model, BLOCK_OF)["segment_trend_r2"] < 0.5

    def test_segment_misordering_is_caught(self):
        """Stripes present but permuted: the residual still carries block power."""
        level = np.array([-0.8, -0.4, 0.0, 0.4, 0.8])
        x, model = _clean(seed=7, level=level)
        perm = np.roll(np.arange(N_SEG), 3)          # chunks shifted vs their model
        s = mosaic_residual_statistics(x[perm] - model, BLOCK_OF)
        # F = 140, segment_mean_excess = 50.0
        assert s["between_block_F"] > 50.0
        assert s["segment_mean_excess"] > 20.0

    def test_a_single_wrong_block_is_caught(self):
        """The subtlest version: one block's level is wrong, the rest fine."""
        level = np.array([-0.8, -0.4, 0.0, 0.4, 0.8])
        x, model = _clean(seed=8, level=level)
        bad = model.copy()
        bad[BLOCK_OF == 2] += 0.6
        s = mosaic_residual_statistics(x - bad, BLOCK_OF)
        # F = 70.0, segment_mean_excess = 8.97
        assert s["between_block_F"] > 20.0
        assert s["segment_mean_excess"] > 5.0


class TestThresholdsAgainstTheMeasuredNull:
    """The thresholds are set from 20 correct realisations, not guessed."""

    def test_the_null_never_alerts(self):
        for seed in range(20):
            x, model = _clean(seed=100 + seed, level=[-0.8, -0.4, 0.0, 0.4, 0.8])
            s = mosaic_residual_statistics(x - model, BLOCK_OF)
            assert not mosaic_alerts(s), f"false alarm at seed {seed}: {mosaic_alerts(s)}"

    def test_every_threshold_clears_the_measured_null_max(self):
        worst = {k: 0.0 for k in MOSAIC_ALERT_THRESHOLDS}
        for seed in range(20):
            x, model = _clean(seed=200 + seed, level=[-0.8, -0.4, 0.0, 0.4, 0.8])
            s = mosaic_residual_statistics(x - model, BLOCK_OF)
            for k in worst:
                worst[k] = max(worst[k], s[k])
        for k, lim in MOSAIC_ALERT_THRESHOLDS.items():
            assert worst[k] < lim, f"{k}: null reaches {worst[k]:.3f} vs threshold {lim}"
            assert worst[k] > lim / 100.0, f"{k}: threshold {lim} is far too loose"

    def test_a_reused_key_is_invisible_to_the_variance_statistics(self):
        """Why the row correlation is a separate statistic and not redundant.

        A duplicated chunk gives segment_mean_excess 0.64, F 0.30 and r2 0.03,
        all AT OR BELOW the null. Only the row correlation sees it.
        """
        x, model = _clean(seed=3)
        x[7] = x[6]
        s = mosaic_residual_statistics(x - model, BLOCK_OF)
        assert mosaic_alerts(s) == ["max_row_correlation_z"]
        assert s["segment_mean_excess"] < 3.0
        assert s["between_block_F"] < 5.0

    def test_a_subtle_single_block_error_still_alerts(self):
        """The hardest case: a 0.2 level offset on one block of five."""
        level = np.array([-0.8, -0.4, 0.0, 0.4, 0.8])
        x, model = _clean(seed=8, level=level)
        bad = model.copy()
        bad[BLOCK_OF == 2] += 0.2
        s = mosaic_residual_statistics(x - bad, BLOCK_OF)
        assert "between_block_F" in mosaic_alerts(s), (
            f"F = {s['between_block_F']:.2f} did not clear {MOSAIC_ALERT_THRESHOLDS['between_block_F']}"
        )


class TestStatisticProperties:
    def test_row_correlation_ignores_the_diagonal(self):
        """Every row correlates perfectly with itself; that must not count."""
        x, model = _clean(seed=9)
        s = mosaic_residual_statistics(x - model, BLOCK_OF)
        assert s["max_row_correlation"] < 0.99

    def test_channel_selection_works(self):
        x, model = _clean(seed=10)
        x[:, 5, :] += np.linspace(-2, 2, N_SEG)[:, None]
        quiet = mosaic_residual_statistics(x - model, BLOCK_OF, channel=0)
        loud = mosaic_residual_statistics(x - model, BLOCK_OF, channel=5)
        assert quiet["segment_trend_r2"] < 0.5
        assert loud["segment_trend_r2"] > 0.9

    def test_statistics_are_json_safe_floats(self):
        import json

        x, model = _clean(seed=11)
        s = mosaic_residual_statistics(x - model, BLOCK_OF)
        json.dumps(s)
        assert all(isinstance(v, float) for v in s.values())


class TestFiguresRender:
    """Thin: the figures are for humans, the numbers above are the gate."""

    @pytest.fixture(scope="class")
    def partition(self):
        from simreturn.core.segment_grid import build_hybrid_fourier_partition

        return build_hybrid_fourier_partition(2.0 / 28800.0, 2.9e-2, 28800.0, 162)

    def test_fig01(self, partition, tmp_path):
        p = fig01_dof_vs_f(partition, tmp_path / "fig01_dof_vs_f.png")
        assert p.exists() and p.stat().st_size > 5000

    def test_fig02_and_02b(self, tmp_path):
        x, model = _clean(seed=12, level=[-0.3, -0.15, 0.0, 0.15, 0.3])
        pres = np.ones(N_SEG, dtype=bool)
        pres[4] = False
        p1 = fig02_mosaic(x, tmp_path / "fig02_mosaic_raw.png", presence=pres)
        p2, stats = fig02b_residual_mosaic(
            x, model, tmp_path / "fig02b_mosaic_resid.png", BLOCK_OF, presence=pres,
        )
        assert p1.exists() and p2.exists()
        assert set(stats) == {
            "max_row_correlation", "max_row_correlation_z", "segment_mean_excess",
            "between_block_F", "segment_trend_r2", "residual_mean", "residual_std",
        }

    def test_fig03_and_03b(self, tmp_path):
        xs = np.stack([_clean(seed=s)[0] for s in range(6)])
        p = fig03_envelope(xs, tmp_path / "fig03_envelope.png")
        assert p.exists()
        inj = np.array([[-0.3, -0.15, 0.0, 0.15, 0.3], [0.2, 0.1, 0.0, -0.1, -0.2]])
        emp = inj + np.array([[0.002], [0.05]]) * np.random.default_rng(0).normal(
            size=inj.shape
        )
        assert fig03b_block_ladder(emp, inj, tmp_path / "fig03b_blockladder.png").exists()

    def test_fig04(self, tmp_path):
        f = np.geomspace(7e-5, 2.9e-2, 162)
        rng = np.random.default_rng(1)
        p = fig04_whitening_audit(
            f, np.geomspace(30.0, 1e-6, 162), np.geomspace(5e7, 1.1, 162),
            (np.full(162, 1e-3), np.ones(162), np.full(162, 1e3)),
            tmp_path / "fig04_whitening_audit.png",
        )
        assert p.exists()
        del rng

    def test_fig05(self, tmp_path):
        a, _ = _clean(seed=13)
        b = a.copy()
        b[0, :, 20:] += 3.0
        assert fig05_glitch_overlay(a, b, tmp_path / "fig05_glitch_overlay.png").exists()
