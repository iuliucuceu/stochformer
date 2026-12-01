"""The segment-count and glitch-multiplicity panels.

Both are reference-free stratifications of a posterior sweep, and both have one
failure mode that matters more than any bug: reporting a number that LOOKS like
evidence when the stratum could not support it. So the tests below check the
guards as much as the arithmetic:

* the segment-count panel must label extrapolation rows as such, because
  `gaps.max_run = 3` means 30 or 25 present chunks is outside the training
  distribution and overconfidence there is the expected result, not a defect;
* the multiplicity panel must SKIP an under-powered bin rather than score it.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.inference.stratified_panels import (
    glitch_multiplicity_panel,
    glitched_chunk_counts,
    segment_count_panel,
)

NAMES = [f"p{i}" for i in range(4)]
N_SEG, SEG_PER_BLOCK = 35, 7


def _make_sampler(width_of_present, rng):
    """A synthetic posterior whose width is a known function of the present count.

    `width_of_present(n_present) -> sd`. Lets a test assert that the panel recovers
    a KNOWN scaling rather than merely producing numbers.
    """
    def sample_fn(x_masked, presence, n_post):
        n_present = int(np.asarray(presence).sum())
        sd = float(width_of_present(n_present))
        # centred on the truth encoded in x_masked's first present chunk, so the
        # ranks are calibrated when sd is the "correct" one
        centre = np.asarray(x_masked)[np.asarray(presence)][0, :len(NAMES)]
        return rng.normal(centre, sd, size=(n_post, len(NAMES)))
    return sample_fn


def _pairs(n=256, seed=0):
    """(theta_true, x) where x carries theta in every chunk, so the synthetic
    sampler above can be centred on it."""
    rng = np.random.default_rng(seed)
    th = rng.normal(size=(n, len(NAMES)))
    x = np.zeros((n, N_SEG, len(NAMES) + 2))
    x[:, :, :len(NAMES)] = th[:, None, :]
    x[:, :, -1] = 1.0                 # a non-zero column so "absent" is detectable
    return th, x


# ------------------------------------------------------- segment-count panel


def test_segment_count_panel_labels_extrapolation():
    th, x = _pairs(96)
    rng = np.random.default_rng(1)
    panel = segment_count_panel(
        _make_sampler(lambda n: 1.0, rng), th, x, NAMES,
        n_present_in_dist=[35, 34], n_present_extrapolation=[25],
        n_seg=N_SEG, seg_per_block=SEG_PER_BLOCK, n_post=32, n_trials=48, seed=0,
    )
    flags = {r["n_present"]: r["in_distribution"] for r in panel["rows"]}
    assert flags == {35: True, 34: True, 25: False}, (
        "an extrapolation row must be labelled; conflating it with an in-distribution "
        "row is the whole mistake this argument exists to prevent"
    )


def test_segment_count_panel_recovers_a_known_width_scaling():
    """A posterior whose width grows exactly as sqrt(35/n) must give
    `width_ratio_over_expected` = 1 at every present count."""
    th, x = _pairs(96)
    rng = np.random.default_rng(2)
    panel = segment_count_panel(
        _make_sampler(lambda n: np.sqrt(N_SEG / n), rng), th, x, NAMES,
        n_present_in_dist=[35, 30, 20],
        n_seg=N_SEG, seg_per_block=SEG_PER_BLOCK, n_post=64, n_trials=64, seed=0,
    )
    for r in panel["rows"]:
        assert r["width_ratio_over_expected"] == pytest.approx(1.0, abs=0.12), (
            f"n_present={r['n_present']}: measured/expected = "
            f"{r['width_ratio_over_expected']:.3f}, should be ~1"
        )


def test_segment_count_panel_detects_a_network_that_ignores_the_gap():
    """The overconfidence signature: width does NOT grow when chunks are removed,
    so measured/expected falls well below 1."""
    th, x = _pairs(96)
    rng = np.random.default_rng(3)
    panel = segment_count_panel(
        _make_sampler(lambda n: 1.0, rng), th, x, NAMES,   # width independent of n
        n_present_in_dist=[35, 20],
        n_seg=N_SEG, seg_per_block=SEG_PER_BLOCK, n_post=64, n_trials=64, seed=0,
    )
    r20 = next(r for r in panel["rows"] if r["n_present"] == 20)
    assert r20["expected_width_ratio"] == pytest.approx(np.sqrt(35 / 20))
    assert r20["width_ratio_over_expected"] < 0.85, (
        "a width that ignores the gap must show measured/expected well below 1"
    )


def test_segment_count_panel_rejects_n_present_above_n_seg():
    th, x = _pairs(32)
    rng = np.random.default_rng(4)
    with pytest.raises(ValueError, match="exceeds n_seg"):
        segment_count_panel(
            _make_sampler(lambda n: 1.0, rng), th, x, NAMES,
            n_present_in_dist=[40], n_seg=N_SEG, seg_per_block=SEG_PER_BLOCK,
            n_post=8, n_trials=8,
        )


def test_segment_count_panel_gap_is_contiguous_and_block_aligned():
    """Captured through the sampler: every call must see a contiguous run of
    absent chunks starting on a multiple of seg_per_block."""
    th, x = _pairs(32)
    seen: list[np.ndarray] = []

    def spy(x_masked, presence, n_post):
        seen.append(np.asarray(presence).copy())
        return np.zeros((n_post, len(NAMES)))

    segment_count_panel(spy, th, x, NAMES, n_present_in_dist=[32],
                        n_seg=N_SEG, seg_per_block=SEG_PER_BLOCK,
                        n_post=4, n_trials=8, seed=0)
    for pres in seen:
        absent = np.flatnonzero(~pres)
        assert absent.size == 3
        # contiguous modulo the wrap
        d = np.diff(np.sort(absent))
        assert np.all(d == 1) or absent.size == 1 or (absent.max() - absent.min()) >= N_SEG - 3
        assert absent.min() % SEG_PER_BLOCK == 0 or absent.max() == N_SEG - 1


# -------------------------------------------------- glitch multiplicity panel


def test_glitched_chunk_counts_from_a_mask():
    class NPZ(dict):
        @property
        def files(self):
            return list(self.keys())

    gm = np.zeros((5, N_SEG, 4), bool)
    gm[0, [1, 2, 3], 0] = True
    gm[1, :, :] = False
    gm[2, [0], [0]] = True
    gm[2, [0], [1]] = True          # two glitches in ONE chunk -> still one chunk
    npz = NPZ(theta=np.zeros((5, 4)), glitch_mask=gm)
    c = glitched_chunk_counts(npz)
    assert c.tolist() == [3, 0, 1, 0, 0]


def test_glitched_chunk_counts_tolerates_a_glitch_free_shard():
    """A shard from a glitch-free run has no glitch_mask; the panel must not crash
    on it."""
    class NPZ(dict):
        @property
        def files(self):
            return list(self.keys())

    c = glitched_chunk_counts(NPZ(theta=np.zeros((7, 4))))
    assert c.shape == (7,) and not c.any()


def _draws_with_width(counts, width_of_count, seed=0):
    rng = np.random.default_rng(seed)
    n, p, n_post = len(counts), len(NAMES), 64
    th = rng.normal(size=(n, p))
    dr = np.empty((n, n_post, p))
    for i, c in enumerate(counts):
        dr[i] = rng.normal(th[i], float(width_of_count(c)), size=(n_post, p))
    return dr, th, n_post


def test_multiplicity_panel_skips_an_underpowered_bin():
    counts = np.array([0] * 5 + [15] * 100)
    dr, th, n_post = _draws_with_width(counts, lambda c: 1.0)
    panel = glitch_multiplicity_panel(dr, th, NAMES, counts,
                                      bins=[[0, 0], [10, 20]], n_post=n_post,
                                      min_trials=32)
    assert panel["rows"][0]["skipped"] is True
    assert "need 32" in panel["rows"][0]["detail"]
    assert panel["rows"][1]["skipped"] is False


def test_multiplicity_panel_detects_a_monotone_degradation():
    counts = np.concatenate([np.zeros(60, int), np.full(60, 12), np.full(60, 25)])
    dr, th, n_post = _draws_with_width(counts, lambda c: 1.0 + 0.05 * c, seed=1)
    panel = glitch_multiplicity_panel(dr, th, NAMES, counts,
                                      bins=[[0, 0], [1, 18], [19, 35]],
                                      n_post=n_post, min_trials=32)
    ok = [r for r in panel["rows"] if not r["skipped"]]
    assert len(ok) == 3
    assert panel["width_monotone_in_multiplicity"] is True
    assert ok[-1]["width_ratio_vs_first_bin"] > 1.8


def test_multiplicity_panel_flat_when_the_network_ignores_glitches():
    counts = np.concatenate([np.zeros(60, int), np.full(60, 25)])
    dr, th, n_post = _draws_with_width(counts, lambda c: 1.0, seed=2)
    panel = glitch_multiplicity_panel(dr, th, NAMES, counts,
                                      bins=[[0, 0], [19, 35]], n_post=n_post,
                                      min_trials=32)
    ok = [r for r in panel["rows"] if not r["skipped"]]
    assert ok[-1]["width_ratio_vs_first_bin"] == pytest.approx(1.0, abs=0.08)


def test_multiplicity_panel_rejects_length_mismatch():
    dr, th, n_post = _draws_with_width(np.zeros(10, int), lambda c: 1.0)
    with pytest.raises(ValueError, match="must have equal length"):
        glitch_multiplicity_panel(dr, th, NAMES, np.zeros(9, int),
                                  bins=[[0, 0]], n_post=n_post)


def test_multiplicity_panel_reports_the_count_histogram():
    counts = np.array([0, 0, 1, 3, 3, 3])
    dr, th, n_post = _draws_with_width(counts, lambda c: 1.0)
    panel = glitch_multiplicity_panel(dr, th, NAMES, counts, bins=[[0, 3]],
                                      n_post=n_post, min_trials=1)
    assert panel["count_histogram"] == [2, 1, 0, 3]


# ---------------------------------------------------------------------------
# The CALLER's schema. Both panels are consumed by `cli/diagnostics`, which must
# read only keys the panels return: a missing key raises KeyError on every real
# invocation, is logged "failed ... continuing" and reaches the manifest as
# SKIPPED. `tests/test_diagnostics_panel_wiring.py` cannot catch that because it
# asserts on the driver's SOURCE TEXT and never executes a panel. These tests
# execute them.
# ---------------------------------------------------------------------------

def _keys_read_from(var: str, src: str) -> set[str]:
    """Every literal key the driver subscripts off `var[...]` or `var.get(...)`."""
    import re

    pat = re.compile(rf"\b{re.escape(var)}(?:\[|\.get\()['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]")
    return set(pat.findall(src))


def _driver_source() -> str:
    import inspect

    from simreturn.cli import diagnostics as D
    return inspect.getsource(D.run_diagnostics)


def test_multiplicity_panel_returns_every_key_the_driver_prints():
    counts = np.repeat([10, 20], 40)
    dr, th, n_post = _draws_with_width(counts, lambda c: 1.0 + 0.01 * c)
    panel = glitch_multiplicity_panel(dr, th, NAMES, counts,
                                      bins=[[8, 15], [16, 35]], n_post=n_post,
                                      min_trials=8)
    assert "rows" in panel and "bins" not in panel
    for r in panel["rows"]:
        # exactly the fields the driver's print loop formats
        for k in ("lo", "hi", "n_trials", "skipped"):
            assert k in r, k
        if not r["skipped"]:
            for k in ("mean_var_z", "worst_var_z", "worst_var_param",
                      "width_ratio_vs_first_bin"):
                assert k in r, k
            assert isinstance(r["worst_var_param"], str)
            assert r["worst_var_param"] in NAMES


def test_segment_panel_returns_every_key_the_driver_prints():
    rng = np.random.default_rng(3)
    n, n_post = 24, 32
    th = rng.normal(size=(n, len(NAMES))).astype(np.float32)
    x = rng.normal(size=(n, 35, 4, 3)).astype(np.float32)

    def sample_fn(x_one, presence, k):
        n_pres = max(int(np.asarray(presence).sum()), 1)
        return rng.normal(scale=np.sqrt(35.0 / n_pres),
                          size=(k, len(NAMES))).astype(np.float32)

    panel = segment_count_panel(
        sample_fn, th, x, NAMES, n_present_in_dist=[35, 34],
        n_present_extrapolation=[30], n_seg=35, seg_per_block=7,
        n_post=n_post, n_trials=n, seed=0,
    )
    assert "rows" in panel
    for r in panel["rows"]:
        for k in ("n_present", "in_distribution", "measured_width_ratio",
                  "expected_width_ratio", "width_ratio_over_expected",
                  "worst_var_z", "worst_var_param"):
            assert k in r, k
    assert [r["in_distribution"] for r in panel["rows"]] == [True, True, False]


def test_driver_only_reads_keys_the_panels_emit():
    """A grep-level guard against the drift itself recurring."""
    src = _driver_source()
    counts = np.repeat([10, 20], 40)
    dr, th, n_post = _draws_with_width(counts, lambda c: 1.0)
    gm = glitch_multiplicity_panel(dr, th, NAMES, counts,
                                   bins=[[8, 15], [16, 35]], n_post=n_post,
                                   min_trials=8)
    assert _keys_read_from("gm", src) <= set(gm), (
        f"driver reads {_keys_read_from('gm', src) - set(gm)} from the "
        "multiplicity panel, which does not return it"
    )
    row_keys = set(gm["rows"][0])
    assert _keys_read_from("b", src) <= row_keys, (
        f"driver reads {_keys_read_from('b', src) - row_keys} from a "
        "multiplicity-panel ROW, which does not have it"
    )

    rng = np.random.default_rng(5)
    sc = segment_count_panel(
        lambda x_one, presence, k: rng.normal(size=(k, len(NAMES))).astype(np.float32),
        rng.normal(size=(16, len(NAMES))).astype(np.float32),
        rng.normal(size=(16, 35, 4, 3)).astype(np.float32),
        NAMES, n_present_in_dist=[35, 34], n_present_extrapolation=[30],
        n_seg=35, seg_per_block=7, n_post=32, n_trials=16, seed=0,
    )
    seg_row_keys = set(sc["rows"][0])
    assert _keys_read_from("sc", src) <= set(sc)
    assert _keys_read_from("r", src) <= seg_row_keys, (
        f"driver reads {_keys_read_from('r', src) - seg_row_keys} from a "
        "segment-panel ROW, which does not have it"
    )
