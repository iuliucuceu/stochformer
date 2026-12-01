"""The per-parameter history panels demote NOISE curves once there are many.

At theta = 27 the `post_std` and `sbc_ks` panels carry 27 curves, 22 of
them instrument noise, and the legend alone crowds out the five parameters the
panel is read for. Those 22 are drawn in one grey at low alpha with no legend
entry: still visible as an envelope, no longer competing for attention.

Smaller schemas must be untouched (theta = 17 with 10 noise parameters has a
perfectly readable legend), so the switch is on the NOISE
count, which is what actually crowds the legend, not on the total.
"""

from __future__ import annotations

import json

import pytest


R45 = (["log_Agal", "log_fr1", "log_frk"]
       + [f"c_oms_{i}" for i in range(6)] + [f"c_tm_{i}" for i in range(6)]
       + ["log10_omega_cosmo", "n_t_cosmo"]
       + [f"d_oms_blk{i}" for i in range(5)] + [f"d_tm_blk{i}" for i in range(5)])
R43 = (["log_Agal", "log_fr1", "log_frk"]
       + [f"c_oms_{i}" for i in range(5)] + [f"c_tm_{i}" for i in range(5)]
       + ["log10_omega_cosmo", "n_t_cosmo"])
SCIENCE = {"log_Agal", "log_fr1", "log_frk", "log10_omega_cosmo", "n_t_cosmo"}


def test_segmented_schema_legends_only_the_science_parameters():
    from simreturn.viz.diagnostics import _split_science_noise

    sci, noise = _split_science_noise(sorted(R45))
    assert set(sci) == SCIENCE, "only galaxy + SGWB should keep a legend entry"
    assert len(noise) == 22, "6+6 knots and 5+5 block levels are all demoted"
    assert not (set(sci) & set(noise))
    assert set(sci) | set(noise) == set(R45), "no curve may be dropped entirely"


def test_pre_run45_schema_is_untouched():
    from simreturn.viz.diagnostics import _split_science_noise

    sci, noise = _split_science_noise(sorted(R43))
    assert noise == [], "run43's 10 noise curves stay legended; nothing changes"
    assert set(sci) == set(R43)


def test_derived_block_scalars_keep_their_legend():
    """`post_std_d_oms_contrast` and friends are AGGREGATE diagnostics.

    They are the numbers a segmented run is judged on (`d_oms_contrast` against
    the reference's), so they are deliberately NOT demoted even though their
    names mention the block levels. Only the per-parameter `d_*_blk<i>` curves are.
    """
    from simreturn.viz.diagnostics import _split_science_noise

    derived = ["d_oms_mean", "d_oms_contrast", "d_tm_mean", "d_tm_contrast",
               "ridge", "ridge_over_prior"]
    sci, noise = _split_science_noise(sorted(R45 + derived))
    for name in derived:
        assert name in sci, f"{name} is an aggregate diagnostic, not a noise curve"
    assert len(noise) == 22


def test_panel_renders_and_greys_the_noise_curves(tmp_path):
    """End to end: the rendered panel has 22 grey lines and no noise legend text."""
    import matplotlib
    matplotlib.use("Agg")
    from simreturn.viz.diagnostics import (
        _NOISE_ALPHA, _NOISE_COLOUR, plot_training_history,
    )

    p = tmp_path / "training_history.jsonl"
    with open(p, "w") as f:
        for step in (10000, 20000, 30000):
            row = {"step": step, "loss": 14.0, "lr": 1e-4, "val_loss": 14.1}
            for j, name in enumerate(R45):
                row[f"post_std_{name}"] = 0.1 + 0.001 * j
            f.write(json.dumps(row) + "\n")

    fig = plot_training_history(p)
    # The post_std panel is the one carrying our parameter names.
    ax = next(a for a in fig.axes if a.get_ylabel() == "post_std")

    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    for name in SCIENCE:
        assert name in labels, f"{name} lost its legend entry"
    for name in R45:
        if name not in SCIENCE:
            assert name not in labels, f"{name} should not be in the legend"
    assert any("noise (22)" in t for t in labels), "the grey group needs one entry"

    # 22 demoted lines drawn at the demoted alpha, plus the legend proxy.
    import matplotlib.colors as mcolors
    target = mcolors.to_rgba(_NOISE_COLOUR)
    greyed = [ln for ln in ax.get_lines()
              if mcolors.to_rgba(ln.get_color()) == target
              and ln.get_alpha() == pytest.approx(_NOISE_ALPHA)]
    assert len(greyed) == 23, (
        f"expected 22 demoted curves + 1 legend proxy, got {len(greyed)}"
    )
    # And every demoted curve still carries its data: visible, not dropped.
    assert all(len(ln.get_xdata()) == 3 for ln in greyed if len(ln.get_xdata()))
    matplotlib.pyplot.close(fig)
