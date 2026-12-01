"""The references must count and bin fine draws with the SIMULATOR's own map.

On `cg_scheme="hybrid_fourier"` the simulator averages each coarse bin over the
exact partition (`FreqGrid.hybrid_partition()`), and the central / L1 / L2
references must use that map rather than rebuild it from geometric-midpoint edges
of `coarse_freqs()` (= the partition's arithmetic-mean `f_rep`). An identity test
on a `log` grid cannot see the difference, because there the two maps coincide, so
these pin the production grids themselves.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

# `simreturn.simulator.simulate` pulls in `offline_writer`, which flips x64 on at
# import: simulator-side tests live in the backgrounds suite (imports stay lazy).
pytestmark = pytest.mark.backgrounds


def _paper_grid(n_cg: int):
    from simreturn.core.metadata import FreqGrid

    return FreqGrid(f_min=3.0e-5, f_max=2.9e-2, t_obs_seconds=1.0e6,
                    n_cg=n_cg, cg_scheme="hybrid_fourier")


# The two production grids (n_cg 500 and 512), with the (reassigned fine bins,
# coarse bins with a wrong DOF) a midpoint rebuild gives.
@pytest.mark.parametrize("n_cg, n_moved, n_bad_bins", [(500, 25, 42), (512, 23, 36)])
def test_assignment_is_the_partition_on_the_paper_grids(n_cg, n_moved, n_bad_bins):
    from simreturn.simulator.simulate import _assign_fine_to_cg, fine_to_coarse_assignment

    g = _paper_grid(n_cg)
    part = g.hybrid_partition()
    fine = g.fine_freqs()
    a = fine_to_coarse_assignment(g, fine)
    assert np.array_equal(a, part.assignment)
    assert np.array_equal(np.bincount(a, minlength=n_cg), part.n_per_bin)

    # WHY the helper exists: the midpoint rebuild is NOT the partition here.
    old = _assign_fine_to_cg(fine, g.coarse_freqs())
    k_old = np.bincount(old, minlength=n_cg)
    assert int((old != part.assignment).sum()) == n_moved
    assert int((k_old != part.n_per_bin).sum()) == n_bad_bins
    assert int(np.abs(k_old - part.n_per_bin).max()) == 1


def test_assignment_unchanged_on_log_grids():
    """On `log` the midpoint cut IS the simulator's map: nothing may move."""
    from simreturn.core.metadata import FreqGrid
    from simreturn.simulator.simulate import _assign_fine_to_cg, fine_to_coarse_assignment

    for g in (FreqGrid(1e-3, 5e-2, n_fine=200, n_cg=16, t_obs_seconds=1e5),
              FreqGrid(3e-5, 2.9e-2, n_fine=4000, n_cg=128, t_obs_seconds=1e6)):
        fine = g.fine_freqs()
        assert np.array_equal(fine_to_coarse_assignment(g, fine),
                              _assign_fine_to_cg(fine, g.coarse_freqs()))


def test_assignment_refuses_a_foreign_fine_grid():
    from simreturn.simulator.simulate import fine_to_coarse_assignment

    g = _paper_grid(500)
    with pytest.raises(RuntimeError, match="partition"):
        fine_to_coarse_assignment(g, g.fine_freqs()[:-1])


def test_reference_k_seg_and_l2_map_equal_the_simulator_on_hybrid():
    """bundle.k_seg == ctx.n_fine_per_cg and the L2 map == ctx.cg_assignment.

    A shortened band (same scheme, same T) keeps the fine grid at a few thousand
    bins; the check is structural, so the band does not matter as long as the
    midpoint rebuild would have differed on it (asserted first).
    """
    pytest.importorskip("backgrounds", reason="needs backgrounds env")
    import jax
    jax.config.update("jax_enable_x64", True)

    from simreturn.core import GalaxyConfig, GlitchConfig, NoiseConfig, SimulationMetadata, default_schema
    from simreturn.core.metadata import FreqGrid, PreprocessingConfig
    from simreturn.reference.marginal_wishart import _l2_grid_setup
    from simreturn.reference.wishart import build_reference_loglikelihood
    from simreturn.simulator.simulate import _assign_fine_to_cg, build_simulator_context
    from simreturn.simulator.templates import make_noise_signal_models

    freq = FreqGrid(f_min=3.0e-5, f_max=4.0e-3, t_obs_seconds=1.0e6, n_cg=120,
                    cg_scheme="hybrid_fourier")
    part = freq.hybrid_partition()
    k_mid = np.bincount(_assign_fine_to_cg(freq.fine_freqs(), freq.coarse_freqs()),
                        minlength=freq.n_cg)
    assert not np.array_equal(k_mid, part.n_per_bin), "grid no longer exercises the defect"

    md = SimulationMetadata(
        schema=default_schema(noise_kind="analytic"), freq=freq,
        channels="XYZ", tdi_gen="2.0", noise=NoiseConfig(kind="analytic"),
        galaxy=GalaxyConfig(), glitch=GlitchConfig(),
        preprocessing=PreprocessingConfig(n_bootstrap=64),
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ctx = build_simulator_context(make_noise_signal_models(md, orbits_root=root), md)
        _, bundle = build_reference_loglikelihood(md, orbits_root=root)
        grid = _l2_grid_setup(md, root)
    assert np.array_equal(ctx.n_fine_per_cg, part.n_per_bin)
    assert np.array_equal(bundle.k_seg, ctx.n_fine_per_cg)
    assert np.array_equal(grid.assign, ctx.cg_assignment)
    assert np.array_equal(grid.k_seg, ctx.n_fine_per_cg)
