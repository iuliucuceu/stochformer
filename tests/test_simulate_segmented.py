"""Segmented simulator: groups G2-G4 and G8.

`@pytest.mark.backgrounds` throughout: these build live `backgrounds` XYZ
covariances, so they run with `scripts/run_backgrounds_tests.sh`, not in the
default CPU sweep.

What each class can falsify:

  - `TestBlockThetaMap`      : `log S(f, b) = log S_ref + spline(f; c) + d_b`,
                               i.e. the per-block LEVEL really is a level.
  - `TestExactCBar`          : G2. `C_bar` is the exact bin mean, so the
                               coarse-graining score bias is identically zero
                               rather than budgeted.
  - `TestThreeTimescales`    : G4. One Cholesky per BLOCK (not per chunk), blocks
                               differ by exactly `exp(d_b)`, chunk realisations
                               are independent, keys are injective. The nastiest
                               failure mode in this design is a silently reused
                               RNG key and it is invisible to every marginal.
  - `TestCoarseBinIsWishart` : G3, including the `N_j = 1` bins where every
                               approximation is naked, and the measured
                               effective-DOF excess at the top of the band.
  - `TestSegmentedGlitches`  : G8. Per-CHUNK Poisson draw, `tau` relative to the
                               chunk's own origin and allowed negative.
  - `TestGuards`             : the cold path refuses the configurations that
                               would be silently wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

ORBITS_ROOT = "tests/fixtures/orbits"
T_CHUNK = 28800.0
F_MIN = 2.0 / T_CHUNK
F_MAX = 2.9e-2
N_CG = 162
N_SEG = 35
N_BLOCK = 5


# ---------------------------------------------------------------------------
# Fixtures. The backgrounds model build is the expensive part and depends only
# on the FINE grid, which T_chunk fixes, so build once per module
# and derive every context from it.
# ---------------------------------------------------------------------------

def _base_cfg(n_cg=N_CG, n_seg=N_SEG, n_block=N_BLOCK, glitch=False):
    import yaml

    cfg = yaml.safe_load(
        open("tests/fixtures/configs/sim/run45_segmented.yaml")
    )
    cfg["freq"]["n_cg"] = int(n_cg)
    cfg["segments"]["n_seg"] = int(n_seg)
    cfg["segments"]["n_block"] = int(n_block)
    if not glitch:
        cfg["glitch"]["rate_hz"] = 0.0
        cfg["glitch"]["n_max"] = 0
        cfg["glitch"]["family"] = None
    return cfg


@pytest.fixture(scope="module")
def jax_x64():
    import jax

    jax.config.update("jax_enable_x64", True)
    return jax


@pytest.fixture(scope="module")
def models(jax_x64):
    from simreturn.cli.common import materialise_metadata
    from simreturn.simulator.templates import make_noise_signal_models

    meta = materialise_metadata(_base_cfg())
    return make_noise_signal_models(meta, orbits_root=ORBITS_ROOT)


def _ctx_from_cfg(models, cfg):
    """Context from an explicit config dict (for one-off prior overrides)."""
    from simreturn.cli.common import materialise_metadata
    from simreturn.simulator.simulate_segmented import build_segmented_simulator_context

    meta = materialise_metadata(cfg)
    return build_segmented_simulator_context(models, meta), meta


def _ctx(models, **kw):
    from simreturn.cli.common import materialise_metadata
    from simreturn.simulator.simulate_segmented import build_segmented_simulator_context

    meta = materialise_metadata(_base_cfg(**kw))
    return build_segmented_simulator_context(models, meta), meta


@pytest.fixture(scope="module")
def ctx_clean(models):
    return _ctx(models)


@pytest.fixture(scope="module")
def ctx_glitch(models):
    return _ctx(models, glitch=True)


def _max_rel_diff(a, b):
    """Max relative difference, scaled per element.

    `np.allclose` / `np.isclose` are USELESS here: their default `atol=1e-8`
    swamps everything when the values are LISA covariances around 1e-45, so two
    completely different spectra compare "close". Every comparison in this file
    goes through a relative measure or passes `atol=0.0` explicitly.
    """
    a, b = np.asarray(a), np.asarray(b)
    scale = np.maximum(np.abs(a), np.abs(b))
    scale = np.where(scale == 0.0, 1.0, scale)
    return float(np.max(np.abs(a - b) / scale))


def _collect_primitives(jaxpr, depth=0, out=None):
    """Walk a jaxpr and its nested sub-jaxprs, collecting (primitive, operand shape).

    Needed because `jnp.linalg.cholesky` lands inside a `jit` sub-jaxpr, so a
    top-level scan over `jaxpr.eqns` finds nothing.
    """
    if out is None:
        out = []
    for eqn in jaxpr.eqns:
        shapes = tuple(getattr(v.aval, "shape", ()) for v in eqn.invars)
        out.append((str(eqn.primitive), shapes))
        for p in eqn.params.values():
            sub = getattr(p, "jaxpr", None)
            if sub is not None:
                _collect_primitives(getattr(sub, "jaxpr", sub), depth + 1, out)
    return out


def _fiducial_theta(meta, ctx, d_oms=None, d_tm=None):
    """Mid-prior theta with explicit per-block levels."""
    th = np.zeros(meta.schema.theta_dim, dtype=np.float64)
    for i, s in enumerate(meta.schema.specs):
        th[i] = s.loc if s.prior == "normal" else 0.5 * (s.low + s.high)
    th[0], th[1], th[2] = -42.5, -2.7, -2.7
    th[meta.schema.index_of("log10_omega_cosmo")] = -11.0
    th[meta.schema.index_of("n_t_cosmo")] = 0.0
    d_oms = np.zeros(ctx.n_block) if d_oms is None else np.asarray(d_oms, float)
    d_tm = np.zeros(ctx.n_block) if d_tm is None else np.asarray(d_tm, float)
    th[ctx.d_oms_theta_idx] = d_oms
    th[ctx.d_tm_theta_idx] = d_tm
    return th


# ---------------------------------------------------------------------------


class TestBlockThetaMap:
    def test_level_is_added_to_every_spline_coefficient(self, ctx_clean):
        from simreturn.simulator.simulate_segmented import block_thetas_jax

        ctx, meta = ctx_clean
        d_oms = [-0.3, -0.15, 0.0, 0.15, 0.3]
        d_tm = [0.2, 0.1, 0.0, -0.1, -0.2]
        th = _fiducial_theta(meta, ctx, d_oms, d_tm)
        tb = np.asarray(block_thetas_jax(th, ctx))
        assert tb.shape == (ctx.n_block, meta.schema.theta_dim)
        for b in range(ctx.n_block):
            assert np.allclose(tb[b, ctx.oms_theta_idx], th[ctx.oms_theta_idx] + d_oms[b])
            assert np.allclose(tb[b, ctx.tm_theta_idx], th[ctx.tm_theta_idx] + d_tm[b])
            # every non-noise slot untouched
            keep = np.setdiff1d(
                np.arange(meta.schema.theta_dim),
                np.concatenate([ctx.oms_theta_idx, ctx.tm_theta_idx]),
            )
            assert np.allclose(tb[b, keep], th[keep])

    # --- the level-shift identities -------------------------------------
    #
    # BAND ISOLATION (shift one component's level, read the band it dominates)
    # does not work: with the TM `[1 + (f/8 mHz)^4]` break
    # (`templates.LISA_TM_FBREAK_HZ`) TM carries a percent-level share of the XX
    # total above 15 mHz, so no band is single-component.
    #
    # The claim being tested does not need a clean band. `block_thetas_jax`
    # adds `d` to every spline knot of one component, and the spline is affine-
    # equivariant in its coefficients, so with `C = C_oms + C_tm + C_sig`:
    #
    #     C(d, 0) - C(0, 0) = (e^d  - 1) C_oms      <- signal cancels
    #     C(0, e) - C(0, 0) = (e^e  - 1) C_tm
    #
    # Both identities below follow from that and hold at EVERY frequency, to
    # float64 round-off, with no negligibility assumption anywhere. Layout:
    # block 0 baseline, blocks 1-2 two OMS shifts, blocks 3-4 two TM shifts.

    _D_OMS = (0.37, -0.21)      # two OMS level shifts
    _D_TM = (0.50, 0.29)        # two TM level shifts

    def _shifted_blocks(self, ctx, meta):
        """`(n_block, n_fine, 3, 3)` covariances for the 5-block layout above."""
        from simreturn.simulator.simulate_segmented import block_covariances_jax

        assert ctx.n_block >= 5, "this layout needs at least 5 blocks"
        d_oms = np.zeros(ctx.n_block)
        d_tm = np.zeros(ctx.n_block)
        d_oms[1], d_oms[2] = self._D_OMS
        d_tm[3], d_tm[4] = self._D_TM
        th = _fiducial_theta(meta, ctx, d_oms=d_oms, d_tm=d_tm)
        # Kill the signal. Not needed for the multiplier identity (the signal
        # cancels in the differences) but it is what makes the two extracted
        # components sum back to the total in the separability test.
        th[0] = -60.0
        th[meta.schema.index_of("log10_omega_cosmo")] = -30.0
        return np.asarray(block_covariances_jax(th, ctx))

    def test_level_shift_is_exactly_multiplicative_on_the_component(self, ctx_clean):
        """Adding `d` to every knot multiplies that component by exactly `exp(d)`.

        Two shifts of the same component give
            [C(d2) - C(0)] / [C(d1) - C(0)] = (e^d2 - 1) / (e^d1 - 1)
        at every frequency and every matrix entry. The other component and the
        signal both cancel in the differences, so this pins the multiplier to
        the exponential with no band and no negligibility assumption.
        """
        ctx, meta = ctx_clean
        C = self._shifted_blocks(ctx, meta)
        for i1, i2, (a, b) in ((1, 2, self._D_OMS), (3, 4, self._D_TM)):
            den = C[i1] - C[0]
            assert np.all(den != 0.0), "a level shift must move every entry"
            got = (C[i2] - C[0]) / den
            want = (np.exp(b) - 1.0) / (np.exp(a) - 1.0)
            assert _max_rel_diff(got, np.full_like(got, want)) < 1e-10

    def test_a_level_shift_moves_only_its_own_component(self, ctx_clean):
        """OMS and TM stay separate additive pieces under the level shifts.

        Recover each component from its own shift and check the two of them
        rebuild the (signal-killed) total. If a TM level leaked into the OMS
        piece, the sum would not close.
        """
        ctx, meta = ctx_clean
        C = self._shifted_blocks(ctx, meta)
        c_oms = (C[1] - C[0]) / (np.exp(self._D_OMS[0]) - 1.0)
        c_tm = (C[3] - C[0]) / (np.exp(self._D_TM[0]) - 1.0)
        assert _max_rel_diff(c_oms + c_tm, C[0]) < 1e-10
        # and the recovered OMS piece must not depend on WHICH shift built it
        c_oms_2 = (C[2] - C[0]) / (np.exp(self._D_OMS[1]) - 1.0)
        assert _max_rel_diff(c_oms, c_oms_2) < 1e-10


class TestExactCBar:
    def test_c_bar_is_the_exact_bin_mean(self, ctx_clean):
        """G2 structural: `C_bar_j = (1/N_j) sum_{k in j} C(f_k)` to float64."""
        from simreturn.simulator.simulate_segmented import (
            block_C_bar_jax,
            block_covariances_jax,
        )

        ctx, meta = ctx_clean
        th = _fiducial_theta(meta, ctx, d_oms=[-0.2, 0, 0.2, 0.1, -0.1])
        C = np.asarray(block_covariances_jax(th, ctx))
        Cbar = np.asarray(block_C_bar_jax(th, ctx))
        assert Cbar.shape == (ctx.n_block, ctx.n_cg, 3, 3)
        P = ctx.partition
        manual = np.stack([
            np.stack([C[b][P.assignment == j].mean(axis=0) for j in range(P.n_cg)])
            for b in range(ctx.n_block)
        ])
        assert np.allclose(Cbar, manual, rtol=1e-13, atol=0.0)

    def test_c_bar_on_singleton_bins_is_c_itself(self, ctx_clean):
        from simreturn.simulator.simulate_segmented import (
            block_C_bar_jax,
            block_covariances_jax,
        )

        ctx, meta = ctx_clean
        th = _fiducial_theta(meta, ctx)
        C = np.asarray(block_covariances_jax(th, ctx))
        Cbar = np.asarray(block_C_bar_jax(th, ctx))
        P = ctx.partition
        singles = np.flatnonzero(P.n_per_bin == 1)
        assert singles.size > 0
        for j in singles:
            k = int(np.flatnonzero(P.assignment == j)[0])
            assert np.allclose(Cbar[0, j], C[0][k], rtol=0.0, atol=0.0)

    def test_score_bias_is_identically_zero(self, ctx_clean):
        """G2 control: with exact `C_bar`, `E[S] - C_bar == 0`, so the analytic
        coarse-graining score bias `b_alpha = sum_j N_j tr(C^-1 dC C^-1 (C_bar - C_rep))`
        vanishes to machine precision: no threshold to defend."""
        from simreturn.simulator.simulate_segmented import (
            block_C_bar_jax,
            block_covariances_jax,
        )

        ctx, meta = ctx_clean
        th = _fiducial_theta(meta, ctx)
        C = np.asarray(block_covariances_jax(th, ctx))[0]
        Cbar = np.asarray(block_C_bar_jax(th, ctx))[0]
        P = ctx.partition
        D = Cbar - np.stack([C[P.assignment == j].mean(axis=0) for j in range(P.n_cg)])
        assert np.abs(D).max() / np.abs(Cbar).max() < 1e-14


class TestThreeTimescales:
    def test_cholesky_is_computed_per_block_not_per_chunk(self, ctx_clean, jax_x64):
        """G4: the 7 chunks of a block SHARE their factor.

        Asserted on the jaxpr rather than by comparing values: the operand of the
        batched `cholesky` must have leading dimension `n_block`, so an
        accidental per-chunk rebuild (7x the cost) fails loudly even though it
        would produce numerically identical output.
        """
        import jax

        from simreturn.simulator.simulate_segmented import _single_sample_segmented_jax

        ctx, meta = ctx_clean
        th = _fiducial_theta(meta, ctx)
        mask = np.zeros((ctx.n_seg, max(ctx.glitch_n_max, 0)), dtype=bool)
        params = np.zeros((ctx.n_seg, max(ctx.glitch_n_max, 0), 4))
        jaxpr = jax.make_jaxpr(
            lambda k, t: _single_sample_segmented_jax(k, t, mask, params, ctx)
        )(jax.random.PRNGKey(0), th)
        chol_shapes = [
            shapes[0]
            for prim, shapes in _collect_primitives(jaxpr.jaxpr)
            if prim == "cholesky"
        ]
        assert chol_shapes, "no cholesky in the jaxpr — did the hot path change?"
        for shape in chol_shapes:
            assert shape == (ctx.n_block, ctx.n_fine, 3, 3), (
                f"cholesky operand has shape {shape}; expected "
                f"{(ctx.n_block, ctx.n_fine, 3, 3)}. A per-chunk rebuild would "
                f"read {ctx.n_seg} in the leading axis and cost 7x."
            )

    def test_blocks_of_the_same_sample_use_their_own_covariance(self, ctx_clean):
        ctx, meta = ctx_clean
        from simreturn.simulator.simulate_segmented import block_C_bar_jax

        th = _fiducial_theta(meta, ctx, d_oms=[-0.3, -0.15, 0.0, 0.15, 0.3])
        Cbar = np.asarray(block_C_bar_jax(th, ctx))
        for b in range(1, ctx.n_block):
            # RELATIVE, not np.allclose: at |C| ~ 1e-45 the default atol=1e-8
            # calls any two spectra identical.
            assert _max_rel_diff(Cbar[b], Cbar[0]) > 1e-3

    def test_key_derivation_is_injective(self, ctx_clean, jax_x64):
        """One `split` per level, so (sample, chunk) -> key has no collisions."""
        import jax

        ctx, _ = ctx_clean
        sample_keys = jax.random.split(jax.random.PRNGKey(0), 8)
        all_keys = np.concatenate(
            [np.asarray(jax.random.split(k, ctx.n_seg)) for k in sample_keys]
        )
        uniq = {tuple(int(v) for v in row) for row in all_keys}
        assert len(uniq) == 8 * ctx.n_seg

    def test_chunk_realisations_are_independent_not_shared(self, ctx_clean, jax_x64):
        """A3: the SIGNAL realisation must differ per chunk.

        Reusing one realisation across the 7 chunks of a block is the tempting
        optimisation A3 forbids (it would make the signal exactly periodic at
        8 h). Checked both ways: the cross-chunk correlation must be ~0 AND
        explicitly not ~1.
        """
        import jax

        from simreturn.simulator.simulate_segmented import simulate_batch_segmented_jax

        ctx, meta = ctx_clean
        M = 150
        th = np.tile(_fiducial_theta(meta, ctx), (M, 1))
        S = np.asarray(simulate_batch_segmented_jax(jax.random.PRNGKey(3), th, ctx))
        lg = np.log(np.real(S[:, :, :, 0, 0]))
        same_block = np.array([
            np.corrcoef(lg[:, 0, j], lg[:, 1, j])[0, 1] for j in range(ctx.n_cg)
        ])
        diff_block = np.array([
            np.corrcoef(lg[:, 0, j], lg[:, 7, j])[0, 1] for j in range(ctx.n_cg)
        ])
        tol = 6.0 / np.sqrt(M)
        assert np.abs(same_block).max() < tol, "cross-chunk correlation is not zero"
        assert np.abs(diff_block).max() < tol
        assert np.abs(same_block).max() < 0.5, "chunks appear to SHARE a realisation"

    def test_empirical_per_block_level_recovers_d_b(self, ctx_clean, jax_x64):
        """G4: the per-block mean over the block's chunks reproduces `d_b`."""
        import jax

        from simreturn.simulator.simulate_segmented import simulate_batch_segmented_jax

        ctx, meta = ctx_clean
        d_oms = np.array([-0.3, -0.15, 0.0, 0.15, 0.3])
        d_tm = np.array([0.2, 0.1, 0.0, -0.1, -0.2])
        th = _fiducial_theta(meta, ctx, d_oms, d_tm)
        M = 150
        S = np.asarray(
            simulate_batch_segmented_jax(jax.random.PRNGKey(4), np.tile(th, (M, 1)), ctx)
        )
        lg = np.log(np.real(S[:, :, :, 0, 0]))
        bos = ctx.block_of_segment
        f = ctx.partition.f_rep
        hi, lo = f > 6e-3, f < 3e-4          # OMS- and TM-dominated respectively
        ref = np.flatnonzero(bos == 2)       # the d = 0 block
        for b in range(ctx.n_block):
            segs = np.flatnonzero(bos == b)
            got_hi = lg[:, segs][:, :, hi].mean() - lg[:, ref][:, :, hi].mean()
            got_lo = lg[:, segs][:, :, lo].mean() - lg[:, ref][:, :, lo].mean()
            assert got_hi == pytest.approx(d_oms[b], abs=0.03)
            # the low band is TM-dominated but not TM-only, so the recovered
            # level is attenuated; check the sign and rough magnitude only.
            assert np.sign(got_lo) == np.sign(d_tm[b]) or d_tm[b] == 0.0
            assert abs(got_lo) <= abs(d_tm[b]) + 0.03


class TestCoarseBinIsWishart:
    @pytest.fixture(scope="class")
    def draws(self, ctx_clean, jax_x64):
        import jax

        from simreturn.simulator.simulate_segmented import (
            block_C_bar_jax,
            simulate_batch_segmented_jax,
        )

        ctx, meta = ctx_clean
        th = _fiducial_theta(meta, ctx, d_oms=[-0.2, 0, 0.2, 0.1, -0.1])
        M = 150
        S = np.concatenate([
            np.asarray(
                simulate_batch_segmented_jax(
                    jax.random.PRNGKey(100 + r), np.tile(th, (M, 1)), ctx
                )
            )
            for r in range(4)
        ])
        return ctx, np.asarray(block_C_bar_jax(th, ctx)), S

    def test_mean_equals_c_bar(self, draws):
        """G3: `E[S_bar_j] == C_bar_j` within MC error, per block."""
        ctx, Cbar, S = draws
        P = ctx.partition
        bos = ctx.block_of_segment
        n_draw = S.shape[0]
        worst = 0.0
        for b in range(ctx.n_block):
            segs = np.flatnonzero(bos == b)
            mean = S[:, segs].mean(axis=(0, 1))
            got = np.real(np.einsum("jii->ji", mean))
            want = np.real(np.einsum("jii->ji", Cbar[b]))
            sd = want / np.sqrt(n_draw * len(segs) * P.n_per_bin[:, None])
            worst = max(worst, float(np.max(np.abs(got - want) / sd)))
        assert worst < 5.0, f"mean deviates by {worst:.1f} MC sigma"

    def test_trace_statistic_has_the_right_dof(self, draws):
        """`N_j tr(C_bar^-1 S_bar_j) ~ Gamma(3 N_j, 1)`: mean AND variance.

        The mean is exact by construction. The variance carries the measured
        within-bin-spread excess, so it is checked against
        `effective_dof_ratio_jax`'s analytic prediction rather than against the
        nominal `3 N_j` (the excess reaches 8% in the top bin).
        """
        import jax.numpy as jnp

        from simreturn.simulator.simulate_segmented import effective_dof_ratio_jax

        ctx, Cbar, S = draws
        P = ctx.partition
        bos = ctx.block_of_segment
        th_dummy = None  # ratio depends on theta; recompute from the same theta
        # Re-derive theta exactly as the `draws` fixture did.
        from simreturn.cli.common import materialise_metadata

        meta = materialise_metadata(_base_cfg())
        th = _fiducial_theta(meta, ctx, d_oms=[-0.2, 0, 0.2, 0.1, -0.1])
        ratio = np.asarray(effective_dof_ratio_jax(jnp.asarray(th), ctx))
        del th_dummy

        Cinv = np.linalg.inv(Cbar)
        for b in (0, ctx.n_block - 1):
            segs = np.flatnonzero(bos == b)
            n = S.shape[0] * len(segs)
            t = np.real(np.einsum("jkl,mcjlk->mcj", Cinv[b], S[:, segs]))
            t = t * P.n_per_bin[None, None, :]
            want_mean = 3.0 * P.n_per_bin
            want_var = 3.0 * P.n_per_bin * ratio[b]
            got_mean = t.reshape(-1, ctx.n_cg).mean(axis=0)
            got_var = t.reshape(-1, ctx.n_cg).var(axis=0)
            # mean: sd = sqrt(var/n)
            z_mean = (got_mean - want_mean) / np.sqrt(want_var / n)
            # variance of a Gamma(k,1) sum: Var[var] ~ 2 var^2 / n
            z_var = (got_var - want_var) / (want_var * np.sqrt(2.0 / n))
            assert np.abs(z_mean).max() < 5.0, f"mean off by {np.abs(z_mean).max():.1f} sd"
            assert np.abs(z_var).max() < 6.0, f"var off by {np.abs(z_var).max():.1f} sd"

    def test_trace_statistic_has_the_right_DISTRIBUTION_not_just_two_moments(
        self, draws
    ):
        """G3's distributional half: per-bin KS against `Gamma(3 N_j, 1)` with an
        FDR gate, run at `N_j = 1` and `N_j = N_max` as separate cases.

        The mean and variance tests above would pass on any distribution with
        the right first two moments: a chi-square with the wrong DOF rescaled,
        a two-component mixture, or a draw that is Gaussian rather than Wishart
        would all survive them. `N_j = 1` is the case where every approximation
        is naked: there is no within-bin averaging to gaussianise anything.

        Benjamini-Hochberg at `alpha = 0.05` over the 162 bins, not a per-bin
        threshold: with 162 independent tests a 5% per-bin rule rejects ~8 bins
        on correct code, which is exactly the flaky gate this suite avoids.
        """
        stats = pytest.importorskip("scipy.stats")

        ctx, Cbar, S = draws
        P = ctx.partition
        bos = ctx.block_of_segment
        Cinv = np.linalg.inv(Cbar)
        n_max = int(P.n_per_bin.max())
        for label, sel in (("N_j = 1", P.n_per_bin == 1),
                           (f"N_j = {n_max}", P.n_per_bin == n_max)):
            js = np.flatnonzero(sel)
            assert js.size, f"no bins with {label}"
            b = 0
            segs = np.flatnonzero(bos == b)
            t = np.real(np.einsum("jkl,mcjlk->mcj", Cinv[b], S[:, segs]))
            t = t * P.n_per_bin[None, None, :]
            pvals = []
            for j in js:
                x = t[:, :, j].reshape(-1)
                k = 3.0 * float(P.n_per_bin[j])
                pvals.append(stats.kstest(x, "gamma", args=(k, 0.0, 1.0)).pvalue)
            pvals = np.sort(np.asarray(pvals))
            m = pvals.size
            # BH: reject if any p_(i) <= alpha * i / m
            crit = 0.05 * np.arange(1, m + 1) / m
            n_rej = int((pvals <= crit).sum())
            assert n_rej == 0, (
                f"{label}: {n_rej}/{m} bins reject Gamma(3 N_j, 1) under BH "
                f"(smallest p = {pvals[0]:.2e}, threshold {crit[0]:.2e})"
            )

    def test_effective_dof_excess_is_confined_to_the_top_of_the_band(self, ctx_clean):
        """Pins the effective-DOF excess that sets `n_cg = 162`.

        The excess is `(dlnC/dlnf . w)^2/12`-ish and the TDI 2.0 zero at
        `1/(4 T_arm) = 0.02998 Hz` sits 3.5% above `f_max`. Assert it is <= 10%
        in the worst bin, under 1% band-summed, and that the bins carrying it are
        the top few: a change to `f_max`, `n_cg` or `T_arm` must fail here.
        """
        import jax.numpy as jnp

        from simreturn.simulator.simulate_segmented import effective_dof_ratio_jax

        ctx, meta = ctx_clean
        th = _fiducial_theta(meta, ctx)
        ratio = np.asarray(effective_dof_ratio_jax(jnp.asarray(th), ctx))[0]
        P = ctx.partition
        # Jensen bound, up to the roundoff of the segment_sum. That floor is
        # PLATFORM-DEPENDENT: ~1e-10 on CPU but 1.75e-9 on GPU, where the
        # scatter-add is atomic and accumulates in a varying order. A real Jensen
        # violation (a wrong `f_rep`, a `C_bar` that is not the exact bin mean)
        # is O(1e-3..1e-1), so 1e-7 still has six orders of margin.
        assert ratio.min() >= 1.0 - 1e-7, "variance cannot fall below nominal (Jensen)"
        assert ratio.max() < 1.10
        band = ((ratio - 1.0) * P.n_per_bin).sum() / P.n_per_bin.sum()
        assert band < 0.01
        bad = np.flatnonzero(ratio > 1.01)
        assert np.all(P.f_rep[bad] > 2.0e-2), (
            "the effective-DOF excess has moved out of the top of the band"
        )

    def test_rank_and_scale_free_invariants_at_low_dof(self, draws):
        """G3: `rank(S_bar_j) == min(3, N_j)`; the rank flags are exact."""
        ctx, _, S = draws
        P = ctx.partition
        for want_n in (1, 2):
            js = np.flatnonzero(P.n_per_bin == want_n)
            if js.size == 0:
                continue
            blk = S[:20, :4][:, :, js]                       # (m, c, nj, 3, 3)
            flat = blk.reshape(-1, 3, 3)
            tr = np.real(np.einsum("nii->n", flat))
            det = np.real(np.linalg.det(flat))
            i2 = 0.5 * (tr**2 - np.real(np.einsum("nij,nji->n", flat, flat)))
            assert np.abs(det / tr**3).max() < 1e-9, "det/tr^3 must vanish at N_j < 3"
            if want_n == 1:
                assert np.abs(i2 / tr**2).max() < 1e-9, "I2/tr^2 must vanish at N_j = 1"
                d = np.real(np.einsum("nii->ni", flat))
                coh = np.abs(flat[:, 0, 1]) / np.sqrt(d[:, 0] * d[:, 1])
                assert np.allclose(coh, 1.0, atol=1e-9), "|coherence| == 1 at N_j = 1"
        js3 = np.flatnonzero(P.n_per_bin >= 8)
        flat3 = S[:20, :4][:, :, js3].reshape(-1, 3, 3)
        tr3 = np.real(np.einsum("nii->n", flat3))
        det3 = np.real(np.linalg.det(flat3))
        assert np.median(det3 / tr3**3) > 1e-4, "full-rank bins must NOT look degenerate"


class TestSegmentedGlitches:
    def test_shapes_carry_the_segment_axis(self, ctx_glitch):
        from simreturn.simulator.simulate_segmented import sample_segmented_glitch_inputs

        ctx, _ = ctx_glitch
        gi = sample_segmented_glitch_inputs(ctx, np.random.default_rng(0), 16)
        assert gi.mask.shape == (16, ctx.n_seg, ctx.glitch_n_max)
        assert gi.params.shape == (16, ctx.n_seg, ctx.glitch_n_max, 4)


    def test_per_chunk_poisson_rate(self, ctx_glitch):
        """lambda = 0.8 PER CHUNK, so P(a chunk is clean) = 0.449."""
        from simreturn.simulator.simulate_segmented import sample_segmented_glitch_inputs

        ctx, _ = ctx_glitch
        gi = sample_segmented_glitch_inputs(ctx, np.random.default_rng(1), 2000)
        counts = gi.mask.sum(axis=2)
        assert counts.mean() == pytest.approx(0.797, abs=0.02)   # 0.8 minus n_max clip
        assert (counts == 0).mean() == pytest.approx(0.449, abs=0.02)
        assert counts.max() <= ctx.glitch_n_max
        # P(all 35 chunks clean) = 0.449^35 = 1.6e-12 -> never observed
        assert not (counts == 0).all(axis=1).any()

    def test_tau_is_chunk_relative_and_NON_NEGATIVE_on_the_run45_prior(
        self, ctx_glitch
    ):
        """G8: `tau in [0, T_chunk]`, measured from the CHUNK's own origin.

        `delta_z` is the CONTINUOUS Fourier transform sampled at `k/T_chunk`,
        which by Poisson summation is the DFT of the glitch PERIODISED over the
        chunk, so a `tau < 0` glitch does not contribute its tail: it has its
        whole HEAD wrapped into the END of the chunk and over-injects its SNR
        many times over. The production prior therefore sets
        `tau_low_beta_multiple: 0.0`.

        The negative-tau CODE PATH is kept and is still tested below: it is the
        prior that excludes it, not the sampler.
        """
        from simreturn.simulator.simulate_segmented import sample_segmented_glitch_inputs

        ctx, _ = ctx_glitch
        gi = sample_segmented_glitch_inputs(ctx, np.random.default_rng(2), 3000)
        tau = gi.params[..., 0][gi.mask]
        beta = gi.params[..., 2][gi.mask]
        assert np.all(tau >= 0.0), (
            f"{int((tau < 0).sum())} negative tau drawn; the run45 prior sets "
            "tau_low_beta_multiple: 0.0 (plan §16.2)"
        )
        assert np.all(tau <= ctx.t_chunk_seconds + 1e-9)
        assert np.all(beta >= 1.0) and np.all(beta <= 1.0e4)
        # chunk-relative, not record-relative: nothing anywhere near T_total.
        assert tau.max() < 2.0 * ctx.t_chunk_seconds
        assert tau.max() > 0.9 * ctx.t_chunk_seconds, "the top of the range is unused"

    def test_the_negative_tau_branch_still_works_when_a_config_asks_for_it(
        self, models
    ):
        """The SAMPLER keeps its negative branch; only the prior excludes it.

        Worth its own test because the exclusion is a one-character config
        value, and a reader changing it back should find evidence the code path
        survives. `0.0` also keeps the segmented branch's beta-first RNG
        consumption order: `None` would silently switch to the legacy tau-first
        order and move every draw.
        """
        from simreturn.simulator.simulate_segmented import sample_segmented_glitch_inputs

        cfg = _base_cfg(glitch=True)
        cfg["glitch"]["params"]["prior"]["tau_low_beta_multiple"] = 3.0
        ctx, _ = _ctx_from_cfg(models, cfg)
        gi = sample_segmented_glitch_inputs(ctx, np.random.default_rng(2), 3000)
        tau = gi.params[..., 0][gi.mask]
        beta = gi.params[..., 2][gi.mask]
        assert np.all(tau >= -3.0 * beta - 1e-9)
        assert (tau < 0).any() and (tau < 0).mean() < 0.2

    def test_glitches_change_the_data(self, ctx_glitch, jax_x64):
        import jax

        from simreturn.simulator.simulate_segmented import (
            sample_segmented_glitch_inputs,
            simulate_batch_segmented_jax,
        )

        from simreturn.simulator.glitch import GlitchInputs

        ctx, meta = ctx_glitch
        th = np.tile(_fiducial_theta(meta, ctx), (8, 1))
        gi = sample_segmented_glitch_inputs(ctx, np.random.default_rng(3), 8)
        key = jax.random.PRNGKey(7)
        touched = gi.mask.any(axis=2)
        assert touched.any() and not touched.all()

        def per_chunk_rel(a, b):
            """Per-chunk max RELATIVE deviation -> (N, n_seg).

            `np.isclose`'s default atol=1e-8 would declare every 1e-45-scale
            spectrum unchanged, so everything here is relative.
            """
            s = np.maximum(np.abs(a), np.abs(b))
            s = np.where(s == 0.0, 1.0, s)
            return np.max(np.abs(a - b) / s, axis=(2, 3, 4))

        dirty = np.asarray(simulate_batch_segmented_jax(key, th, ctx, glitch_inputs=gi))
        repeat = np.asarray(simulate_batch_segmented_jax(key, th, ctx, glitch_inputs=gi))
        floor = per_chunk_rel(dirty, repeat).max()

        clean = np.asarray(simulate_batch_segmented_jax(key, th, ctx))
        rel = per_chunk_rel(clean, dirty)
        assert np.all(rel[touched] > 1e-12), (
            "glitched chunks must differ; smallest relative change "
            f"{rel[touched].min():.3e}"
        )

        # Chunk INDEPENDENCE. Not bit-equality: `clean` and `dirty` are two
        # different compiled programs, and on GPU `segment_sum` is an atomic
        # scatter-add, so two IDENTICAL calls already differ by ~2e-14 (`floor`).
        # The discriminating question is whether the untouched chunks' deviation
        # SCALES WITH THE GLITCH. A much louder glitch leaves the untouched chunks'
        # deviation unchanged: it does not scale, so it is roundoff.
        assert np.all(rel[~touched] <= max(8.0 * floor, 1e-12)), (
            f"glitch-free chunks moved {rel[~touched].max():.3e} > floor {floor:.3e}"
        )
        for dlog in (0.5, 3.0):
            p = gi.params.copy()
            p[..., 1] = np.where(gi.mask, p[..., 1] + dlog, p[..., 1])
            louder = np.asarray(simulate_batch_segmented_jax(
                key, th, ctx, glitch_inputs=GlitchInputs(mask=gi.mask, params=p)))
            r = per_chunk_rel(dirty, louder)
            assert np.all(r[~touched] <= max(8.0 * floor, 1e-12)), (
                f"a {dlog} louder glitch moved the glitch-free chunks by "
                f"{r[~touched].max():.3e} (floor {floor:.3e}): energy is LEAKING "
                "across the chunk boundary"
            )
            assert r[touched].max() > 0.1, "the louder glitch did not take effect"

    def test_wrong_glitch_shape_is_refused(self, ctx_glitch, jax_x64):
        import jax

        from simreturn.simulator.simulate_segmented import simulate_batch_segmented_jax

        ctx, meta = ctx_glitch
        th = np.tile(_fiducial_theta(meta, ctx), (4, 1))
        bad_mask = np.zeros((4, ctx.glitch_n_max), dtype=bool)     # segment axis missing
        bad_params = np.zeros((4, ctx.glitch_n_max, 4))
        with pytest.raises(ValueError, match="segment axis is mandatory"):
            simulate_batch_segmented_jax(
                jax.random.PRNGKey(0), th, ctx, glitch_inputs=(bad_mask, bad_params)
            )


class TestGuards:
    def test_models_on_the_wrong_grid_are_refused(self, models, jax_x64):
        """A model built on the COARSE grid would move the spline's top edge knot
        from 0.02899 Hz to f_rep[-1] = 0.02852 Hz: a silent ~1% PSD change."""
        from simreturn.cli.common import materialise_metadata
        from simreturn.simulator.simulate_segmented import (
            build_segmented_simulator_context,
        )
        from simreturn.simulator.templates import make_noise_signal_models_on_grid

        meta = materialise_metadata(_base_cfg())
        cg_models = make_noise_signal_models_on_grid(
            meta, meta.freq.coarse_freqs(), orbits_root=ORBITS_ROOT
        )
        with pytest.raises(ValueError, match="edge knots are pinned"):
            build_segmented_simulator_context(cg_models, meta)

    def test_single_channel_is_refused(self, models):
        from dataclasses import replace

        from simreturn.cli.common import materialise_metadata
        from simreturn.simulator.simulate_segmented import (
            build_segmented_simulator_context,
        )

        meta = replace(materialise_metadata(_base_cfg()), channels="X")
        with pytest.raises(NotImplementedError, match="multi-channel"):
            build_segmented_simulator_context(models, meta)

    def test_block_count_mismatch_is_refused(self, models):
        """A schema with n_block level params but a config asking for another."""
        from dataclasses import replace

        from simreturn.cli.common import materialise_metadata
        from simreturn.core.metadata import SegmentConfig
        from simreturn.simulator.simulate_segmented import (
            build_segmented_simulator_context,
        )

        meta = materialise_metadata(_base_cfg())
        # 35 = 7 x 5 is also a valid nesting, so this passes SegmentConfig but
        # leaves the schema with 5 level params against 7 blocks.
        meta = replace(meta, segments=SegmentConfig(n_seg=35, n_block=7))
        with pytest.raises(ValueError, match="per-block OMS level"):
            build_segmented_simulator_context(models, meta)
