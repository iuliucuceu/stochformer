"""Route alpha, gate G9. `@pytest.mark.backgrounds` for the parts needing models.

The kernel and grid algebra is exact and needs no physics, so most of this file
is CPU-fast and checks the closed forms against brute force. The two classes
that build real `backgrounds` covariances carry the mark.

Each test names the silent failure it catches; see `route_alpha.py`'s module
note for the measurements behind them.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.simulator.route_alpha import (
    SEVEN,
    RouteAlphaGrid,
    dirichlet_complex,
    dirichlet_power,
    inter_bin_correlation_floor,
    inter_chunk_leakage,
    leakage_kernels,
    leaked_mean,
    leaked_pseudo,
    pseudo_kernel,
)

T_CHUNK = 28800.0
N_CHUNK = 1838


def _grid(k_lo=2, k_hi=835, n_chunk=N_CHUNK, n_seg=35, n_blk=5):
    return RouteAlphaGrid(
        t_chunk=T_CHUNK, n_chunk=n_chunk, n_seg=n_seg,
        n_block_groups=n_blk, k_lo=k_lo, k_hi=k_hi,
    )


# ---------------------------------------------------------------------------


class TestGridArithmetic:
    def test_the_pinned_constants(self):
        g = _grid()
        assert g.seg_per_block == 7
        assert g.n_block == 7 * N_CHUNK == 12866
        assert g.n_seg * g.n_chunk == 64330
        assert g.dt == pytest.approx(T_CHUNK / 1838)
        # Nyquist must sit ABOVE 1.1 f_max
        assert g.f_nyquist > 1.1 * 2.9e-2

    def test_n_chunk_is_the_smallest_that_works(self):
        """2.2*f_max*T_chunk = 1837.44, and N_block = 7*N_chunk must be integer."""
        assert 2.2 * 2.9e-2 * T_CHUNK == pytest.approx(1837.44)
        assert N_CHUNK == 1838
        assert (7 * N_CHUNK) % 7 == 0 and (35 * N_CHUNK) % 35 == 0

    def test_band_edges_are_bit_identical_to_the_chunk_grid(self):
        """THE hazard: a 1e-14 endpoint shift moves the spline knots and costs a
        typical 67% error in C_total at a random prior draw, while being exactly
        zero at theta = 0 so every fiducial smoke test passes."""
        g = _grid()
        assert 835 / 28800.0 == 5845 / 201600.0, (
            "the float64 identity that makes the truncation safe"
        )
        assert np.array_equal(g.block_freqs[::SEVEN], g.chunk_freqs)

    def test_validate_rejects_a_shifted_grid(self):
        g = _grid()
        fine = g.chunk_freqs.copy()
        fine[-1] *= 1 + 1e-13
        with pytest.raises(ValueError, match="BIT-identical"):
            g.validate(fine)

    def test_validate_rejects_a_wrong_length_grid(self):
        g = _grid()
        with pytest.raises(ValueError, match="bins"):
            g.validate(g.chunk_freqs[:-1])

    def test_validate_rejects_nyquist_inside_the_band(self):
        g = _grid(n_chunk=100)
        with pytest.raises(ValueError, match="Nyquist"):
            g.validate(g.chunk_freqs)

    def test_validate_rejects_a_non_seven_nesting(self):
        g = _grid(n_seg=30, n_blk=5)
        with pytest.raises(ValueError, match="5 x 7"):
            g.validate(g.chunk_freqs)


class TestDirichletKernel:
    def test_closed_form_matches_brute_force(self):
        n_c, n_b = 40, 280
        n = np.arange(n_c)
        for d in (0, 1, 2, 6, 7, 8, 13, 14, 21, 139, 279, 280, 283):
            brute = abs(np.exp(2j * np.pi * d * n / n_b).sum()) ** 2
            assert dirichlet_power(np.array([d]), n_c, n_b)[0] == pytest.approx(
                brute, rel=1e-12, abs=1e-9
            ), f"delta={d}"

    def test_it_is_exactly_zero_on_the_coarse_lattice(self):
        """A chunk-grid frequency is a Dirichlet null of every OTHER chunk-grid
        frequency. That is what makes the kernel interpolating rather than merely
        diagonal-dominant, and it is why DC and Nyquist cannot leak into the band."""
        n_c, n_b = 40, 280
        d = np.array([7, 14, 21, -7, -14, 273])
        assert np.allclose(dirichlet_power(d, n_c, n_b), 0.0, atol=1e-18)

    def test_the_peak_is_n_chunk_squared(self):
        assert dirichlet_power(np.array([0]), 40, 280)[0] == 1600.0


class TestPseudoCovarianceKernel:
    """The improper (non-circular) term: G9's VARIANCE companion to the leakage.

    Production draws proper `CN` amplitudes per fine bin, so its pseudo-
    covariance is identically zero. A windowed real time series' is not, and the
    difference is invisible in the mean and large in the DOF.
    """

    def test_dirichlet_complex_matches_brute_force_including_the_phase(self):
        """`dirichlet_power` only pins the modulus; the pseudo kernel pairs two
        DIFFERENT arguments, so a wrong phase convention would survive every
        existing test and silently change the sign of the term."""
        n_c, n_b = 40, 280
        n = np.arange(n_c)
        for d in (0, 1, 2, 6, 7, 8, 13, -3, 139, 279, 280, 1234):
            brute = np.exp(2j * np.pi * d * n / n_b).sum()
            got = dirichlet_complex(np.array([d]), n_c, n_b)[0]
            assert got == pytest.approx(brute, rel=1e-11, abs=1e-9), f"delta={d}"

    def test_its_modulus_squared_is_dirichlet_power(self):
        d = np.arange(-300, 300)
        n_c, n_b = 40, 280
        got = np.abs(dirichlet_complex(d, n_c, n_b)) ** 2
        want = dirichlet_power(d, n_c, n_b)
        assert np.allclose(got, want, rtol=1e-10, atol=1e-9 * want.max())

    def test_a_FLAT_spectrum_has_NO_pseudo_covariance(self):
        """The full-circle row sums vanish, which is why the fixed prewhitener
        removes the term entirely. If this ever fails, prewhitening stops being
        a cure and the DOF deficit becomes structural."""
        g = _grid(k_lo=2, k_hi=60, n_chunk=200)
        kp = pseudo_kernel(g, full_band=True)
        scale = np.abs(kp).sum(1).max()
        assert np.abs(kp.sum(1)).max() < 1e-10 * scale, (
            f"row sums {np.abs(kp.sum(1)).max():.3e} against scale {scale:.3e}")

    def test_the_in_band_kernel_does_not_vanish_at_the_bottom(self):
        """The in-band restriction is where the effect lives: the sum no longer
        cancels because the out-of-band columns are missing, and the residue is
        largest at the smallest `k`, i.e. nearest DC."""
        g = _grid(k_lo=2, k_hi=60, n_chunk=200)
        kp = pseudo_kernel(g, full_band=False)
        r = np.abs(kp.sum(1))
        assert r[0] == r.max(), "the residue should peak at the bottom bin"
        assert r[0] > 5.0 * r[-1], f"bottom {r[0]:.3e} vs top {r[-1]:.3e}"

    def test_leaked_pseudo_is_symmetric_in_the_channel_indices(self):
        """`P = sum_m Kp (C + C^T)` is symmetric (NOT Hermitian) by construction;
        a Hermitian result would mean the conjugation was applied twice."""
        g = _grid(k_lo=2, k_hi=20, n_chunk=100)
        rng = np.random.default_rng(0)
        A = rng.normal(size=(g.n_block_bins, 3, 3)) + 1j * rng.normal(
            size=(g.n_block_bins, 3, 3))
        C = np.einsum("mij,mkj->mik", A, np.conjugate(A))     # Hermitian PSD
        P = leaked_pseudo(pseudo_kernel(g), C)
        assert np.allclose(P, np.swapaxes(P, -1, -2), rtol=1e-12, atol=0.0)

    def test_it_vanishes_for_a_flat_spectrum_on_the_full_band(self):
        g = _grid(k_lo=2, k_hi=60, n_chunk=200)
        kp = pseudo_kernel(g, full_band=True)
        C = np.broadcast_to(np.eye(3, dtype=np.complex128),
                            (kp.shape[1], 3, 3)).copy()
        P = leaked_pseudo(kp, C)
        assert np.abs(P).max() < 1e-10


class TestLeakageKernels:
    @pytest.fixture(scope="class")
    def kernels(self):
        """FULL-BAND kernel: the setting in which Parseval holds."""
        g = _grid(k_lo=2, k_hi=60, n_chunk=200)
        return g, *leakage_kernels(g, full_band=True)

    def test_shapes(self, kernels):
        g, kp, km = kernels
        assert kp.shape == km.shape == (g.k_hi - g.k_lo + 1, g.n_block // 2 - 1)

    def test_the_in_band_kernel_has_the_in_band_columns(self):
        g = _grid(k_lo=2, k_hi=60, n_chunk=200)
        kp, km = leakage_kernels(g, full_band=False)
        assert kp.shape == km.shape == (g.k_hi - g.k_lo + 1, g.n_block_bins)

    def test_row_sums_of_the_COMBINED_kernel_are_exactly_one(self, kernels):
        """Parseval. A single-kernel formula is 2.5% low at the
        bottom of the band, which would read as a real leakage deficit."""
        _, kp, km = kernels
        tot = kp.sum(1) + km.sum(1)
        assert np.abs(tot - 1.0).max() < 1e-10, f"max dev {np.abs(tot-1).max():.3e}"

    def test_k_plus_alone_is_NOT_row_stochastic(self, kernels):
        """The reason both kernels are kept."""
        _, kp, _ = kernels
        assert kp.sum(1).min() < 0.999, (
            "K+ row sums look stochastic; the K- term would then be missing"
        )

    def test_the_self_weight_is_one_seventh(self, kernels):
        """The full-band columns start at m = 1, so the self column is 7k - 1."""
        g, kp, _ = kernels
        k = np.arange(g.k_lo, g.k_hi + 1)
        sw = kp[np.arange(k.size), SEVEN * k - 1]
        assert np.allclose(sw, 1.0 / SEVEN, rtol=1e-9)

    def test_the_kernels_are_theta_independent(self, kernels):
        """They depend on the grids and the window only; C carries every
        parameter. Rebuilding must give the identical matrix."""
        g, kp, km = kernels
        kp2, km2 = leakage_kernels(g, full_band=True)
        assert np.array_equal(kp, kp2) and np.array_equal(km, km2)

    def test_a_flat_spectrum_leaks_to_itself(self, kernels):
        """Row-stochasticity in action: a constant C over the FULL circle must
        come back unchanged. This identity does NOT hold for the in-band kernel,
        and expecting it to would be asserting the band edge away."""
        g, kp, km = kernels
        C = np.broadcast_to(np.eye(3, dtype=np.complex128),
                            (kp.shape[1], 3, 3)).copy()
        out = leaked_mean(kp, km, C)
        assert np.abs(out - np.eye(3)).max() < 1e-9

    def test_the_in_band_kernel_LOSES_weight_at_the_band_edges(self):
        """The band-edge truncation term: real, and largest exactly where the
        leakage under test lives, so it is reported separately."""
        from simreturn.simulator.route_alpha import band_edge_truncation

        g = _grid(k_lo=2, k_hi=60, n_chunk=200)
        d = band_edge_truncation(g)
        assert np.all(d["weight_lost"] >= -1e-12)
        assert d["max_lost"] > d["median_lost"], "the loss is not edge-concentrated"
        edge = max(d["weight_lost"][0], d["weight_lost"][-1])
        assert edge > np.median(d["weight_lost"])

    def test_the_transpose_term_matters_for_the_imaginary_part(self, kernels):
        """E[P] = K+ C + K- C^T. Dropping K- leaves Im wrong; a Hermitian,
        positive-definite result comes out either way, so nothing else fires."""
        g, kp, km = kernels
        n_m = kp.shape[1]
        rng = np.random.default_rng(0)
        A = rng.normal(size=(n_m, 3, 3)) + 1j * rng.normal(size=(n_m, 3, 3))
        C = A @ np.conjugate(np.swapaxes(A, -1, -2)) + 3 * np.eye(3)
        both = leaked_mean(kp, km, C)
        plus_only = np.einsum("km,mij->kij", kp, C)
        assert np.abs(both.imag - plus_only.imag).max() > 0
        # and the combined form preserves hermiticity
        assert np.abs(both - np.conjugate(np.swapaxes(both, -1, -2))).max() < 1e-9

    def test_leaked_mean_is_linear_in_C(self, kernels):
        """The claim that makes K a reusable precomputed operator."""
        g, kp, km = kernels
        n_m = kp.shape[1]
        rng = np.random.default_rng(1)
        C1 = rng.normal(size=(n_m, 3, 3)) + 0j
        C2 = rng.normal(size=(n_m, 3, 3)) + 0j
        a, b = 2.5, -0.75
        lhs = leaked_mean(kp, km, a * C1 + b * C2)
        rhs = a * leaked_mean(kp, km, C1) + b * leaked_mean(kp, km, C2)
        assert np.abs(lhs - rhs).max() < 1e-9


class TestInterChunkAndCorrelation:
    def test_the_inter_bin_floor_is_one_over_n_chunk_squared(self):
        """Exact, k- and dk-independent, and NOT reducible by synthesising DC or
        Nyquist. G9's |rho| <= 1e-5 gate must therefore be analytic: resolving
        1e-5 by Monte Carlo needs ~1e10 chunk draws."""
        assert inter_bin_correlation_floor(1838) == pytest.approx(2.9598e-07, rel=1e-3)
        assert inter_bin_correlation_floor(1840) == pytest.approx(2.9537e-07, rel=1e-3)

    def test_the_g9_rho_gate_is_met_at_the_production_chunk_length(self):
        assert inter_bin_correlation_floor(N_CHUNK) < 1e-5

    def test_off_bin_weight_is_reported_and_row_sums_hold(self):
        g = _grid(k_lo=2, k_hi=60, n_chunk=200)
        d = inter_chunk_leakage(g)
        assert d["max_full_row_sum_dev"] < 1e-10
        assert np.all(d["row_sum_in_band"] <= 1.0 + 1e-12)
        assert np.allclose(d["self_weight"], 1.0 / SEVEN, rtol=1e-9)
        assert np.all(d["off_bin_weight"] > 0)


# ---------------------------------------------------------------------------
# the parts that need real physics
# ---------------------------------------------------------------------------

@pytest.mark.backgrounds
class TestAgainstProduction:
    @pytest.fixture(scope="class")
    def env(self):
        import jax
        import yaml

        jax.config.update("jax_enable_x64", True)
        from simreturn.cli.common import materialise_metadata
        from simreturn.simulator.route_alpha import build_route_alpha_grid
        from simreturn.simulator.simulate_segmented import (
            build_segmented_simulator_context,
        )
        from simreturn.simulator.templates import (
            make_noise_signal_models,
            make_noise_signal_models_on_grid,
        )

        cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
        cfg["glitch"].update(rate_hz=0.0, n_max=0, family=None)
        meta = materialise_metadata(cfg)
        models = make_noise_signal_models(meta, orbits_root="tests/fixtures/orbits")
        ctx = build_segmented_simulator_context(models, meta)
        grid = build_route_alpha_grid(meta)
        block_models = make_noise_signal_models_on_grid(
            meta, grid.block_freqs, orbits_root="tests/fixtures/orbits",
        )
        return dict(meta=meta, models=models, ctx=ctx, grid=grid,
                    block_models=block_models)

    def test_the_grid_validates_against_the_real_partition(self, env):
        env["grid"].validate(np.asarray(env["ctx"].partition.fine_freqs))
        assert env["grid"].n_chunk == N_CHUNK
        assert env["grid"].n_block_bins == 7 * 833 + 1 == 5832

    def _C(self, models, meta, theta):
        from simreturn.simulator.noise import schema_to_bg_noise_thetas

        _, tho, tht = schema_to_bg_noise_thetas(meta.schema, theta, jax_mode=False)
        return (np.asarray(models.noise_oms.compute_covariances(np.asarray(tho)))
                + np.asarray(models.noise_tm.compute_covariances(np.asarray(tht))))

    def test_the_block_grid_model_is_the_SAME_model_at_a_RANDOM_theta(self, env):
        """The knot hazard. At theta_spline = 0 the spline is flat and knot
        placement is irrelevant, so this MUST be checked at a random draw: the
        naive full-block-grid build is exactly 0.000e+00 wrong at theta = 0 and
        a typical 67% wrong at a prior draw."""
        from simreturn.core.priors import sample_prior

        meta = env["meta"]
        theta = np.asarray(sample_prior(meta.schema, 1, np.random.default_rng(7))[0])
        C_chunk = self._C(env["models"], meta, theta)
        C_block = self._C(env["block_models"], meta, theta)
        sub = C_block[::SEVEN]
        assert sub.shape == C_chunk.shape
        scale = np.maximum(np.abs(sub), np.abs(C_chunk))
        rel = np.abs(sub - C_chunk) / np.where(scale == 0.0, 1.0, scale)
        assert rel.max() < 1e-12, (
            f"the block-grid model differs from production by {rel.max():.3e} at a "
            "random theta: the spline knots have moved"
        )

    def test_the_knots_are_bit_identical(self, env):
        for comp in ("oms", "tm"):
            a = getattr(env["models"], f"noise_{comp}")
            b = getattr(env["block_models"], f"noise_{comp}")
            for attr in ("x_min", "x_max"):
                if hasattr(a, attr) and hasattr(b, attr):
                    assert getattr(a, attr) == getattr(b, attr), f"{comp}.{attr}"

    def test_leakage_bias_is_computable_and_bounded(self, env):
        from simreturn.core.priors import sample_prior
        from simreturn.simulator.route_alpha import leakage_bias

        meta = env["meta"]
        theta = np.asarray(sample_prior(meta.schema, 1, np.random.default_rng(3))[0])
        C_block = self._C(env["block_models"], meta, theta)
        out = leakage_bias(meta, env["ctx"], C_block, env["grid"])
        assert np.isfinite(out["bias_trace"]).all()
        assert out["bias_trace"].shape == (meta.freq.n_cg,)
        # the bias must be LARGEST at the bottom of the band, where the spectrum
        # is steepest; if it were flat the kernel would not be doing anything
        lo = np.abs(out["bias_trace"][:10]).max()
        hi = np.abs(out["bias_trace"][-10:]).max()
        assert lo > hi, f"leakage bias not concentrated at low f: {lo:.3e} vs {hi:.3e}"

    def test_the_regulariser_matches_production(self, env):
        """It is part of the forward model, not a numerical detail."""
        from simreturn.simulator.route_alpha import _regularise
        from simreturn.simulator.simulate_segmented import (
            SIM_CHOLESKY_ABS_FLOOR,
            SIM_CHOLESKY_REG_EPS,
        )

        C = np.broadcast_to(np.eye(3, dtype=np.complex128) * 1e-40, (4, 3, 3)).copy()
        got = _regularise(C)
        eps = max(3e-40 / 3.0 * SIM_CHOLESKY_REG_EPS, SIM_CHOLESKY_ABS_FLOOR)
        assert np.allclose(np.real(got[0, 0, 0]), 1e-40 + eps, rtol=1e-12)

    # --- the VARIANCE term (G18) -----------------------------------------

    def test_dof_ratio_is_one_on_a_flat_spectrum_except_at_the_band_edge(self, env):
        """No slope, no improperness: the windowed periodogram of white noise IS
        Wishart_{N_j}. The ONE exception is structural and worth pinning rather
        than tolerating: the in-band kernel loses up to 42.8% of its weight in
        the top bin (`band_edge_truncation`), and that deficit varies ACROSS a
        coarse bin, so the spread term picks it up. Everything below the top
        three bins must be 1 to 1e-9."""
        from simreturn.simulator.route_alpha import band_edge_truncation, dof_ratio

        grid, ctx = env["grid"], env["ctx"]
        C = np.broadcast_to(np.eye(3, dtype=np.complex128),
                            (grid.n_block_bins, 3, 3)).copy()
        out = dof_ratio(grid, ctx, C)
        # improperness: a flat spectrum over the FULL circle has none, and what
        # survives here is the LOW band edge alone: 2.7e-2 in the bottom bin,
        # then a 1/k^4 collapse, one single bin above 1e-3 out of 162.
        im = np.abs(out["improper_term"])
        assert int((im > 1e-3).sum()) == 1 and int(np.argmax(im)) == 0
        assert im[0] < 0.05 and im[1:].max() < 1e-3
        # spread: the HIGH band edge, confined to the top three bins
        assert np.allclose(out["spread_term"][:-4], 1.0, atol=1e-9)
        assert out["spread_term"][-1] < 1.02
        lost = band_edge_truncation(grid)["weight_lost"]
        assert lost.max() > 0.1 and int(np.argmax(lost)) == lost.size - 1

    def test_the_prewhitener_is_load_bearing_for_the_DOF_too(self, env):
        """The prewhitener is mandatory for the MEAN (G9a) and equally for the
        VARIANCE: on the raw spectrum the improper term inflates nu/N_j well
        above 1 in the bottom coarse bins, and prewhitening removes it. If this
        ever inverts, `nu == N_j` is false and the reference Wishart is
        overconfident at the bottom of the band."""
        from simreturn.core.priors import sample_prior
        from simreturn.simulator.route_alpha import (
            block_grid_total_covariance,
            build_prewhitener,
            dof_ratio,
        )

        meta, ctx, grid, bm = env["meta"], env["ctx"], env["grid"], env["block_models"]
        theta = np.asarray(sample_prior(meta.schema, 1, np.random.default_rng(3)))[0]
        C = block_grid_total_covariance(meta, ctx, bm, theta, block=0)
        th_ref = np.asarray(meta.schema.denormalize(np.zeros(meta.schema.theta_dim)))
        H = build_prewhitener(block_grid_total_covariance(meta, ctx, bm, th_ref, block=0))

        raw = dof_ratio(grid, ctx, C)
        pw = dof_ratio(grid, ctx, C, prewhitener=H)
        assert raw["improper_term"][0] > 0.5, raw["improper_term"][0]
        assert raw["n_bins_over_10pct"] > 50, raw["n_bins_over_10pct"]
        assert pw["max_dof_ratio"] < 1.10, pw["max_dof_ratio"]
        assert pw["n_bins_over_10pct"] == 0
        # what SURVIVES prewhitening is the band edge, not the slope: it lands
        # within a factor of two of the flat-spectrum residue of the test above
        flat = np.broadcast_to(np.eye(3, dtype=np.complex128),
                               (grid.n_block_bins, 3, 3)).copy()
        edge = dof_ratio(grid, ctx, flat)["improper_term"][0]
        assert 0.5 * edge < pw["improper_term"][0] < 2.0 * edge
        # and the spread term, which production shares, survives prewhitening
        assert pw["spread_term"].max() > 1.0


@pytest.mark.backgrounds
class TestTimeDomainRoundTrip:
    """The synthesis convention, checked end to end against C."""

    @pytest.fixture(scope="class")
    def env(self):
        import jax
        import yaml

        jax.config.update("jax_enable_x64", True)
        from simreturn.cli.common import materialise_metadata
        from simreturn.simulator.route_alpha import build_route_alpha_grid
        from simreturn.simulator.simulate_segmented import (
            build_segmented_simulator_context,
        )
        from simreturn.simulator.templates import make_noise_signal_models

        cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
        cfg["glitch"].update(rate_hz=0.0, n_max=0, family=None)
        meta = materialise_metadata(cfg)
        models = make_noise_signal_models(meta, orbits_root="tests/fixtures/orbits")
        return dict(meta=meta,
                    ctx=build_segmented_simulator_context(models, meta),
                    grid=build_route_alpha_grid(meta))

    def test_a_flat_spectrum_round_trips_to_itself(self, env):
        """Pins the normalisation with no physics in the way: synthesise from a
        KNOWN flat C, chunk-FFT it back, and require E|z|^2 / C = 1. A factor 2
        or a factor dt here is frequency-independent and would read as a uniform
        leakage excess."""
        from simreturn.simulator.route_alpha import chunk_amplitudes, synthesise_block

        grid = env["grid"]
        C = np.broadcast_to(np.eye(3, dtype=np.complex128),
                            (grid.n_block_bins, 3, 3)).copy()
        rng = np.random.default_rng(0)
        acc = np.zeros((3, grid.k_hi - grid.k_lo + 1))
        n_draw, n_ch = 40, 0
        for _ in range(n_draw):
            z = chunk_amplitudes(synthesise_block(rng, C, grid), grid)
            acc += np.abs(z).sum(0) ** 0 * (np.abs(z) ** 2).sum(0)
            n_ch += z.shape[0]
        ratio = acc / n_ch
        # flat C => every bin has the same expectation; average over the band
        m = ratio.mean()
        err = ratio.std() / np.sqrt(ratio.size)
        assert abs(m - 1.0) < 6 * err + 0.01, f"E|z|^2/C = {m:.5f} +- {err:.5f}"

    def test_synthesised_series_is_real_and_finite(self, env):
        from simreturn.simulator.route_alpha import synthesise_block

        grid = env["grid"]
        C = np.broadcast_to(np.eye(3, dtype=np.complex128),
                            (grid.n_block_bins, 3, 3)).copy()
        x = synthesise_block(np.random.default_rng(1), C, grid)
        assert x.shape == (3, grid.n_block) and x.dtype == np.float64
        assert np.isfinite(x).all()

    def test_out_of_band_power_is_exactly_zero(self, env):
        """DC and Nyquist are never populated, and every in-band chunk bin sits
        at a Dirichlet null of both, so they cannot enter the analysis."""
        from simreturn.simulator.route_alpha import synthesise_block

        grid = env["grid"]
        C = np.broadcast_to(np.eye(3, dtype=np.complex128),
                            (grid.n_block_bins, 3, 3)).copy()
        x = synthesise_block(np.random.default_rng(2), C, grid)
        X = np.fft.rfft(x, axis=-1)
        assert np.abs(X[:, 0]).max() < 1e-6 * np.abs(X).max()
        assert np.abs(X[:, -1]).max() < 1e-6 * np.abs(X).max()

    def test_chunking_gives_seven_chunks_per_block(self, env):
        from simreturn.simulator.route_alpha import chunk_amplitudes, synthesise_block

        grid = env["grid"]
        C = np.broadcast_to(np.eye(3, dtype=np.complex128),
                            (grid.n_block_bins, 3, 3)).copy()
        z = chunk_amplitudes(synthesise_block(np.random.default_rng(3), C, grid), grid)
        assert z.shape == (SEVEN, 3, grid.k_hi - grid.k_lo + 1)

    def test_coarse_graining_uses_the_production_partition(self, env):
        """56 of 162 bins have N_j = 1 where mean, sum and width-weighted mean
        coincide, so a low-band check cannot tell them apart."""
        from simreturn.simulator.route_alpha import (
            chunk_amplitudes,
            coarse_grain_amplitudes,
            synthesise_block,
        )

        grid, ctx = env["grid"], env["ctx"]
        C = np.broadcast_to(np.eye(3, dtype=np.complex128),
                            (grid.n_block_bins, 3, 3)).copy()
        z = chunk_amplitudes(synthesise_block(np.random.default_rng(4), C, grid), grid)
        S = coarse_grain_amplitudes(z, ctx)
        assert S.shape == (SEVEN, env["meta"].freq.n_cg, 3, 3)
        # a MEAN, so a flat unit spectrum stays order 1 at every N_j
        d = np.real(np.einsum("cjii->cj", S)) / 3.0
        assert 0.2 < d.mean() < 5.0, f"coarse-grained level {d.mean():.3f}"
