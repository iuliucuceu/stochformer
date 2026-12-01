"""Truncated-Gaussian priors and the per-block noise-level group (theta = 27).

The design decision this file pins down: a `prior="normal"` spec keeps
`low`/`high` as its HARD support (the truncation), so

  - `schema.normalize` stays ONE affine map to [-1, 1] for every coordinate
    (`inference/log_prob.py`'s Jacobian and `guided_flow`'s [-1, 1] clipping
    both depend on that), and
  - every box-consuming caller (eryn bounds, corner ranges, theta-marginal
    checks) keeps working unchanged,

while `sample_prior` / `prior_log_prob` / `unit_cube_to_theta` carry the actual
Gaussian shape. Truncation at 5 sigma costs 5.7e-7 of the mass.

The load-bearing risk being guarded is that the REFERENCE would sample a
uniform box over the truncation range: the block levels' prior sd (0.2) is a
tenth of that box's half-width, so the mistake would be invisible in a
posterior plot and fatal to SBC.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from simreturn.core.parameters import (
    BLOCK_LEVEL_GROUP,
    ParameterSchema,
    ParameterSpec,
    block_level_indices,
    cosmo_group,
    default_schema,
    normal_spec,
    warped_log_knots_hz,
    with_block_level_group,
    with_cosmo_group,
)
from simreturn.core.priors import (
    has_non_uniform_prior,
    prior_bounds_array,
    prior_log_prob,
    sample_prior,
    unit_cube_to_theta,
)


SIGMA = 0.2
N_BLOCK = 5


@pytest.fixture(scope="module")
def schema27() -> ParameterSchema:
    """The locked theta = 27 schema: 3 galaxy + 6 OMS + 6 TM + 2 cosmo + 10 levels."""
    base = default_schema(noise_kind="spline", n_spline_oms=6, n_spline_tm=6)
    base = with_cosmo_group(base, cosmo_group())
    return with_block_level_group(base, n_block=N_BLOCK, sigma=SIGMA)


# ---------------------------------------------------------------------------


class TestNormalSpec:
    def test_bounds_are_the_truncation(self):
        s = normal_spec("d", "g", loc=0.0, scale=SIGMA, truncate_sigma=5.0)
        assert s.low == pytest.approx(-5 * SIGMA)
        assert s.high == pytest.approx(+5 * SIGMA)
        assert s.truncation_sigma == pytest.approx(5.0)

    def test_loc_scale_required_and_exclusive(self):
        with pytest.raises(ValueError, match="requires loc and scale"):
            ParameterSpec("d", "g", low=-1.0, high=1.0, prior="normal")
        with pytest.raises(ValueError, match="only meaningful for"):
            ParameterSpec("d", "g", low=-1.0, high=1.0, prior="uniform", loc=0.0, scale=1.0)

    def test_rejects_loc_outside_bounds(self):
        with pytest.raises(ValueError, match="must lie strictly inside"):
            ParameterSpec("d", "g", low=0.1, high=1.0, prior="normal", loc=0.0, scale=0.2)


class TestSchema27:
    def test_shape_and_group_order(self, schema27):
        assert schema27.theta_dim == 27
        assert schema27.groups == (
            "galactic",
            "inst_oms_spline",
            "inst_tm_spline",
            "cosmo",
            f"{BLOCK_LEVEL_GROUP}_oms",
            f"{BLOCK_LEVEL_GROUP}_tm",
        )

    def test_block_levels_are_appended_and_contiguous(self, schema27):
        oms = block_level_indices(schema27, "oms")
        tm = block_level_indices(schema27, "tm")
        assert oms == (17, 18, 19, 20, 21)
        assert tm == (22, 23, 24, 25, 26)
        assert [schema27.specs[i].name for i in oms] == [f"d_oms_blk{b}" for b in range(5)]

    def test_base_15_schema_is_a_prefix(self, schema27):
        """Appending must not disturb the theta = 15 base layout."""
        base = with_cosmo_group(
            default_schema(noise_kind="spline", n_spline_oms=6, n_spline_tm=6),
            cosmo_group(),
        )
        assert schema27.names[: base.theta_dim] == base.names

    def test_block_levels_are_normal_others_are_not(self, schema27):
        level_idx = set(block_level_indices(schema27, "oms")) | set(
            block_level_indices(schema27, "tm")
        )
        for i, spec in enumerate(schema27.specs):
            assert (spec.prior == "normal") is (i in level_idx)
            if spec.prior == "normal":
                assert spec.loc == 0.0 and spec.scale == pytest.approx(SIGMA)

    def test_json_roundtrip_preserves_loc_scale(self, schema27):
        rt = ParameterSchema.from_json(schema27.to_json())
        assert rt == schema27

    def test_legacy_schema_json_has_no_new_keys(self):
        """A pre-existing metadata.json must round-trip to the same dict."""
        legacy = with_cosmo_group(default_schema(), cosmo_group())
        d = legacy.to_dict()
        assert all("loc" not in e and "scale" not in e for e in d["specs"])
        assert ParameterSchema.from_dict(d) == legacy


class TestPriorSampling:
    def test_marginal_is_the_truncated_gaussian(self, schema27):
        rng = np.random.default_rng(0)
        th = sample_prior(schema27, 200_000, rng).astype(np.float64)
        for i in block_level_indices(schema27, "oms"):
            col = th[:, i]
            assert col.mean() == pytest.approx(0.0, abs=4e-3)
            assert col.std() == pytest.approx(SIGMA, rel=0.01)
            assert np.all(np.abs(col) <= 5 * SIGMA + 1e-12)
            # A uniform box over the same support would have sd 5*sigma/sqrt(3)
            # = 0.577; make sure we are nowhere near that.
            assert col.std() < 0.3

    def test_uniform_columns_are_untouched(self, schema27):
        rng = np.random.default_rng(1)
        th = sample_prior(schema27, 100_000, rng).astype(np.float64)
        i = schema27.index_of("c_oms_0")
        spec = schema27.specs[i]
        assert th[:, i].min() == pytest.approx(spec.low, abs=1e-3)
        assert th[:, i].max() == pytest.approx(spec.high, abs=1e-3)
        assert th[:, i].std() == pytest.approx((spec.high - spec.low) / np.sqrt(12), rel=0.02)

    def test_stream_length_is_deterministic_in_n(self, schema27):
        """The resume / never-repeat contracts need exactly one draw per value.

        Two RNGs seeded identically must produce the same theta whether or not
        another schema's worth of draws happened in between, i.e. the sampler
        must not consume a value-dependent number of variates (which rejection
        sampling would).
        """
        a = sample_prior(schema27, 512, np.random.default_rng(7))
        b = sample_prior(schema27, 512, np.random.default_rng(7))
        assert np.array_equal(a, b)
        rng = np.random.default_rng(7)
        _ = sample_prior(schema27, 512, rng)
        c = sample_prior(schema27, 512, rng)
        assert not np.array_equal(a, c)          # the stream really advanced
        rng2 = np.random.default_rng(7)
        _ = sample_prior(schema27, 512, rng2)
        assert np.array_equal(c, sample_prior(schema27, 512, rng2))

    def test_legacy_schema_draws_are_bit_identical(self):
        """No regression for any schema without block levels: same seed, same bytes."""
        legacy = with_cosmo_group(default_schema(), cosmo_group())
        rng = np.random.default_rng(3)
        got = sample_prior(legacy, 1000, rng)
        rng_ref = np.random.default_rng(3)
        want = np.empty_like(got)
        for j, s in enumerate(legacy.specs):
            want[:, j] = rng_ref.uniform(s.low, s.high, size=1000)
        assert np.array_equal(got, want)


class TestPriorLogProb:
    def test_normal_density_shape(self, schema27):
        i = schema27.index_of("d_tm_blk2")
        base = np.zeros((3, schema27.theta_dim), dtype=np.float64)
        for k, s in enumerate(schema27.specs):
            base[:, k] = s.loc if s.prior == "normal" else 0.5 * (s.low + s.high)
        shifted = base.copy()
        shifted[1, i] = SIGMA           # 1 sigma
        shifted[2, i] = 2.0 * SIGMA     # 2 sigma
        lp = prior_log_prob(schema27, shifted)
        assert lp[0] - lp[1] == pytest.approx(0.5, abs=1e-9)   # 0.5*(1^2-0^2)
        assert lp[0] - lp[2] == pytest.approx(2.0, abs=1e-9)   # 0.5*(2^2-0^2)

    def test_normalised_over_the_truncation(self, schema27):
        """The joint prior must integrate to 1: check the one non-flat factor.

        Marginalise the schema down to the single normal column by holding the
        others fixed: `exp(log p)` then differs from the truncated-normal
        density only by the (constant) product of the uniform factors, which we
        divide out analytically. Riemann-integrating that over [low, high] must
        give exactly 1.
        """
        i = schema27.index_of("d_oms_blk0")
        spec = schema27.specs[i]
        grid = np.linspace(spec.low, spec.high, 200_001)
        th = np.zeros((grid.size, schema27.theta_dim))
        for k, s in enumerate(schema27.specs):
            th[:, k] = s.loc if s.prior == "normal" else 0.5 * (s.low + s.high)
        th[:, i] = grid

        log_uniform_const = sum(
            -np.log(s.high - s.low) for s in schema27.specs if s.prior != "normal"
        )
        n_other_normal = sum(
            1 for k, s in enumerate(schema27.specs) if s.prior == "normal" and k != i
        )
        from scipy.special import ndtr

        log_peak = -np.log(spec.scale) - 0.5 * np.log(2 * np.pi) - np.log(
            ndtr(5.0) - ndtr(-5.0)
        )
        density = np.exp(
            prior_log_prob(schema27, th) - log_uniform_const - n_other_normal * log_peak
        )
        # `np.trapz` was removed in NumPy 2 and `np.trapezoid` does not exist
        # in the 1.26 of the simformer env; the suite spans both.
        trapezoid = getattr(np, "trapezoid", None) or np.trapz
        assert trapezoid(density, grid) == pytest.approx(1.0, rel=1e-9)

    def test_minus_inf_outside_truncation(self, schema27):
        th = np.zeros((1, schema27.theta_dim))
        for k, s in enumerate(schema27.specs):
            th[0, k] = s.loc if s.prior == "normal" else 0.5 * (s.low + s.high)
        th[0, schema27.index_of("d_oms_blk1")] = 5.5 * SIGMA
        assert prior_log_prob(schema27, th)[0] == -np.inf

    def test_consistent_with_the_sampler(self, schema27):
        """Sampler and density agree: the prerequisite for SBC to mean anything.

        Compared as EXPECTED COUNTS per bin (exact CDF differences, not the
        density at the bin centre, which carries an O(h^2 p''/p) curvature bias
        that is 2% in the tail bins here) against a Poisson tolerance.
        """
        from scipy.special import ndtr

        i = schema27.index_of("d_tm_blk4")
        n = 400_000
        rng = np.random.default_rng(11)
        draws = sample_prior(schema27, n, rng)[:, i].astype(np.float64)
        edges = np.linspace(-3 * SIGMA, 3 * SIGMA, 25)
        obs, _ = np.histogram(draws, bins=edges)
        norm = ndtr(5.0) - ndtr(-5.0)
        p_bin = np.diff(ndtr(edges / SIGMA)) / norm
        exp = n * p_bin
        # |obs - exp| / sqrt(exp) is ~N(0,1) per bin; 4.5 sigma over 24 bins is
        # a ~1e-4 false-alarm rate, so this is a real check, not a rubber stamp.
        assert np.max(np.abs(obs - exp) / np.sqrt(exp)) < 4.5
        assert obs.sum() == pytest.approx(n * p_bin.sum(), rel=0.01)


class TestPriorTransformAndBounds:
    def test_unit_cube_transform_matches_the_sampler(self, schema27):
        """The nested-sampling prior transform must be the same distribution."""
        rng = np.random.default_rng(5)
        u = rng.uniform(size=(200_000, schema27.theta_dim))
        th = unit_cube_to_theta(schema27, u)
        i = schema27.index_of("d_oms_blk3")
        assert th[:, i].mean() == pytest.approx(0.0, abs=4e-3)
        assert th[:, i].std() == pytest.approx(SIGMA, rel=0.01)
        j = schema27.index_of("log_Agal")
        spec = schema27.specs[j]
        assert th[:, j].std() == pytest.approx((spec.high - spec.low) / np.sqrt(12), rel=0.02)

    def test_transform_endpoints_hit_the_bounds(self, schema27):
        lo = unit_cube_to_theta(schema27, np.zeros((1, schema27.theta_dim)))[0]
        hi = unit_cube_to_theta(schema27, np.ones((1, schema27.theta_dim)))[0]
        low, high = schema27.prior_low_high()
        assert np.allclose(lo, low)
        assert np.allclose(hi, high)

    def test_bounds_array_is_the_support(self, schema27):
        b = prior_bounds_array(schema27)
        for i in block_level_indices(schema27, "oms"):
            assert b[i, 0] == pytest.approx(-5 * SIGMA)
            assert b[i, 1] == pytest.approx(+5 * SIGMA)

    def test_has_non_uniform_prior_flag(self, schema27):
        assert has_non_uniform_prior(schema27)
        assert not has_non_uniform_prior(default_schema())

    def test_normalize_is_still_affine_to_pm_one(self, schema27):
        """`inference/log_prob.py` and `guided_flow` depend on this."""
        low, high = schema27.prior_low_high()
        assert np.allclose(schema27.normalize(low.astype(np.float32)), -1.0)
        assert np.allclose(schema27.normalize(high.astype(np.float32)), +1.0)
        rng = np.random.default_rng(2)
        th = sample_prior(schema27, 64, rng)
        assert np.allclose(schema27.denormalize(schema27.normalize(th)), th, atol=1e-5)
        assert np.all(np.abs(schema27.normalize(th)) <= 1.0 + 1e-6)


class TestWarpedKnots:
    def test_interior_count_and_monotonicity(self):
        k = warped_log_knots_hz(6.944e-5, 2.9e-2, n_coeffs=6, p=1.4)
        assert len(k) == 4                       # n_coeffs - 2
        assert all(k[i] < k[i + 1] for i in range(3))
        assert 6.944e-5 < k[0] and k[-1] < 2.9e-2

    def test_p_one_is_plain_log_uniform(self):
        full = warped_log_knots_hz(1e-4, 1e-1, n_coeffs=7, p=1.0, interior_only=False)
        assert np.allclose(np.log10(full), np.linspace(-4, -1, 7))

    def test_p_above_one_pushes_knots_down(self):
        flat = np.asarray(warped_log_knots_hz(6.944e-5, 2.9e-2, 6, 1.0))
        warp = np.asarray(warped_log_knots_hz(6.944e-5, 2.9e-2, 6, 1.4))
        assert np.all(warp < flat)

    def test_endpoints_are_pinned_exactly(self):
        full = warped_log_knots_hz(6.944e-5, 2.9e-2, 6, 1.4, interior_only=False)
        assert full[0] == 6.944e-5 and full[-1] == 2.9e-2


class TestNoiseConfigKnots:
    def test_per_component_override_and_fallback(self):
        from simreturn.core.metadata import NoiseConfig

        shared = (1e-4, 3e-4, 1e-3, 5e-3)
        nc = NoiseConfig(n_coeffs=6, knots_hz=shared)
        assert nc.knots_for("oms") == shared and nc.knots_for("tm") == shared
        nc2 = NoiseConfig(n_coeffs=6, knots_hz=shared, knots_hz_tm=(2e-4, 4e-4, 2e-3, 6e-3))
        assert nc2.knots_for("oms") == shared
        assert nc2.knots_for("tm") == (2e-4, 4e-4, 2e-3, 6e-3)

    def test_wrong_knot_count_is_refused(self):
        from simreturn.core.metadata import NoiseConfig

        with pytest.raises(ValueError, match="interior knots but"):
            NoiseConfig(n_coeffs=5, knots_hz=(1e-4, 3e-4, 1e-3, 5e-3))

    def test_json_roundtrip(self):
        from simreturn.core.metadata import NoiseConfig

        nc = NoiseConfig(n_coeffs=6, knots_hz_oms=(1e-4, 3e-4, 1e-3, 5e-3),
                         knots_hz_tm=(2e-4, 4e-4, 2e-3, 6e-3))
        assert NoiseConfig.from_dict(json.loads(json.dumps(nc.to_dict()))) == nc

    def test_legacy_config_roundtrips_without_new_keys_mattering(self):
        from simreturn.core.metadata import NoiseConfig

        legacy = NoiseConfig.from_dict({"kind": "spline", "n_coeffs": 5, "fixed_knots": True})
        assert legacy.knots_for("oms") is None and legacy.knots_for("tm") is None
