"""The per-link schema: the sum-zero gauge and the TM arm restriction.

Two additive refinements of MODEL B (`schema.per_link: spline_offsets`), both
off by default:

  `schema.per_link_gauge: sum_zero`
      theta carries the FIVE orthonormal sum-zero contrasts per component
      instead of six offsets, which removes the exactly-flat offset/knot
      direction (`e_k -> e_k + a` against a uniform `-a` knot shift). The
      common level is then carried by the knots, whose prior is a decade wide
      rather than 20%.

  `schema.per_link_tm_grouping: arm`
      for TM only, theta carries just the two arm-MEAN contrasts. The three
      arm-ANTISYMMETRIC ones are still DRAWN by the simulator and become
      per-sample LATENTS the network marginalises over. The inferred
      coordinate is the mean of the two LOG offsets, i.e. the geometric mean
      of the two MOSA PSDs.

What these tests can falsify:

  - that the two refinements are conservative: at zero contrasts the
    covariance must be the equal-link one, bit for bit, and a legacy config
    must still materialise exactly the schema it did before;
  - that `arm contrasts + latents` reproduces the six-offset model EXACTLY,
    which is the whole claim: the simulator's fidelity is unchanged and only
    the inferred coordinate collapses;
  - that the arm/antisym split is the one the hardware has (arms
    {12,21}, {23,32}, {31,13}) and not the position pairing, which
    `lisaorbits.LINKS` invites and which is wrong by two links;
  - that the simulator cannot SILENTLY fall back to the arm-symmetric point:
    a schema that declares latents refuses a call that does not supply them,
    because that failure would produce a plausible run with a quietly
    different instrument;
  - that the latents survive the shard round trip, since they are not
    recoverable from theta afterwards.

`@pytest.mark.backgrounds` on the covariance tests: they build real
`backgrounds` models and need an orbit file.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import yaml

from simreturn.core.contracts import DatasetShard
from simreturn.core.parameters import (
    PERLINK_ARM_LABELS,
    PERLINK_ARM_OF_LINK,
    PERLINK_ARM_PAIRS,
    PERLINK_MOSAS,
    PERLINK_N_ARM_MEAN,
    PERLINK_SIGMA_LN_PSD,
    default_schema,
    draw_perlink_latents,
    flat_likelihood_directions,
    perlink_contrast_basis,
    perlink_indices,
    perlink_kind,
    perlink_latent_names,
    perlink_link_offsets_matrix,
    perlink_tm_grouping,
    with_perlink_group,
)

CFG = "tests/fixtures/configs/sim/run63.yaml"


def _schema(gauge: str = "none", tm_grouping: str = "link"):
    base = default_schema(n_spline_oms=6, n_spline_tm=6)
    return with_perlink_group(
        base, kind="spline_offsets", gauge=gauge, tm_grouping=tm_grouping
    )


# ---------------------------------------------------------------------------
# The basis
# ---------------------------------------------------------------------------

def test_contrast_basis_is_orthonormal_and_sum_zero():
    B = perlink_contrast_basis()
    assert B.shape == (6, 5)
    assert np.allclose(B.T @ B, np.eye(5), atol=1e-14)
    assert np.allclose(B.sum(axis=0), 0.0, atol=1e-14)


def test_arm_pairing_is_the_hardware_one_not_the_position_one():
    # PERLINK_MOSAS = (12, 23, 31, 13, 21, 32): the arms are {12,21}, {23,32},
    # {31,13}, i.e. index pairs (0,4), (1,5), (2,3). Pairing by POSITION would
    # give (0,3), (1,4), (2,5) and put 12 with 13.
    assert PERLINK_ARM_PAIRS == ((0, 4), (1, 5), (2, 3))
    for a, (k1, k2) in enumerate(PERLINK_ARM_PAIRS):
        assert PERLINK_ARM_OF_LINK[k1] == PERLINK_ARM_OF_LINK[k2] == a


def test_each_named_contrast_lands_on_the_two_links_its_NAME_says():
    """The gap the other guards leave: a permutation of `PERLINK_MOSAS`.

    `perlink_contrast_basis` self-checks orthonormality and sum-zero on every
    call, and both are invariant under ANY permutation of the six links, which
    is exactly what its own docstring warns about ("a silent permutation of two
    links is otherwise invisible"). `test_arm_pairing_...` above hard-codes the
    index pairs, so it too survives a relabelling of `PERLINK_MOSAS`.

    This derives the pairing from the LABEL STRINGS (MOSA "ij" is on
    spacecraft i pointing at j, so its arm partner is "ji") and pins each
    antisymmetric column of B to the two links named in its own label. Under a
    permutation of `PERLINK_MOSAS`, `d23_32` would pick up a nonzero entry on a
    link that is not 23 or 32, and this fails.

    Consistent with `backgrounds.tdi.mosa_order`, which
    `simulator.noise.assert_perlink_mosa_order` pins at use time.
    """
    B = perlink_contrast_basis()
    n_mean = PERLINK_N_ARM_MEAN
    for a, (k_near, k_far) in enumerate(PERLINK_ARM_PAIRS):
        near, far = PERLINK_MOSAS[k_near], PERLINK_MOSAS[k_far]
        assert far == near[::-1], (
            f"arm {a} pairs {near!r} with {far!r}, which are not the two MOSAs "
            f"of one arm; PERLINK_MOSAS or PERLINK_ARM_PAIRS has moved")
        assert PERLINK_ARM_LABELS[a] == f"{near}_{far}", (
            f"arm {a} is labelled {PERLINK_ARM_LABELS[a]!r} but pairs "
            f"({near}, {far})")
        col = B[:, n_mean + a]
        assert col[k_near] == pytest.approx(+1 / np.sqrt(2.0), abs=1e-14)
        assert col[k_far] == pytest.approx(-1 / np.sqrt(2.0), abs=1e-14)
        off = [k for k in range(6) if k not in (k_near, k_far)]
        assert np.allclose(col[off], 0.0, atol=1e-14), (
            f"contrast d{PERLINK_ARM_LABELS[a]} has weight on links "
            f"{[PERLINK_MOSAS[k] for k in off if abs(col[k]) > 1e-14]}, which "
            f"its name does not mention")


def test_basis_blocks_are_arm_symmetric_and_antisymmetric():
    B = perlink_contrast_basis()
    for k1, k2 in PERLINK_ARM_PAIRS:
        for j in range(PERLINK_N_ARM_MEAN):                 # arm-mean columns
            assert B[k1, j] == pytest.approx(B[k2, j], abs=1e-14)
        for j in range(PERLINK_N_ARM_MEAN, 5):              # antisymmetric ones
            assert B[k1, j] == pytest.approx(-B[k2, j], abs=1e-14)


# ---------------------------------------------------------------------------
# Schema shape
# ---------------------------------------------------------------------------

def test_default_is_unchanged():
    s = _schema()
    assert len(perlink_indices(s, "oms")) == len(perlink_indices(s, "tm")) == 6
    assert perlink_kind(s) == "spline_offsets"
    assert perlink_latent_names(s) == ()
    assert s.names[perlink_indices(s, "oms")[0]].startswith("e_")


def test_gauge_drops_one_coordinate_per_component():
    s = _schema(gauge="sum_zero")
    assert len(perlink_indices(s, "oms")) == len(perlink_indices(s, "tm")) == 5
    assert perlink_kind(s) == "spline_offsets_gauged"
    assert perlink_tm_grouping(s) == "link"
    assert perlink_latent_names(s) == ()


def test_arm_grouping_keeps_two_tm_coordinates_and_declares_three_latents():
    s = _schema(gauge="sum_zero", tm_grouping="arm")
    assert len(perlink_indices(s, "oms")) == 5
    assert len(perlink_indices(s, "tm")) == 2
    assert perlink_tm_grouping(s) == "arm"
    assert perlink_latent_names(s) == ("d_tm_12_21", "d_tm_23_32", "d_tm_31_13")


def test_theta_dim_arithmetic_matches_the_section_iv_count():
    # 3 galactic + 6 c_oms + 6 c_tm + 5 u_oms + 2 u_tm = 22, plus 2 cosmo = 24
    # in the shipped configs.
    assert _schema().theta_dim - _schema(
        gauge="sum_zero", tm_grouping="arm").theta_dim == 5


def test_gauge_removes_every_exactly_flat_direction():
    # MODEL B's two flat directions are the whole reason the gauge exists, and
    # the TM cyclic null is arm-antisymmetric so the arm restriction removes it
    # too. A gauged arm schema must have none.
    assert len(flat_likelihood_directions(_schema())) == 2
    assert flat_likelihood_directions(_schema(gauge="sum_zero")) == []
    assert flat_likelihood_directions(
        _schema(gauge="sum_zero", tm_grouping="arm")) == []


def test_the_perlink_group_names_are_unchanged_so_the_dag_still_sees_them():
    # `model/dag.py::_GLOBAL_KNOT_GROUPS` collects by GROUP name; a renamed
    # group would leave the new tokens with no DAG edges at all, silently.
    s = _schema(gauge="sum_zero", tm_grouping="arm")
    assert "perlink_oms" in s.groups and "perlink_tm" in s.groups


def test_arm_grouping_without_the_gauge_is_refused():
    with pytest.raises(ValueError, match="requires gauge='sum_zero'"):
        _schema(tm_grouping="arm")


def test_gauge_is_refused_on_model_a():
    base = default_schema(n_spline_oms=6, n_spline_tm=6)
    with pytest.raises(ValueError, match="only defined for kind"):
        with_perlink_group(base, kind="analytic", gauge="sum_zero")


# ---------------------------------------------------------------------------
# Offsets algebra
# ---------------------------------------------------------------------------

def test_expansion_matrices_split_theta_from_latent():
    s = _schema(gauge="sum_zero", tm_grouping="arm")
    B_th, B_lat = perlink_link_offsets_matrix(s, "tm")
    assert B_th.shape == (6, 2) and B_lat.shape == (6, 3)
    B_oms, lat_oms = perlink_link_offsets_matrix(s, "oms")
    assert B_oms.shape == (6, 5) and lat_oms is None


def test_offsets_sum_to_zero_and_the_latent_carries_only_the_antisym_part():
    from simreturn.simulator.noise import perlink_link_offsets

    s = _schema(gauge="sum_zero", tm_grouping="arm")
    rng = np.random.default_rng(0)
    th = rng.normal(size=s.theta_dim)
    lat = np.array([0.4, -0.3, 0.2])
    e = perlink_link_offsets(s, th, "tm", lat, jax_mode=False)
    e0 = perlink_link_offsets(s, th, "tm", None, jax_mode=False)
    assert e.sum() == pytest.approx(0.0, abs=1e-13)
    for a, (k1, k2) in enumerate(PERLINK_ARM_PAIRS):
        # the arm MEAN is untouched by the latent ...
        assert (e[k1] + e[k2]) / 2 == pytest.approx((e0[k1] + e0[k2]) / 2, abs=1e-13)
        # ... and the half-difference IS the latent (in the orthonormal
        # coordinate, so scaled by 1/sqrt2)
        assert (e[k1] - e[k2]) / 2 == pytest.approx(lat[a] / np.sqrt(2), abs=1e-13)
    # `None` means the arm-symmetric point, exactly
    assert np.allclose(e0[[0, 1, 2]], e0[[4, 5, 3]], atol=1e-14)


def test_zero_contrasts_are_zero_offsets():
    from simreturn.simulator.noise import perlink_link_offsets

    s = _schema(gauge="sum_zero", tm_grouping="arm")
    th = np.zeros(s.theta_dim)
    for comp in ("oms", "tm"):
        e = perlink_link_offsets(s, th, comp, np.zeros(3), jax_mode=False)
        assert np.allclose(e, 0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# The latent draw
# ---------------------------------------------------------------------------

def test_latents_are_drawn_at_the_same_width_as_their_inferred_siblings():
    s = _schema(gauge="sum_zero", tm_grouping="arm")
    lat = draw_perlink_latents(s, np.random.default_rng(3), 40000)
    assert lat.shape == (40000, 3)
    assert lat.std() == pytest.approx(PERLINK_SIGMA_LN_PSD, rel=0.03)
    assert abs(lat.mean()) < 0.02
    sigma = float(s.specs[perlink_indices(s, "tm")[0]].scale)
    assert sigma == pytest.approx(PERLINK_SIGMA_LN_PSD)


def test_no_latents_without_the_arm_grouping():
    for s in (_schema(), _schema(gauge="sum_zero")):
        assert draw_perlink_latents(s, np.random.default_rng(0), 4) is None


def test_latents_are_deterministic_in_the_rng():
    s = _schema(gauge="sum_zero", tm_grouping="arm")
    a = draw_perlink_latents(s, np.random.default_rng(11), 16)
    b = draw_perlink_latents(s, np.random.default_rng(11), 16)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# Shard round trip
# ---------------------------------------------------------------------------

def test_shard_round_trips_the_latents(tmp_path):
    n = 7
    lat = np.random.default_rng(0).normal(size=(n, 3)).astype(np.float32)
    sh = DatasetShard(
        theta=np.zeros((n, 24), dtype=np.float32),
        x=np.zeros((n, 9, 8), dtype=np.float32),
        seed=0, channel="XYZ", p_glitch_applied=0.0, split="test",
        data_layout="matrix9_xyz", perlink_latents=lat,
    )
    p = tmp_path / "t.npz"
    sh.save(p)
    back = DatasetShard.load(p)
    assert back.perlink_latents is not None
    assert np.allclose(back.perlink_latents, lat, atol=0)


def test_shard_without_latents_round_trips_as_none(tmp_path):
    sh = DatasetShard(
        theta=np.zeros((3, 24), dtype=np.float32),
        x=np.zeros((3, 9, 8), dtype=np.float32),
        seed=0, channel="XYZ", p_glitch_applied=0.0, split="test",
        data_layout="matrix9_xyz",
    )
    p = tmp_path / "t.npz"
    sh.save(p)
    assert DatasetShard.load(p).perlink_latents is None


# ---------------------------------------------------------------------------
# The simulator must not default silently
# ---------------------------------------------------------------------------

class _FakeCtx:
    def __init__(self, schema):
        self.schema = schema


def test_simulator_refuses_a_schema_with_latents_and_no_values():
    from simreturn.simulator.simulate import resolve_perlink_latents

    ctx = _FakeCtx(_schema(gauge="sum_zero", tm_grouping="arm"))
    with pytest.raises(ValueError, match="marginalises"):
        resolve_perlink_latents(ctx, None, 4)


def test_simulator_accepts_the_explicit_zero_sentinel_under_any_schema():
    from simreturn.simulator.simulate import resolve_perlink_latents

    arm = _FakeCtx(_schema(gauge="sum_zero", tm_grouping="arm"))
    assert np.asarray(resolve_perlink_latents(arm, "zero", 5)).shape == (5, 3)
    # vacuously true, and therefore harmless, when there are no latents: a
    # diagnostic call site can pass it unconditionally
    legacy = _FakeCtx(_schema())
    assert resolve_perlink_latents(legacy, "zero", 5) is None
    assert resolve_perlink_latents(legacy, None, 5) is None


def test_simulator_refuses_an_array_when_the_schema_declares_none():
    from simreturn.simulator.simulate import resolve_perlink_latents

    legacy = _FakeCtx(_schema())
    with pytest.raises(ValueError, match="declares none"):
        resolve_perlink_latents(legacy, np.zeros((5, 3)), 5)


def test_simulator_refuses_the_wrong_shape():
    from simreturn.simulator.simulate import resolve_perlink_latents

    ctx = _FakeCtx(_schema(gauge="sum_zero", tm_grouping="arm"))
    with pytest.raises(ValueError, match="must be"):
        resolve_perlink_latents(ctx, np.zeros((5, 2)), 5)


# ---------------------------------------------------------------------------
# Covariance equivalence: the load-bearing claim
# ---------------------------------------------------------------------------

@pytest.mark.backgrounds
class TestCovariance:
    """`arm contrasts + latents` must reproduce the six-offset model exactly."""

    @staticmethod
    def _ctx(**schema_kw):
        from simreturn.cli.common import materialise_metadata
        from simreturn.simulator.simulate import build_simulator_context
        from simreturn.simulator.templates import make_noise_signal_models

        cfg = copy.deepcopy(yaml.safe_load(open(CFG)))
        cfg["freq"]["n_cg"] = 32
        # Pin BOTH switches from the test rather than inheriting the run63
        # fixture's, which ships the gauged arm schema: this class compares the
        # gauged model against the ungauged one, so it has to own both sides.
        cfg["schema"]["per_link_gauge"] = "none"
        cfg["schema"]["per_link_tm_grouping"] = "link"
        cfg["schema"].update(schema_kw)
        md = materialise_metadata(cfg)
        models = make_noise_signal_models(md, "tests/fixtures/orbits")
        return md, build_simulator_context(models, md)

    @staticmethod
    def _C(ctx, md, theta, lat=None):
        from simreturn.simulator.noise import compute_total_covariance

        return np.asarray(compute_total_covariance(
            ctx.models, np.asarray(theta, dtype=np.float64),
            ctx.signal_response_ref, ctx.galaxy_psd_ref, md.schema,
            alpha=ctx.galaxy_alpha, fr2=ctx.galaxy_fr2,
            cosmo_f_ref=ctx.cosmo_f_ref, jax_mode=False, perlink_latents=lat,
        ))

    def test_arm_plus_latent_equals_six_offsets(self):
        md_o, ctx_o = self._ctx()
        md_a, ctx_a = self._ctx(per_link_gauge="sum_zero",
                                per_link_tm_grouping="arm")
        B = perlink_contrast_basis()
        rng = np.random.default_rng(0)
        th_o = np.zeros(md_o.schema.theta_dim)
        th_a = np.zeros(md_a.schema.theta_dim)
        for nm in md_a.schema.names:                 # shared coordinates
            if nm in md_o.schema.names and not nm.startswith("u_"):
                v = rng.normal() * 0.1
                th_a[list(md_a.schema.names).index(nm)] = v
                th_o[list(md_o.schema.names).index(nm)] = v
        u_oms, u_tm, d_tm = rng.normal(size=5) * .3, rng.normal(size=2) * .3, \
            rng.normal(size=3) * .3
        th_a[list(perlink_indices(md_a.schema, "oms"))] = u_oms
        th_a[list(perlink_indices(md_a.schema, "tm"))] = u_tm
        th_o[list(perlink_indices(md_o.schema, "oms"))] = B @ u_oms
        th_o[list(perlink_indices(md_o.schema, "tm"))] = (
            B[:, :2] @ u_tm + B[:, 2:] @ d_tm
        )
        C_a = self._C(ctx_a, md_a, th_a, d_tm)
        C_o = self._C(ctx_o, md_o, th_o)
        assert np.abs(C_a - C_o).max() / np.abs(C_o).max() < 1e-13

    def test_zero_contrasts_reproduce_the_equal_link_covariance(self):
        md_a, ctx_a = self._ctx(per_link_gauge="sum_zero",
                                per_link_tm_grouping="arm")
        md_o, ctx_o = self._ctx()
        th_a = np.zeros(md_a.schema.theta_dim)
        th_o = np.zeros(md_o.schema.theta_dim)
        for nm in ("log_Agal", "log_fr1", "log_frk",
                   "log10_omega_cosmo", "n_t_cosmo"):
            v = {"log_Agal": -42.5, "log_fr1": -2.75, "log_frk": -2.75,
                 "log10_omega_cosmo": -12.0, "n_t_cosmo": 0.0}[nm]
            th_a[list(md_a.schema.names).index(nm)] = v
            th_o[list(md_o.schema.names).index(nm)] = v
        C_a = self._C(ctx_a, md_a, th_a, np.zeros(3))
        C_o = self._C(ctx_o, md_o, th_o)
        assert np.abs(C_a - C_o).max() == 0.0

    def test_the_simulator_actually_uses_the_latents(self):
        import jax

        from simreturn.simulator.simulate import simulate_batch_jax

        md, ctx = self._ctx(per_link_gauge="sum_zero",
                            per_link_tm_grouping="arm")
        th = np.zeros((1, md.schema.theta_dim))
        for nm, v in (("log_Agal", -42.5), ("log_fr1", -2.75),
                      ("log_frk", -2.75), ("log10_omega_cosmo", -12.0)):
            th[0, list(md.schema.names).index(nm)] = v
        key = jax.random.PRNGKey(0)
        a = np.asarray(simulate_batch_jax(key, th, ctx, perlink_latents="zero"))
        b = np.asarray(simulate_batch_jax(
            key, th, ctx, perlink_latents=np.array([[0.4, -0.3, 0.2]])))
        # same key, same theta: any difference is the latent, and it must be
        # well above float noise or the draw is not reaching the covariance
        assert np.abs(a - b).max() / np.abs(a).max() > 1e-4
        c = np.asarray(simulate_batch_jax(
            key, th, ctx, perlink_latents=np.zeros((1, 3))))
        assert np.array_equal(a, c)
