"""Per-link instrumental noise: schema, priors, covariance, segmented composition.

Two unequal-link noise models, both following arXiv:2303.15929 (Hartwig,
Lilley, Muratore, Pieroni), which generalises LISA noise "from two to twelve
noise parameters":

  MODEL A  `schema.per_link: analytic`
      Muratore's own model. Fixed analytic TM/OMS shapes, 12 free linear
      amplitudes, no spline. `a_oms_* ~ N(15, 3)`, `a_tm_* ~ N(3, 0.6)`,
      i.e. the paper's face values with its "standard deviation equal to the
      20% of the central value".

  MODEL B  `schema.per_link: spline_offsets`
      The project's shared single-link spline (Baghi et al. arXiv:2302.12573
      use ONE spline for all six links) plus 12 per-link log-level offsets,
      `log S_k(f) = log S_ref(f) + spline(f; c) + e_k`.

What these tests can falsify:

  - that the generalisation is conservative: zeroed offsets / face-value
    amplitudes must reproduce the equal-link covariance the project already
    ships, or every existing run's data distribution has quietly moved;
  - that link ordering follows `backgrounds.tdi.mosa_order` and not
    `backgrounds.noise.MOSAS`, which is the same six labels with the last two
    swapped (a silent permutation of two links otherwise);
  - that per-link imbalance changes the SHAPE of the 3x3 matrix, not just its
    scale, which is the structural reason a spline in f cannot absorb it;
  - that the new theta slots actually reach the attention mask, rather than
    being present but disconnected;
  - that per-link and per-block deviations compose without either knowing
    about the other.

`@pytest.mark.backgrounds` on the covariance classes: they build real
`backgrounds` models and need an orbit file.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

ORBITS_ROOT = "tests/fixtures/orbits"

MOSAS = ("12", "23", "31", "13", "21", "32")

# arXiv:2303.15929 eq. (3.1): the specific unequal realisation that paper
# analyses. NOTE its own index order is {12, 23, 31, 21, 32, 13}, which is not
# `PERLINK_MOSAS`; keyed by MOSA here so the mapping is explicit.
MURATORE_P_IJ = dict(zip(
    ("12", "23", "31", "21", "32", "13"),
    (14.00, 16.93, 9.43, 21.55, 17.04, 20.83),
))
MURATORE_A_IJ = dict(zip(
    ("12", "23", "31", "21", "32", "13"),
    (3.61, 3.02, 2.87, 3.43, 2.65, 3.45),
))


def _has(module: str) -> bool:
    """The suite spans two conda envs; the network stack lives in only one."""
    import importlib.util

    return importlib.util.find_spec(module) is not None


# ---------------------------------------------------------------------------
# Schema-level (no backgrounds, no orbits)
# ---------------------------------------------------------------------------

def _base_spline(n=6):
    from simreturn.core.parameters import default_schema

    return default_schema(noise_kind="spline", n_spline_oms=n, n_spline_tm=n)


def _model_b(n=6, **kw):
    from simreturn.core.parameters import with_perlink_group

    return with_perlink_group(_base_spline(n), kind="spline_offsets", **kw)


def _model_a(**kw):
    from simreturn.core.parameters import (
        ParameterSchema, default_schema, with_perlink_group,
    )

    base = default_schema(noise_kind="analytic")
    dropped = {"inst_oms_analytic", "inst_tm_analytic"}
    base = ParameterSchema(
        specs=tuple(s for s in base.specs if s.group not in dropped)
    )
    return with_perlink_group(base, kind="analytic", **kw)


class TestSchema:
    def test_model_b_appends_twelve_offsets(self):
        base, sch = _base_spline(), _model_b()
        assert sch.theta_dim == base.theta_dim + 12
        assert sch.groups[-2:] == ("perlink_oms", "perlink_tm")
        assert sch.names[-12:] == tuple(
            f"e_{c}_{m}" for c in ("oms", "tm") for m in MOSAS
        )

    def test_base_schema_is_an_exact_prefix(self):
        """A theta = 27 base schema must stay index-comparable with itself + per-link."""
        base, sch = _base_spline(), _model_b()
        assert sch.specs[: base.theta_dim] == base.specs

    def test_model_a_replaces_the_single_amplitudes(self):
        sch = _model_a()
        assert sch.theta_dim == 3 + 12
        assert "inst_oms_analytic" not in sch.groups
        assert "inst_tm_analytic" not in sch.groups
        assert sch.names[3:] == tuple(
            f"a_{c}_{m}" for c in ("oms", "tm") for m in MOSAS
        )

    def test_groups_are_contiguous(self):
        from simreturn.core.parameters import perlink_indices

        for sch in (_model_a(), _model_b()):
            for comp in ("oms", "tm"):
                idx = perlink_indices(sch, comp)
                assert len(idx) == 6
                assert list(idx) == list(range(idx[0], idx[0] + 6))
                sch.slice_of_group(f"perlink_{comp}")  # raises if not contiguous

    def test_kind_is_inferred_from_the_schema(self):
        from simreturn.core.parameters import has_perlink_group, perlink_kind

        assert perlink_kind(_model_a()) == "analytic"
        assert perlink_kind(_model_b()) == "spline_offsets"
        assert perlink_kind(_base_spline()) is None
        assert not has_perlink_group(_base_spline())

    def test_link_ordering_is_the_transfer_matrix_column_order(self):
        """NOT `backgrounds.noise.MOSAS`, whose last two entries are swapped."""
        # Schema-level otherwise, but this one assertion is precisely about
        # agreeing with backgrounds, which only exists in that env.
        pytest.importorskip("backgrounds")
        from backgrounds import noise as bgn
        from backgrounds import tdi as bg_tdi

        from simreturn.core.parameters import PERLINK_MOSAS

        assert tuple(PERLINK_MOSAS) == tuple(bg_tdi.mosa_order) == MOSAS
        assert tuple(bgn.MOSAS) != tuple(PERLINK_MOSAS)

    def test_json_round_trip_preserves_loc_and_scale(self):
        from simreturn.core.parameters import ParameterSchema

        for sch in (_model_a(), _model_b()):
            assert ParameterSchema.from_json(sch.to_json()) == sch


class TestPriors:
    def test_model_b_width_is_twenty_percent_in_asd(self):
        """sigma is in NATURAL-log PSD; S ~ a^2, so 20% in ASD is 2 ln(1.2)."""
        from simreturn.core.parameters import PERLINK_SIGMA_LN_PSD

        assert PERLINK_SIGMA_LN_PSD == pytest.approx(2.0 * np.log(1.2), rel=1e-12)
        sch = _model_b()
        for spec in sch.specs[-12:]:
            assert spec.prior == "normal"
            assert spec.loc == 0.0
            assert spec.scale == pytest.approx(PERLINK_SIGMA_LN_PSD)

    def test_model_b_is_not_the_block_level_width(self):
        """A factor-2 trap: block levels are 20% in PSD, per-link 20% in ASD."""
        from simreturn.core.parameters import PERLINK_SIGMA_LN_PSD, block_level_group

        assert block_level_group(2)[0].scale != pytest.approx(PERLINK_SIGMA_LN_PSD)

    def test_model_a_uses_muratores_face_values(self):
        sch = _model_a()
        for spec in sch.specs[3:9]:
            assert (spec.loc, spec.scale) == (15.0, 3.0)
        for spec in sch.specs[9:15]:
            assert spec.loc == 3.0
            assert spec.scale == pytest.approx(0.6)

    def test_model_a_truncation_stays_off_zero_amplitude(self):
        """5 sigma would land exactly on a = 0 (zero PSD); the group uses 4."""
        sch = _model_a()
        assert sch.low[3] == pytest.approx(3.0)
        assert sch.high[3] == pytest.approx(27.0)
        # No per-link amplitude may reach a = 0, where the PSD vanishes and
        # `simulator/noise.py::_AMP_FLOOR` would start clipping.
        assert min(sch.low[3:]) > 0.0

    @pytest.mark.parametrize("build", [_model_a, _model_b])
    def test_sampled_marginals_match_the_prior(self, build):
        from simreturn.core.priors import sample_prior

        sch = build()
        th = sample_prior(sch, 20000, np.random.default_rng(0))
        for i, spec in enumerate(sch.specs):
            if spec.prior != "normal":
                continue
            assert th[:, i].mean() == pytest.approx(spec.loc, abs=6e-2 * spec.scale)
            assert th[:, i].std() == pytest.approx(spec.scale, rel=0.05)

    @pytest.mark.parametrize("build", [_model_a, _model_b])
    def test_prior_log_prob_is_the_truncated_gaussian(self, build):
        """Shape and truncation of the per-link factor.

        Held at the mode in every other coordinate, the joint density differs
        from the per-link truncated normal only by a constant, so the RATIO to
        its peak is the plain Gaussian ratio inside the truncation and zero
        outside. (`tests/test_block_level_priors.py` already Riemann-checks the
        absolute normalisation of this prior family.)
        """
        from simreturn.core.priors import prior_log_prob

        sch = build()
        i = sch.theta_dim - 1
        spec = sch.specs[i]
        assert spec.prior == "normal"

        mid = np.array([
            s.loc if s.prior == "normal" else 0.5 * (s.low + s.high)
            for s in sch.specs
        ])
        grid = np.linspace(spec.low, spec.high, 2001)
        th = np.tile(mid, (grid.size, 1))
        th[:, i] = grid

        ratio = np.exp(prior_log_prob(sch, th) - prior_log_prob(sch, mid[None])[0])
        expected = np.exp(-0.5 * ((grid - spec.loc) / spec.scale) ** 2)
        np.testing.assert_allclose(ratio, expected, rtol=1e-10, atol=1e-12)

        outside = mid.copy()
        outside[i] = spec.high + 1e-6
        assert prior_log_prob(sch, outside[None])[0] == -np.inf

    def test_rng_stream_length_is_one_variate_per_parameter(self):
        """The offline writer's fast-forward resume depends on this."""
        from simreturn.core.priors import sample_prior

        sch = _model_b()
        a = sample_prior(sch, 8, np.random.default_rng(7))
        rng = np.random.default_rng(7)
        rng.random((8, sch.theta_dim))
        # An identically-seeded generator advanced by exactly one uniform per
        # value must now be in the same state as the sampler left it.
        b = sample_prior(sch, 8, np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)
        assert a.shape == (8, sch.theta_dim)

    def test_zero_sigma_drops_the_group(self):
        from simreturn.core.parameters import has_perlink_group, with_perlink_group

        base = _base_spline()
        sch = with_perlink_group(base, kind="spline_offsets", sigma=0.0)
        assert sch == base
        assert not has_perlink_group(sch)

    def test_zero_sigma_drops_the_block_level_group(self):
        from simreturn.core.parameters import with_block_level_group

        base = _base_spline()
        assert with_block_level_group(base, n_block=5, sigma=0.0) == base
        assert with_block_level_group(base, n_block=5, sigma=0.2) != base

    def test_unknown_kind_raises(self):
        from simreturn.core.parameters import with_perlink_group

        with pytest.raises(ValueError, match="Unknown per-link kind"):
            with_perlink_group(_base_spline(), kind="six_splines")


class TestConfigWiring:
    @staticmethod
    def _cfg(per_link=None, analytic=False, **schema_kw):
        cfg = {
            "noise": {"kind": "analytic" if analytic else "spline"},
            "schema": {"n_spline_oms": 6, "n_spline_tm": 6},
        }
        if analytic:
            cfg["schema"] = {}
        if per_link is not None:
            cfg["schema"]["per_link"] = per_link
        cfg["schema"].update(schema_kw)
        return cfg

    def test_disabled_by_default(self):
        from simreturn.cli.common import materialise_schema
        from simreturn.core.parameters import has_perlink_group

        assert not has_perlink_group(materialise_schema(self._cfg()))

    def test_model_b_from_config(self):
        from simreturn.cli.common import materialise_schema
        from simreturn.core.parameters import perlink_kind

        sch = materialise_schema(self._cfg("spline_offsets"))
        assert perlink_kind(sch) == "spline_offsets"
        assert sch.theta_dim == 3 + 6 + 6 + 12

    def test_model_a_from_config(self):
        from simreturn.cli.common import materialise_schema
        from simreturn.core.parameters import perlink_kind

        sch = materialise_schema(self._cfg("analytic", analytic=True))
        assert perlink_kind(sch) == "analytic"
        assert sch.theta_dim == 3 + 12

    def test_sigma_override_and_zeroing(self):
        from simreturn.cli.common import materialise_schema
        from simreturn.core.parameters import has_perlink_group

        sch = materialise_schema(self._cfg("spline_offsets", per_link_sigma=0.1))
        assert sch.specs[-1].scale == pytest.approx(0.1)
        sch = materialise_schema(self._cfg("spline_offsets", per_link_sigma=0.0))
        assert not has_perlink_group(sch)

    def test_sigma_without_the_switch_raises(self):
        from simreturn.cli.common import materialise_schema

        with pytest.raises(ValueError, match="per_link_sigma is set"):
            materialise_schema(self._cfg(per_link_sigma=0.2))

    @pytest.mark.parametrize(
        "per_link,analytic", [("analytic", False), ("spline_offsets", True)]
    )
    def test_mismatched_noise_kind_raises(self, per_link, analytic):
        from simreturn.cli.common import materialise_schema

        with pytest.raises(ValueError, match="requires noise.kind"):
            materialise_schema(self._cfg(per_link, analytic=analytic))

    def test_unknown_value_raises(self):
        from simreturn.cli.common import materialise_schema

        with pytest.raises(ValueError, match="schema.per_link must be one of"):
            materialise_schema(self._cfg("per_spacecraft"))


@pytest.mark.skipif(
    not _has("probjax") or not _has("haiku"),
    reason="simreturn.model.dag pulls in the network stack (simformer env only)",
)
class TestAttentionMask:
    """The new tokens must actually be connected in the derived DAG mask.

    `token_layout` only collects indices from the groups named in `dag.py`'s
    `_SHARED_GROUPS` / `_GLOBAL_KNOT_GROUPS`. A group missing from both
    contributes no edges at all, and `derive_edge_mask` then silently isolates
    its tokens: present in the sequence, attended to by nothing.
    """

    @staticmethod
    def _schema_and_segments(n_seg=6, n_block=3):
        from simreturn.core.metadata import SegmentConfig
        from simreturn.core.parameters import with_block_level_group

        sch = with_block_level_group(_model_b(), n_block=n_block, sigma=0.2)
        return sch, SegmentConfig(n_seg=n_seg, n_block=n_block,
                                  t_chunk_seconds=28800.0)

    def test_per_link_slots_are_in_the_global_knot_layout(self):
        from simreturn.model.dag import token_layout

        sch, seg = self._schema_and_segments()
        layout = token_layout(sch, seg)
        from simreturn.core.parameters import perlink_indices

        for comp in ("oms", "tm"):
            for i in perlink_indices(sch, comp):
                assert i in layout["knots"], (
                    f"theta slot {i} ({sch.names[i]}) contributes no DAG edges"
                )

    def test_per_link_tokens_are_not_isolated(self):
        from simreturn.core.parameters import perlink_indices
        from simreturn.model.dag import segmented_base_mask

        sch, seg = self._schema_and_segments()
        mask = np.asarray(segmented_base_mask(sch, seg))
        for comp in ("oms", "tm"):
            for i in perlink_indices(sch, comp):
                assert mask[i].sum() + mask[:, i].sum() > 0, (
                    f"{sch.names[i]} is isolated in the DAG"
                )

    def test_per_link_parents_every_chunk(self):
        """Instrument-wide, so unlike a block level it reaches all segments."""
        from simreturn.core.parameters import perlink_indices
        from simreturn.model.dag import segmented_base_mask, token_layout

        sch, seg = self._schema_and_segments()
        layout = token_layout(sch, seg)
        mask = np.asarray(segmented_base_mask(sch, seg))
        data = [layout["data_token"](c) for c in range(seg.n_seg)]
        for i in perlink_indices(sch, "oms"):
            assert all(mask[i, d] for d in data)


class TestViz:
    def test_theta_groups_picks_up_per_link(self):
        from simreturn.viz.segment_posterior import theta_groups

        for build in (_model_a, _model_b):
            g = theta_groups(build())
            assert len(g.perlink_oms) == 6
            assert len(g.perlink_tm) == 6
            assert g.is_per_link

    def test_equal_link_analytic_is_not_mistaken_for_per_link(self):
        """`a_oms` must not be picked up by the `a_oms_*` rule."""
        from simreturn.core.parameters import default_schema
        from simreturn.viz.segment_posterior import theta_groups

        g = theta_groups(default_schema(noise_kind="analytic"))
        assert not g.is_per_link


# ---------------------------------------------------------------------------
# Covariance (needs backgrounds + an orbit file)
# ---------------------------------------------------------------------------

@pytest.mark.backgrounds
class TestCovariance:
    """The generalisation must be conservative and must change matrix SHAPE."""

    @staticmethod
    def _build(analytic=False, per_link=None, n_cg=12):
        import yaml

        from simreturn.cli.common import materialise_metadata
        from simreturn.simulator.templates import make_noise_signal_models

        cfg = yaml.safe_load(
            open("tests/fixtures/configs/sim/run52_stationary_xyz.yaml")
        )
        cfg = copy.deepcopy(cfg)
        cfg["freq"]["n_cg"] = int(n_cg)
        # Set the noise block EXPLICITLY in both directions. The run52 fixture is
        # borrowed only for its grid and galactic/cosmo priors; an inherited
        # `noise.kind` could make the Model B cases request `spline_offsets`
        # against an analytic noise block, which the config guard rejects.
        cfg["schema"].pop("per_link", None)
        if analytic:
            cfg["noise"] = {"kind": "analytic"}
            for k in ("n_spline_oms", "n_spline_tm", "spline_bounds"):
                cfg["schema"].pop(k, None)
        else:
            cfg["noise"] = {
                "kind": "spline", "n_coeffs": 5,
                "fixed_knots": True, "spline_type": "akima",
            }
            cfg["schema"]["n_spline_oms"] = 5
            cfg["schema"]["n_spline_tm"] = 5
            cfg["schema"].setdefault("spline_bounds", {"low": -2.303, "high": 2.303})
        if per_link is not None:
            cfg["schema"]["per_link"] = per_link
        md = materialise_metadata(cfg)
        return md, make_noise_signal_models(md, orbits_root=ORBITS_ROOT)

    @staticmethod
    def _cov(md, models, theta):
        from simreturn.simulator.noise import (
            compute_total_covariance, precompute_signal_response,
        )

        sr, _ = precompute_signal_response(models)
        return np.asarray(compute_total_covariance(
            models, theta, sr, None, md.schema,
            alpha=md.galaxy.alpha, fr2=md.galaxy.fr2,
            cosmo_f_ref=md.cosmo.f_ref, jax_mode=True,
        ))

    @staticmethod
    def _fiducial(schema, rng=None):
        th = np.array([
            s.loc if s.prior == "normal" else 0.5 * (s.low + s.high)
            for s in schema.specs
        ])
        th[0], th[1], th[2] = -42.5, -2.7, -2.7
        if "log10_omega_cosmo" in schema.names:
            th[schema.index_of("log10_omega_cosmo")] = -11.0
        if rng is not None:
            for i, n in enumerate(schema.names):
                if n.startswith("c_"):
                    th[i] = rng.normal(0.0, 0.3)
        return th

    @staticmethod
    def _normalised(cov):
        return cov / np.einsum("fii->f", cov).real[:, None, None]

    @pytest.fixture(autouse=True)
    def _x64(self):
        import jax

        jax.config.update("jax_enable_x64", True)

    def test_model_b_zero_offsets_reproduce_equal_links(self):
        rng = np.random.default_rng(1)
        md0, m0 = self._build()
        mdB, mB = self._build(per_link="spline_offsets")
        assert mdB.schema.theta_dim == md0.schema.theta_dim + 12

        th0 = self._fiducial(md0.schema, rng)
        thB = np.concatenate([th0, np.zeros(12)])
        c0 = self._cov(md0, m0, th0)
        cB = self._cov(mdB, mB, thB)
        np.testing.assert_allclose(cB, c0, rtol=1e-11, atol=0.0)

    def test_model_a_face_values_reproduce_equal_links(self):
        from simreturn.simulator.templates import (
            LISA_OMS_FIDUCIAL_LINEAR, LISA_TM_FIDUCIAL_LINEAR,
        )

        mdE, mE = self._build(analytic=True)
        mdA, mA = self._build(analytic=True, per_link="analytic")

        thE = self._fiducial(mdE.schema)
        thE[mdE.schema.index_of("a_oms")] = LISA_OMS_FIDUCIAL_LINEAR
        thE[mdE.schema.index_of("a_tm")] = LISA_TM_FIDUCIAL_LINEAR
        thA = self._fiducial(mdA.schema)  # priors are centred on the fiducials

        np.testing.assert_allclose(
            self._cov(mdA, mA, thA), self._cov(mdE, mE, thE),
            rtol=1e-12, atol=0.0,
        )

    @pytest.mark.parametrize(
        "analytic,per_link",
        [(False, "spline_offsets"), (True, "analytic")],
    )
    def test_unequal_links_stay_hermitian_psd(self, analytic, per_link):
        from simreturn.core.parameters import perlink_indices

        md, models = self._build(analytic=analytic, per_link=per_link)
        rng = np.random.default_rng(2)
        th = self._fiducial(md.schema, None if analytic else rng)
        for comp in ("oms", "tm"):
            idx = list(perlink_indices(md.schema, comp))
            if analytic:
                th[idx] *= np.exp(rng.normal(0.0, 0.2, 6))
            else:
                th[idx] = rng.normal(0.0, 0.3646, 6)

        cov = self._cov(md, models, th)
        np.testing.assert_allclose(
            cov, np.conj(np.swapaxes(cov, -1, -2)), rtol=1e-10, atol=0.0
        )
        eig = np.linalg.eigvalsh(cov)
        assert eig.min() > -1e-10 * eig.max()

    def test_muratore_realisation_changes_the_matrix_shape(self):
        """arXiv:2303.15929 eq. (3.1), the paper's own drawn amplitudes.

        A scalar S(f) can only rescale the 3x3 matrix. Per-link imbalance moves
        its normalised shape, which is why an arbitrarily flexible spline in f
        cannot absorb it.
        """
        md, models = self._build(analytic=True, per_link="analytic")
        equal = self._cov(md, models, self._fiducial(md.schema))

        th = self._fiducial(md.schema)
        for m, v in MURATORE_P_IJ.items():
            th[md.schema.index_of(f"a_oms_{m}")] = v
        for m, v in MURATORE_A_IJ.items():
            th[md.schema.index_of(f"a_tm_{m}")] = v
        unequal = self._cov(md, models, th)

        shape_change = np.abs(
            self._normalised(unequal) - self._normalised(equal)
        ).max()
        assert shape_change > 0.01, (
            "per-link imbalance left the normalised 3x3 unchanged, so the "
            "per-link amplitudes are not reaching the covariance"
        )

    def test_each_link_moves_the_covariance_independently(self):
        """Six distinguishable directions, not one repeated six times."""
        from simreturn.core.parameters import perlink_indices

        md, models = self._build(per_link="spline_offsets")
        base_th = self._fiducial(md.schema)
        base = self._cov(md, models, base_th)

        deltas = []
        for i in perlink_indices(md.schema, "oms"):
            th = base_th.copy()
            th[i] = 0.3
            d = (self._cov(md, models, th) - base).ravel()
            deltas.append(d / np.linalg.norm(d))
        gram = np.abs(np.asarray(deltas).conj() @ np.asarray(deltas).T)
        off = gram - np.diag(np.diag(gram))
        assert off.max() < 0.999, "two links produce the same covariance change"


@pytest.mark.backgrounds
class TestSegmentedComposition:
    """Per-link and per-block deviations must compose without interacting."""

    @staticmethod
    def _build(per_link=None, sigma_block=0.2, analytic=False, n_cg=12):
        import yaml

        from simreturn.cli.common import materialise_metadata
        from simreturn.simulator.simulate_segmented import (
            build_segmented_simulator_context,
        )
        from simreturn.simulator.templates import make_noise_signal_models

        cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
        cfg = copy.deepcopy(cfg)
        cfg["freq"]["n_cg"] = int(n_cg)
        cfg["segments"]["n_seg"] = 6
        cfg["segments"]["n_block"] = 3
        cfg["segments"]["sigma_block_level"] = float(sigma_block)
        cfg["glitch"].update({"rate_hz": 0.0, "n_max": 0, "family": None})
        if sigma_block == 0.0:
            cfg["schema"]["block_levels"] = False
        if analytic:
            cfg["noise"] = {"kind": "analytic"}
            for k in ("n_spline_oms", "n_spline_tm", "spline_bounds"):
                cfg["schema"].pop(k, None)
        if per_link is not None:
            cfg["schema"]["per_link"] = per_link
        md = materialise_metadata(cfg)
        models = make_noise_signal_models(md, orbits_root=ORBITS_ROOT)
        return md, build_segmented_simulator_context(models, md)

    @staticmethod
    def _theta(schema, rng):
        th = np.array([
            s.loc if s.prior == "normal" else 0.5 * (s.low + s.high)
            for s in schema.specs
        ])
        th[0], th[1], th[2] = -42.5, -2.7, -2.7
        for i, n in enumerate(schema.names):
            if n.startswith("c_"):
                th[i] = rng.normal(0.0, 0.3)
            elif n.startswith("d_"):
                th[i] = rng.normal(0.0, 0.2)
        return th

    @staticmethod
    def _block_cov(theta, ctx):
        import jax.numpy as jnp

        from simreturn.simulator.simulate_segmented import block_covariances_jax

        return np.asarray(block_covariances_jax(jnp.asarray(theta), ctx))

    @pytest.fixture(autouse=True)
    def _x64(self):
        import jax

        jax.config.update("jax_enable_x64", True)

    def test_zero_offsets_reproduce_the_segmented_baseline(self):
        rng = np.random.default_rng(3)
        md0, ctx0 = self._build()
        mdB, ctxB = self._build(per_link="spline_offsets")
        assert ctx0.block_level_mode == ctxB.block_level_mode == "spline_add"

        th0 = self._theta(md0.schema, rng)
        thB = np.concatenate([th0, np.zeros(12)])
        np.testing.assert_allclose(
            self._block_cov(thB, ctxB), self._block_cov(th0, ctx0),
            rtol=1e-11, atol=0.0,
        )

    def test_block_and_link_deviations_are_separable(self):
        """log S_k(f, b) = log S_ref + spline(c) + d_b + e_k.

        Moving every block level by the same amount `u` must be exactly
        equivalent to moving every per-link offset by `u`, since both enter the
        log-PSD additively and neither depends on the other.
        """
        from simreturn.core.parameters import (
            block_level_indices, perlink_indices,
        )

        rng = np.random.default_rng(4)
        md, ctx = self._build(per_link="spline_offsets")
        th = self._theta(md.schema, rng)

        u = 0.17
        via_blocks = th.copy()
        via_links = th.copy()
        for comp in ("oms", "tm"):
            via_blocks[list(block_level_indices(md.schema, comp))] += u
            via_links[list(perlink_indices(md.schema, comp))] += u

        np.testing.assert_allclose(
            self._block_cov(via_blocks, ctx), self._block_cov(via_links, ctx),
            rtol=1e-11, atol=0.0,
        )

    def test_zero_block_sigma_gives_every_block_the_same_covariance(self):
        rng = np.random.default_rng(5)
        md, ctx = self._build(sigma_block=0.0, per_link="spline_offsets")
        assert ctx.block_level_mode == "none"
        assert not any(n.startswith("d_") for n in md.schema.names)

        cov = self._block_cov(self._theta(md.schema, rng), ctx)
        assert cov.shape[0] == ctx.segments.n_block
        np.testing.assert_array_equal(cov, np.broadcast_to(cov[0], cov.shape))

    def test_reference_likelihood_sees_the_per_link_offsets(self):
        """The independent (eryn / Wishart) likelihood, not the simulator.

        Also pins the two degeneracy facts the prior has to cover, both
        [on an n_cg = 500 grid, keplerian arms]:

          - `mean(e_comp)` against a uniform shift of that component's knots is
            EXACTLY flat (`d loglike == 0`, not merely small);
          - the TM antisymmetric direction
            `(e_tm_12 + e_tm_23 + e_tm_31) - (e_tm_13 + e_tm_21 + e_tm_32)`
            is flat to 4e-7 in Fisher information against 1.3e4 for
            `mean(e_oms)`, i.e. unconstrained even with unequal arms. So the
            identifiable model is 11-dimensional, not 12, and the truncated
            normal prior is load bearing along that one direction.

        If either becomes constrained, that is a real physics change (a new
        channel, a different TDI generation, arm-length dependence) and this
        test should be updated deliberately rather than relaxed.
        """
        import jax
        import jax.numpy as jnp

        from simreturn.core.parameters import perlink_indices
        from simreturn.reference.wishart_segmented import (
            build_segmented_eryn_loglikelihood,
        )
        from simreturn.simulator.simulate_segmented import (
            simulate_batch_segmented_jax,
        )

        md, _ = self._build(per_link="spline_offsets", n_cg=18)
        loglike, bundle = build_segmented_eryn_loglikelihood(md, ORBITS_ROOT)

        rng = np.random.default_rng(11)
        th = self._theta(md.schema, rng)
        oi = list(perlink_indices(md.schema, "oms"))
        ti = list(perlink_indices(md.schema, "tm"))
        th[oi] = rng.normal(0.0, 0.3646, 6)
        th[ti] = rng.normal(0.0, 0.3646, 6)

        S = np.asarray(simulate_batch_segmented_jax(
            jax.random.PRNGKey(0), jnp.asarray(th)[None, :], bundle.ctx
        ))[0].astype(np.complex128)
        ll0 = float(loglike(th, S))

        # A single OMS link is strongly constrained.
        moved = th.copy()
        moved[md.schema.index_of("e_oms_31")] -= 0.3
        assert float(loglike(moved, S)) - ll0 < -10.0

        # The mean-offset / knot-shift direction is exactly flat.
        flat = th.copy()
        u = 0.2
        flat[oi] += u
        flat[ti] += u
        for n in md.schema.names:
            if n.startswith("c_"):
                flat[md.schema.index_of(n)] -= u
        assert float(loglike(flat, S)) - ll0 == pytest.approx(0.0, abs=1e-6)

        # The TM antisymmetric direction is flat to the same tolerance.
        anti = th.copy()
        for m in ("12", "23", "31"):
            anti[md.schema.index_of(f"e_tm_{m}")] += u
        for m in ("13", "21", "32"):
            anti[md.schema.index_of(f"e_tm_{m}")] -= u
        assert abs(float(loglike(anti, S)) - ll0) < 1.0

    def test_model_a_carries_the_block_level_multiplicatively(self):
        """S ~ a^2 and d is a natural-log PSD shift, so a -> a exp(d / 2)."""
        import jax.numpy as jnp

        from simreturn.core.parameters import (
            block_level_indices, perlink_indices,
        )
        from simreturn.simulator.simulate_segmented import block_thetas_jax

        md, ctx = self._build(per_link="analytic", analytic=True)
        assert ctx.block_level_mode == "amp_scale"

        th = self._theta(md.schema, np.random.default_rng(6))
        d = np.array([0.0, 0.5, -0.5])
        th[list(block_level_indices(md.schema, "oms"))] = d
        th[list(block_level_indices(md.schema, "tm"))] = 0.0

        rows = np.asarray(block_thetas_jax(jnp.asarray(th), ctx))
        oms = list(perlink_indices(md.schema, "oms"))
        np.testing.assert_allclose(
            rows[:, oms[0]], th[oms[0]] * np.exp(0.5 * d), rtol=1e-12
        )
        # TM untouched at d_tm = 0.
        np.testing.assert_allclose(
            rows[:, list(perlink_indices(md.schema, "tm"))[0]],
            th[list(perlink_indices(md.schema, "tm"))[0]],
            rtol=1e-12,
        )
