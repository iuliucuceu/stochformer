"""The theta = 27 posterior diagnostics. CPU-fast, no simulator.

Every statistic is checked by INJECTING the effect it is supposed to measure and
asserting it reads back: a ridge of known width, a block level pinned away from
zero, an end-block miscalibration. A diagnostic that cannot detect the thing it
was built for is worse than no diagnostic, because a null result from it reads
as reassurance.

The plotting functions are smoke-tested only (they render under Agg without
raising); what carries the claims is the pure-statistics layer beside them.
"""

from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from simreturn.viz.segment_posterior import (  # noqa: E402
    ck_plus_db_statistics,
    per_block_sbc_statistics,
    plot_block_level_ladder,
    plot_ck_plus_db_recovery,
    plot_per_block_sbc,
    plot_ridge_panel,
    ridge_direction,
    ridge_statistics,
    segment_corner_groups,
    theta_groups,
)


@pytest.fixture(scope="module")
def schema():
    import yaml

    from simreturn.cli.common import materialise_schema

    return materialise_schema(
        yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
    )


@pytest.fixture(scope="module")
def prior(schema):
    from simreturn.core.priors import sample_prior

    return np.asarray(sample_prior(schema, 4000, np.random.default_rng(0)))


def _posterior(schema, prior, *, ridge_sd=0.088, tight=0.01, seed=1):
    """A synthetic posterior: tight everywhere EXCEPT along the ridge."""
    g = theta_groups(schema)
    rng = np.random.default_rng(seed)
    truth = prior[0]
    post = truth[None, :] + rng.normal(0, tight, (4000, len(g.names)))
    post += np.outer(rng.normal(0, ridge_sd, 4000), ridge_direction(g))
    return post, truth


# ---------------------------------------------------------------------------


class TestGroups:
    def test_the_run45_schema_splits_as_5_12_10(self, schema):
        g = theta_groups(schema)
        assert len(g.science) == 5
        assert len(g.knots_oms) == len(g.knots_tm) == 6
        assert len(g.d_oms) == len(g.d_tm) == 5
        assert g.n_block == 5 and g.is_segmented

    def test_the_groups_partition_nothing_twice(self, schema):
        g = theta_groups(schema)
        all_ids = list(g.science) + list(g.knots) + list(g.blocks)
        assert len(all_ids) == len(set(all_ids)) == len(g.names), (
            "a parameter is in two display groups or in none"
        )

    def test_a_non_segmented_schema_is_not_segmented(self):
        from simreturn.core import default_schema

        g = theta_groups(default_schema(n_spline_oms=2, n_spline_tm=2))
        assert not g.is_segmented and g.blocks == ()

    def test_the_corner_policy_excludes_the_block_deviations(self, schema):
        """They are a priori independent, so a corner would assert
        structure that is not there. They get the ladder instead."""
        groups = segment_corner_groups(schema)
        assert set(groups) == {"science5", "knots12"}
        g = theta_groups(schema)
        for ids in groups.values():
            assert not set(ids) & set(g.blocks)

    def test_ridge_direction_is_the_flat_one(self, schema):
        g = theta_groups(schema)
        u = ridge_direction(g)
        assert np.isclose(np.linalg.norm(u), 1.0)
        assert np.all(u[list(g.knots)] > 0) and np.all(u[list(g.blocks)] < 0)
        assert np.all(u[list(g.science)] == 0.0), (
            "the ridge must not touch the science parameters"
        )

    def test_ridge_direction_needs_both_groups(self):
        from simreturn.core import default_schema

        with pytest.raises(ValueError, match="knot and block-level"):
            ridge_direction(theta_groups(default_schema(n_spline_oms=2, n_spline_tm=2)))


class TestRidgeStatistics:
    def test_it_recovers_an_injected_ridge_width(self, schema, prior):
        for injected in (0.02, 0.088, 0.3):
            post, _ = _posterior(schema, prior, ridge_sd=injected)
            st = ridge_statistics(post, schema, theta_prior=prior)
            assert abs(st["sd_along_ridge"] - injected) < 0.05 * injected + 0.005, (
                f"injected {injected}, measured {st['sd_along_ridge']}"
            )

    def test_it_recovers_an_injected_anisotropy(self, schema, prior):
        post, _ = _posterior(schema, prior, ridge_sd=0.15, tight=0.01)
        st = ridge_statistics(post, schema, theta_prior=prior)
        # sd_ridge / sd_perp with perp built from the isotropic 0.01 scatter
        assert 10.0 < st["ridge_anisotropy"] < 20.0, st["ridge_anisotropy"]

    def test_the_prior_ratio_is_the_convention_free_number(self, schema, prior):
        """0.088 absolute against a prior sd of 1.33 is a DIFFERENT normalisation
        of the same direction, so the ratio is what compares."""
        post, _ = _posterior(schema, prior, ridge_sd=0.088)
        st = ridge_statistics(post, schema, theta_prior=prior)
        assert "sd_over_prior_sd" in st and "predicted_over_prior_sd" in st
        assert abs(st["sd_over_prior_sd"] - st["predicted_over_prior_sd"]) < 0.02

    def test_a_prior_width_posterior_reads_as_unconstrained(self, schema, prior):
        st = ridge_statistics(prior, schema, theta_prior=prior)
        assert st["sd_over_prior_sd"] == pytest.approx(1.0, abs=1e-9)

    def test_it_works_without_prior_draws(self, schema, prior):
        post, _ = _posterior(schema, prior)
        st = ridge_statistics(post, schema)
        assert "sd_along_ridge" in st and "sd_over_prior_sd" not in st


class TestPerBlockSBC:
    def _ranks(self, schema, *, n_post=100, n_trials=2000, bad=(), seed=0):
        """Uniform ranks, except `bad` parameter names get a biased sweep."""
        names = list(schema.names)
        rng = np.random.default_rng(seed)
        r = rng.integers(0, n_post + 1, size=(n_trials, len(names)))
        for n in bad:
            j = names.index(n)
            # push mass to the top: the signature of an over-confident posterior
            r[:, j] = rng.binomial(n_post, 0.72, size=n_trials)
        return r, names, n_post

    def test_uniform_ranks_pass_everywhere(self, schema):
        r, names, n_post = self._ranks(schema)
        st = per_block_sbc_statistics(r, names, n_post)
        assert len(st["per_param"]) == 10
        ps = [v["ks_pvalue"] for v in st["per_param"].values()]
        assert min(ps) > 0.01, f"a uniform sweep failed KS: {ps}"

    def test_a_miscalibrated_block_is_caught(self, schema):
        r, names, n_post = self._ranks(schema, bad=("d_oms_blk0",))
        st = per_block_sbc_statistics(r, names, n_post)
        assert st["per_param"]["d_oms_blk0"]["ks_pvalue"] < 1e-6
        assert st["per_param"]["d_oms_blk2"]["ks_pvalue"] > 0.01

    def test_ends_versus_middle_fires_when_only_the_ends_are_bad(self, schema):
        """The actual question, and the reason a two-sample test is used:
        a global miscalibration makes every per-param KS fail without the ENDS
        being special."""
        r, names, n_post = self._ranks(
            schema, bad=("d_oms_blk0", "d_oms_blk4"),
        )
        st = per_block_sbc_statistics(r, names, n_post)
        assert st["ends_vs_middle"]["d_oms"]["ks_pvalue"] < 1e-6
        assert st["ends_vs_middle"]["d_oms"]["end_blocks"] == [0, 4]
        assert st["ends_vs_middle"]["d_oms"]["middle_blocks"] == [1, 2, 3]
        # d_tm untouched
        assert st["ends_vs_middle"]["d_tm"]["ks_pvalue"] > 0.01

    def test_a_global_miscalibration_does_not_blame_the_ends(self, schema):
        """Every block bad: per-param KS all fail, ends-vs-middle must NOT."""
        r, names, n_post = self._ranks(
            schema, bad=tuple(f"d_oms_blk{b}" for b in range(5)),
        )
        st = per_block_sbc_statistics(r, names, n_post)
        assert max(
            st["per_param"][f"d_oms_blk{b}"]["ks_pvalue"] for b in range(5)
        ) < 1e-6
        assert st["ends_vs_middle"]["d_oms"]["ks_pvalue"] > 0.01, (
            "a uniform-across-blocks miscalibration was misreported as an "
            "end-block effect"
        )

    def test_no_block_levels_gives_an_empty_result(self):
        from simreturn.core import default_schema

        sc = default_schema(n_spline_oms=2, n_spline_tm=2)
        st = per_block_sbc_statistics(
            np.zeros((10, sc.theta_dim), dtype=int), list(sc.names), 100
        )
        assert st["per_param"] == {} and "ends_vs_middle" not in st


class TestCkPlusDb:
    def test_the_combination_is_tighter_than_the_global_level(self, schema, prior):
        """The ridge inflates the knot marginals and leaves c_k + d_b
        alone, so a run where the knots look bad and this is tight is behaving
        as designed."""
        post, truth = _posterior(schema, prior, ridge_sd=0.3, tight=0.01)
        st = ck_plus_db_statistics(post, schema, truth)
        assert st["oms"]["tightening_vs_knot_level"] > 1.5, st["oms"]
        for v in st["oms"]["per_block"].values():
            assert abs(v["z"]) < 5.0, f"c_k + d_b biased away from truth: {v}"

    def test_no_ridge_means_no_tightening(self, schema, prior):
        post, truth = _posterior(schema, prior, ridge_sd=0.0, tight=0.05)
        st = ck_plus_db_statistics(post, schema, truth)
        assert st["oms"]["tightening_vs_knot_level"] < 1.3

    def test_a_biased_block_shows_up_as_a_large_z(self, schema, prior):
        g = theta_groups(schema)
        post, truth = _posterior(schema, prior, ridge_sd=0.0, tight=0.01)
        post[:, g.d_oms[2]] += 0.5
        st = ck_plus_db_statistics(post, schema, truth)
        assert abs(st["oms"]["per_block"]["blk2"]["z"]) > 10
        assert abs(st["oms"]["per_block"]["blk1"]["z"]) < 5


class TestPlotsRender:
    def test_all_four_panels(self, schema, prior):
        import matplotlib.pyplot as plt

        post, truth = _posterior(schema, prior)
        names = list(schema.names)
        rng = np.random.default_rng(0)
        ranks = rng.integers(0, 101, size=(500, len(names)))
        for fig in (
            plot_per_block_sbc(ranks, names, 100),
            plot_ridge_panel(post, schema, theta_prior=prior, theta_true=truth),
            plot_block_level_ladder(post, schema, theta_true=truth),
            plot_ck_plus_db_recovery(post, schema, truth),
        ):
            assert fig.axes
            plt.close(fig)

    def test_figure_text_has_no_em_dashes(self, schema, prior):
        """Standing convention for user-facing output."""
        import matplotlib.pyplot as plt

        post, truth = _posterior(schema, prior)
        names = list(schema.names)
        rng = np.random.default_rng(0)
        for fig in (
            plot_per_block_sbc(ranks := rng.integers(0, 101, (500, len(names))),
                               names, 100),
            plot_ridge_panel(post, schema, theta_prior=prior, theta_true=truth),
            plot_block_level_ladder(post, schema, theta_true=truth),
            plot_ck_plus_db_recovery(post, schema, truth),
        ):
            texts = [t.get_text() for t in fig.findobj(matplotlib.text.Text)]
            bad = [s for s in texts if "—" in s]
            assert not bad, f"em dash in figure text: {bad}"
            plt.close(fig)
        assert ranks is not None


class TestSubsetCorner:
    """`plot_corner(param_indices=...)`: the mechanism behind the corner policy."""

    def test_full_corner_is_unchanged(self, schema):
        import matplotlib.pyplot as plt

        from simreturn.viz.corner import plot_corner

        s = np.random.default_rng(0).normal(size=(200, schema.theta_dim))
        fig = plot_corner(s, schema)
        assert len(fig.axes) == schema.theta_dim ** 2 == 729
        plt.close(fig)

    def test_subset_corner_has_only_the_selected_parameters(self, schema):
        import matplotlib.pyplot as plt

        from simreturn.viz.corner import plot_corner

        idx = segment_corner_groups(schema)["science5"]
        s = np.random.default_rng(0).normal(size=(200, schema.theta_dim))
        fig = plot_corner(s, schema, param_indices=idx)
        assert len(fig.axes) == len(idx) ** 2 == 25
        plt.close(fig)

    def test_labels_follow_the_selection(self, schema):
        """A subset that sliced samples but not labels would mislabel silently."""
        import matplotlib.pyplot as plt

        from simreturn.viz.corner import plot_corner

        idx = segment_corner_groups(schema)["knots12"]
        s = np.random.default_rng(0).normal(size=(200, schema.theta_dim))
        fig = plot_corner(s, schema, param_indices=idx)
        assert fig.axes[-1].get_xlabel() == schema.labels[idx[-1]]
        plt.close(fig)

    def test_truth_and_reference_are_sliced_too(self, schema):
        import matplotlib.pyplot as plt

        from simreturn.viz.corner import plot_corner

        idx = [0, 1, 2]
        s = np.random.default_rng(0).normal(size=(200, schema.theta_dim))
        fig = plot_corner(
            s, schema, param_indices=idx,
            theta_true=np.zeros(schema.theta_dim),
            reference_samples=s,
        )
        assert len(fig.axes) == 9
        plt.close(fig)
