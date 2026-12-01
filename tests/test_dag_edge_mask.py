"""The DAG and the DERIVED attention mask (gate G7).

CPU-fast; needs `probjax` (simformer env), so it is skipped where that is absent.

The group that earns its place is `TestProbjaxOrientation`. `faithfull_mask`
expects **rows = children, columns = parents**, the TRANSPOSE of what
`scoresbibm/utils/edge_masks.py`'s own comment says. Feeding the documented
orientation returns the base DAG plus one diagonal entry per conditioned node (no
couplings at all), and **every structural assertion in G7
still passes**, because `d_b <-> d_b'` is absent either way. So the orientation
needs its own test, pinned on a minimal graph whose true ancestors are known.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("probjax")

from simreturn.core.metadata import SegmentConfig  # noqa: E402
from simreturn.core.parameters import (  # noqa: E402
    cosmo_group,
    default_schema,
    with_block_level_group,
    with_cosmo_group,
)
from simreturn.model.dag import (  # noqa: E402
    EDGE_MASK_MODES,
    derive_edge_mask,
    edge_mask_summary,
    posterior_condition_mask,
    segmented_base_mask,
    token_layout,
)

N_SEG, N_BLOCK = 35, 5


@pytest.fixture(scope="module")
def sch():
    base = default_schema(noise_kind="spline", n_spline_oms=6, n_spline_tm=6)
    base = with_cosmo_group(base, cosmo_group())
    return with_block_level_group(base, n_block=N_BLOCK, sigma=0.2)


@pytest.fixture(scope="module")
def seg():
    return SegmentConfig(n_seg=N_SEG, n_block=N_BLOCK)


@pytest.fixture(scope="module")
def lay(sch, seg):
    return token_layout(sch, seg)


# ---------------------------------------------------------------------------


class TestProbjaxOrientation:
    def test_find_ancestors_wants_children_rows(self):
        """`a -> b -> c`, condition on `c`. True ancestors of `c` are `{a, b}`."""
        import jax.numpy as jnp
        from probjax.utils.graph import find_ancestors_jax

        A = np.zeros((3, 3), dtype=bool)
        A[0, 1] = True                                  # a -> b
        A[1, 2] = True                                  # b -> c
        as_parents = np.asarray(find_ancestors_jax(jnp.asarray(A), 2))
        as_children = np.asarray(find_ancestors_jax(jnp.asarray(A.T), 2))
        assert not as_parents[0], "rows=parents wrongly misses the grandparent"
        assert as_children[0] and as_children[1] and not as_children[2]

    def test_faithfull_couples_ancestors_only_in_the_children_orientation(self):
        import jax.numpy as jnp
        from probjax.utils.graph import faithfull_mask

        A = np.zeros((3, 3), dtype=bool)
        A[0, 1] = True
        A[1, 2] = True
        cond = np.array([False, False, True])
        wrong = np.asarray(faithfull_mask(jnp.asarray(A), jnp.asarray(cond)))
        right = np.asarray(faithfull_mask(jnp.asarray(A.T), jnp.asarray(cond)))
        assert not (wrong[0, 1] and wrong[1, 0]), "no coupling expected here"
        assert right[0, 1] and right[1, 0], "a and b must be coupled"

    def test_the_wrong_orientation_would_be_nearly_inert(self, sch, seg):
        """Quantifies the trap: base DAG + one diagonal entry per conditioned node."""
        import jax.numpy as jnp
        from probjax.utils.graph import faithfull_mask

        dag = segmented_base_mask(sch, seg)
        cond = posterior_condition_mask(sch, seg)
        wrong = np.asarray(
            faithfull_mask(jnp.asarray(dag), jnp.asarray(cond))
        ).astype(bool)
        assert int(wrong.sum()) == int(dag.sum()) + N_SEG
        lay = token_layout(sch, seg)
        assert not wrong[lay["shared"][0], lay["knots"][0]]

    def test_marrying_parents_of_common_children_is_dead_code_upstream(self):
        """Recorded, not relied on: probjax computes it and drops it.

        `faithfull_mask` builds `parents_of_children_of_i` and then returns without
        using it, so the "parents of common children are married" step is NOT
        implemented. It does not matter for OUR DAG, because every parent of
        `x_c` is also an ancestor of `x_c`, so the `is_ancestor` outer product
        already couples them, but a future DAG where that is untrue would silently
        lose the step.
        """
        import inspect

        from probjax.utils.graph import faithfull_mask

        src = inspect.getsource(faithfull_mask)
        assert "parents_of_children_of_i" in src, "upstream renamed it"
        # It appears exactly three times: two assignment targets plus one read
        # inside the second assignment's own right-hand side. Anything else means
        # the value is now consumed and this note is stale.
        assert src.count("parents_of_children_of_i") == 3
        returns = [ln for ln in src.splitlines() if ln.strip().startswith("return")]
        assert returns, "could not find a return statement"
        assert all("parents_of_children_of_i" not in ln for ln in returns)


class TestBaseMask:
    def test_directed_edge_count(self, sch, seg, lay):
        """5 shared + 12 knots to every chunk, 2 levels to their own block only."""
        A = segmented_base_mask(sch, seg)
        assert A.shape == (lay["n_tokens"], lay["n_tokens"]) == (62, 62)
        want = len(lay["shared"]) * N_SEG + len(lay["knots"]) * N_SEG + 2 * N_BLOCK * 7
        assert int(A.sum()) == want == 665

    def test_only_theta_are_parents_and_only_data_are_children(self, sch, seg, lay):
        A = segmented_base_mask(sch, seg)
        td = lay["theta_dim"]
        assert not A[:, :td].any(), "no theta token may be a child"
        assert not A[td:, :].any(), "no data token may be a parent"

    def test_block_levels_reach_only_their_own_block(self, sch, seg, lay):
        A = segmented_base_mask(sch, seg)
        td = lay["theta_dim"]
        bos = seg.block_of_segment()
        for grp, idx in lay["block_levels"].items():
            for b, tok in enumerate(idx):
                for c in range(N_SEG):
                    assert bool(A[tok, td + c]) == (bos[c] == b), (grp, b, c)


class TestDerivedMask:
    @pytest.fixture(scope="class")
    def mask(self, sch, seg):
        return derive_edge_mask(sch, seg, "faithfull")

    def test_none_mode_is_a_real_no_op(self, sch, seg):
        """G7: the ablation switch must be genuine, not an all-ones matrix."""
        assert derive_edge_mask(sch, seg, "none") is None

    def test_unknown_mode_raises(self, sch, seg):
        with pytest.raises(KeyError, match="Unknown edge_mask_mode"):
            derive_edge_mask(sch, seg, "definitely_not_a_mode")

    def test_all_modes_build(self, sch, seg):
        for m in EDGE_MASK_MODES:
            out = derive_edge_mask(sch, seg, m)
            assert out is None or out.shape == (62, 62)

    def test_symmetric(self, mask):
        """Attention is symmetric; probjax leaves it directed."""
        assert np.array_equal(mask, mask.T)

    def test_d_b_attends_exactly_its_own_block(self, sch, seg, lay, mask):
        """The DERIVED half of the mask, not asserted by construction."""
        td = lay["theta_dim"]
        bos = seg.block_of_segment()
        for idx in lay["block_levels"].values():
            for b, tok in enumerate(idx):
                for c in range(N_SEG):
                    assert bool(mask[tok, td + c]) == (bos[c] == b)

    def test_no_cross_block_level_coupling(self, lay, mask):
        """`d_b <-> d_b'` must be ABSENT: two block deviations share no child.

        This is the sparsity the parametrisation buys; a hard sum-to-zero
        alternative would make block 4 a shared child and destroy it.
        """
        for idx in lay["block_levels"].values():
            for bi, i in enumerate(idx):
                for bj, j in enumerate(idx):
                    if bi != bj:
                        assert not mask[i, j], f"blocks {bi},{bj} coupled"

    def test_globals_and_same_block_levels_are_coupled(self, lay, mask):
        """The other derived half: shared parents of a common child get married."""
        s, k = lay["shared"][0], lay["knots"][0]
        assert mask[s, k], "theta_s and the knots must be coupled"
        d_oms = lay["block_levels"]["block_level_oms"]
        d_tm = lay["block_levels"]["block_level_tm"]
        assert mask[s, d_oms[0]], "theta_s and d_b must be coupled"
        for b in range(N_BLOCK):
            assert mask[d_oms[b], d_tm[b]], f"same-block OMS/TM levels, b={b}"

    def test_no_data_to_data_edges(self, lay, mask):
        """Chunks share no child, so they are never coupled to each other."""
        td = lay["theta_dim"]
        block = mask[td:, td:]
        assert int(block.sum()) == N_SEG, "only the diagonal should survive"

    def test_removal_fraction_is_measured_not_assumed(self, sch, seg):
        """The DERIVED mask removes **48%** of 62x62.

        Pinned as a number so a change to the DAG, the schema or probjax moves it
        loudly.
        """
        s = edge_mask_summary(sch, seg, "faithfull")
        assert s["n_tokens"] == 62
        assert s["n_cross_block_edges"] == 0
        assert 0.40 < s["removal_fraction"] < 0.55
        assert s["removal_fraction"] == pytest.approx(0.476, abs=0.02)

    def test_min_faithfull_is_sparser_than_faithfull(self, sch, seg):
        a = derive_edge_mask(sch, seg, "faithfull").sum()
        b = derive_edge_mask(sch, seg, "min_faithfull").sum()
        assert b < a

    def test_theta_is_never_isolated(self, lay, mask):
        """Every theta token must reach at least one data token, or it is unlearnable."""
        td = lay["theta_dim"]
        for i in range(td):
            assert mask[i, td:].any(), f"theta token {i} sees no data"


class TestLegacySchemaStillWorks:
    def test_single_segment_schema_has_no_block_levels(self):
        sch = with_cosmo_group(default_schema(), cosmo_group())
        seg = SegmentConfig()                     # n_seg = 1
        lay = token_layout(sch, seg)
        assert lay["block_levels"] == {}
        A = segmented_base_mask(sch, seg)
        assert A.shape == (sch.theta_dim + 1,) * 2
        # every theta parents the single data token
        assert int(A.sum()) == len(lay["shared"]) + len(lay["knots"])
        m = derive_edge_mask(sch, seg, "faithfull")
        assert m.shape == A.shape
        assert np.array_equal(m, m.T)


class TestItIsREACHABLEFromAConfig:
    """A mask that is implemented and tested must also be WIRED.

    Every other test in this file calls `derive_edge_mask` directly. None of
    them goes through `make_attention_mask`, which is the only path
    `build_score_network` uses, so without these `attention_mask_mode: derived`
    could raise `KeyError` and be unreachable from any config. The lesson is
    G7's own, one level up: a feature that is implemented and tested
    but not plumbed passes every test that tests the implementation.
    """

    @pytest.fixture(scope="class")
    def schema(self):
        import yaml

        from simreturn.cli.common import materialise_schema

        return materialise_schema(
            yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
        )

    def test_make_attention_mask_accepts_derived(self, schema):
        import numpy as np

        from simreturn.model.conditioning import make_attention_mask

        ek = {"n_seg": 35, "n_block": 5}
        m = make_attention_mask(
            "derived", schema.theta_dim, 162, [(i, i + 1) for i in range(35)],
            schema=schema, embedder_kwargs=ek,
        )
        a = np.asarray(m)
        assert a.shape == (schema.theta_dim + 35,) * 2
        # the 48% the removal-fraction test pins
        removed = 1.0 - float(a.sum()) / a.size
        assert 0.45 < removed < 0.50, removed

    def test_derived_min_is_sparser_than_derived(self, schema):
        import numpy as np

        from simreturn.model.conditioning import make_attention_mask

        ek = {"n_seg": 35, "n_block": 5}
        a = np.asarray(make_attention_mask("derived", schema.theta_dim, 162, None,
                                           schema=schema, embedder_kwargs=ek))
        b = np.asarray(make_attention_mask("derived_min", schema.theta_dim, 162, None,
                                           schema=schema, embedder_kwargs=ek))
        assert b.sum() < a.sum()

    def test_it_refuses_rather_than_silently_falling_back(self, schema):
        from simreturn.model.conditioning import make_attention_mask

        with pytest.raises(ValueError, match="n_seg"):
            make_attention_mask("derived", schema.theta_dim, 162, None,
                                schema=schema, embedder_kwargs={})
        with pytest.raises(ValueError, match="schema"):
            make_attention_mask("derived", schema.theta_dim, 162, None,
                                embedder_kwargs={"n_seg": 35, "n_block": 5})
