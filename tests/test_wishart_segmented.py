"""Segmented Wishart reference: G2's structural half and G6.

`@pytest.mark.backgrounds`.

G2's load-bearing assertion is that the reference's `C_bar` and the simulator's
are the SAME object, not two numbers that happen to agree: the exact-bin-mean
design rests on there being one implementation.

G6 items covered here: the reduction at `n_seg = 1`, the sum-of-chunks identity,
and the degenerate-Wishart safety at `N_j = 1 < p = 3` that G13 also names. The
seam invariant (glitch non-centrality) belongs with the L1 machinery and is not
touched here, since the segmented reference uses `reference.likelihood: background`.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

ORBITS_ROOT = "tests/fixtures/orbits"


def _cfg(n_seg=35, n_block=5, glitch=False):
    import yaml

    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
    cfg["segments"]["n_seg"] = n_seg
    cfg["segments"]["n_block"] = n_block
    if not glitch:
        cfg["glitch"]["rate_hz"] = 0.0
        cfg["glitch"]["n_max"] = 0
        cfg["glitch"]["family"] = None
    return cfg


@pytest.fixture(scope="module")
def env():
    import jax

    jax.config.update("jax_enable_x64", True)
    from simreturn.cli.common import materialise_metadata
    from simreturn.reference.wishart_segmented import (
        build_segmented_wishart_loglikelihood,
    )
    from simreturn.simulator.simulate_segmented import (
        build_segmented_simulator_context,
    )
    from simreturn.simulator.templates import make_noise_signal_models

    meta = materialise_metadata(_cfg())
    models = make_noise_signal_models(meta, orbits_root=ORBITS_ROOT)
    ctx = build_segmented_simulator_context(models, meta)
    loglik, bundle = build_segmented_wishart_loglikelihood(
        meta, ORBITS_ROOT, ctx=ctx,
    )
    return dict(meta=meta, models=models, ctx=ctx, loglik=loglik, bundle=bundle)


def _theta(meta, ctx, d_oms=None, d_tm=None):
    th = np.zeros(meta.schema.theta_dim, dtype=np.float64)
    for i, s in enumerate(meta.schema.specs):
        th[i] = s.loc if s.prior == "normal" else 0.5 * (s.low + s.high)
    th[0], th[1], th[2] = -42.5, -2.7, -2.7
    th[meta.schema.index_of("log10_omega_cosmo")] = -11.0
    th[meta.schema.index_of("n_t_cosmo")] = 0.0
    if d_oms is not None:
        th[ctx.d_oms_theta_idx] = d_oms
    if d_tm is not None:
        th[ctx.d_tm_theta_idx] = d_tm
    return th


def _draw(env, theta, seed=0, n=1):
    import jax

    from simreturn.simulator.simulate_segmented import simulate_batch_segmented_jax

    S = simulate_batch_segmented_jax(
        jax.random.PRNGKey(seed), np.tile(theta, (n, 1)), env["ctx"],
    )
    return np.asarray(S)


# ---------------------------------------------------------------------------


class TestG2SharedCBar:
    def test_reference_calls_the_simulators_own_c_bar(self, env):
        """Structural: one implementation, so the bias is zero by construction."""
        import inspect

        from simreturn.reference import wishart_segmented

        src = inspect.getsource(wishart_segmented)
        assert "from ..simulator.simulate_segmented import block_C_bar_jax" in src
        assert "block_C_bar_jax(theta, ctx)" in src

    def test_c_bar_is_the_same_computation_as_the_simulators(self, env):
        """What matters is STRUCTURAL: one implementation, one context object.

        The load-bearing assertion is the last one: the reference holds the
        very same `SegmentedSimulatorContext` the simulator drew from, and
        `reference/wishart_segmented.py` calls `block_C_bar_jax` itself rather
        than re-deriving a bin mean. Two implementations that agree numerically
        today can drift; one implementation cannot disagree with itself.

        The numerical check is against a MEASURED repeat floor, not bit-equality:
        on GPU `jax.ops.segment_sum` lowers to an atomic scatter-add, so calling
        the same function twice on the same inputs already differs (~1e-16
        relative on GPU; exact on CPU).
        """
        import jax.numpy as jnp

        from simreturn.simulator.simulate_segmented import block_C_bar_jax

        th = _theta(env["meta"], env["ctx"], d_oms=[-0.2, 0, 0.2, 0.1, -0.1])
        a = np.asarray(block_C_bar_jax(jnp.asarray(th), env["ctx"]))
        b = np.asarray(block_C_bar_jax(jnp.asarray(th), env["bundle"].ctx))
        s = np.maximum(np.abs(a), np.abs(b))
        s = np.where(s == 0.0, 1.0, s)
        assert float(np.max(np.abs(a - b) / s)) < 1e-14
        assert env["bundle"].ctx is env["ctx"]


class TestG6Consistency:
    def test_equals_the_sum_over_chunks(self, env):
        """The block reduction must reproduce a per-chunk evaluation exactly."""
        import jax.numpy as jnp

        from simreturn.reference.wishart_segmented import single_chunk_loglikelihood
        from simreturn.simulator.simulate_segmented import block_C_bar_jax

        ctx, bundle = env["ctx"], env["bundle"]
        th = _theta(env["meta"], ctx, d_oms=[-0.3, -0.15, 0.0, 0.15, 0.3])
        S = _draw(env, th, seed=1)[0]                       # (n_seg, n_cg, 3, 3)
        got = float(env["loglik"](jnp.asarray(th), jnp.asarray(S)))

        C_bar = block_C_bar_jax(jnp.asarray(th), ctx)
        bos = bundle.block_of_segment
        want = sum(
            float(single_chunk_loglikelihood(
                C_bar[bos[c]], jnp.asarray(S[c]), bundle.n_per_bin
            ))
            for c in range(ctx.n_seg)
        )
        assert got == pytest.approx(want, rel=1e-10)

    def test_one_chunk_per_block_reduces_to_the_plain_wishart_form(self):
        """G6 item 1, in its achievable form, at the smallest valid config.

        Two departures from a naive statement, both deliberate:

        1. "Reduces bit-exactly to `reference/wishart.py`" cannot hold, and the
           reason IS the design rather than a defect: `reference/wishart.py` evaluates
           `C` at the coarse-bin representative of a model built on the COARSE grid,
           while this one uses the exact bin mean of a FINE-grid model. Those differ by
           design (the exact bin mean is the point). What is bit-exact is the reduction
           to the same FORM, `wishart_loglikelihood(C_bar, S, N_j)`.
        2. `n_seg = 1, n_block = 1` is refused by the config guards: with
           one block there is nothing for a block level to deviate between, and a
           `segments.n_seg = 1` run is not a segmented run at all. The smallest
           VALID configuration that exercises the same reduction is
           `n_seg = n_block = 2`, where `seg_per_block = 1` so the block average is
           a division by one and the comparison stays bit-exact.
        """
        import jax
        import jax.numpy as jnp
        from backgrounds.analysis import wishart_loglikelihood

        jax.config.update("jax_enable_x64", True)
        from simreturn.cli.common import materialise_metadata
        from simreturn.reference.wishart_segmented import (
            build_segmented_wishart_loglikelihood,
        )
        from simreturn.simulator.simulate_segmented import (
            block_C_bar_jax,
            build_segmented_simulator_context,
            simulate_batch_segmented_jax,
        )
        from simreturn.simulator.templates import make_noise_signal_models

        meta = materialise_metadata(_cfg(n_seg=2, n_block=2))
        assert meta.segments.seg_per_block == 1
        models = make_noise_signal_models(meta, orbits_root=ORBITS_ROOT)
        ctx = build_segmented_simulator_context(models, meta)
        loglik, bundle = build_segmented_wishart_loglikelihood(meta, ORBITS_ROOT, ctx=ctx)

        th = _theta(meta, ctx, d_oms=[-0.2, 0.2], d_tm=[0.1, -0.1])
        S = np.asarray(
            simulate_batch_segmented_jax(jax.random.PRNGKey(3), th[None, :], ctx)
        )[0]
        got = float(loglik(jnp.asarray(th), jnp.asarray(S)))
        C_bar = block_C_bar_jax(jnp.asarray(th), ctx)
        dof = jnp.asarray(bundle.n_per_bin, dtype=jnp.float64)
        want = sum(
            float(wishart_loglikelihood(C_bar[c], jnp.asarray(S[c]), dof))
            for c in range(2)
        )
        assert got == want, "one chunk per block must reduce EXACTLY to the plain form"

    def test_a_non_segmented_config_is_refused(self):
        """`n_seg = 1` is not a segmented run; the guards say so rather than
        silently building a degenerate one."""
        from simreturn.cli.common import materialise_metadata

        cfg = _cfg(n_seg=1, n_block=1)
        cfg["schema"]["block_levels"] = True
        with pytest.raises(ValueError, match="nothing to deviate between"):
            materialise_metadata(cfg)
        cfg["schema"]["block_levels"] = False
        with pytest.raises(ValueError, match="segmented_fine_cholesky"):
            materialise_metadata(cfg)

    def test_finite_and_degenerate_safe_at_low_dof(self, env):
        """56 of 162 bins have `N_j = 1 < p = 3`; the density would be `0^{-2}`.

        Safe only because `wishart_loglikelihood` drops every theta-independent
        term. Asserted directly, because a backend change would reintroduce it.
        """
        import inspect

        import jax.numpy as jnp
        from backgrounds.analysis import wishart_loglikelihood

        src = inspect.getsource(wishart_loglikelihood)
        assert "det(cov_sample)" not in src and "logdet_sample" not in src
        p = env["ctx"].partition
        assert int((p.n_per_bin == 1).sum()) > 0

        th = _theta(env["meta"], env["ctx"])
        S = _draw(env, th, seed=4)[0]
        val = float(env["loglik"](jnp.asarray(th), jnp.asarray(S)))
        assert np.isfinite(val)

    def test_peaks_near_the_truth(self, env):
        """A displaced theta must score worse: the basic sanity of a likelihood."""
        import jax.numpy as jnp

        ctx = env["ctx"]
        th = _theta(env["meta"], ctx, d_oms=[-0.3, -0.15, 0.0, 0.15, 0.3])
        S = _draw(env, th, seed=5, n=1)[0]
        base = float(env["loglik"](jnp.asarray(th), jnp.asarray(S)))
        for shift in (0.3, -0.3):
            bad = th.copy()
            bad[ctx.oms_theta_idx] += shift
            assert float(env["loglik"](jnp.asarray(bad), jnp.asarray(S))) < base

    def test_sensitive_to_the_per_block_levels(self, env):
        """The block levels must actually enter: otherwise theta=27 is theta=17."""
        import jax.numpy as jnp

        ctx = env["ctx"]
        truth = [-0.3, -0.15, 0.0, 0.15, 0.3]
        th = _theta(env["meta"], ctx, d_oms=truth)
        S = _draw(env, th, seed=6)[0]
        base = float(env["loglik"](jnp.asarray(th), jnp.asarray(S)))
        wrong = _theta(env["meta"], ctx, d_oms=list(reversed(truth)))
        assert float(env["loglik"](jnp.asarray(wrong), jnp.asarray(S))) < base

    def test_block_levels_are_identified_per_block(self, env):
        """Perturbing ONE block's level must change logL, and by less than
        perturbing all five, i.e. each block is separately constrained."""
        import jax.numpy as jnp

        ctx = env["ctx"]
        th = _theta(env["meta"], ctx)
        S = _draw(env, th, seed=7)[0]
        base = float(env["loglik"](jnp.asarray(th), jnp.asarray(S)))
        one = th.copy()
        one[ctx.d_oms_theta_idx[2]] += 0.1
        allf = th.copy()
        allf[ctx.d_oms_theta_idx] += 0.1
        d_one = base - float(env["loglik"](jnp.asarray(one), jnp.asarray(S)))
        d_all = base - float(env["loglik"](jnp.asarray(allf), jnp.asarray(S)))
        assert d_one > 0
        assert d_all > d_one


class TestPresence:
    def test_absent_chunks_do_not_contribute(self, env):
        """A dropped chunk must be exactly equivalent to not having drawn it."""
        import jax.numpy as jnp

        ctx = env["ctx"]
        th = _theta(env["meta"], ctx, d_oms=[-0.2, 0, 0.2, 0.1, -0.1])
        S = _draw(env, th, seed=8)[0]
        pres = np.ones(ctx.n_seg, dtype=bool)
        pres[[0, 17]] = False
        got = float(env["loglik"](jnp.asarray(th), jnp.asarray(S), jnp.asarray(pres)))

        from simreturn.reference.wishart_segmented import single_chunk_loglikelihood
        from simreturn.simulator.simulate_segmented import block_C_bar_jax

        C_bar = block_C_bar_jax(jnp.asarray(th), ctx)
        bos = env["bundle"].block_of_segment
        want = sum(
            float(single_chunk_loglikelihood(
                C_bar[bos[c]], jnp.asarray(S[c]), env["bundle"].n_per_bin
            ))
            for c in range(ctx.n_seg) if pres[c]
        )
        assert got == pytest.approx(want, rel=1e-10)

    def test_all_present_matches_the_default(self, env):
        import jax.numpy as jnp

        th = _theta(env["meta"], env["ctx"])
        S = _draw(env, th, seed=9)[0]
        a = float(env["loglik"](jnp.asarray(th), jnp.asarray(S)))
        b = float(env["loglik"](
            jnp.asarray(th), jnp.asarray(S),
            jnp.ones(env["ctx"].n_seg, dtype=bool),
        ))
        assert a == pytest.approx(b, rel=1e-12)

    def test_a_fully_dropped_block_is_finite(self, env):
        """Block 0 entirely absent: its DOF is zero and it must contribute 0."""
        import jax.numpy as jnp

        ctx = env["ctx"]
        th = _theta(env["meta"], ctx)
        S = _draw(env, th, seed=10)[0]
        pres = np.ones(ctx.n_seg, dtype=bool)
        pres[np.asarray(ctx.block_of_segment) == 0] = False
        val = float(env["loglik"](jnp.asarray(th), jnp.asarray(S), jnp.asarray(pres)))
        assert np.isfinite(val)
        # and block 0's level is then unconstrained: perturbing it changes nothing
        moved = th.copy()
        moved[ctx.d_oms_theta_idx[0]] += 0.5
        val2 = float(env["loglik"](jnp.asarray(moved), jnp.asarray(S), jnp.asarray(pres)))
        assert val2 == pytest.approx(val, rel=1e-12)


class TestJaxUsability:
    def test_jits_and_vmaps(self, env):
        """eryn needs `jit(vmap(loglik, in_axes=(0, None)))`."""
        import jax
        import jax.numpy as jnp

        ctx = env["ctx"]
        th = _theta(env["meta"], ctx)
        S = jnp.asarray(_draw(env, th, seed=11)[0])
        batch = jnp.asarray(np.tile(th, (4, 1)))
        f = jax.jit(jax.vmap(env["loglik"], in_axes=(0, None)))
        out = np.asarray(f(batch, S))
        assert out.shape == (4,)
        assert np.allclose(out, out[0], rtol=1e-12)

    def test_gradient_is_finite(self, env):
        import jax
        import jax.numpy as jnp

        ctx = env["ctx"]
        th = _theta(env["meta"], ctx)
        S = jnp.asarray(_draw(env, th, seed=12)[0])
        g = jax.grad(lambda t: env["loglik"](t, S))(jnp.asarray(th))
        assert np.isfinite(np.asarray(g)).all()
        # the block levels must have non-zero gradient
        assert np.abs(np.asarray(g)[ctx.d_oms_theta_idx]).max() > 0


class TestBlockedProposal:
    def test_groups_partition_theta(self, env):
        from simreturn.reference.wishart_segmented import blocked_proposal_groups

        meta = env["meta"]
        groups = blocked_proposal_groups(meta.schema, meta.segments)
        flat = [i for g in groups for i in g]
        assert sorted(flat) == list(range(meta.schema.theta_dim))
        assert len(flat) == len(set(flat)), "groups must be disjoint"

    def test_one_group_per_block_plus_the_globals(self, env):
        from simreturn.reference.wishart_segmented import blocked_proposal_groups

        meta = env["meta"]
        groups = blocked_proposal_groups(meta.schema, meta.segments)
        assert len(groups) == 1 + meta.segments.n_block
        assert len(groups[0]) == 17          # 3 galaxy + 12 knots + 2 cosmo
        for g in groups[1:]:
            assert len(g) == 2               # d_oms_blk{b} and d_tm_blk{b}

    def test_same_block_components_move_together(self, env):
        """`d_oms_blk1` and `d_tm_blk1` share block 1's chunks as children."""
        from simreturn.reference.wishart_segmented import blocked_proposal_groups

        meta = env["meta"]
        ctx = env["ctx"]
        groups = blocked_proposal_groups(meta.schema, meta.segments)
        for b, g in enumerate(groups[1:]):
            assert set(g) == {int(ctx.d_oms_theta_idx[b]), int(ctx.d_tm_theta_idx[b])}
