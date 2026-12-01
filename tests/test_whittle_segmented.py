"""The Whittle reference, and G13's exact cross-check against the Wishart.

`@pytest.mark.backgrounds`.

G13 is the one that earns its place: build the partition degenerately so
`n_cg = n_fine` and every `N_j = 1`, then

    Wishart:  sum_j -N_j (tr(C^-1 S_j) + ln det C_j)     with S_j = z_j z_j^H
    Whittle:  sum_k -(z_k^H C^-1 z_k + ln det C_k)

are **exactly equal**, because `tr(C^-1 z z^H) = z^H C^-1 z`. Any disagreement in
the THETA dependence is a bug in one of the two implementations, and this is a
cheap way to find it that does not rely on either being "obviously right".
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

ORBITS_ROOT = "tests/fixtures/orbits"


def _cfg(n_seg=35, n_block=5, n_cg=None):
    import yaml

    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
    cfg["segments"]["n_seg"] = n_seg
    cfg["segments"]["n_block"] = n_block
    cfg["glitch"]["rate_hz"] = 0.0
    cfg["glitch"]["n_max"] = 0
    cfg["glitch"]["family"] = None
    if n_cg is not None:
        cfg["freq"]["n_cg"] = n_cg
    return cfg


@pytest.fixture(scope="module")
def env():
    import jax

    jax.config.update("jax_enable_x64", True)
    from simreturn.cli.common import materialise_metadata
    from simreturn.reference.whittle_segmented import (
        build_segmented_whittle_loglikelihood,
    )
    from simreturn.simulator.simulate_segmented import (
        build_segmented_simulator_context,
    )
    from simreturn.simulator.templates import make_noise_signal_models

    meta = materialise_metadata(_cfg())
    models = make_noise_signal_models(meta, orbits_root=ORBITS_ROOT)
    ctx = build_segmented_simulator_context(models, meta)
    loglik, bundle = build_segmented_whittle_loglikelihood(meta, ORBITS_ROOT, ctx=ctx)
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


def _draw(env, theta, seed=0):
    import jax

    from simreturn.simulator.simulate_segmented import simulate_batch_segmented_jax

    S, z = simulate_batch_segmented_jax(
        jax.random.PRNGKey(seed), theta[None, :], env["ctx"], return_amplitudes=True,
    )
    return np.asarray(S)[0], np.asarray(z)[0]


# ---------------------------------------------------------------------------


class TestBasics:
    def test_shape_and_finiteness(self, env):
        import jax.numpy as jnp

        th = _theta(env["meta"], env["ctx"], d_oms=[-0.2, 0, 0.2, 0.1, -0.1])
        _, z = _draw(env, th, seed=1)
        assert z.shape == (env["ctx"].n_seg, env["ctx"].n_fine, 3)
        val = env["loglik"](jnp.asarray(th), jnp.asarray(z))
        assert np.isfinite(float(val))

    def test_peaks_near_the_truth(self, env):
        import jax.numpy as jnp

        ctx = env["ctx"]
        th = _theta(env["meta"], ctx, d_oms=[-0.3, -0.15, 0.0, 0.15, 0.3])
        _, z = _draw(env, th, seed=2)
        base = float(env["loglik"](jnp.asarray(th), jnp.asarray(z)))
        for shift in (0.3, -0.3):
            bad = th.copy()
            bad[ctx.oms_theta_idx] += shift
            assert float(env["loglik"](jnp.asarray(bad), jnp.asarray(z))) < base

    def test_sensitive_to_the_block_levels(self, env):
        import jax.numpy as jnp

        ctx = env["ctx"]
        truth = [-0.3, -0.15, 0.0, 0.15, 0.3]
        th = _theta(env["meta"], ctx, d_oms=truth)
        _, z = _draw(env, th, seed=3)
        base = float(env["loglik"](jnp.asarray(th), jnp.asarray(z)))
        wrong = _theta(env["meta"], ctx, d_oms=list(reversed(truth)))
        assert float(env["loglik"](jnp.asarray(wrong), jnp.asarray(z))) < base

    def test_presence_drops_a_chunk_exactly(self, env):
        import jax.numpy as jnp

        ctx = env["ctx"]
        th = _theta(env["meta"], ctx)
        _, z = _draw(env, th, seed=4)
        pres = np.ones(ctx.n_seg, dtype=bool)
        pres[[2, 9]] = False
        got = float(env["loglik"](jnp.asarray(th), jnp.asarray(z), None, jnp.asarray(pres)))
        z2 = z.copy()
        full = float(env["loglik"](jnp.asarray(th), jnp.asarray(z2)))
        # dropping chunks can only remove terms
        assert got != full
        # and equals the sum over the kept chunks
        keep = np.flatnonzero(pres)
        parts = []
        for c in keep:
            p1 = np.zeros(ctx.n_seg, dtype=bool)
            p1[c] = True
            parts.append(float(env["loglik"](
                jnp.asarray(th), jnp.asarray(z), None, jnp.asarray(p1)
            )))
        assert got == pytest.approx(sum(parts), rel=1e-10)

    def test_mu_shifts_the_residual(self, env):
        """A deterministic mean must enter as `z - mu`, not be ignored."""
        import jax.numpy as jnp

        th = _theta(env["meta"], env["ctx"])
        _, z = _draw(env, th, seed=5)
        base = float(env["loglik"](jnp.asarray(th), jnp.asarray(z)))
        with_mu = float(env["loglik"](
            jnp.asarray(th), jnp.asarray(z), jnp.asarray(z)
        ))
        # mu == z leaves a zero residual, which is the maximum of the quadratic
        assert with_mu > base

    def test_jits_and_vmaps_and_differentiates(self, env):
        import jax
        import jax.numpy as jnp

        ctx = env["ctx"]
        th = _theta(env["meta"], ctx)
        _, z = _draw(env, th, seed=6)
        zj = jnp.asarray(z)
        f = jax.jit(jax.vmap(lambda t: env["loglik"](t, zj)))
        out = np.asarray(f(jnp.asarray(np.tile(th, (3, 1)))))
        assert out.shape == (3,) and np.allclose(out, out[0], rtol=1e-12)
        g = np.asarray(jax.grad(lambda t: env["loglik"](t, zj))(jnp.asarray(th)))
        assert np.isfinite(g).all()
        assert np.abs(g[ctx.d_oms_theta_idx]).max() > 0


class TestG13WhittleEqualsWishart:
    """`n_cg = n_fine` -> every `N_j = 1` -> the two references coincide exactly."""

    @pytest.fixture(scope="class")
    def degenerate(self):
        import jax

        jax.config.update("jax_enable_x64", True)
        from simreturn.cli.common import materialise_metadata
        from simreturn.reference.whittle_segmented import (
            build_segmented_whittle_loglikelihood,
            degenerate_partition_metadata,
        )
        from simreturn.reference.wishart_segmented import (
            build_segmented_wishart_loglikelihood,
        )
        from simreturn.simulator.simulate_segmented import (
            build_segmented_simulator_context,
        )
        from simreturn.simulator.templates import make_noise_signal_models

        # A short chunk so `n_fine` is modest; `n_cg` must be a VALID hybrid
        # grid on it before `degenerate_partition_metadata` replaces it with
        # `n_fine`, because materialising the config builds the partition.
        cfg = _cfg(n_seg=4, n_block=2, n_cg=24)
        cfg["freq"]["t_obs_seconds"] = 3600.0
        cfg["freq"]["f_min"] = 2.0 / 3600.0
        cfg["freq"]["f_max"] = 2.0e-2
        # T_chunk IS freq.t_obs_seconds; the optional cross-check key must follow.
        cfg["segments"]["t_chunk_seconds"] = 3600.0
        cfg["noise"]["knot_placement"] = {"warp_p": 1.4}
        meta = materialise_metadata(cfg)
        meta = degenerate_partition_metadata(meta)
        part = meta.freq.hybrid_partition()
        assert int(part.n_per_bin.min()) == int(part.n_per_bin.max()) == 1
        models = make_noise_signal_models(meta, orbits_root=ORBITS_ROOT)
        ctx = build_segmented_simulator_context(models, meta)
        wh, _ = build_segmented_whittle_loglikelihood(
            meta, ORBITS_ROOT, ctx=ctx, match_simulator_regulariser=True,
        )
        wi, wb = build_segmented_wishart_loglikelihood(meta, ORBITS_ROOT, ctx=ctx)
        return dict(meta=meta, ctx=ctx, whittle=wh, wishart=wi, wbundle=wb)

    def test_every_bin_has_dof_one(self, degenerate):
        p = degenerate["ctx"].partition
        assert p.n_cg == p.n_fine
        assert np.array_equal(p.n_per_bin, np.ones(p.n_cg, dtype=np.int64))
        assert np.allclose(p.f_rep, p.fine_freqs)

    def test_the_two_references_agree_up_to_a_constant(self, degenerate):
        """Equal in their THETA dependence, which is all a likelihood must be.

        The Whittle path adds the simulator's `eps I` regulariser to `C` and the
        Wishart path does not, so the two differ by a theta-dependent-but-tiny
        amount; both drop `-n log pi`. Compared as DIFFERENCES across theta, which
        is the quantity any sampler actually uses.
        """
        import jax
        import jax.numpy as jnp

        from simreturn.simulator.simulate_segmented import simulate_batch_segmented_jax

        ctx = degenerate["ctx"]
        meta = degenerate["meta"]
        th0 = _theta(meta, ctx, d_oms=[-0.2, 0.2], d_tm=[0.1, -0.1])
        S, z = simulate_batch_segmented_jax(
            jax.random.PRNGKey(11), th0[None, :], ctx, return_amplitudes=True,
        )
        S, z = jnp.asarray(np.asarray(S)[0]), jnp.asarray(np.asarray(z)[0])

        # S_j must literally be z z^H at N_j = 1
        S_from_z = np.einsum("sni,snj->snij", np.asarray(z), np.conjugate(np.asarray(z)))
        rel = np.abs(S_from_z - np.asarray(S)) / np.maximum(np.abs(np.asarray(S)), 1e-300)
        assert rel.max() < 1e-12

        deltas = []
        for shift in (0.0, 0.1, -0.15, 0.25):
            th = th0.copy()
            th[ctx.oms_theta_idx] += shift
            a = float(degenerate["whittle"](jnp.asarray(th), z))
            b = float(degenerate["wishart"](jnp.asarray(th), S))
            deltas.append(a - b)
        deltas = np.asarray(deltas)
        spread = float(np.abs(deltas - deltas[0]).max())
        scale = abs(
            float(degenerate["wishart"](jnp.asarray(th0), S))
            - float(degenerate["wishart"](
                jnp.asarray(th0 + 0.1 * np.isin(
                    np.arange(len(th0)), ctx.oms_theta_idx
                )), S,
            ))
        )
        assert scale > 0
        assert spread / scale < 1e-6, (
            f"theta dependence differs by {spread:.3e} against a {scale:.3e} scale"
        )

    def test_exactly_equal_without_the_regulariser(self, degenerate):
        """With the same `C`, the identity `tr(C^-1 z z^H) = z^H C^-1 z` is exact."""
        import jax
        import jax.numpy as jnp

        from simreturn.reference.whittle_segmented import (
            build_segmented_whittle_loglikelihood,
        )
        from simreturn.simulator.simulate_segmented import simulate_batch_segmented_jax

        ctx, meta = degenerate["ctx"], degenerate["meta"]
        wh_raw, _ = build_segmented_whittle_loglikelihood(
            meta, ORBITS_ROOT, ctx=ctx, match_simulator_regulariser=False,
        )
        th = _theta(meta, ctx, d_oms=[-0.2, 0.2])
        S, z = simulate_batch_segmented_jax(
            jax.random.PRNGKey(12), th[None, :], ctx, return_amplitudes=True,
        )
        S, z = jnp.asarray(np.asarray(S)[0]), jnp.asarray(np.asarray(z)[0])
        a = float(wh_raw(jnp.asarray(th), z))
        b = float(degenerate["wishart"](jnp.asarray(th), S))
        assert a == pytest.approx(b, rel=1e-9), f"{a} vs {b}"

    def test_the_regulariser_matters_only_negligibly(self, degenerate):
        """The sim's `eps` is ~4e-5 of the null eigenvalue at f_min."""
        import jax
        import jax.numpy as jnp

        from simreturn.reference.whittle_segmented import (
            build_segmented_whittle_loglikelihood,
        )
        from simreturn.simulator.simulate_segmented import simulate_batch_segmented_jax

        ctx, meta = degenerate["ctx"], degenerate["meta"]
        wh_on, _ = build_segmented_whittle_loglikelihood(meta, ORBITS_ROOT, ctx=ctx)
        wh_off, _ = build_segmented_whittle_loglikelihood(
            meta, ORBITS_ROOT, ctx=ctx, match_simulator_regulariser=False,
        )
        th = _theta(meta, ctx)
        _, z = simulate_batch_segmented_jax(
            jax.random.PRNGKey(13), th[None, :], ctx, return_amplitudes=True,
        )
        z = jnp.asarray(np.asarray(z)[0])
        a = float(wh_on(jnp.asarray(th), z))
        b = float(wh_off(jnp.asarray(th), z))
        assert a == pytest.approx(b, rel=1e-6)

    def test_wishart_backend_still_drops_the_degenerate_normalisation(self):
        """The reason `N_j = 1 < p = 3` is safe at all."""
        import inspect

        from backgrounds.analysis import wishart_loglikelihood

        src = inspect.getsource(wishart_loglikelihood)
        assert "cov_sample" in src
        assert "det(cov_sample)" not in src
        # only the model determinant appears
        assert src.count("jnp.log(det)") == 1


class TestCostShape:
    def test_inversion_count_grows_by_the_documented_factor(self, env):
        """The 5.15x inversion count, as arithmetic rather than a claim.

        The Wishart path inverts `n_block x n_cg`; this one inverts
        `n_block x n_fine`. The exact-C_bar Wishart stays cheap because its count
        does NOT grow; this path gives that up, so the number is pinned here.
        """
        ctx = env["ctx"]
        wishart_inversions = ctx.n_block * ctx.n_cg
        whittle_inversions = ctx.n_block * ctx.n_fine
        assert wishart_inversions == 5 * 162 == 810
        assert whittle_inversions == 5 * 834 == 4170
        assert whittle_inversions / wishart_inversions == pytest.approx(5.15, abs=0.02)
        # quadratic forms vs traces
        assert ctx.n_seg * ctx.n_fine == 29190
        assert ctx.n_seg * ctx.n_cg == 5670
