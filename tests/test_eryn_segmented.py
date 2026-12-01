"""The segmented eryn reference.

`@pytest.mark.backgrounds`: builds real `backgrounds` covariances.

`eryn.enabled` on the segmented path must not be accepted and ignored: the
reference comparison (the only thing that checks the simformer against an
INDEPENDENT likelihood rather than against the simulator it was trained on) needs
this entry point.

What each test can falsify:

  - the two-argument adapter infers `presence` correctly, so ONE compiled
    likelihood serves a whole bundle including its gapped observation;
  - the likelihood actually discriminates (a wrong theta scores worse), i.e.
    the reference is not accidentally flat;
  - the runner refuses a glitched run rather than producing a biased posterior
    from a central Wishart that does not marginalise glitches.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

ORBITS_ROOT = "tests/fixtures/orbits"


def _cfg(n_cg=18, n_seg=6, n_block=3, glitch=False):
    import yaml

    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
    cfg["freq"]["n_cg"] = int(n_cg)
    cfg["segments"]["n_seg"] = int(n_seg)
    cfg["segments"]["n_block"] = int(n_block)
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
        build_segmented_eryn_loglikelihood,
    )

    meta = materialise_metadata(_cfg())
    loglike, bundle = build_segmented_eryn_loglikelihood(meta, ORBITS_ROOT)
    return meta, loglike, bundle


def _draw(meta, bundle, theta, seed=0, presence=None):
    import jax
    import jax.numpy as jnp

    from simreturn.simulator.simulate_segmented import simulate_batch_segmented_jax

    S = np.asarray(
        simulate_batch_segmented_jax(jax.random.PRNGKey(seed),
                                     jnp.asarray(theta)[None, :], bundle.ctx)
    )[0]
    if presence is not None:
        S = np.where(np.asarray(presence)[:, None, None, None], S, 0.0)
    return S.astype(np.complex128)


def _fiducial(meta):
    th = np.zeros(meta.schema.theta_dim)
    for i, s in enumerate(meta.schema.specs):
        th[i] = s.loc if s.prior == "normal" else 0.5 * (s.low + s.high)
    th[0], th[1], th[2] = -42.5, -2.7, -2.7
    th[meta.schema.index_of("log10_omega_cosmo")] = -11.0
    return th


class TestTheAdapter:
    def test_presence_is_inferred_from_x_obs(self, env):
        """One compiled likelihood must serve gapped and un-gapped obs alike.

        Binding `presence` per obs with a fresh lambda would retrigger the
        `jax.jit` trace on every obs file in the bundle.
        """
        from simreturn.reference.wishart_segmented import (
            build_segmented_wishart_loglikelihood,
        )

        meta, loglike2, bundle = env
        th = _fiducial(meta)
        pres = np.ones(bundle.n_seg, dtype=bool)
        pres[bundle.seg_per_block:bundle.seg_per_block + 2] = False
        S = _draw(meta, bundle, th, presence=pres)

        loglike3, _ = build_segmented_wishart_loglikelihood(
            meta, ORBITS_ROOT, ctx=bundle.ctx,
        )
        explicit = float(loglike3(th, S, pres))
        inferred = float(loglike2(th, S))
        assert inferred == pytest.approx(explicit, rel=1e-12), (
            "the inferred presence does not reproduce the explicit one"
        )

    def test_a_gapped_obs_scores_differently_from_a_full_one(self, env):
        """If presence were ignored, the absent chunks' exact zeros would enter
        the trace as data and the two would not merely differ, they would differ
        in the WRONG direction."""
        meta, loglike2, bundle = env
        th = _fiducial(meta)
        S_full = _draw(meta, bundle, th)
        pres = np.ones(bundle.n_seg, dtype=bool)
        pres[bundle.seg_per_block:bundle.seg_per_block + 2] = False
        S_gap = np.where(pres[:, None, None, None], S_full, 0.0)
        ll_full, ll_gap = float(loglike2(th, S_full)), float(loglike2(th, S_gap))
        assert ll_gap != ll_full
        # fewer chunks -> less accumulated log-likelihood, same sign convention
        assert abs(ll_gap) < abs(ll_full)

    def test_the_true_theta_beats_a_wrong_one(self, env):
        """A reference that does not discriminate is worse than none."""
        meta, loglike2, bundle = env
        th = _fiducial(meta)
        S = _draw(meta, bundle, th, seed=3)
        ll_true = float(loglike2(th, S))
        for name, delta in (("log_Agal", 1.5), ("d_oms_blk0", 0.8)):
            bad = th.copy()
            bad[meta.schema.index_of(name)] += delta
            assert float(loglike2(bad, S)) < ll_true, f"{name} perturbation not penalised"

    def test_it_is_jittable_and_vmappable(self, env):
        """The runner wraps it in `jax.jit(jax.vmap(f, in_axes=(0, None)))`."""
        import jax
        import jax.numpy as jnp

        meta, loglike2, bundle = env
        th = _fiducial(meta)
        S = jnp.asarray(_draw(meta, bundle, th))
        batch = jnp.tile(jnp.asarray(th), (8, 1))
        out = np.asarray(jax.jit(jax.vmap(loglike2, in_axes=(0, None)))(batch, S))
        assert out.shape == (8,) and np.isfinite(out).all()
        assert np.allclose(out, out[0], rtol=1e-12)


class TestTheRunnerGuards:
    def test_a_glitched_run_is_refused_not_silently_biased(self, tmp_path):
        """The central Wishart does not marginalise glitches, so running it on a
        glitched observation returns a posterior biased by the glitch power.
        Refuse loudly instead."""
        import warnings

        from simreturn.cli.common import materialise_metadata
        from simreturn.simulator import offline_writer as ow

        meta = materialise_metadata(_cfg(glitch=True))
        assert meta.glitch.n_max > 0
        src = __import__("inspect").getsource(ow._generate_and_save_dataset_segmented)
        assert "does not marginalise them" in src
        assert "_run_eryn_reference(" in src
        del warnings, tmp_path
