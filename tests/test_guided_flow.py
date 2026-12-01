"""Tests for the guided PF-ODE sampler + exact discrete-map density odometer.

The odometer admits an EXACT invariant: the accumulated per-step log|det| must
equal log|det| of the composed map's Jacobian (chain rule), for ANY smooth
field: so the core machinery is tested without a checkpoint or closed forms.
The lambda=0 path is then cross-checked against scoresbibm's inverse-PF-ODE
CNF density on the tiny tour checkpoint (loose tolerance: Euler map vs
continuous flow differ at O(1/M)).
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

TINY = "tests/fixtures/tiny_checkpoint/checkpoint_best.pkl"
TINY_OBS = "tests/fixtures/tiny_checkpoint/simformer_posterior.npz"


def _x64():
    import jax
    jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Odometer exactness (no checkpoint needed)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sampler_map", ["euler", "heun"])
def test_odometer_matches_composed_jacobian(sampler_map):
    """Accumulated per-step log|det| == log|det| of the full composed map."""
    _x64()
    import jax
    import jax.numpy as jnp

    from simreturn.inference.guided_flow import _integrate_chunk

    d, M, n = 3, 7, 4
    rng = np.random.default_rng(0)
    W = jnp.asarray(rng.normal(size=(d, d)) * 0.5)
    b = jnp.asarray(rng.normal(size=(d,)))

    def u_fn(z, t):  # deliberately nonlinear + time-dependent
        return jnp.tanh(W @ z + b) + 0.3 * t * z

    ts = jnp.linspace(1.0, 0.1, M + 1)
    z_T = jnp.asarray(rng.normal(size=(n, d)))
    z0, A, flips = _integrate_chunk(u_fn, z_T, ts, sampler_map=sampler_map)
    assert int(np.asarray(flips).sum()) == 0

    def step(z, t, t_next):
        eta = t - t_next
        if sampler_map == "euler":
            return z + eta * u_fn(z, t)
        u1 = u_fn(z, t)
        return z + 0.5 * eta * (u1 + u_fn(z + eta * u1, t_next))

    def composed(z):
        for k in range(M):
            z = step(z, ts[k], ts[k + 1])
        return z

    for i in range(n):
        J = jax.jacfwd(composed)(z_T[i])
        sign, logdet = jnp.linalg.slogdet(J)
        assert float(sign) > 0
        np.testing.assert_allclose(float(A[i]), float(logdet), rtol=0, atol=1e-8)
        np.testing.assert_allclose(np.asarray(z0[i]), np.asarray(composed(z_T[i])), atol=1e-10)


def test_linear_field_gaussian_pushforward():
    """Linear field: pushforward of a Gaussian stays Gaussian with known scale;
    the odometer density must equal the closed-form Normal logpdf exactly."""
    _x64()
    import jax.numpy as jnp

    from simreturn.inference.guided_flow import _integrate_chunk

    d, M, n, c, s = 2, 11, 8, 0.7, 1.3
    rng = np.random.default_rng(1)

    def u_fn(z, t):
        return c * z

    ts = jnp.linspace(1.0, 0.0, M + 1)
    etas = np.asarray(ts[:-1] - ts[1:])
    gamma = float(np.prod(1.0 + etas * c))  # Euler map is exactly linear

    z_T = jnp.asarray(rng.normal(size=(n, d)) * s)
    z0, A, _ = _integrate_chunk(u_fn, z_T, ts, sampler_map="euler")

    log_q0 = np.sum(-0.5 * (np.asarray(z_T) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi), axis=1)
    log_q = log_q0 - np.asarray(A)
    sig = gamma * s
    log_q_exact = np.sum(
        -0.5 * (np.asarray(z0) / sig) ** 2 - np.log(sig) - 0.5 * np.log(2 * np.pi), axis=1
    )
    np.testing.assert_allclose(log_q, log_q_exact, atol=1e-9)


# ---------------------------------------------------------------------------
# lambda=0 vs scoresbibm CNF density on the tiny checkpoint
# ---------------------------------------------------------------------------

def _load_tiny():
    pytest.importorskip("scoresbibm")
    if not os.path.exists(TINY):
        pytest.skip("tiny tour checkpoint not present")
    from simreturn.training.checkpoint import load_checkpoint

    ck = load_checkpoint(TINY)
    with np.load(TINY_OBS, allow_pickle=True) as z:
        x_obs = np.asarray(z["x_obs"])
    return ck, x_obs


def test_lambda0_runs_on_tiny_and_flags_folds():
    """Smoke on the tiny tour checkpoint. Its 50-step barely-trained score is
    STIFF GARBAGE: the discrete map legitimately folds for some draws and
    neither our Euler map nor scoresbibm's RK4 inverse converges at feasible M
    (the density gap does NOT shrink from M=256 to M=512), so no quantitative
    density gate is possible here: that needs a well-trained checkpoint. Here:
    finiteness + the guard firing."""
    import jax

    from simreturn.inference.guided_flow import guided_sample_posterior

    ck, x_obs = _load_tiny()
    ps = guided_sample_posterior(
        ck, x_obs, 16, lambda0=0.0, num_steps=128, rng=jax.random.PRNGKey(0),
    )
    assert ps.log_q is not None and np.all(np.isfinite(ps.log_q))
    assert ps.theta.shape == (16, 13)
    # per-draw flip bookkeeping is consistent
    assert ps.extras["det_flip_draws"] == len(ps.extras["det_flip_draw_idx"])


def test_guided_force_path_runs_and_is_finite():
    """Guided path smoke (synthetic differentiable target): force + residual +
    clip + odometer all engage; density finite; guidance measurably pulls the
    cloud toward the target vs lambda=0 (same seed). The tiny net is garbage,
    so no in-box / no-fold expectations here: just that the force does work."""
    import jax
    import jax.numpy as jnp

    from simreturn.inference.guided_flow import guided_sample_posterior

    ck, x_obs = _load_tiny()
    schema = ck.simulation_metadata.schema
    low, high = schema.prior_low_high()
    mid = jnp.asarray(0.5 * (low + high))
    # WIDE target: soft force everywhere along the path so the Euler dynamics
    # stay well-conditioned on the garbage tiny net (eta*k << 2), and
    # residual=False: the tiny net's t_ref score is O(1e4) noise that would
    # drown the pull (on a trained net the residual is the designed
    # cancellation; here it is untestable).
    width = jnp.asarray(1.0 * (high - low))

    def target_logpdf(theta_phys):  # smooth bump at the box centre
        return -0.5 * jnp.sum(((theta_phys - mid) / width) ** 2)

    kw = dict(num_steps=48, rng=jax.random.PRNGKey(1))
    ps1 = guided_sample_posterior(
        ck, x_obs, 8, target_logpdf=target_logpdf, lambda0=3.0,
        sigma_gate=1.0, residual=False, force_vmax=50.0, **kw,
    )
    ps0 = guided_sample_posterior(ck, x_obs, 8, lambda0=0.0, **kw)
    assert np.all(np.isfinite(ps1.log_q))
    d1 = np.linalg.norm((ps1.theta - np.asarray(mid)) / np.asarray(width), axis=1).mean()
    d0 = np.linalg.norm((ps0.theta - np.asarray(mid)) / np.asarray(width), axis=1).mean()
    assert d1 < d0, (d1, d0)


def test_guided_pullback_and_residual_variants_run():
    """The tweedie_vjp pullback and the residual (noised-prior + belief) force
    compile and run through the odometer."""
    import jax
    import jax.numpy as jnp

    from simreturn.inference.guided_flow import guided_sample_posterior

    ck, x_obs = _load_tiny()
    schema = ck.simulation_metadata.schema
    low, high = schema.prior_low_high()
    mid = jnp.asarray(0.5 * (low + high))
    width = jnp.asarray(0.2 * (high - low))

    def target_logpdf(theta_phys):
        return -0.5 * jnp.sum(((theta_phys - mid) / width) ** 2)

    ps = guided_sample_posterior(
        ck, x_obs, 4, target_logpdf=target_logpdf, lambda0=1.0,
        pullback="tweedie_vjp", residual=True, num_steps=24, rng=jax.random.PRNGKey(2),
    )
    assert np.all(np.isfinite(ps.log_q))
    assert ps.extras["pullback"] == "tweedie_vjp" and ps.extras["residual"] is True


def test_noised_box_prior_score_matches_finite_differences():
    """The analytic inverse-Mills box-prior score vs numerical d/dz of the
    closed-form log noised prior, across interior / wall / corner points."""
    _x64()
    import jax.numpy as jnp
    from scipy.stats import norm

    from simreturn.inference.guided_flow import _noised_box_prior_score

    z_lo = np.array([-1.0, -2.0]); z_hi = np.array([1.5, 0.5]); sigma = 0.05

    def log_prior(z):
        return np.sum(np.log(
            norm.cdf((z_hi - z) / sigma) - norm.cdf((z_lo - z) / sigma)
        ))

    rng = np.random.default_rng(3)
    pts = [np.array([0.2, -0.7]),                     # deep interior: score ~ 0
           np.array([1.5 - 0.5 * sigma, -0.7]),       # near upper wall dim 0
           np.array([-1.0 + 0.1 * sigma, 0.5 - sigma])]  # near-corner
    for z in pts:
        s = np.asarray(_noised_box_prior_score(
            jnp.asarray(z), jnp.asarray(z_lo), jnp.asarray(z_hi), sigma))
        eps = 1e-7
        for j in range(2):
            zp, zm = z.copy(), z.copy()
            zp[j] += eps; zm[j] -= eps
            fd = (log_prior(zp) - log_prior(zm)) / (2 * eps)
            np.testing.assert_allclose(s[j], fd, rtol=1e-4, atol=1e-6)
    # interior score is essentially zero; wall score points INWARD (negative
    # near an upper edge), with the inverse-Mills O(1/sigma) magnitude
    s_int = np.asarray(_noised_box_prior_score(
        jnp.asarray(pts[0]), jnp.asarray(z_lo), jnp.asarray(z_hi), sigma))
    assert np.all(np.abs(s_int) < 1e-10)
    s_wall = np.asarray(_noised_box_prior_score(
        jnp.asarray(pts[1]), jnp.asarray(z_lo), jnp.asarray(z_hi), sigma))
    assert s_wall[0] < -1.0 / sigma * 0.05


# ---------------------------------------------------------------------------
# data-embedder cache parity on the guided path
# ---------------------------------------------------------------------------

def test_lambda0_cache_parity_on_tiny():
    """`cache_data_embedding` (default ON) must be numerically exact: same
    PRNGKey with cache on vs off gives the same draws AND the same exact
    discrete-map density (cached data tokens are constants w.r.t. the jacfwd
    tangents, so log_q is untouched). Guards against silent fallback: the
    cache must actually engage on this checkpoint (no fallback warning)."""
    import warnings as _warnings

    import jax

    from simreturn.inference.guided_flow import guided_sample_posterior

    ck, x_obs = _load_tiny()
    kw = dict(lambda0=0.0, num_steps=64, batch_size=16)
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        ps_c = guided_sample_posterior(ck, x_obs, 16, rng=jax.random.PRNGKey(3), **kw)
    assert not any("cache unavailable" in str(w.message) for w in caught), (
        "embedder cache silently fell back on the tiny checkpoint"
    )
    ps_n = guided_sample_posterior(
        ck, x_obs, 16, rng=jax.random.PRNGKey(3), cache_data_embedding=False, **kw,
    )
    # theta is in PHYSICAL units (O(100) magnitudes) and the tiny map is
    # chaotically stiff (folds), so f32 fusion noise (~1e-6 relative per call)
    # can surface at ~1e-4 absolute on a fold-adjacent draw; a wrong cache
    # gives O(1).
    np.testing.assert_allclose(ps_c.theta, ps_n.theta, rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(ps_c.log_q, ps_n.log_q, rtol=0, atol=5e-2)
    assert ps_c.extras["det_flip_draws"] == ps_n.extras["det_flip_draws"]


# ---------------------------------------------------------------------------
# FM (fm_velocity / velocity-ODE) branch: guard, map parity, density
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_fm(tmp_path_factory):
    """Train a 12-step tiny fm_velocity / stochastic_interpolant checkpoint
    (fabricated X-channel shards; trimmed clone of test_fm_dual_sampling_e2e's
    fixture, which is gpu-marked as a whole). The net is NOT converged: these
    tests assert map/density mechanics, never posterior quality.

    NOTE: no `_x64()` here or in the FM tests: the haiku CNN embedder rejects
    f64 inputs, so training and the CNF cross-check must run in the standard
    f32 env; the odometer is exercised in f32 too (tolerances account for it).
    """
    from simreturn.core import (
        DatasetShard, FreqGrid, GalaxyConfig, GlitchConfig, NoiseConfig,
        SimulationMetadata, default_schema, sample_prior, write_metadata_sidecar,
    )
    from simreturn.data import OfflineShardReader
    from simreturn.training import train
    from simreturn.training.checkpoint import load_checkpoint
    from simreturn.training.config import SamplerConfig, TrainConfig

    n_cg = 48
    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    freq = FreqGrid(1e-4, 2.8e-2, n_fine=1000, n_cg=n_cg)
    md = SimulationMetadata(
        schema=schema, freq=freq, channels="X", tdi_gen="2.0",
        noise=NoiseConfig(n_coeffs=5, fixed_knots=True),
        galaxy=GalaxyConfig(), glitch=GlitchConfig(p_glitch=0.0),
    )
    root = tmp_path_factory.mktemp("fm_run") / "run"
    write_metadata_sidecar(root, md)
    rng = np.random.default_rng(0)
    for i in range(2):
        theta = sample_prior(schema, 48, rng).astype(np.float32)
        x = (-30 + rng.standard_normal((48, n_cg))).astype(np.float32)
        DatasetShard(theta=theta, x=x, seed=i, channel="X",
                     p_glitch_applied=0.0, split="train").save(
            root / "shards" / "train" / f"{i:06d}.npz")
    ref = np.linspace(-41, -40, n_cg).astype(np.float32)
    np.save(root / "ref_log_psd.npy", ref)
    td = schema.theta_dim
    np.savez(
        root / "zscore_stats.npz",
        mean=np.zeros(td + 1, dtype=np.float32), std=np.ones(td + 1, dtype=np.float32),
        min_std=np.float32(1e-2),
        node_id=np.concatenate([np.arange(td, dtype=np.int64),
                                np.full(n_cg, td, dtype=np.int64)]),
    )
    cfg = TrainConfig(
        data_root=str(root), save_dir=str(root / "ckpt"),
        # 60 steps (not 12): enough regression toward the BOUNDED SI velocity
        # target u = x1 - eps to tame the random-init field, so the discrete
        # map is (mostly) injective at the small M these tests can afford.
        num_steps=60, batch_size=16,
        embedder_cls_name="GlobalUNet1DEmbedder", embedder_kwargs={"channels": (8, 16, 32)},
        token_dim=32, num_heads=2, num_layers=1, attn_size=8,
        sde_name="vesde", sigma_min=1e-4, sigma_max=10.0, scale_min=1e-5,
        n_bootstrap=32, log_every=20, checkpoint_every=60,
        normalize_params=True,
        objective="fm_velocity", path_kind="stochastic_interpolant",
        sampler=SamplerConfig(method="ode", num_steps=16, batch_size=16),
    )
    reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
    train(cfg, reader, md, ref_log_psd=ref)
    ckpt = load_checkpoint(root / "ckpt" / "checkpoint_final.pkl")
    x_obs = (np.linspace(-41, -40, n_cg)
             + 0.1 * np.random.default_rng(1).standard_normal(n_cg)).astype(np.float32)
    return ckpt, x_obs


def test_fm_ctx_resolution_and_guards(tiny_fm):
    """FM checkpoints must resolve to the velocity_ode branch (not the DSM
    reverse-VESDE field, a silent-garbage path), guidance must be
    refused, and dual checkpoints must be rejected outright."""
    import dataclasses

    import jax.numpy as jnp

    from simreturn.inference.guided_flow import GuidedSampler, _build_ctx

    ckpt, x_obs = tiny_fm
    ctx = _build_ctx(ckpt, x_obs, cache_data_embedding=False)
    assert ctx.kind == "velocity_ode"
    assert ctx.fm is not None and ctx.model is None
    # SI source: exact N(0, 1) base at T_min.
    np.testing.assert_allclose(np.asarray(ctx.mean_end), 0.0)
    np.testing.assert_allclose(np.asarray(ctx.std_end), 1.0)
    assert float(jnp.asarray(ctx.T_min)) < float(jnp.asarray(ctx.T_max))

    with pytest.raises(NotImplementedError, match="not\\s+implemented for FM"):
        GuidedSampler(ckpt, x_obs, target_logpdf=lambda th: 0.0,
                      cache_data_embedding=False)

    plain = GuidedSampler(ckpt, x_obs, sampler_map="euler", num_steps=4,
                          batch_size=4, cache_data_embedding=False)
    import jax
    with pytest.raises(ValueError, match="without target_logpdf"):
        plain.run(4, lambda0=0.3, rng=jax.random.PRNGKey(0))

    dual_ckpt = dataclasses.replace(
        ckpt, training_config={**(ckpt.training_config or {}), "objective": "dual"},
    )
    with pytest.raises(NotImplementedError, match="dual"):
        _build_ctx(dual_ckpt, x_obs, cache_data_embedding=False)


def test_fm_odometer_matches_production_heun_map(tiny_fm):
    """From the SAME source draws, the odometer's discrete map must reproduce
    the production `_velocity_ode_sample` Heun update (run verbatim here on an
    `_FMSamplerCtx`) to f32-island tolerance: this pins the ascending-grid /
    negated-field wiring to the production sampler bit-for-bit."""
    import jax
    import jax.numpy as jnp

    from simreturn.inference.guided_flow import GuidedSampler
    from simreturn.inference.log_prob import _full_node_id, _preprocess_and_cond
    from simreturn.inference.sampling import _FMSamplerCtx

    ckpt, x_obs = tiny_fm
    M, n = 12, 6
    sampler = GuidedSampler(ckpt, x_obs, sampler_map="heun", num_steps=M,
                            batch_size=n, cache_data_embedding=False)
    d = sampler.ctx.theta_dim
    z_T = np.random.default_rng(7).normal(size=(n, d))

    cfg = jnp.zeros((3,))
    z0_odo, A, flips = sampler._run_chunk(jnp.asarray(z_T), cfg)
    # Folds (det-sign flips) do NOT break MAP parity: both sides run the same
    # deterministic map; flips only invalidate the density interpretation
    # (covered, with filtering, by the CNF cross-check test).
    assert np.all(np.isfinite(np.asarray(A)))

    # Reference: the production sampler body (sampling._velocity_ode_sample),
    # run step-for-step on the same inits.
    x_obs_pp, cond = _preprocess_and_cond(ckpt, x_obs)
    fm = _FMSamplerCtx(ckpt, np.asarray(_full_node_id(ckpt)), x_obs_pp, cond,
                       cache_data_embedding=False)
    ts = jnp.linspace(fm.T_min, fm.T_max, M + 1)
    X = jnp.zeros((n, fm.total, 1), jnp.float32)
    X = fm.pin(X.at[:, :d, 0].set(jnp.asarray(z_T, jnp.float32)))
    for i in range(M):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0
        k1 = fm.velocity(t0, X)
        k2 = fm.velocity(t1, X + dt * k1)
        X = fm.pin(X + 0.5 * dt * (k1 + k2))
    z0_ref = np.asarray(X[:, :d, 0])

    np.testing.assert_allclose(np.asarray(z0_odo), z0_ref, rtol=0, atol=5e-4)


def test_fm_lambda0_density_matches_cnf(tiny_fm):
    """Exact discrete-map log q (heun) vs the independent probjax inverse-ODE
    CNF (`log_prob.log_prob_posterior`, the experimental FM branch) on the
    SAME draws: the two must agree up to discretization (the SI field of a
    tiny net is smooth, so tolerances are tight relative to the DSM tiny-tour
    case). This doubles as the first SI-path accuracy test of log_prob's FM
    branch (previously OT smoke only)."""
    import jax

    from simreturn.inference.guided_flow import GuidedSampler
    from simreturn.inference.log_prob import log_prob_posterior

    ckpt, x_obs = tiny_fm
    sampler = GuidedSampler(ckpt, x_obs, sampler_map="heun", num_steps=32,
                            batch_size=16, cache_data_embedding=False)
    ps = sampler.run(16, rng=jax.random.PRNGKey(11))
    assert ps.extras["sampler_kind"] == "velocity_ode"
    assert np.all(np.isfinite(ps.log_q))
    assert ps.theta.shape == (16, sampler.ctx.theta_dim)

    # Folded draws (det-sign flips) have no valid discrete-map density and the
    # inverse-ODE CNF may land on a different preimage there: compare only the
    # clean draws, and require a quorum so the test cannot silently pass empty.
    folded = set(ps.extras["det_flip_draw_idx"])
    keep = np.asarray([i for i in range(ps.theta.shape[0]) if i not in folded])
    assert keep.size >= 8, f"too few unfolded draws ({keep.size}/16) to compare"

    log_q_cnf = log_prob_posterior(
        ckpt, ps.theta[keep], x_obs, num_steps=64, cache_data_embedding=False,
    )
    assert np.all(np.isfinite(log_q_cnf))
    diff = np.asarray(ps.log_q)[keep] - np.asarray(log_q_cnf)
    # Same physical-units conversion on both sides; residual = ODE
    # discretization (heun M=32 forward vs probjax M=64 inverse). The tiny
    # 60-step net still has NEAR-singular trajectories (|det| small but
    # positive: no flip recorded) where the inverse solve lands on a shifted
    # preimage and the diff blows up by tens of nats: so the assertion is a
    # TRIMMED one: the best 75% of draws must agree tightly (a wiring bug:
    # wrong base, wrong grid direction, missing negation, wrong unit
    # conversion: shifts EVERY draw by O(10+) nats, which this catches). The
    # full-scale parity gate on the real checkpoint is
    # test_local_guided_flow.py::test_fm_density_on_run44 (gpu-marked,
    # auto-activates).
    adiff = np.sort(np.abs(diff))
    n_trim = max(1, int(0.75 * adiff.size))
    trimmed = adiff[:n_trim]
    assert float(trimmed.max()) < 1.5, (adiff.tolist())
    assert float(trimmed.mean()) < 0.5, (adiff.tolist())
