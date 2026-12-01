"""The velocity-ODE time grid (`SamplerConfig.time_grid`, `inference.time_grids`).

Three things are pinned here.

1. THE DEFAULT IS UNCHANGED. `time_grid="uniform"` (and an absent key) must run
   the uniform grid bit for bit, on the looped and the batched path.
2. THE DEFECT AND ITS FIX, with an exact field. On a Gaussian posterior the exact
   velocity is known, the sampler is affine in its initial point, and pushing 0
   and 1 through the REPO's own `_velocity_ode_sample` reads the map off exactly
   (no Monte Carlo, no network). "uniform" inflates a width-0.003 posterior by
   1.26; "lnsigma" is within 0.1% from 0.03 down to 0.001.
3. DRAWS AND DENSITY SHARE ONE GRID. `log_prob._fm_latent_log_q_fn` is checked
   against the density of what the sampler actually draws: equal on "lnsigma",
   and measurably not on "uniform", which is the documented limitation of the
   default and the reason `log_prob_posterior` warns there.
"""

from __future__ import annotations

import dataclasses
import os
import types

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

GAMMA_MIN = 1e-5
T_MIN, T_MAX = 1e-5, 1.0
SIGMA_MIN, SIGMA_MAX = 1e-4, 10.0


# ---------------------------------------------------------------------------
# the grid itself
# ---------------------------------------------------------------------------

def test_uniform_grid_is_the_old_expression_bit_for_bit():
    import jax.numpy as jnp

    from simreturn.inference.time_grids import fm_time_grid

    for steps in (3, 16, 200):
        g = fm_time_grid("uniform", T_min=T_MIN, T_max=T_MAX, steps=steps,
                         path_kind="stochastic_interpolant")
        old = jnp.linspace(T_MIN, T_MAX, steps + 1)
        assert g.dtype == old.dtype
        assert np.array_equal(np.asarray(g), np.asarray(old))
    # None means the default; vp_equiv is already uniform in ln(sigma)
    g = fm_time_grid(None, T_min=T_MIN, T_max=T_MAX, steps=16, path_kind="vp_equiv")
    v = fm_time_grid("lnsigma", T_min=T_MIN, T_max=T_MAX, steps=16, path_kind="vp_equiv",
                     sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX)
    assert np.array_equal(np.asarray(g), np.asarray(v))


def test_lnsigma_grid_shape_endpoints_and_spacing():
    from simreturn.inference.time_grids import fm_time_grid, lnsigma_grid

    for steps in (3, 16, 200):
        g = lnsigma_grid(T_MIN, T_MAX, steps, SIGMA_MIN, SIGMA_MAX)
        assert g.shape == (steps + 1,) and g.dtype == np.float64
        assert g[0] == T_MIN and g[-1] == T_MAX            # same ends as "uniform"
        assert np.all(np.diff(g.astype(np.float32)) > 0)   # increasing in the sampler's dtype
        sigma = (1.0 - g[1:-1]) / g[1:-1]
        np.testing.assert_allclose(sigma[0], SIGMA_MAX, rtol=1e-12)
        np.testing.assert_allclose(sigma[-1], SIGMA_MIN, rtol=1e-9)
        if steps > 3:
            d = np.diff(np.log(sigma))
            np.testing.assert_allclose(d, d[0], rtol=1e-9)  # uniform in ln(sigma)
    j = fm_time_grid("lnsigma", T_min=T_MIN, T_max=T_MAX, steps=200,
                     path_kind="stochastic_interpolant", sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX)
    np.testing.assert_allclose(np.asarray(j, np.float64),
                               lnsigma_grid(T_MIN, T_MAX, 200, SIGMA_MIN, SIGMA_MAX), rtol=1e-6)


def test_lnsigma_grid_trig_path():
    """Trig: same steps and sigma range, `sigma = cot(pi t/2)`. The
    linear grid is the default and is bit-identical whether or not the path is named."""
    from simreturn.inference.time_grids import fm_time_grid, lnsigma_grid

    for steps in (3, 16, 200):
        lin = lnsigma_grid(T_MIN, T_MAX, steps, SIGMA_MIN, SIGMA_MAX)
        assert np.array_equal(lin, lnsigma_grid(T_MIN, T_MAX, steps, SIGMA_MIN, SIGMA_MAX,
                                                path_kind="stochastic_interpolant"))
        g = lnsigma_grid(T_MIN, T_MAX, steps, SIGMA_MIN, SIGMA_MAX, path_kind="trig")
        assert g.shape == (steps + 1,) and g.dtype == np.float64
        assert g[0] == T_MIN and g[-1] == T_MAX
        assert np.all(np.diff(g.astype(np.float32)) > 0)
        sigma = 1.0 / np.tan(0.5 * np.pi * g[1:-1])
        np.testing.assert_allclose(sigma[0], SIGMA_MAX, rtol=1e-12)
        np.testing.assert_allclose(sigma[-1], SIGMA_MIN, rtol=1e-9)
        if steps > 3:
            d = np.diff(np.log(sigma))
            np.testing.assert_allclose(d, d[0], rtol=1e-9)
    j = fm_time_grid("lnsigma", T_min=T_MIN, T_max=T_MAX, steps=200, path_kind="trig",
                     sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX)
    np.testing.assert_allclose(np.asarray(j, np.float64),
                               lnsigma_grid(T_MIN, T_MAX, 200, SIGMA_MIN, SIGMA_MAX,
                                            path_kind="trig"), rtol=1e-6)
    with pytest.raises(NotImplementedError, match="linear and trig"):
        lnsigma_grid(T_MIN, T_MAX, 200, SIGMA_MIN, SIGMA_MAX, path_kind="ot")


def test_lnsigma_grid_refuses_coarse_bounds():
    from simreturn.inference.time_grids import (
        MIN_SIGMA_MAX, fm_time_grid, lnsigma_grid, validate_time_grid,
    )

    with pytest.raises(ValueError, match="at least 3 steps"):
        lnsigma_grid(T_MIN, T_MAX, 2, SIGMA_MIN, SIGMA_MAX)
    with pytest.raises(ValueError, match="diffusion metadata"):
        lnsigma_grid(T_MIN, T_MAX, 200, None, SIGMA_MAX)
    with pytest.raises(ValueError, match="0 < sigma_min < sigma_max"):
        lnsigma_grid(T_MIN, T_MAX, 200, 10.0, 1e-4)
    # noise end: one Heun step from T_min to t(sigma_max) must stay short
    with pytest.raises(ValueError, match="too long for Heun"):
        lnsigma_grid(T_MIN, T_MAX, 200, SIGMA_MIN, 0.9 * MIN_SIGMA_MAX)
    # data end: never coarser than the uniform grid it replaces
    with pytest.raises(ValueError, match="coarser at the data end"):
        lnsigma_grid(T_MIN, T_MAX, 200, 1e-2, SIGMA_MAX)
    lnsigma_grid(T_MIN, T_MAX, 200, 4e-3, SIGMA_MAX)       # just inside the bound
    with pytest.raises(NotImplementedError, match="one-sided linear path"):
        fm_time_grid("lnsigma", T_min=T_MIN, T_max=T_MAX, steps=200, path_kind="ot",
                     sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX)
    with pytest.raises(ValueError, match="time_grid must be one of"):
        validate_time_grid("log")


def test_sampler_config_time_grid_defaults_and_round_trip():
    from simreturn.training import SamplerConfig, TrainConfig, as_dict, sampler_config_from_dict

    assert SamplerConfig().time_grid == "uniform"
    # every checkpoint and YAML written before the key existed
    assert sampler_config_from_dict(None).time_grid == "uniform"
    assert sampler_config_from_dict({"method": "ode", "kind": "velocity_ode"}).time_grid == "uniform"
    assert sampler_config_from_dict({"time_grid": None}).time_grid == "uniform"
    d = as_dict(TrainConfig(sampler=SamplerConfig(kind="velocity_ode", time_grid="lnsigma")))
    assert d["sampler"]["time_grid"] == "lnsigma"
    assert sampler_config_from_dict(d["sampler"]).time_grid == "lnsigma"
    with pytest.raises(ValueError, match="sampler.time_grid"):
        sampler_config_from_dict({"time_grid": "log_sigma"})


# ---------------------------------------------------------------------------
# exact field through the repo sampler
# ---------------------------------------------------------------------------

def _exact_field_ctx(W, MU, *, deterministic=True, path_kind="stochastic_interpolant"):
    """A stand-in `_FMSamplerCtx` whose velocity is the EXACT field of independent
    Gaussian posteriors N(MU_j, W_j^2) (network units) on the linear path, or on
    the trig path `x_t = sin(pi t/2) theta + cos(pi t/2) eps` with `path_kind="trig"`.
    Both clamp the noise coefficient at GAMMA_MIN, as `build_fm_path` does."""
    import jax
    import jax.numpy as jnp

    W = jnp.asarray(W, jnp.float32)
    MU = jnp.asarray(MU, jnp.float32)
    D = int(W.shape[0])

    class Ctx:
        def __init__(self, *a, **k):
            self.T_min, self.T_max = T_MIN, T_MAX
            self.theta_dim = self.total = D
            self.source_std = 1.0
            self.cond_full_z = jnp.zeros((1, D, 1), jnp.float32)
            self.fm = types.SimpleNamespace(path_kind=path_kind)

        def velocity(self, t, X):
            x = X[:, :, 0]
            if path_kind == "trig":
                h = 0.5 * jnp.pi
                m, c = jnp.sin(h * t), jnp.cos(h * t)
                clamped = c <= GAMMA_MIN
                g = jnp.where(clamped, GAMMA_MIN, c)
                gdot = jnp.where(clamped, 0.0, -h * m)
                mdot = h * c
                V = m * m * W * W + g * g
                return (mdot * MU + (mdot * m * W * W + gdot * g) / V * (x - m * MU))[..., None]
            om = 1.0 - t
            clamped = om <= GAMMA_MIN
            g = jnp.where(clamped, GAMMA_MIN, om)
            gdot = jnp.where(clamped, 0.0, -1.0)
            V = t * t * W * W + g * g
            return (MU + (t * W * W + gdot * g) / V * (x - t * MU))[..., None]

        def init_X(self, n, key):
            if deterministic:
                return jnp.stack([jnp.zeros((D,)), jnp.ones((D,))])[..., None]
            return jax.random.normal(key, (n, D, 1))

        def pin(self, X):
            return X

        def theta_from_X(self, X):
            return np.asarray(X[:, :, 0], dtype=np.float64)

    return Ctx


def _fake_ckpt(theta_dim=1):
    return types.SimpleNamespace(
        diffusion_metadata=types.SimpleNamespace(sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX),
        simulation_metadata=types.SimpleNamespace(
            schema=types.SimpleNamespace(theta_dim=theta_dim)),
    )


def _affine_map(monkeypatch, W, MU, *, steps, time_grid, path_kind="stochastic_interpolant"):
    """(slope, offset) of the sampler's affine map, read off from x0 = 0 and 1."""
    import jax

    from simreturn.inference import sampling as S

    monkeypatch.setattr(S, "_FMSamplerCtx", _exact_field_ctx(W, MU, path_kind=path_kind))
    out = S._velocity_ode_sample(_fake_ckpt(len(W)), None, None, None, n_samples=2,
                                 batch_size=2, steps=steps, rng=jax.random.PRNGKey(0),
                                 time_grid=time_grid)
    return out[1] - out[0], out[0]


def test_exact_field_uniform_broadens_and_lnsigma_does_not(monkeypatch):
    W = np.array([0.3, 0.03, 0.01, 0.005, 0.003, 0.001])
    MU = np.full_like(W, 1.7)

    a_u, c_u = _affine_map(monkeypatch, W, MU, steps=200, time_grid="uniform")
    # the uniform-grid sampler, pinned: sampled sd / true sd on 200 uniform steps
    np.testing.assert_allclose(np.abs(a_u) / W, [1.0000, 1.0033, 1.0265, 1.0955, 1.2605, 2.6602],
                               atol=2e-3)
    np.testing.assert_allclose((c_u - MU) / W, 0.0, atol=5e-3)

    a_l, c_l = _affine_map(monkeypatch, W, MU, steps=200, time_grid="lnsigma")
    np.testing.assert_allclose(np.abs(a_l) / W, 1.0, atol=1.5e-3)
    np.testing.assert_allclose((c_l - MU) / W, 0.0, atol=5e-3)

    # a quarter of the steps on "lnsigma" still beats 200 uniform steps where it matters
    a_q, _ = _affine_map(monkeypatch, W, MU, steps=50, time_grid="lnsigma")
    assert np.all(np.abs(np.abs(a_q) / W - 1.0) < 1e-2)


def test_exact_field_trig_uniform_broadens_more_and_lnsigma_does_not(monkeypatch):
    """Trig's uniform last step spans sigma 0.0079 -> 0 (linear: 0.005), so the
    uniform grid is worse there; the lnsigma grid is converged on both paths."""
    W = np.array([0.3, 0.03, 0.01, 0.005, 0.003, 0.001])
    MU = np.full_like(W, 1.7)

    a_u, c_u = _affine_map(monkeypatch, W, MU, steps=200, time_grid="uniform", path_kind="trig")
    # [this harness] sampled sd / true sd, 200 uniform steps
    np.testing.assert_allclose(np.abs(a_u) / W, [1.0001, 1.0079, 1.0609, 1.2326, 1.6031, 4.0300],
                               rtol=2e-3)
    a_lin, _ = _affine_map(monkeypatch, W, MU, steps=200, time_grid="uniform")
    assert np.all(np.abs(a_u)[2:] > np.abs(a_lin)[2:])

    a_l, c_l = _affine_map(monkeypatch, W, MU, steps=200, time_grid="lnsigma", path_kind="trig")
    np.testing.assert_allclose(np.abs(a_l) / W, 1.0, atol=1.5e-3)
    np.testing.assert_allclose((c_l - MU) / W, 0.0, atol=5e-3)


def test_looped_sampler_default_is_uniform(monkeypatch):
    """No `time_grid` argument == "uniform" == an explicit Heun loop on linspace."""
    import jax
    import jax.numpy as jnp

    from simreturn.inference import sampling as S

    W, MU = np.array([0.2, 0.004]), np.array([0.5, -1.0])
    Ctx = _exact_field_ctx(W, MU)
    monkeypatch.setattr(S, "_FMSamplerCtx", Ctx)
    key = jax.random.PRNGKey(3)
    # ckpt=None on purpose: the default path must not touch the checkpoint for its grid
    default = S._velocity_ode_sample(None, None, None, None, n_samples=2, batch_size=2,
                                     steps=24, rng=key)
    explicit = S._velocity_ode_sample(None, None, None, None, n_samples=2, batch_size=2,
                                      steps=24, rng=key, time_grid="uniform")
    assert np.array_equal(default, explicit)

    ctx = Ctx()
    ts = jnp.linspace(ctx.T_min, ctx.T_max, 24 + 1)
    X = ctx.init_X(2, None)
    for i in range(24):
        dt = ts[i + 1] - ts[i]
        k1 = ctx.velocity(ts[i], X)
        X = X + 0.5 * dt * (k1 + ctx.velocity(ts[i + 1], X + dt * k1))
    np.testing.assert_allclose(default, np.asarray(X[:, :, 0]), rtol=0, atol=1e-5)


# ---------------------------------------------------------------------------
# draws and density on one grid
# ---------------------------------------------------------------------------

def _sampler_vs_density(monkeypatch, w, time_grid, steps=200):
    """Width the sampler draws, and width / log q error of the density the repo
    reports for those draws, for a 1-D Gaussian posterior of width `w`."""
    from simreturn.inference import log_prob as LP
    from simreturn.inference import sampling as S

    mu = 1.0
    a, c = _affine_map(monkeypatch, np.array([w]), np.array([mu]), steps=steps,
                       time_grid=time_grid)
    a_s, c_s = abs(float(a[0])), float(c[0])
    monkeypatch.setattr(LP, "_full_node_id", lambda ckpt: np.arange(1))
    log_q_fn = LP._fm_latent_log_q_fn(_fake_ckpt(1), np.zeros((0,), np.float32),
                                      np.zeros((1,), bool), steps=steps, time_grid=time_grid)
    # log q of a Gaussian pushforward is quadratic in theta: fit it around the draws
    z = np.linspace(-3.0, 3.0, 13)
    th = (c_s + a_s * z).reshape(-1, 1)
    lq = np.asarray(log_q_fn(th), dtype=np.float64)
    p2, p1, p0 = np.polyfit(z, lq, 2)                      # in units of the sampler's sd
    a_q = a_s * np.sqrt(-0.5 / p2)
    # error of the reported log q on the sampler's own draws theta = c_s + a_s z
    zz = np.random.default_rng(0).standard_normal(50_000)
    err = np.polyval([p2, p1, p0], zz) - (-0.5 * zz * zz - 0.5 * np.log(2 * np.pi) - np.log(a_s))
    return a_s / w, a_q / a_s, float(err.mean()), float(err.std())


def test_density_matches_the_draws_on_lnsigma(monkeypatch):
    for w in (0.03, 0.003):
        infl, q_over_s, err_mean, err_sd = _sampler_vs_density(monkeypatch, w, "lnsigma")
        assert abs(infl - 1.0) < 1.5e-3
        assert abs(q_over_s - 1.0) < 2e-3        # the density describes the drawn width
        assert abs(err_mean) < 3e-3 and err_sd < 3e-3


def test_density_does_not_match_the_draws_on_uniform(monkeypatch):
    """The documented limitation of the default grid: rk4 density, Heun draws."""
    infl, q_over_s, _err_mean, err_sd = _sampler_vs_density(monkeypatch, 0.003, "uniform")
    assert infl > 1.2                            # draws 26% too wide
    assert q_over_s < 0.85                       # the density is 20% narrower than the draws
    assert err_sd > 0.2                          # nats, per draw


# ---------------------------------------------------------------------------
# dispatch: keyword > checkpoint config > "uniform"; inert / refused elsewhere
# ---------------------------------------------------------------------------

def test_resolve_time_grid_precedence():
    from simreturn.inference.sampling import _resolve_time_grid

    def ckpt(sampler):
        return types.SimpleNamespace(training_config={"sampler": sampler})

    assert _resolve_time_grid(types.SimpleNamespace(training_config=None)) == "uniform"
    assert _resolve_time_grid(ckpt({"kind": "velocity_ode"})) == "uniform"
    assert _resolve_time_grid(ckpt({"time_grid": "lnsigma"})) == "lnsigma"
    assert _resolve_time_grid(ckpt({"time_grid": "lnsigma"}), "uniform") == "uniform"
    assert _resolve_time_grid(ckpt({}), "lnsigma") == "lnsigma"
    with pytest.raises(ValueError, match="time_grid"):
        _resolve_time_grid(ckpt({}), "karras")


def test_eps_interpolant_sampler_refuses_a_non_uniform_grid():
    from simreturn.inference import sampling as S

    ckpt = types.SimpleNamespace(
        training_config={"objective": "dual", "path_kind": "stochastic_interpolant"},
        simulation_metadata=types.SimpleNamespace(schema=types.SimpleNamespace(theta_dim=2)),
    )
    assert S._effective_sampler_kind(ckpt) == "epsilon_interpolant"
    with pytest.raises(NotImplementedError, match="velocity-ODE"):
        S._run_sampler(ckpt, None, None, None, np.array([False, False, True]),
                       n_samples=2, batch_size=2, steps=4, method="ode", resampling=0,
                       merged_kwargs={}, rng=None, verbose=False, x_obs_for_extras=None,
                       theta_true=None, time_grid="lnsigma")


def test_uniform_grid_warns_once_per_process(monkeypatch, caplog):
    import logging

    from simreturn.inference import sampling as S

    monkeypatch.setattr(S, "_WARNED_ONCE", set())
    with caplog.at_level(logging.WARNING, logger=S.__name__):
        S._warn_uniform_fm_grid(200)
        S._warn_uniform_fm_grid(200)
    hits = [r for r in caplog.records if "UNIFORM time grid" in r.getMessage()]
    assert len(hits) == 1 and "lnsigma" in hits[0].getMessage()


# ---------------------------------------------------------------------------
# end to end on a tiny trained FM checkpoint (not converged: mechanics only)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_fm(tmp_path_factory):
    """60-step fm_velocity / stochastic_interpolant checkpoint on fabricated
    X-channel shards (the `tests/test_guided_flow.py` recipe)."""
    import jax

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
    md = SimulationMetadata(
        schema=schema, freq=FreqGrid(1e-4, 2.8e-2, n_fine=1000, n_cg=n_cg), channels="X",
        tdi_gen="2.0", noise=NoiseConfig(n_coeffs=5, fixed_knots=True),
        galaxy=GalaxyConfig(), glitch=GlitchConfig(p_glitch=0.0),
    )
    root = tmp_path_factory.mktemp("fm_grid") / "run"
    write_metadata_sidecar(root, md)
    rng = np.random.default_rng(0)
    for i in range(2):
        DatasetShard(theta=sample_prior(schema, 48, rng).astype(np.float32),
                     x=(-30 + rng.standard_normal((48, n_cg))).astype(np.float32),
                     seed=i, channel="X", p_glitch_applied=0.0, split="train").save(
            root / "shards" / "train" / f"{i:06d}.npz")
    ref = np.linspace(-41, -40, n_cg).astype(np.float32)
    np.save(root / "ref_log_psd.npy", ref)
    td = schema.theta_dim
    np.savez(root / "zscore_stats.npz",
             mean=np.zeros(td + 1, dtype=np.float32), std=np.ones(td + 1, dtype=np.float32),
             min_std=np.float32(1e-2),
             node_id=np.concatenate([np.arange(td, dtype=np.int64),
                                     np.full(n_cg, td, dtype=np.int64)]))
    cfg = TrainConfig(
        data_root=str(root), save_dir=str(root / "ckpt"), num_steps=60, batch_size=16,
        embedder_cls_name="GlobalUNet1DEmbedder", embedder_kwargs={"channels": (8, 16, 32)},
        token_dim=32, num_heads=2, num_layers=1, attn_size=8,
        sde_name="vesde", sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX, scale_min=GAMMA_MIN,
        n_bootstrap=32, log_every=20, checkpoint_every=60, normalize_params=True,
        objective="fm_velocity", path_kind="stochastic_interpolant",
        sampler=SamplerConfig(method="ode", num_steps=16, batch_size=16),
    )
    train(cfg, OfflineShardReader(root, split="train", shuffle=True, repeat=True), md,
          ref_log_psd=ref)
    ckpt = load_checkpoint(root / "ckpt" / "checkpoint_final.pkl")
    x_obs = (np.linspace(-41, -40, n_cg)
             + 0.1 * np.random.default_rng(1).standard_normal(n_cg)).astype(np.float32)
    yield ckpt, x_obs
    jax.clear_caches()


def _with_grid(ckpt, grid):
    tc = dict(ckpt.training_config or {})
    tc["sampler"] = {**(tc.get("sampler") or {}), "time_grid": grid}
    return dataclasses.replace(ckpt, training_config=tc)


def _z(ckpt, theta_phys):
    """Physical theta -> network (z-scored) units: one tolerance for every parameter."""
    from simreturn.inference.log_prob import _encode_theta_to_latent
    from simreturn.inference.sampling import inference_checkpoint

    return _encode_theta_to_latent(inference_checkpoint(ckpt), np.asarray(theta_phys))


def _reference_heun(ckpt, x_obs, key, n, ts):
    """The sampler body, written out on an explicit grid (as test_guided_flow does).
    Returns network units."""
    import jax
    import jax.numpy as jnp

    from simreturn.inference.log_prob import _full_node_id, _preprocess_and_cond
    from simreturn.inference.sampling import _FMSamplerCtx, inference_checkpoint

    ckpt = inference_checkpoint(ckpt)
    x_pp, cond = _preprocess_and_cond(ckpt, x_obs)
    fm = _FMSamplerCtx(ckpt, np.asarray(_full_node_id(ckpt)), x_pp, cond,
                       cache_data_embedding=False)
    X = fm.init_X(n, jax.random.fold_in(key, 0))           # what `_chunked` hands chunk 0
    ts = jnp.asarray(ts, jnp.float32)
    for i in range(ts.shape[0] - 1):
        dt = ts[i + 1] - ts[i]
        k1 = fm.velocity(ts[i], X)
        X = fm.pin(X + 0.5 * dt * (k1 + fm.velocity(ts[i + 1], X + dt * k1)))
    return np.asarray(X[:, :fm.theta_dim, 0], dtype=np.float64)


def test_sample_posterior_grid_selection_end_to_end(tiny_fm):
    import jax
    import jax.numpy as jnp

    from simreturn.inference.sampling import sample_posterior
    from simreturn.inference.time_grids import lnsigma_grid

    ckpt, x_obs = tiny_fm
    assert "time_grid" not in (ckpt.training_config.get("sampler") or {}) or \
        ckpt.training_config["sampler"]["time_grid"] == "uniform"
    key, n, steps = jax.random.PRNGKey(11), 8, 16

    old = sample_posterior(ckpt, x_obs, n, rng=key)
    assert old.extras["time_grid"] == "uniform" and old.extras["num_steps"] == steps
    ref_u = _reference_heun(ckpt, x_obs, key, n, jnp.linspace(T_MIN, T_MAX, steps + 1))
    np.testing.assert_allclose(_z(ckpt, old.theta), ref_u, rtol=0, atol=1e-3)
    # an explicit "uniform" is the same call
    assert np.array_equal(sample_posterior(ckpt, x_obs, n, rng=key, time_grid="uniform").theta,
                          old.theta)

    new = sample_posterior(ckpt, x_obs, n, rng=key, time_grid="lnsigma")
    assert new.extras["time_grid"] == "lnsigma"
    assert np.all(np.isfinite(new.theta))
    ref_l = _reference_heun(ckpt, x_obs, key, n,
                            lnsigma_grid(T_MIN, T_MAX, steps, SIGMA_MIN, SIGMA_MAX))
    np.testing.assert_allclose(_z(ckpt, new.theta), ref_l, rtol=0, atol=1e-3)
    # 16 steps on two different grids are two visibly different maps
    assert np.max(np.abs(_z(ckpt, new.theta) - _z(ckpt, old.theta))) > 1e-2

    # the checkpoint's sampler block is the other way in (YAML key, CLI overrides)
    via_cfg = sample_posterior(_with_grid(ckpt, "lnsigma"), x_obs, n, rng=key)
    assert via_cfg.extras["time_grid"] == "lnsigma"
    assert np.array_equal(via_cfg.theta, new.theta)
    # and the keyword wins over it
    back = sample_posterior(_with_grid(ckpt, "lnsigma"), x_obs, n, rng=key, time_grid="uniform")
    assert np.array_equal(back.theta, old.theta)


def test_batched_sampler_follows_the_same_grid(tiny_fm):
    import jax

    from simreturn.inference.sampling import sample_posterior, sample_posterior_batched

    ckpt, x_obs = tiny_fm
    key, n = jax.random.PRNGKey(5), 8
    xs = [x_obs, x_obs + np.float32(0.05)]
    for grid in ("uniform", "lnsigma"):
        batched = sample_posterior_batched(ckpt, xs, n, rng=key, obs_chunk=2, time_grid=grid)
        assert batched.shape[:2] == (2, n) and np.all(np.isfinite(batched))
        for t, x in enumerate(xs):
            # documented RNG contract of the batched path: per-observation key fold_in(rng, t)
            looped = sample_posterior(ckpt, x, n, rng=jax.random.fold_in(key, t), time_grid=grid)
            np.testing.assert_allclose(_z(ckpt, batched[t]), _z(ckpt, looped.theta),
                                       rtol=0, atol=2e-3)
    b_cfg = sample_posterior_batched(_with_grid(ckpt, "lnsigma"), xs, n, rng=key, obs_chunk=2)
    np.testing.assert_allclose(b_cfg, batched, rtol=0, atol=1e-6)


def test_log_prob_posterior_resolves_the_same_grid(tiny_fm):
    import jax

    from simreturn.inference.log_prob import log_prob_posterior
    from simreturn.inference.sampling import sample_posterior

    ckpt, x_obs = tiny_fm
    ps = sample_posterior(ckpt, x_obs, 4, rng=jax.random.PRNGKey(2), time_grid="lnsigma")
    by_kw = log_prob_posterior(ckpt, ps.theta, x_obs, batch_size=4,
                               time_grid=ps.extras["time_grid"])
    by_cfg = log_prob_posterior(_with_grid(ckpt, "lnsigma"), ps.theta, x_obs, batch_size=4)
    assert np.all(np.isfinite(by_kw))
    np.testing.assert_allclose(by_kw, by_cfg, rtol=0, atol=1e-5)
    legacy = log_prob_posterior(ckpt, ps.theta, x_obs, batch_size=4)       # uniform
    assert np.all(np.isfinite(legacy)) and not np.allclose(legacy, by_kw, atol=1e-4)


# ---------------------------------------------------------------------------
# diag_chunk: the merge must not pool chunks drawn on different grids
# ---------------------------------------------------------------------------

def _write_chunks(chunk_dir, n_chunks, grids):
    from simreturn.cli.diag_chunk import _CHUNK_FMT

    per = 4
    for c in range(n_chunks):
        extra = {} if grids[c] is None else {"sampler_time_grid": np.array(grids[c])}
        np.savez(chunk_dir / _CHUNK_FMT.format(which="sweep", chunk=c, n=n_chunks),
                 n_trials_total=np.int64(per * n_chunks), n_post=np.int64(8),
                 seed=np.int64(2026), n_chunks=np.int64(n_chunks),
                 ckpt_sha=np.array("abc"), ckpt_name=np.array("checkpoint_final.pkl"),
                 sampler_method=np.array("ode"),
                 global_lo=np.int64(per * c), global_hi=np.int64(per * (c + 1)), **extra)


@pytest.mark.parametrize("stamps, configured, ok", [
    ((None, None), "uniform", True),            # every sweep on disk today
    ((None, None), "lnsigma", False),           # stale uniform chunks, lnsigma merge
    (("lnsigma", "lnsigma"), "lnsigma", True),
    (("lnsigma", "lnsigma"), "uniform", False),
    ((None, "lnsigma"), "lnsigma", False),      # a resumed sweep that skipped an old chunk
    (("uniform", None), "uniform", True),       # stamped and unstamped uniform are one grid
])
def test_merge_refuses_mixed_time_grids(tmp_path, stamps, configured, ok):
    from simreturn.cli import diag_chunk as DC

    _write_chunks(tmp_path, 2, stamps)
    setup = types.SimpleNamespace(
        chunk_dir=tmp_path, ckpt_sha="abc", sampler_method="ode",
        sampler_time_grid=configured,
        ckpt_path=types.SimpleNamespace(name="checkpoint_final.pkl"),
        sweep_sizes=lambda which: (8, 8, np.arange(8)),
    )
    if ok:
        assert len(DC._load_chunks(setup, "sweep", 2)) == 2
    else:
        with pytest.raises(SystemExit, match="time grid"):
            DC._load_chunks(setup, "sweep", 2)
