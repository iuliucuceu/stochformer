"""Tilted-prior SBC (`simreturn/inference/tilted_sbc.py`): exactness and its traps.

Exact worlds only: a linear-Gaussian likelihood with a box + truncated-normal prior, whose
posterior is sampled EXACTLY (Gaussian restricted to the box, by rejection). Under H0 every
weighted rank must be uniform, and that is
asserted as a REJECTION RATE over >= 12 seeds plus a tight pooled mean, never as one seed's
p-value. numpy + scipy only: no x64 or simulator imports, so it belongs to the CPU sweep.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kstest

from simreturn.core.parameters import ParameterSchema, ParameterSpec, normal_spec
from simreturn.core.priors import sample_prior
from simreturn.inference import tilted_sbc as ts

SEEDS = range(12)


def _schema():
    return ParameterSchema(specs=(
        ParameterSpec(name="a", group="g", low=-5.0, high=5.0),
        ParameterSpec(name="b", group="g", low=-5.0, high=5.0),
        normal_spec("c", "n", loc=0.0, scale=1.0, truncate_sigma=4.0),
    ))


class _World:
    """x ~ N(A theta, s^2 I); posterior = Gaussian (prior's normal factor included) on the box."""

    def __init__(self, schema, s=0.35):
        self.schema = schema
        self.A = np.array([[1.0, 0.6, 0.0], [0.0, 1.0, 0.3], [0.2, 0.0, 1.0]])
        self.s = s
        self.lo = np.array([sp.low for sp in schema.specs])
        self.hi = np.array([sp.high for sp in schema.specs])
        self.lam_prior = np.array([0.0, 0.0, 1.0])            # N(0, 1) factor on c
        self.P = self.A.T @ self.A / s ** 2 + np.diag(self.lam_prior)
        self.L = np.linalg.cholesky(np.linalg.inv(self.P))

    def simulate(self, theta, rng):
        return theta @ self.A.T + self.s * rng.standard_normal(theta.shape)

    def posterior(self, x, K, rng, shift=0.0):
        """(N, K, 3) exact posterior draws at each row of x (optionally a wrong `shift`)."""
        mean = np.linalg.solve(self.P, (x @ self.A / self.s ** 2).T).T + shift
        out = np.empty((x.shape[0], K, 3))
        need = np.ones((x.shape[0], K), dtype=bool)
        while need.any():
            cand = mean[:, None, :] + rng.standard_normal((x.shape[0], K, 3)) @ self.L.T
            ok = np.all((cand >= self.lo) & (cand <= self.hi), axis=-1) & need
            out[ok] = cand[ok]
            need &= ~ok
        return out


def _tilt(world, rng, k=3.0, n_pool=4000):
    th_obs = np.array([[0.8, -1.2, 0.4]])
    x_obs = world.simulate(th_obs, rng)
    pool = world.posterior(x_obs, n_pool, rng)[0]
    return ts.build_rung_tilt({"pool": pool}, world.schema, k=k, n_axes=1, extra_group=None)


def _trials(world, tilt, N, K, rng, shift=0.0):
    th, _ = ts.sample_tilted_prior(tilt, N, rng)
    x = world.simulate(th, rng)
    draws = world.posterior(x, K, rng, shift=shift)
    w_t, w_d = ts.weights_from_log_g(tilt.log_g(th), tilt.log_g(draws))
    return th, draws, w_t, w_d


def _quantities(tilt, th, draws):
    q = {f"marg{j}": (draws[:, :, j], th[:, j]) for j in range(3)}
    q["axis1"] = (tilt.project_axes(draws)[..., 0], tilt.project_axes(th)[:, 0])
    return q


def test_weighted_rank_reduces_to_the_plain_randomised_rank():
    rng = np.random.default_rng(0)
    fd, ft, v = rng.standard_normal((500, 64)), rng.standard_normal(500), rng.random(500)
    fd[:5, 0] = ft[:5]                                         # a few exact ties
    u = ts.weighted_rank(fd, ft, np.ones_like(fd), np.ones(500), v)
    r = (fd < ft[:, None]).sum(1)
    ties = (fd == ft[:, None]).sum(1)
    np.testing.assert_array_equal(u, (r + v * (ties + 1)) / 65.0)


@pytest.mark.parametrize("k", [1.5, 3.0])
def test_tilted_rank_is_exactly_uniform_under_h0(k):
    world = _World(_schema())
    pvals, pooled = [], {}
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        tilt = _tilt(world, rng, k=k)
        th, draws, w_t, w_d = _trials(world, tilt, 800, 32, rng)
        for name, (fd, ft) in _quantities(tilt, th, draws).items():
            u = ts.weighted_rank(fd, ft, w_d, w_t, rng.random(len(ft)))
            pvals.append(kstest(u, "uniform").pvalue)
            pooled.setdefault(name, []).append(u)
    assert (np.asarray(pvals) < 0.05).mean() <= 0.25
    for name, us in pooled.items():
        u = np.concatenate(us)
        se = np.sqrt(1.0 / (12.0 * u.size))
        assert abs(u.mean() - 0.5) < 4.0 * se, (name, u.mean())
        assert ts.kl_mom(u) < 6.0 / u.size, (name, ts.kl_mom(u))


def test_the_truth_needs_its_own_weight():
    """Give the truth the AVERAGE draw weight instead of its own (the self-normalised
    habit): identical to the exact rank at g = 1, biased under a tilt at finite K."""
    world = _World(_schema())
    us, us_exact = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(2000 + seed)
        tilt = _tilt(world, rng, k=1.0)
        th, draws, w_t, w_d = _trials(world, tilt, 800, 16, rng)
        fd, ft = draws[:, :, 0], th[:, 0]
        v = rng.random(len(ft))
        wbar = w_d.mean(1)
        us.append(((w_d * (fd < ft[:, None])).sum(1) + v * wbar) / (w_d.sum(1) + wbar))
        us_exact.append(ts.weighted_rank(fd, ft, w_d, w_t, v))
    u, ue = np.concatenate(us), np.concatenate(us_exact)
    assert ts.kl_mom(ue) < 6.0 / ue.size
    assert ts.kl_mom(u) > 20.0 / u.size


def test_self_null_is_uniform_even_for_a_wrong_estimator():
    world = _World(_schema())
    pvals, all_u = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(3000 + seed)
        tilt = _tilt(world, rng, k=2.0)
        th, draws, w_t, w_d = _trials(world, tilt, 800, 32, rng, shift=0.5)
        u = ts.weighted_self_null(draws[:, :, 1], w_d, rng)
        u = u[np.isfinite(u)]
        pvals.append(kstest(u, "uniform").pvalue)
        all_u.append(u)
    assert (np.asarray(pvals) < 0.05).mean() <= 0.25
    u = np.concatenate(all_u)
    assert abs(u.mean() - 0.5) < 4.0 * np.sqrt(1.0 / (12.0 * u.size))


def test_a_wrong_estimator_is_detected():
    world = _World(_schema())
    rng = np.random.default_rng(4000)
    tilt = _tilt(world, rng, k=3.0)
    th, draws, w_t, w_d = _trials(world, tilt, 3000, 64, rng, shift=np.array([0.0, 0.15, 0.0]))
    u = ts.weighted_rank(draws[:, :, 1], th[:, 1], w_d, w_t, rng.random(3000))
    assert ts.kl_mom(u) > 10.0 / 3000


def test_sampler_matches_the_importance_weighted_prior():
    world = _World(_schema())
    rng = np.random.default_rng(5)
    tilt = _tilt(world, rng, k=3.0)
    th, acc = ts.sample_tilted_prior(tilt, 200_000, rng)
    assert acc > 0.5 and tilt.in_support(th).all()
    prior = sample_prior(world.schema, 2_000_000, rng).astype(np.float64)
    w = np.exp(tilt.log_g(prior) - tilt.log_g(prior).max())
    m_is = (w[:, None] * prior).sum(0) / w.sum()
    ess = w.sum() ** 2 / (w ** 2).sum()
    sd = th.std(0)
    se = sd * np.sqrt(1.0 / ess + 1.0 / len(th))
    assert np.all(np.abs(th.mean(0) - m_is) < 5.0 * se), (th.mean(0), m_is, se)
    v_is = (w[:, None] * (prior - m_is) ** 2).sum(0) / w.sum()
    assert np.all(np.abs(th.var(0) / v_is - 1.0) < 6.0 * np.sqrt(2.0 / ess) + 0.01)


def test_positive_part_leaves_prior_dominated_directions_untilted():
    schema = _schema()
    rng = np.random.default_rng(6)
    # pool wider than the N(0, 1) prior along c, narrow along a and b
    pool = np.column_stack([0.1 * rng.standard_normal(5000), 0.1 * rng.standard_normal(5000),
                            2.0 * rng.standard_normal(5000).clip(-1.9, 1.9)])
    tilt = ts.build_rung_tilt({"pool": pool}, schema, k=3.0, n_axes=1, extra_group=None)
    assert np.linalg.eigvalsh(tilt.Lambda_w).min() > -1e-10
    Sig = np.cov((pool / tilt.sd).T)
    P = tilt.Lambda_w + np.diag(tilt.lam0)
    assert np.linalg.eigvalsh(P - np.linalg.inv(9.0 * Sig)).min() > -1e-8
    assert tilt.Lambda_w[2, 2] < 1e-6 * tilt.Lambda_w[0, 0]
    assert tilt.meta["n_clipped_directions"] >= 1


def test_simultaneous_band_has_its_nominal_coverage():
    band = ts.simultaneous_ecdf_band(200, alpha=0.1, n_sim=3000, seed=1)
    rng = np.random.default_rng(11)
    inside = []
    for _ in range(2000):
        u = np.sort(rng.random(200))
        e = np.searchsorted(u, band["z"], side="right") / 200 - band["z"]
        inside.append(np.all((e >= band["lower"] - 1e-12) & (e <= band["upper"] + 1e-12)))
    assert 0.86 <= np.mean(inside) <= 0.94


@pytest.mark.parametrize("width,shift", [(1.1, 0.0), (0.9, 0.0), (1.0, 0.3)])
def test_flat_coordinate_prediction_matches_monte_carlo(width, shift):
    """The V2 predictions: the note's law against a 1-d flat-coordinate world."""
    schema = ParameterSchema(specs=(ParameterSpec(name="a", group="g", low=-50.0, high=50.0),))
    rng = np.random.default_rng(12)
    k, N, K = 3.0, 100_000, 256
    pool = rng.standard_normal((20_000, 1))                    # obs posterior N(0, 1)
    tilt = ts.build_rung_tilt({"pool": pool}, schema, k=k, n_axes=1, extra_group=None)
    th, _ = ts.sample_tilted_prior(tilt, N, rng)
    x = th + rng.standard_normal(th.shape)                     # posterior N(x, 1), walls far
    draws = x[:, None, :] + shift + width * rng.standard_normal((N, K, 1))
    w_t, w_d = ts.weights_from_log_g(tilt.log_g(th), tilt.log_g(draws))
    u = ts.weighted_rank(draws[:, :, 0], th[:, 0], w_d, w_t, rng.random(N))
    pred = ts.flat_coordinate_kl(k, width=width, shift=shift)
    assert abs(ts.kl_mom(u) - pred) < 0.2 * pred + 5.0 / N, (ts.kl_mom(u), pred)


def test_rung_tilt_roundtrips_through_json(tmp_path):
    world = _World(_schema())
    tilt = _tilt(world, np.random.default_rng(7))
    tilt.save(tmp_path / "tilt.json")
    back = ts.RungTilt.load(tmp_path / "tilt.json")
    th = np.random.default_rng(8).uniform(-1, 1, (50, 3))
    np.testing.assert_allclose(back.log_g(th), tilt.log_g(th), rtol=1e-12, atol=0)
    np.testing.assert_allclose(back.project_axes(th), tilt.project_axes(th), rtol=1e-12, atol=0)
    assert back.names == tilt.names


def test_log_g_is_minus_infinity_outside_the_support():
    world = _World(_schema())
    tilt = _tilt(world, np.random.default_rng(9))
    th = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0.0, 0.0, -4.5]])
    lg = tilt.log_g(th)
    assert np.isfinite(lg[0]) and np.isneginf(lg[1]) and np.isneginf(lg[2])
    w_t, w_d = ts.weights_from_log_g(lg[:1], lg[None, 1:])
    assert w_t[0] == 1.0 and np.all(w_d == 0.0)


def test_axes_group_takes_the_axes_inside_the_block_and_leaves_the_default_alone():
    """`axes_group`: the axes are the tightest directions of the
    trimmed covariance RESTRICTED to the block, zero outside it, unit norm; the tilt itself
    and the default axes are unchanged."""
    world = _World(_schema())
    rng = np.random.default_rng(11)
    th_obs = np.array([[0.8, -1.2, 0.4]])
    pool = world.posterior(world.simulate(th_obs, rng), 4000, rng)[0]
    base = ts.build_rung_tilt({"pool": pool}, world.schema, k=3.0, n_axes=1, extra_group=None)
    blk = ts.build_rung_tilt({"pool": pool}, world.schema, k=3.0, n_axes=2, extra_group=None,
                             axes_group=("a", "c"))
    np.testing.assert_array_equal(blk.Lambda_w, base.Lambda_w)
    np.testing.assert_array_equal(blk.mu_w, base.mu_w)
    assert blk.axes_w.shape == (2, 3)
    np.testing.assert_array_equal(blk.axes_w[:, 1], 0.0)                     # "b" is outside the block
    np.testing.assert_allclose(np.linalg.norm(blk.axes_w, axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(blk.axes_w[0] @ blk.axes_w[1], 0.0, atol=1e-12)
    _, Ct = ts.trimmed_cov(pool / blk.sd)
    sub = Ct[np.ix_([0, 2], [0, 2])]
    lb = np.linalg.eigvalsh(sub)
    np.testing.assert_allclose(blk.meta["axes_trimmed_eigvals"], lb, rtol=1e-10)
    np.testing.assert_allclose([a[[0, 2]] @ sub @ a[[0, 2]] for a in blk.axes_w], lb, rtol=1e-10)
    assert "axes_group" not in base.meta and blk.meta["axes_group"] == ["a", "c"]
    with pytest.raises(ValueError):
        ts.build_rung_tilt({"pool": pool}, world.schema, n_axes=1, extra_group=None, axes_group=("a", "zz"))
    with pytest.raises(ValueError):
        ts.build_rung_tilt({"pool": pool}, world.schema, n_axes=3, extra_group=None, axes_group=("a", "c"))
