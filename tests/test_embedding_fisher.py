"""The embedding-Fisher estimator, checked against cases with known answers.

Three levels:

1. analytic: a linear-Gaussian summary (mean term only) and a scale-family
   summary (covariance term only), where the Fisher is known in closed form;
2. self-consistent: the exact complex-Wishart Fisher of the coarse sample
   covariance, against the estimator run on an essentially lossless summary of
   the same data. At high DOF the two must agree, because the Whittle
   likelihood is asymptotically Gaussian and the estimator's Gaussian
   approximation stops costing anything;
3. behavioural: a deliberately lossy summary must lose measurable information,
   and never gain any.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from simreturn.inference.embedding_fisher import (  # noqa: E402
    build_embed_sample,
    summary_fisher,
)
from simreturn.inference.fisher_bundle import (  # noqa: E402
    FisherBundle,
    information_ratio,
    marginal_sigma,
    wishart_fisher,
)

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# 1. Analytic cases
# ---------------------------------------------------------------------------

def test_linear_gaussian_summary_recovers_the_exact_fisher():
    """`t = A theta + L eps` has Fisher `A^T (L L^T)^-1 A` exactly, and no
    covariance term. This checks the pathwise Jacobian, the Hartlap factor and
    the Cholesky solve together."""
    rng = np.random.default_rng(0)
    p, d = 3, 12
    A = rng.normal(size=(d, p))
    Lc = np.tril(rng.normal(size=(d, d))) * 0.3 + np.eye(d)
    Sigma = Lc @ Lc.T
    want = A.T @ np.linalg.solve(Sigma, A)

    Aj, Lj = jnp.asarray(A), jnp.asarray(Lc)

    def embed_sample(theta, key):
        eps = jax.random.normal(key, (d,), dtype=jnp.float64)
        return Aj @ theta + Lj @ eps

    res = summary_fisher(
        embed_sample, np.zeros(p), n_sim=20000, seed=1, batch=2000,
        include_cov_term=True,
    )
    assert res.d == d
    # The covariance is theta-independent here, so the second term must vanish.
    assert abs(res.diagnostics["cov_term_fraction"]) < 5e-3
    rel = np.abs(res.F_mean - want) / np.abs(want).max()
    assert rel.max() < 0.05, rel.max()


def test_scale_family_recovers_the_covariance_term():
    """`t = exp(theta) eps` has zero mean-derivative and Fisher `2 d`, entirely
    in the `1/2 tr(...)` term. If that term were dropped the answer would be
    exactly zero, so this is a sharp test of it.

    It is also the WORST case for the compression: the covariance response is
    isotropic, so its information is spread evenly over all `d` directions and a
    `q`-direction linear compression keeps only `~q/d` of it. Recovering the
    full `2d` therefore requires `cov_dirs = d`, and the test pins both ends so
    the lower-bound behaviour is a documented property rather than a surprise.
    """
    d = 10

    def embed_sample(theta, key):
        eps = jax.random.normal(key, (d,), dtype=jnp.float64)
        return jnp.exp(theta[0]) * eps

    full = summary_fisher(
        embed_sample, np.zeros(1), n_sim=30000, seed=2, batch=3000,
        include_cov_term=True, cov_dirs=d,
    )
    assert abs(float(full.F_mean[0, 0])) < 0.2 * 2 * d
    assert np.isclose(float(full.F_cov[0, 0]), 2.0 * d, rtol=0.15)
    assert full.diagnostics["cov_term_fraction"] > 0.9
    assert full.diagnostics["cov_capture_min"] > 0.99

    # Truncated: still a valid lower bound, and the diagnostic says how loose.
    trunc = summary_fisher(
        embed_sample, np.zeros(1), n_sim=30000, seed=2, batch=3000,
        include_cov_term=True, cov_dirs=2,
    )
    assert float(trunc.F_cov[0, 0]) < float(full.F_cov[0, 0])
    assert np.isclose(trunc.diagnostics["cov_capture_min"], 2 / d, rtol=0.2)


def test_cov_capture_is_one_for_a_low_rank_covariance_response():
    """The other end: when only one direction's variance moves with theta, two
    compression directions capture all of it."""
    d = 12

    def embed_sample(theta, key):
        eps = jax.random.normal(key, (d,), dtype=jnp.float64)
        scale = jnp.ones(d).at[0].set(jnp.exp(theta[0]))
        return scale * eps

    res = summary_fisher(
        embed_sample, np.zeros(1), n_sim=20000, seed=3, batch=2000,
        include_cov_term=True, cov_dirs=2,
    )
    assert res.diagnostics["cov_capture_min"] > 0.99
    assert np.isclose(float(res.F_cov[0, 0]), 2.0, rtol=0.2)


def test_covariance_term_can_be_switched_off():
    d = 10

    def embed_sample(theta, key):
        eps = jax.random.normal(key, (d,), dtype=jnp.float64)
        return jnp.exp(theta[0]) * eps

    res = summary_fisher(
        embed_sample, np.zeros(1), n_sim=4000, seed=2, batch=1000,
        include_cov_term=False,
    )
    assert float(res.F_cov[0, 0]) == 0.0
    assert res.diagnostics["cov_term_fraction"] is None


def test_too_few_draws_is_refused_not_fudged():
    """At `n_sim = d` the sample covariance has rank `n - 1`, so the missing
    direction is not structural and the Jacobian leaks into it. The estimator
    must say so rather than return a number: dropping a direction the summary
    genuinely uses would report unbounded information as if it were zero."""
    d = 20

    def embed_sample(theta, key):
        return jax.random.normal(key, (d,), dtype=jnp.float64) + theta[0]

    with pytest.raises(
        (ValueError, np.linalg.LinAlgError),
        match="Hartlap|negligible variance",
    ):
        summary_fisher(
            embed_sample, np.zeros(1), n_sim=d, n_cov=d, seed=0, batch=8
        )


def test_structural_rank_deficiency_is_projected_not_refused():
    """A summary that is a low-rank linear image of its inputs has an exactly
    singular covariance BY CONSTRUCTION (the `K=1` pooling control does this:
    32 pooled numbers projected into a 192-dim token). Projection is exact
    there, because the mean lives in the same subspace as the covariance."""
    rng = np.random.default_rng(3)
    p_dim, r, d = 2, 5, 24
    P = jnp.asarray(rng.normal(size=(r, d)))          # rank-5 image in 24 dims
    A = jnp.asarray(rng.normal(size=(r, p_dim)))

    def embed_sample(theta, key):
        z = A @ theta + jax.random.normal(key, (r,), dtype=jnp.float64)
        return z @ P

    res = summary_fisher(
        embed_sample, np.zeros(p_dim), n_sim=4000, seed=4, batch=500,
        include_cov_term=False,
    )
    assert res.d == d
    assert res.diagnostics["d_effective"] == r
    want = np.asarray(A).T @ np.asarray(A)            # unit noise covariance
    assert np.allclose(res.F_mean, want, rtol=0.1), (res.F_mean, want)


def test_marginal_n_cov_warns():
    d = 20

    def embed_sample(theta, key):
        return jax.random.normal(key, (d,), dtype=jnp.float64) + theta[0]

    with pytest.warns(UserWarning, match="residual bias"):
        summary_fisher(
            embed_sample, np.zeros(1), n_sim=40, n_cov=40, seed=0, batch=20
        )


def test_default_n_cov_scales_with_the_summary_dimension():
    """The default has to be driven by `d`, not by `n_sim`: `n_sim` sets the
    precision of `J` and `n_cov` sets the bias of `Sigma^-1`, and only the
    second one is what goes wrong."""
    d = 20

    def embed_sample(theta, key):
        return jax.random.normal(key, (d,), dtype=jnp.float64) + theta[0]

    res = summary_fisher(embed_sample, np.zeros(1), n_sim=200, seed=0, batch=100)
    assert res.diagnostics["n_cov"] == 16 * d
    assert res.n_sim == 200


# ---------------------------------------------------------------------------
# A small but real bundle
# ---------------------------------------------------------------------------

def _toy_bundle(n_cg=8, dof=400.0, seed=0):
    """A 2-parameter power-law covariance on a small grid.

    `C(theta) = 10**a * (f/f0)**n * M0` with `M0` a fixed HPD matrix carrying
    genuine cross-channel correlation, so the exact Wishart Fisher has the
    off-diagonal structure the real problem has.
    """
    rng = np.random.default_rng(seed)
    f = np.geomspace(1e-4, 1e-2, n_cg)
    B = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    M0 = B @ B.conj().T + 3 * np.eye(3)
    M0 = M0 / np.trace(M0).real * 3.0

    a0, n0 = -40.0, -2.0
    shape = (f / 1e-3) ** n0
    C0 = (10.0 ** a0) * shape[:, None, None] * M0[None]
    dC = np.stack([np.log(10.0) * C0, np.log(f / 1e-3)[:, None, None] * C0], axis=0)

    # An exactly diagonal whitener at the fiducial, which is what
    # `MatrixWhitening.from_C_noise_ref` produces up to the Cholesky.
    L = np.linalg.cholesky(C0)
    Li = np.linalg.inv(L)
    return FisherBundle(
        theta0=np.array([a0, n0]),
        param_names=["log_A", "slope"],
        C0=C0,
        dC=dC,
        k_seg=np.full(n_cg, float(dof)),
        freqs=f,
        L_ref_inv=Li,
        diag_floor=1e-100,
        zscore_mean=np.zeros(9),
        zscore_std=np.ones(9),
        prior_precision=np.array([12.0 / 4.0 ** 2, 12.0 / 4.0 ** 2]),
        regularization_eps=1e-12,
        channels="XYZ",
    ).check()


def test_bundle_round_trips(tmp_path):
    b = _toy_bundle()
    p = tmp_path / "bundle.npz"
    b.save(p)
    got = FisherBundle.load(p)
    assert got.param_names == b.param_names
    for name in ("theta0", "C0", "dC", "k_seg", "freqs", "L_ref_inv",
                 "zscore_mean", "zscore_std", "prior_precision"):
        assert np.allclose(getattr(got, name), getattr(b, name))
    assert got.diag_floor == b.diag_floor


def test_bundle_check_catches_a_non_hermitian_covariance():
    b = _toy_bundle()
    bad = b.C0.copy()
    bad[0, 0, 1] += 1e3 * np.abs(bad).max()
    with pytest.raises(ValueError, match="Hermitian"):
        FisherBundle(**{**b.__dict__, "C0": bad}).check()


def test_wishart_fisher_ladder_orders_as_the_physics_requires():
    b = _toy_bundle()
    F_full = wishart_fisher(b, "full")
    F_diag = wishart_fisher(b, "diag")
    F_one = wishart_fisher(b, "single")
    for F in (F_full, F_diag, F_one):
        assert np.allclose(F, F.T)
        assert np.all(np.linalg.eigvalsh(F) > 0)
    # Fewer channels can only mean wider posteriors, once the misspecified
    # `diag` analysis is excluded (see `wishart_fisher`'s docstring on why its
    # sigmas can come out narrower than the truth).
    s_full = marginal_sigma(F_full, b.prior_precision)
    s_one = marginal_sigma(F_one, b.prior_precision)
    assert np.all(s_one >= s_full)


def test_analytic_wishart_fisher_matches_a_scalar_hand_calculation():
    """A pure amplitude scales the whole matrix, so `C^-1 dC = ln10 * I_3` and
    `tr(...) = 3 (ln10)^2` per bin. One factor of the channel count, from the
    trace, not two."""
    b = _toy_bundle(n_cg=5, dof=100.0)
    F = wishart_fisher(b, "full")
    want = 3.0 * b.k_seg.sum() * np.log(10.0) ** 2
    assert np.isclose(F[0, 0], want, rtol=1e-8)


# ---------------------------------------------------------------------------
# 2. Self-consistency: a lossless summary must recover the exact Fisher
# ---------------------------------------------------------------------------

def test_lossless_summary_recovers_the_exact_wishart_fisher_at_high_dof():
    """The 9-channel representation is an invertible reparametrisation of the
    whitened 3x3, so a summary that is the identity on it loses nothing. At high
    DOF the Whittle likelihood is asymptotically Gaussian, so the estimator's
    Gaussian approximation also stops costing anything and the two Fishers must
    agree. This is the end-to-end check that the draw, the whitener, the
    9-channel map, the z-score and the estimator are all consistent."""
    b = _toy_bundle(n_cg=6, dof=2000.0)
    embed_sample = build_embed_sample(b, embed_flat=lambda flat: flat)
    res = summary_fisher(
        embed_sample, b.theta0, n_sim=6000, seed=3, batch=500,
        include_cov_term=True, param_names=b.param_names,
    )
    F_exact = wishart_fisher(b, "full")
    ratio = information_ratio(res.F, F_exact, b.prior_precision)
    assert np.all(ratio > 0.9), ratio
    assert np.all(ratio < 1.15), ratio


def test_summary_fisher_never_beats_the_data_it_summarises():
    """The data-processing inequality, as a live assertion. A lossy summary of
    the same draw must land ABOVE 1 on every parameter."""
    b = _toy_bundle(n_cg=6, dof=2000.0)

    def lossy(flat):
        # Keep only the three log-diagonals, band-averaged into two halves:
        # a caricature of the global-mean-pool antipattern.
        u = flat.reshape(9, -1)[:3]
        half = u.shape[1] // 2
        return jnp.concatenate([u[:, :half].mean(axis=1), u[:, half:].mean(axis=1)])

    embed_sample = build_embed_sample(b, embed_flat=lossy)
    # 32000, not 8000: at 8000 the log_A ratio is 0.989 and `report` correctly
    # flags it as "n_sim too small" (see the test below, which pins that).
    res = summary_fisher(
        embed_sample, b.theta0, n_sim=32000, seed=4, batch=2000,
        include_cov_term=True, param_names=b.param_names,
    )
    F_exact = wishart_fisher(b, "full")
    # For a PURE AMPLITUDE the band-mean of the log-diagonals is already
    # sufficient, so log_A must sit at 1, not above it. It lands a few tenths of
    # a percent below because the estimator's Hartlap correction is exact only
    # for Gaussian tokens and log-Gamma tokens are not quite Gaussian; the
    # residual shrinks with n_sim (0.975 at 2000, 0.997 at 32000) and 0.99 is
    # the threshold `report` uses to distinguish that from a real failure.
    ratio_mean = information_ratio(res.F_mean, F_exact, b.prior_precision)
    assert np.all(ratio_mean > 0.985), ratio_mean
    assert ratio_mean[0] < 1.02, ratio_mean
    # The SLOPE is what a two-bin pool genuinely cannot measure, and it must
    # come out clearly worse than the full data.
    ratio = information_ratio(res.F, F_exact, b.prior_precision)
    assert ratio[1] > 1.1, ratio
    rep = res.report(F_exact, b.prior_precision)
    assert rep["ratio_below_one"] == []
    assert rep["warning"] is None
    assert abs(rep["ratio_mean_term"][1] - ratio[1]) < 0.05


def test_finer_pooling_keeps_more_information_than_coarser():
    """The measurement the whole tool exists for: more sub-bands must not lose,
    and on a sloped spectrum must strictly gain."""
    b = _toy_bundle(n_cg=24, dof=2000.0)

    def make(k):
        def emb(flat):
            u = flat.reshape(9, -1)[:3]
            return jnp.concatenate(
                [u[:, i::k].mean(axis=1) for i in range(k)]
            )
        return emb

    ratios = {}
    for k in (1, 4):
        res = summary_fisher(
            build_embed_sample(b, embed_flat=make(k)), b.theta0,
            n_sim=4000, seed=5, batch=500, include_cov_term=True,
            param_names=b.param_names,
        )
        ratios[k] = information_ratio(
            res.F, wishart_fisher(b, "full"), b.prior_precision
        )
    # k = 1 is one number per channel for the whole band: it cannot measure a
    # slope at all, so it must be far worse on that parameter specifically.
    assert ratios[4][1] < ratios[1][1]
    assert ratios[1][1] / ratios[4][1] > 1.5


# ---------------------------------------------------------------------------
# 3. Reporting
# ---------------------------------------------------------------------------

def _lossy_two_bin(flat):
    """Band-mean log-diagonals in two halves: sufficient for a pure amplitude,
    blind to a slope. The true ratios are therefore exactly 1 and > 1."""
    u = flat.reshape(9, -1)[:3]
    half = u.shape[1] // 2
    return jnp.concatenate([u[:, :half].mean(axis=1), u[:, half:].mean(axis=1)])


def test_report_flags_a_marginal_n_cov_on_a_sufficient_summary():
    """The guard has to fire on the case it exists for.

    At `n_cov = 96` against `d = 6` the estimator puts `log_A` at 0.936, i.e. it
    over-states the information by 7%, and the report must say so rather than
    present a sub-1 ratio as a good embedding.
    """
    b = _toy_bundle(n_cg=6, dof=2000.0)
    res = summary_fisher(
        build_embed_sample(b, embed_flat=_lossy_two_bin), b.theta0,
        n_sim=2000, n_cov=96, seed=4, batch=500, include_cov_term=False,
        param_names=b.param_names,
    )
    rep = res.report(wishart_fisher(b, "full"), b.prior_precision)
    assert rep["ratio_below_one"] == ["log_A"]
    assert "n_cov" in rep["warning"] or "n_sim" in rep["warning"]


def test_bias_converges_away_as_n_cov_grows():
    """The whole reason `n_cov` is a separate knob.

    `log_A` has a known true ratio of exactly 1 here and the estimate converges
    to it as n_cov grows, so the far end must land on 1 and beat the near end.
    """
    b = _toy_bundle(n_cg=6, dof=2000.0)
    es = build_embed_sample(b, embed_flat=_lossy_two_bin)
    F_exact = wishart_fisher(b, "full")
    err = {}
    for n_cov in (96, 64000):
        res = summary_fisher(
            es, b.theta0, n_sim=2000, n_cov=n_cov, seed=4, batch=500,
            include_cov_term=False, param_names=b.param_names,
        )
        r = information_ratio(res.F_mean, F_exact, b.prior_precision)
        err[n_cov] = abs(r[0] - 1.0)
    assert err[64000] < 0.01
    assert err[64000] < err[96]


def test_jacobian_split_is_reported_and_shrinks_with_n():
    """The correction must be visible and must behave like a 1/n bias."""
    b = _toy_bundle(n_cg=6, dof=2000.0)
    rng = np.random.default_rng(0)
    W = jnp.asarray(rng.normal(size=(6, 12)))

    def nonlinear(flat):
        u = flat.reshape(9, -1)[:3]
        half = u.shape[1] // 2
        v = jnp.concatenate([u[:, :half].mean(axis=1), u[:, half:].mean(axis=1)])
        return jnp.tanh(3.0 * (v @ W))

    fracs = {}
    for n in (2000, 16000):
        res = summary_fisher(
            build_embed_sample(b, embed_flat=nonlinear), b.theta0,
            n_sim=n, seed=7, batch=1000, include_cov_term=False,
            param_names=b.param_names,
        )
        assert res.diagnostics["jacobian_split"] is True
        fracs[n] = res.diagnostics["jacobian_bias_fraction"]
    assert fracs[2000] > 0
    assert fracs[16000] < fracs[2000]


def test_jacobian_split_can_be_disabled():
    b = _toy_bundle(n_cg=4, dof=500.0)
    res = summary_fisher(
        build_embed_sample(b, embed_flat=lambda f: f), b.theta0,
        n_sim=2000, seed=8, batch=500, include_cov_term=False,
        jacobian_split=False, param_names=b.param_names,
    )
    assert res.diagnostics["jacobian_split"] is False
    assert res.diagnostics["jacobian_bias_fraction"] == 0.0


def test_report_flags_an_impossible_ratio():
    b = _toy_bundle(n_cg=4, dof=500.0)
    F_exact = wishart_fisher(b, "full")
    res = summary_fisher(
        build_embed_sample(b, embed_flat=lambda f: f), b.theta0,
        n_sim=2000, seed=6, batch=500, param_names=b.param_names,
    )
    # Against a deliberately understated "reference" the ratio drops below 1,
    # which the report must call out rather than present as a good result.
    rep = res.report(0.01 * F_exact, b.prior_precision)
    assert rep["ratio_below_one"]
    assert "over-fitted" in rep["warning"]


def test_channel_selection_matches_the_auto_only_rung():
    """The 3-channel rung must see exactly the auto log-diagonals."""
    b = _toy_bundle(n_cg=6, dof=500.0)
    full = build_embed_sample(b, embed_flat=lambda f: f)
    autos = build_embed_sample(b, embed_flat=lambda f: f, channel_selection=(0, 1, 2))
    key = jax.random.PRNGKey(11)
    t_full = np.asarray(full(jnp.asarray(b.theta0), key)).reshape(9, -1)
    t_auto = np.asarray(autos(jnp.asarray(b.theta0), key)).reshape(3, -1)
    assert np.allclose(t_full[:3], t_auto)


# ---------------------------------------------------------------------------
# 4. The Wishart draw itself
# ---------------------------------------------------------------------------

def test_wishart_draw_is_unbiased_and_rank_correct_at_every_dof():
    """`E[S] = C` and `rank = min(k, 3)` for every DOF, including `k < p`.

    This is the property `simulate_direct_wishart`'s docstring claims ("equivalent
    to drawing k complex normals and forming (1/k) sum eps eps^H") and which its
    `max(k - i, 1)` clamp breaks below `k = 3`; see `draw_wishart_factor`.
    """
    from simreturn.inference.embedding_fisher import draw_wishart_factor

    rng = np.random.default_rng(0)
    B = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    C = B @ B.conj().T + 3 * np.eye(3)
    L = np.linalg.cholesky(C)
    k_seg = np.array([1.0, 2.0, 3.0, 12.0])

    f = jax.jit(jax.vmap(lambda key: draw_wishart_factor(key, k_seg)))
    M = np.asarray(f(jax.random.split(jax.random.PRNGKey(0), 120_000)))  # (N, 4, 3, 3)
    S = np.einsum("ij,nbjk,lk->nbil", L, M, np.conjugate(L)) / k_seg[None, :, None, None]
    ES = S.mean(axis=0)                                                  # (4, 3, 3)

    for b, k in enumerate(k_seg):
        ratio = np.real(np.diag(ES[b])) / np.real(np.diag(C))
        assert np.abs(ratio - 1.0).max() < 0.02, (k, ratio)
        assert abs(abs(ES[b][0, 1] / C[0, 1]) - 1.0) < 0.03, (k, ES[b][0, 1])
        ranks = [np.linalg.matrix_rank(m, tol=1e-9) for m in M[:100, b]]
        assert set(ranks) == {min(int(k), 3)}, (k, set(ranks))


def test_emulating_the_clamp_reproduces_the_measured_low_dof_bias():
    """Pin the defect's size, so a future simulator fix has a number to match.

    The clamped draw gives `E[S]/C` of `[1.00, 1.78, 2.68]`
    at `k = 1` and `[1.00, 1.00, 1.41]` at `k = 2`.
    """
    from simreturn.inference.embedding_fisher import draw_wishart_factor

    rng = np.random.default_rng(0)
    B = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    C = B @ B.conj().T + 3 * np.eye(3)
    L = np.linalg.cholesky(C)
    k_seg = np.array([1.0, 2.0])

    f = jax.jit(jax.vmap(
        lambda key: draw_wishart_factor(key, k_seg, emulate_bartlett_clamp=True)
    ))
    M = np.asarray(f(jax.random.split(jax.random.PRNGKey(3), 120_000)))
    S = np.einsum("ij,nbjk,lk->nbil", L, M, np.conjugate(L)) / k_seg[None, :, None, None]
    ES = S.mean(axis=0)
    r1 = np.real(np.diag(ES[0])) / np.real(np.diag(C))
    r2 = np.real(np.diag(ES[1])) / np.real(np.diag(C))
    assert np.allclose(r1, [1.0, 1.78, 2.68], rtol=0.05), r1
    assert np.allclose(r2, [1.0, 1.0, 1.41], rtol=0.05), r2
    # And every drawn matrix is full rank, where the truth is rank k.
    assert {np.linalg.matrix_rank(m, tol=1e-9) for m in M[:100, 0]} == {3}
