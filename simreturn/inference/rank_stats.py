"""Rank statistics for SBC and TARP. ONE implementation, used everywhere.

Env-neutral: numpy + scipy only, so the trainer's mini-SBC probe, the
post-training diagnostics and any offline re-analysis all read the same ranks the
same way.

Three things this module exists to get right.

**1. The rank-to-uniform map.** `u = ranks / n_post` is NOT uniform under H0:
with `n_post` posterior draws the rank takes `n_post + 1` discrete values, so `u`
is uniform on a lattice of `n_post + 1` points and a Kolmogorov-Smirnov test
against the CONTINUOUS uniform sees a systematic floor of about
`1 / (2 (n_post + 1))`. That is harmless at `n_post = 300` with 256 trials (floor
0.0017 against a critical value of 0.085) and NOT harmless at 4096 trials with
`n_post = 64`: the floor is 0.0077 against a critical value of 0.021, i.e. 37% of
it, which manufactures false positives. `rank_to_uniform` applies the standard
randomisation `u = (rank + V) / (n_post + 1)`, `V ~ U(0,1)`, which is EXACTLY
uniform under H0 at any `n_post`. `self_test()` at the bottom verifies it.

**2. The statistic.** A two-sided KS test on the ranks has little power against a
width error; a one-sided rank-VARIANCE test has much more for no extra compute
(`test_variance_beats_ks_on_a_dispersion_defect`), and it reports the DIRECTION of
the miscalibration, which a two-sided KS cannot. So the variance test is provided
alongside KS and both are logged.

**3. Which summary carries a WIDTH error depends on whether the rank is marginal
or joint, and they are opposites.** A MARGINAL rank deforms symmetrically under a
width error, so its mean is pinned at 1/2 and only the variance moves: Talts et
al. 2018's U / inverted-U histogram shapes, and why Modrak et al. 2025 propose
FOLDED ranks to turn that into a location shift. A JOINT radius/density rank is
one-sided, so a too-wide posterior pushes the truth systematically inward and the
MEAN moves at first order, more than the variance in null-sd units
(`test_the_mean_beats_the_variance_on_a_width_error`).
That is also the reading the coverage literature already uses: Hermans et al.
2021 (arXiv:2110.06581) call an estimator conservative when its expected-coverage
curve lies ABOVE the diagonal, which is exactly `mean(u) < 1/2`. So
`sbc_width_from_var` inverts the VARIANCE for marginal ranks and
`joint_mean_calibration` inverts the MEAN for joint ones.

A note on what NOT to add: Anderson-Darling weights the tails of the rank
distribution, and an over-dispersed posterior DEPLETES the rank extremes, which
LOWERS A-squared. A one-sided upper-tail AD test therefore has power ~0 against
over-dispersion. If AD is ever wanted it must be two-sided or deliberately
oriented.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "rank_to_uniform",
    "rank_statistics",
    "combine_pvalues_fisher",
    "family_statistics",
    "radius_ranks",
    "joint_ranks",
    "joint_mean_calibration",
    "sbc_var_of_width",
    "sbc_width_from_var",
    "sbc_width_slope",
    "drp_var_calibration",
    "self_test",
]

# The three joint orderings. `pooled` is `radius_ranks`, kept as the default so
# older bundles still read the same key.
JOINT_KINDS: tuple[str, ...] = ("pooled", "per_trial", "knn")

# The rank statistics computed for every parameter. Order is the reporting order.
STATISTICS: tuple[str, ...] = ("ks", "chi2", "var", "outer")

# Outer-tail statistic: the fraction of ranks in the outer `2 * OUTER_Q` of the
# distribution. 0.10 each side, so the nominal mass is 0.20: large enough that
# the normal approximation is good at a few hundred trials, small enough to be a
# tail statistic rather than a repeat of the variance test.
OUTER_Q: float = 0.10

# chi-square bin count. 20 is a compromise: enough bins to see a shape, few
# enough that the expected count per bin stays above 5 at n_trials >= 100.
CHI2_BINS: int = 20


def rank_to_uniform(
    ranks: np.ndarray, n_post: int, *, rng: Any = None,
) -> np.ndarray:
    """`(n_trials, ...)` integer ranks in [0, n_post] -> exactly-uniform values.

    `u = (rank + V) / (n_post + 1)` with `V ~ U(0, 1)` drawn independently per
    entry. Under H0 (the truth is exchangeable with the posterior draws) `u` is
    exactly `U(0, 1)` for any `n_post`, which `rank / n_post` is not (see the
    module docstring).

    `rng` may be a `numpy.random.Generator`, an int seed, or None (a fixed seed,
    so a re-analysis of the same ranks is reproducible; the randomisation is a
    tie-break, not a source of signal).
    """
    ranks = np.asarray(ranks)
    n_post = int(n_post)
    if n_post <= 0:
        raise ValueError(f"n_post must be positive, got {n_post}")
    if ranks.size and (ranks.min() < 0 or ranks.max() > n_post):
        raise ValueError(
            f"ranks must lie in [0, n_post] = [0, {n_post}]; got "
            f"[{ranks.min()}, {ranks.max()}]. A rank above n_post usually means "
            "n_post was passed from the wrong config field."
        )
    if rng is None:
        rng = np.random.default_rng(0)
    elif not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)
    return (ranks + rng.random(ranks.shape)) / (n_post + 1.0)


def rank_statistics(u: np.ndarray, *, n_post: int | None = None) -> dict[str, float]:
    """Every rank statistic for one parameter's uniforms `u`, shape `(n_trials,)`.

    Returns p-values plus the signed z of the two directional tests, so the
    DIRECTION of a miscalibration is on the record and not just its significance:

      `var_z`   < 0  ranks concentrated in the middle -> posterior OVER-dispersed
                > 0  ranks piled at the ends         -> posterior UNDER-dispersed
      `outer_z` < 0  outer ranks depleted            -> OVER-dispersed
                > 0  outer ranks in excess           -> UNDER-dispersed

    `var` and `outer` are reported as ONE-SIDED-low and two-sided respectively;
    `var_p_two_sided` is provided for when a symmetric decision is wanted.

    Passing `n_post` adds the EFFECT SIZE: `c_hat` (the implied marginal width
    factor, > 1 = too broad) with `c_hat_se` from the delta method on the
    EMPIRICAL variance of the sample variance, so the interval does not assume the
    null it is being read against. At 16384 trials and n_post 64 that SE is 0.0066
    per parameter. Nothing else in the dict changes, so every existing call site
    that omits `n_post` is unaffected.
    """
    from scipy.stats import chi2 as chi2_dist, kstest, norm

    u = np.asarray(u, dtype=np.float64).reshape(-1)
    n = u.size
    if n < 2:
        raise ValueError(f"need at least 2 trials for a rank statistic, got {n}")

    out: dict[str, float] = {"n_trials": float(n), "mean_u": float(u.mean()),
                             "sd_u": float(u.std())}
    out["ks"] = float(kstest(u, "uniform").pvalue)

    counts, _ = np.histogram(u, bins=np.linspace(0.0, 1.0, CHI2_BINS + 1))
    expected = n / CHI2_BINS
    out["chi2"] = float(chi2_dist.sf(((counts - expected) ** 2 / expected).sum(),
                                     CHI2_BINS - 1))

    # Var(U(0,1)) = 1/12; Var of the sample variance = (mu4 - sigma^4)/n with
    # mu4 = 1/80 for the uniform.
    se_var = np.sqrt((1.0 / 80.0 - (1.0 / 12.0) ** 2) / n)
    z_var = (u.var() - 1.0 / 12.0) / se_var
    out["var_z"] = float(z_var)
    out["var"] = float(norm.cdf(z_var))                    # one-sided LOW
    out["var_p_two_sided"] = float(2.0 * norm.sf(abs(z_var)))

    k = int(((u < OUTER_Q) | (u > 1.0 - OUTER_Q)).sum())
    p0 = 2.0 * OUTER_Q
    z_out = (k - n * p0) / np.sqrt(n * p0 * (1.0 - p0))
    out["outer_z"] = float(z_out)
    out["outer"] = float(2.0 * norm.sf(abs(z_out)))
    out["outer_mass"] = float(k / n)

    if n_post is not None:
        v = float(u.var())
        c_hat = float(sbc_width_from_var(v, int(n_post)))
        # EMPIRICAL SE of the sample variance, (mu4_hat - sigma_hat^4)/n. Under H0
        # this reduces to sqrt(1/(180 n)); away from it the null formula would be
        # the wrong scale for an interval around a c_hat that is not 1.
        mu4 = float(((u - u.mean()) ** 4).mean())
        se_v_emp = float(np.sqrt(max(mu4 - v ** 2, 0.0) / n))
        slope = float(sbc_width_slope(c_hat if np.isfinite(c_hat) else 1.0, int(n_post)))
        out["n_post"] = float(int(n_post))
        out["var_u"] = v
        out["c_hat"] = c_hat
        out["c_hat_se"] = float(se_v_emp / abs(slope)) if slope else float("nan")
        out["c_hat_se_null"] = float(np.sqrt(1.0 / (180.0 * n)) / abs(slope)) if slope \
            else float("nan")
    return out


# ---------------------------------------------------------------------------
# Rank variance <-> posterior width factor. CLOSED FORM, not a Monte-Carlo fit.
# ---------------------------------------------------------------------------
#
# `var_z` says whether a width error is significant. It does NOT say how big it
# is, and at large trial counts a width error of a few percent is already
# significant: the 80%-power detection threshold at 16384 x 64 is 1.65%. So the
# reportable quantity is the EFFECT SIZE with an interval, and a p-value alone
# would be a worse summary than useless.
#
# The map is exact under one assumption, stated rather than hidden: in coordinate
# j the marginal posterior and the truth-given-data are Gaussian with the SAME
# mean and a width ratio c_j. Then the SBC rank is exactly `Phi(G / c)` with
# `G ~ N(0,1)`, independently of how informative the posterior is and of the other
# coordinates: the same assumption `training/tarp_probe.build_var_calibration`
# makes, but inverted analytically instead of by quadrature over a MC fit.
#
#   Var(Phi(G/c)) = arcsin(rho) / (2 pi),          rho = 1 / (1 + c^2)
#
# (rho is the correlation of `(c Z1 - G, c Z2 - G)`, so `E[Phi^2] = Phi_2(0,0;rho)
# = 1/4 + arcsin(rho)/(2 pi)`.) At c = 1, rho = 1/2 and the variance is 1/12.
#
# Finite `n_post` enters EXACTLY and only as an attenuation. With `k ~ Bin(M, F)`
# and `u = (k + U)/(M + 1)`,
#
#   Var(u) - 1/12 = [M (M - 1) / (M + 1)^2] * (Var(F) - 1/12)
#
# so the null is 1/12 at every M (which is the whole point of the randomised
# rank) and the SIGNAL is damped by M(M-1)/(M+1)^2: 0.954 at M = 64, 0.977 at
# 128, 0.830 at 16. n_post is therefore a ~5% knob and n_trials is the only one
# that moves power. `tests/test_rank_stats_width.py` checks the map: the exact
# null, the round trip, and an unbiased `c_hat` with the predicted SE on ranks
# simulated at a known c.

def _attenuation(n_post: int) -> float:
    m = float(n_post)
    if m < 2:
        raise ValueError(f"n_post must be >= 2 to carry any width signal, got {n_post}")
    return m * (m - 1.0) / (m + 1.0) ** 2


def sbc_var_of_width(c: Any, n_post: int) -> Any:
    """Expected `Var(u)` at width factor `c` and `n_post` posterior draws."""
    c = np.asarray(c, dtype=np.float64)
    rho = 1.0 / (1.0 + c ** 2)
    v_inf = np.arcsin(rho) / (2.0 * np.pi)
    return 1.0 / 12.0 + _attenuation(n_post) * (v_inf - 1.0 / 12.0)


def sbc_width_slope(c: Any, n_post: int) -> Any:
    """`d Var(u) / dc`. -0.0877 at c = 1, n_post = 64."""
    c = np.asarray(c, dtype=np.float64)
    rho = 1.0 / (1.0 + c ** 2)
    dv = (1.0 / (2.0 * np.pi)) / np.sqrt(1.0 - rho ** 2) * (-2.0 * c / (1.0 + c ** 2) ** 2)
    return _attenuation(n_post) * dv


def sbc_width_from_var(var_u: Any, n_post: int) -> Any:
    """Invert `Var(u) -> c`. `c > 1` = posterior too BROAD (over-dispersed).

    Returns NaN outside the invertible range: `Var(F)` must lie in `(0, 1/4)`,
    i.e. the ranks must be neither degenerate nor perfectly bimodal.
    """
    var_u = np.asarray(var_u, dtype=np.float64)
    v_inf = 1.0 / 12.0 + (var_u - 1.0 / 12.0) / _attenuation(n_post)
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.sin(2.0 * np.pi * v_inf)
        c = np.sqrt((1.0 - rho) / rho)
        c = np.where((v_inf > 0.0) & (v_inf < 0.25) & (rho > 0.0), c, np.nan)
    return c if c.ndim else float(c)


def drp_var_calibration(
    p: int, n_post: int, sigma_frac: float, *, grid: Any = None,
    n_mc: int = 50_000, seed: int = 0, mc_block: int = 5_000, smooth_deg: int = 3,
) -> dict[str, np.ndarray]:
    """`Var(DRP rank) -> c` for TARP, by Monte Carlo. MODEL-BASED, unlike SBC's.

    TARP's rank is a JOINT statistic over a distance in p dimensions, so it has no
    closed form and its sensitivity depends on how informative the posterior is.
    The generative model here is the correct SBC joint, NOT the zero-information
    idealisation `tarp_probe._model_ranks` encodes:

        mu ~ N(0, (1 - s^2) I_p)      the posterior mean over the prior-predictive
        truth = mu + s G              truth drawn from its OWN posterior (H0)
        draws = mu + s c G'           the estimator, c times too wide
        ref ~ N(0, I_p)               a prior reference point

    `s = sigma_frac` is the posterior sd as a fraction of the prior sd and is
    MEASURED from the same sweep (`post_sd`), not assumed. Getting the joint wrong
    matters: centring the posterior on the TRUTH instead of on mu gives a null
    variance far from 1/12, i.e. a completely different statistic.

    Why the variance and not the signed coverage area: the area is first-order
    blind to a width error in the informative limit (small `s`); the variance is
    not.

    SMOOTHED, and that is not cosmetic. The raw grid's own MC error at n_mc = 50000
    is sd(Var) = sqrt(1/(180 n_mc)) = 3.3e-4, which through a slope of ~0.09
    is 0.0037 in c, comparable to the 0.0066 measurement SE it is supposed to
    convert. The true curve is smooth in c, so a degree-`smooth_deg` least-squares
    fit over the whole grid averages that down by ~sqrt(n_grid / (deg + 1)), to
    ~0.0012. The RAW grid is returned alongside so the smoothing is auditable and
    can be switched off with `smooth_deg=0`.
    """
    import numpy as _np

    grid = _np.linspace(0.6, 2.2, 33) if grid is None else _np.asarray(grid, dtype=float)
    rng = _np.random.default_rng(seed)
    s = float(sigma_frac)
    n_mc, n_post, p = int(n_mc), int(n_post), int(p)
    var = _np.empty(grid.size, dtype=float)
    for i, c in enumerate(grid):
        us: list[_np.ndarray] = []
        for lo in range(0, n_mc, int(mc_block)):
            m = min(int(mc_block), n_mc - lo)
            mu = rng.normal(size=(m, p)) * _np.sqrt(max(1.0 - s * s, 0.0))
            truth = mu + rng.normal(size=(m, p)) * s
            draws = mu[:, None, :] + rng.normal(size=(m, n_post, p)) * (s * float(c))
            ref = rng.normal(size=(m, p))
            d_true = _np.linalg.norm(truth - ref, axis=-1)
            d_post = _np.linalg.norm(draws - ref[:, None, :], axis=-1)
            k = (d_post < d_true[:, None]).sum(1)
            us.append((k + rng.random(m)) / (n_post + 1.0))
        var[i] = float(_np.concatenate(us).var())

    var_fit = var
    if smooth_deg and grid.size > int(smooth_deg) + 1:
        var_fit = _np.polyval(_np.polyfit(grid, var, int(smooth_deg)), grid)
    # ANCHOR at the exactly-known null. TARP's theorem makes the randomised DRP
    # rank exactly uniform when the estimator is correct, at any p, s and n_post,
    # so `Var(c = 1) = 1/12` is not something the Monte Carlo has to discover,
    # and shifting the curve onto it removes the leading MC offset. The shift is
    # reported.
    anchor = float(_np.interp(1.0, grid, var_fit)) if grid.min() <= 1.0 <= grid.max() \
        else float("nan")
    offset = (anchor - 1.0 / 12.0) if _np.isfinite(anchor) else 0.0
    var_fit = var_fit - offset
    order = _np.argsort(var_fit)
    return {"c_grid": grid, "var_grid": var_fit, "var_grid_raw": var,
            "c_sorted": grid[order], "var_sorted": var_fit[order],
            "smooth_deg": int(smooth_deg), "n_mc": n_mc, "null_anchor_shift": offset,
            "smooth_residual_sd": float(_np.std(var - var_fit - offset, ddof=1)),
            "p": int(p), "n_post": int(n_post), "sigma_frac": s}


def combine_pvalues_fisher(pvalues: Iterable[float]) -> float:
    """Fisher's method over independent p-values. Clipped to avoid log(0)."""
    from scipy.stats import chi2 as chi2_dist

    p = np.clip(np.asarray(list(pvalues), dtype=np.float64), 1e-300, 1.0)
    if p.size == 0:
        return float("nan")
    return float(chi2_dist.sf(-2.0 * np.log(p).sum(), 2 * p.size))


def family_statistics(
    per_param: Mapping[str, Mapping[str, float]],
    families: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, float]]:
    """Fisher-combine each statistic within each named family of parameters.

    Combining within a family is what gives a readable verdict at theta = 27:
    a per-parameter table with 27 rows and a Bonferroni threshold hides a
    coherent family-wide effect.

    Fisher's method assumes independence, which per-parameter p-values within a
    correlated family are NOT, so the combined p is anti-conservative and must
    be read as a ranking device, not as a calibrated test. The `mean_*_z` columns
    are the honest summary.
    """
    out: dict[str, dict[str, float]] = {}
    for fam, names in families.items():
        present = [n for n in names if n in per_param]
        if not present:
            continue
        rec: dict[str, float] = {"n_params": float(len(present))}
        for stat in STATISTICS:
            rec[stat] = combine_pvalues_fisher(per_param[n][stat] for n in present)
        for zname in ("var_z", "outer_z"):
            rec[f"mean_{zname}"] = float(np.mean([per_param[n][zname] for n in present]))
        rec["mean_sd_u"] = float(np.mean([per_param[n]["sd_u"] for n in present]))
        # Family width factor: the inverse-variance mean of the per-parameter
        # c_hat. Its SE assumes the members are INDEPENDENT, which they are not
        # (the a_oms block is strongly correlated), so the quoted SE is a LOWER
        # BOUND and is labelled as such. It is here because a family-wide width
        # error is the common defect shape, and 6 or 12 separate rows hide it.
        cs = [per_param[n].get("c_hat") for n in present]
        ses = [per_param[n].get("c_hat_se") for n in present]
        if all(c is not None and np.isfinite(c) for c in cs) and \
                all(s is not None and np.isfinite(s) and s > 0 for s in ses):
            w = np.array([1.0 / s ** 2 for s in ses])
            rec["c_hat"] = float(np.sum(w * np.array(cs)) / w.sum())
            rec["c_hat_se_indep"] = float(1.0 / np.sqrt(w.sum()))
            rec["c_hat_spread"] = float(np.std(cs, ddof=1)) if len(cs) > 1 else 0.0
        out[fam] = rec
    return out


def radius_ranks(
    theta_true: np.ndarray, draws: np.ndarray, *, rng: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Joint highest-posterior-density coverage ranks, plus an exact self-null.

    Returns `(u, u_self_null)`, each `(n_trials,)`.

    `u[i]` is the rank of the truth's Mahalanobis radius among a HELD-OUT half of
    trial `i`'s posterior draws. Aggregating all `p` coordinates into one rank is
    what makes the power GROW with dimension instead of paying a
    multiple-comparison penalty: in `p` dimensions the radius has relative width
    `sqrt(2/p)`, so a uniform scale error of `(1+e)` displaces it by
    `e / sqrt(2/p)` of its own width.

    Two implementation details are load-bearing:

    * the metric SHAPE comes from the POOLED covariance over all trials, not from
      the per-trial sample covariance. At `n_post = 64` with `p = 27` a per-trial
      covariance is badly conditioned and the statistic becomes noise;
    * the CENTRE comes from half the draws and the rank is taken among the OTHER
      half, so the truth and the ranked draws are equally independent of the
      metric. Without the split the draws define the metric while the truth does
      not, the truth's rank is biased OUTWARD, and a perfectly calibrated
      posterior reads as miscalibrated.

    `u_self_null` repeats the construction with a held-out DRAW standing in for
    the truth. It is exactly uniform by exchangeability, so a non-uniform
    `u_self_null` means the implementation is broken and `u` must be discarded
    rather than interpreted. Always report it.
    """
    theta_true = np.asarray(theta_true, dtype=np.float64)
    draws = np.asarray(draws, dtype=np.float64)
    if draws.ndim != 3:
        raise ValueError(f"draws must be (n_trials, n_post, p); got {draws.shape}")
    n_trials, n_post, p = draws.shape
    if theta_true.shape != (n_trials, p):
        raise ValueError(
            f"theta_true must be ({n_trials}, {p}); got {theta_true.shape}"
        )
    if n_post < 4:
        raise ValueError(f"need n_post >= 4 for the split-half radius; got {n_post}")
    if rng is None:
        rng = np.random.default_rng(0)
    elif not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)

    return joint_ranks(theta_true, draws, kind="pooled", rng=rng)


def joint_ranks(
    theta_true: np.ndarray, draws: np.ndarray, *, kind: str = "pooled",
    rng: Any = None, knn_k: int = 5, chunk: int = 1024,
    use_jax: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Joint coverage ranks under one of three ORDERINGS. `(u, u_self_null)`.

    All three answer "how far out is the truth, among this trial's own draws",
    and differ only in what "far out" means:

      "pooled"     Mahalanobis radius in ONE covariance pooled over every trial.
                   The original, and what `radius_ranks` still calls. Cheap and
                   well conditioned, but it is HPD only if every posterior has
                   the SAME shape up to scale (roughly the prior-predictive
                   shape), which is exactly what a channel ladder varies.
      "per_trial"  Mahalanobis radius in THAT trial's own held-out covariance.
                   Exact HPD for a Gaussian posterior of any shape. Needs enough
                   draws to estimate a p x p covariance from the centre half:
                   at n_post 64 that is 32 draws against theta_dim 17, too few
                   for a usable estimate (the code refuses only below p + 2);
                   n_post 256 gives 128 and makes it viable.
      "knn"        rank of the truth's kNN density estimate among the draws'.
                   Genuinely non-parametric HPD, no Gaussian assumption. Noisier
                   in high dimension, and the self-null is what certifies it.

    Reporting all three is not redundancy: they agree when the posterior is
    Gaussian-and-shape-stable and diverge otherwise, so the DIFFERENCE between
    them is a non-Gaussianity read that no single one provides.

    Two implementation details are load-bearing in every variant:

    * the metric (or the density) is estimated from the CENTRE half and the rank
      is taken among the OTHER half, so the truth and the ranked draws are
      equally independent of it. Without the split the draws define the metric
      while the truth does not, the truth ranks biased OUTWARD, and a perfectly
      calibrated posterior reads as miscalibrated.
    * `u_self_null` repeats the construction with a held-out DRAW standing in for
      the truth, and is exactly uniform by exchangeability. A non-uniform
      self-null means the statistic is broken and `u` must be DISCARDED rather
      than interpreted. Always report it.

    The MEAN of `u` carries the width signal, not its variance
    (`tests/test_joint_rank_statistics.py`). That is the opposite of TARP's DRP
    rank, where the mean is first-order blind and the variance is the sensitive
    summary. So the effect size for these is inverted from the MEAN.
    """
    theta_true = np.asarray(theta_true, dtype=np.float64)
    draws = np.asarray(draws, dtype=np.float64)
    if draws.ndim != 3:
        raise ValueError(f"draws must be (n_trials, n_post, p); got {draws.shape}")
    n_trials, n_post, p = draws.shape
    if theta_true.shape != (n_trials, p):
        raise ValueError(f"theta_true must be ({n_trials}, {p}); got {theta_true.shape}")
    if n_post < 4:
        raise ValueError(f"need n_post >= 4 for a split-half joint rank; got {n_post}")
    if kind not in ("pooled", "per_trial", "knn"):
        raise ValueError(f"kind must be pooled, per_trial or knn; got {kind!r}")
    if rng is None:
        rng = np.random.default_rng(0)
    elif not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)
    # JIT BY DEFAULT WHERE JAX EXISTS. These reductions run in the merge stage,
    # which holds a GPU, and every one of them is a dense batched primitive
    # (cholesky, inverse, matmul, top-k). The numpy branch below stays as the
    # portable reference and is what `tests/test_joint_rank_statistics.py`
    # checks the jitted path against.
    if use_jax is None:
        use_jax = _jax_available()

    half = n_post // 2
    if kind == "per_trial" and half < p + 2:
        raise ValueError(
            f"per_trial needs the centre half ({half} draws) to support a "
            f"{p}x{p} covariance; raise n_post above {2 * (p + 2)}.")

    L_inv_pooled = None
    if kind == "pooled":
        pooled = np.atleast_2d(np.cov(draws.reshape(-1, p).T))
        pooled = pooled + 1e-10 * np.eye(p) * max(np.trace(pooled) / p, 1e-300)
        L_inv_pooled = np.linalg.inv(np.linalg.cholesky(pooled))

    # VECTORISED OVER TRIALS, in chunks: a per-trial Python loop is far too slow
    # at the sweeps' 16384 trials. `chunk` bounds the peak: the widest
    # intermediate is (chunk, half, half) float64 for the kNN branch.
    chunk = max(1, min(int(chunk), n_trials))
    u = np.empty(n_trials)
    u_null = np.empty(n_trials)
    jit_chunk = _jit_joint_chunk(kind, int(knn_k)) if use_jax else None
    jitter_u = rng.random(n_trials)
    jitter_n = rng.random(n_trials)
    eye = np.eye(p)

    for lo in range(0, n_trials, chunk):
        hi = min(lo + chunk, n_trials)
        a = draws[lo:hi, :half, :]                     # centre half
        b = draws[lo:hi, half:, :]                     # ranked half
        t = theta_true[lo:hi]
        if jit_chunk is not None:
            s_true, s_self, s_cmp = (np.asarray(v) for v in jit_chunk(
                t, a, b, None if kind != "pooled" else L_inv_pooled))
            m = s_cmp.shape[1]
            u[lo:hi] = ((s_cmp < s_true[:, None]).sum(1) + jitter_u[lo:hi]) / (m + 1.0)
            u_null[lo:hi] = ((s_cmp < s_self[:, None]).sum(1) + jitter_n[lo:hi]) / (m + 1.0)
            continue
        if kind == "knn":
            # Density from the centre half, ranked on the other half. HIGHER
            # density = further IN, so the sign is flipped to keep the shared
            # convention "large u = the truth sits far out".
            s_all = -_knn_log_density_batched(
                np.concatenate([t[:, None, :], b], axis=1), a, knn_k)
            s_true, s_self, s_cmp = s_all[:, 0], s_all[:, 1], s_all[:, 2:]
        else:
            centre = a.mean(axis=1)                            # (c, p)
            bc = b - centre[:, None, :]
            tc = t - centre
            if kind == "per_trial":
                ac = a - centre[:, None, :]
                cov = np.einsum("cnp,cnq->cpq", ac, ac) / (half - 1)
                tr = np.einsum("cpp->c", cov) / p
                cov = cov + 1e-6 * eye[None] * np.maximum(tr, 1e-300)[:, None, None]
                # INVERT THE CHOLESKY FACTOR, then matmul. `np.linalg.solve`
                # here would run a general LU factorisation per trial and throw
                # away the triangular structure just computed, many times slower
                # than the pooled branch's same arithmetic with one shared
                # factor. Inverting a stack of lower-triangular p x p factors is
                # batched and cheap, and the result is one matmul, exactly like
                # the pooled branch.
                L_inv = np.linalg.inv(np.linalg.cholesky(cov))
                rb = np.linalg.norm(bc @ np.swapaxes(L_inv, 1, 2), axis=2)
                rt = np.linalg.norm(np.einsum("cpq,cq->cp", L_inv, tc), axis=1)
            else:
                rb = np.linalg.norm(bc @ L_inv_pooled.T, axis=2)
                rt = np.linalg.norm(tc @ L_inv_pooled.T, axis=1)
            s_true, s_self, s_cmp = rt, rb[:, 0], rb[:, 1:]
        # Rank among the comparison set, with element 0 of the outer half
        # reserved as the self-null's pseudo-truth so BOTH ranks are taken
        # against the SAME comparison set.
        m = s_cmp.shape[1]
        u[lo:hi] = ((s_cmp < s_true[:, None]).sum(1) + jitter_u[lo:hi]) / (m + 1.0)
        u_null[lo:hi] = ((s_cmp < s_self[:, None]).sum(1) + jitter_n[lo:hi]) / (m + 1.0)
    return u, u_null


def _jax_available() -> bool:
    """Is jax importable? Cached, because the import itself is not cheap here."""
    global _JAX_OK
    if _JAX_OK is None:
        try:
            import jax  # noqa: F401
            _JAX_OK = True
        except Exception:                                    # noqa: BLE001
            _JAX_OK = False
    return _JAX_OK


_JAX_OK: bool | None = None
_JIT_CACHE: dict[tuple[str, int], Any] = {}


def _jit_joint_chunk(kind: str, knn_k: int):
    """Jitted `(theta, a, b) -> (s_true, s_self, s_cmp)` for one chunk of trials.

    Everything here is a dense batched primitive (Cholesky, inverse, matmul,
    top-k), so it belongs on the accelerator the merge job already holds. One
    jitted function per (kind, knn_k), cached and reused across chunks and
    calls; jax traces it once per input shape, so a call traces once for its
    full chunks and once more for a shorter final chunk (nothing is padded).

    `jax.jit` is applied with `kind` and `knn_k` closed over rather than passed,
    so they are compile-time constants and no `static_argnums` bookkeeping is
    needed. Returns None if jax is unavailable, and the caller falls back to the
    numpy branch.
    """
    key = (str(kind), int(knn_k))
    if key in _JIT_CACHE:
        return _JIT_CACHE[key]
    try:
        import jax
        import jax.numpy as jnp
    except Exception:                                        # noqa: BLE001
        _JIT_CACHE[key] = None
        return None

    def _fn(t, a, b, L_inv_pooled):
        p = a.shape[-1]
        if kind == "knn":
            q = jnp.concatenate([t[:, None, :], b], axis=1)
            q2 = jnp.einsum("cnp,cnp->cn", q, q)[:, :, None]
            r2 = jnp.einsum("cmp,cmp->cm", a, a)[:, None, :]
            d2 = jnp.maximum(q2 + r2 - 2.0 * (q @ jnp.swapaxes(a, 1, 2)), 0.0)
            # k-th SMALLEST via top_k on the negation; top_k is the primitive
            # that maps onto the accelerator, np.partition is not.
            kth = -jax.lax.top_k(-d2, knn_k)[0][..., knn_k - 1]
            # `+0.5 p log d2`, i.e. MINUS the log density, so that large `s`
            # means "far out" and the convention matches the two Mahalanobis
            # branches. Getting this sign wrong inverts the ordering and the
            # ranks come out as 1 - u; the numpy-vs-jax parity check in
            # tests/test_joint_rank_statistics.py guards it.
            s_all = 0.5 * p * jnp.log(jnp.maximum(kth, 1e-300))
        else:
            centre = a.mean(axis=1)
            bc = b - centre[:, None, :]
            tc = t - centre
            if kind == "per_trial":
                ac = a - centre[:, None, :]
                cov = jnp.einsum("cnp,cnq->cpq", ac, ac) / (a.shape[1] - 1)
                tr = jnp.einsum("cpp->c", cov) / p
                cov = cov + 1e-6 * jnp.eye(p)[None] * jnp.maximum(
                    tr, 1e-300)[:, None, None]
                # Same reason as the numpy branch: invert the triangular
                # factor and matmul, never a general solve after a Cholesky.
                L_inv = jnp.linalg.inv(jnp.linalg.cholesky(cov))
                rb = jnp.linalg.norm(bc @ jnp.swapaxes(L_inv, 1, 2), axis=2)
                rt = jnp.linalg.norm(jnp.einsum("cpq,cq->cp", L_inv, tc), axis=1)
            else:
                rb = jnp.linalg.norm(bc @ L_inv_pooled.T, axis=2)
                rt = jnp.linalg.norm(tc @ L_inv_pooled.T, axis=1)
            s_all = jnp.concatenate([rt[:, None], rb], axis=1)
        return s_all[:, 0], s_all[:, 1], s_all[:, 2:]

    fn = jax.jit(_fn)
    _JIT_CACHE[key] = fn
    return fn


def _knn_log_density_batched(
    query: np.ndarray, ref: np.ndarray, k: int,
) -> np.ndarray:
    """log kNN density, batched over trials. `(c, nq)` for `(c, nq, p)` queries.

    `-p * log(r_k)` with `r_k` the distance to the k-th neighbour in `ref`. The
    Loftsgaarden-Quesenberry constants do not depend on the query and a RANK is
    invariant to them, so they are dropped.

    Distances go through `|q|^2 + |r|^2 - 2 q.r` so the inner product is a BLAS
    matmul; the explicit-difference form would materialise `(c, nq, nref, p)`.
    `np.partition` beats a full sort: only the k-th order statistic is used.
    """
    k = max(1, min(int(k), ref.shape[1]))
    q2 = np.einsum("cnp,cnp->cn", query, query)[:, :, None]
    r2 = np.einsum("cmp,cmp->cm", ref, ref)[:, None, :]
    d2 = q2 + r2 - 2.0 * (query @ np.swapaxes(ref, 1, 2))
    np.maximum(d2, 0.0, out=d2)
    kth = np.partition(d2, k - 1, axis=-1)[..., k - 1]
    return -query.shape[-1] * 0.5 * np.log(np.maximum(kth, 1e-300))


def joint_mean_calibration(
    p: int, n_post: int, sigma_frac: float, *, kind: str = "pooled",
    grid: Any = None, n_mc: int = 4000, seed: int = 0, smooth_deg: int = 3,
) -> dict[str, np.ndarray]:
    """`mean(u) -> c` for a joint rank, by Monte Carlo. Same shape as the DRP map.

    Generative model is the correct SBC joint, NOT a truth-centred posterior:

        mu    ~ N(0, (1 - s^2) I_p)    the posterior mean over the prior-predictive
        truth = mu + s G               truth drawn from its OWN posterior (H0)
        draws = mu + s c G'            the estimator, c times too wide

    ANCHORED at the exactly-known null: `mean(u) = 1/2` at c = 1 by
    exchangeability, at any p, s and n_post, so the curve is shifted onto it and
    the leading Monte-Carlo offset drops out for free.

    `n_mc` is far smaller than the DRP calibration's because the mean is a much
    stronger summary here: its null sd is `1/sqrt(12 n)` and the slope is steep,
    so the calibration is not the error budget's limiting term.
    """
    import numpy as _np

    # DISK-CACHED. This Monte Carlo does not touch the data at all: it depends
    # only on (kind, p, n_post, sigma_frac, grid, n_mc, seed). Every arm-route of
    # a ladder shares p and n_post and lands on nearly the same sigma_frac, so
    # without a cache the same curve is recomputed for every arm-route.
    # sigma_frac is rounded into the key because the map is smooth in it and the
    # third decimal is far below the measurement SE.
    _key = (str(kind), int(p), int(n_post), round(float(sigma_frac), 3),
            int(n_mc), int(seed), int(smooth_deg))
    _cached = _calibration_cache_load(_key)
    if _cached is not None:
        return _cached

    # A FINE grid over a NARROW range, and NO polynomial smoothing: mean(u)
    # falls steeply near c = 1 and then saturates, which no low-order polynomial
    # over a wide range tracks (a fit is biased by several SE). The curve is
    # monotone in c, so plain interpolation is exact and unbiased; the noise is
    # handled by common random numbers instead.
    grid = _np.linspace(0.70, 1.80, 45) if grid is None else _np.asarray(grid, float)
    rng = _np.random.default_rng(seed)
    s = float(sigma_frac)
    p, n_post, n_mc = int(p), int(n_post), int(n_mc)

    # COMMON RANDOM NUMBERS across the grid: mu, the truth's offset and the
    # draws' unit deviates are drawn ONCE and only rescaled by c. So the curve is
    # smooth in c by construction rather than by fitting, and its Monte-Carlo
    # error is a nearly COMMON offset, which the anchor at c = 1 then removes.
    # It is also much cheaper, since the (n_mc, n_post, p) normal draw dominates.
    mu = rng.normal(size=(n_mc, p)) * _np.sqrt(max(1.0 - s * s, 0.0))
    truth = mu + rng.normal(size=(n_mc, p)) * s
    eps = rng.normal(size=(n_mc, n_post, p))
    means = _np.empty(grid.size, dtype=float)
    for i, c in enumerate(grid):
        dr = mu[:, None, :] + eps * (s * float(c))
        uu, _ = joint_ranks(truth, dr, kind=kind,
                            rng=_np.random.default_rng(seed + 1))
        means[i] = float(uu.mean())

    # Enforce monotonicity before inverting. CRN makes the curve monotone up to
    # a tiny residual wobble; `np.interp` needs a sorted x, and a wobble would
    # otherwise put a kink in the inverse.
    fit = _np.minimum.accumulate(means)
    anchor = float(_np.interp(1.0, grid, fit)) if grid.min() <= 1.0 <= grid.max() \
        else _np.nan
    offset = (anchor - 0.5) if _np.isfinite(anchor) else 0.0
    fit = fit - offset
    order = _np.argsort(fit)
    out = {"c_grid": grid, "mean_grid": fit, "mean_grid_raw": means,
           "c_sorted": grid[order], "mean_sorted": fit[order],
           "null_anchor_shift": offset, "kind": str(kind), "n_mc": n_mc,
           "monotonised_max_shift": float(_np.max(_np.abs(means - _np.minimum.accumulate(means)))),
           "p": p, "n_post": n_post, "sigma_frac": s}
    _calibration_cache_store(_key, out)
    return out


def _calibration_cache_dir():
    import os
    from pathlib import Path

    d = os.environ.get("SIMRETURN_CALIB_CACHE")
    if d:
        return Path(d)
    return Path(__file__).resolve().parents[2] / ".cache" / "joint_calibration"


def _calibration_cache_load(key: tuple):
    import hashlib
    import json

    try:
        path = _calibration_cache_dir() / (
            hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16] + ".npz")
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            out = {k: z[k] for k in z.files}
        # Scalars round-trip as 0-d arrays; restore the types callers expect.
        for k in ("null_anchor_shift", "sigma_frac", "monotonised_max_shift"):
            if k in out:
                out[k] = float(out[k])
        for k in ("n_mc", "p", "n_post"):
            if k in out:
                out[k] = int(out[k])
        if "kind" in out:
            out["kind"] = str(out["kind"])
        return out
    except Exception:                                        # noqa: BLE001
        return None                       # a cache miss must never be an error


def _calibration_cache_store(key: tuple, out: dict) -> None:
    import hashlib
    import json

    try:
        d = _calibration_cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / (hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16] + ".npz")
        # `np.savez` APPENDS `.npz` when the name does not already end in it, so
        # a temp named `<hash>.npz.tmp` is written as `<hash>.npz.tmp.npz` and the
        # rename below would then fail silently into the bare except, leaving
        # stray files and a cache that never hits.
        # Keep `.npz` LAST so savez leaves the name alone. The pid keeps two
        # concurrent merges from writing the same temp.
        import os as _os
        tmp = path.with_name(f"{path.stem}.{_os.getpid()}.tmp.npz")
        np.savez(tmp, **out)
        tmp.replace(path)                 # atomic: concurrent merges are fine
    except Exception:                                        # noqa: BLE001
        pass                              # caching is an optimisation, not a contract


def self_test(n_trials: int = 4000, n_post: int = 64, p: int = 27,
              seed: int = 0, verbose: bool = True) -> dict[str, float]:
    """Verify every statistic is calibrated under H0. Cheap; run it in CI.

    Builds ranks from an EXACTLY calibrated setup (truth and draws from the same
    distribution) and checks that each p-value is uniform, i.e. that the
    machinery does not reject a correct posterior. This is the check that catches
    the `rank / n_post` bias and the radius statistic's metric bias, both of
    which are silent otherwise.
    """
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=(n_trials, p))
    draws = rng.normal(size=(n_trials, n_post, p))
    ranks = (draws < theta[:, None, :]).sum(1)
    u = rank_to_uniform(ranks, n_post, rng=rng)

    res: dict[str, float] = {}
    from scipy.stats import kstest
    res["u_uniformity_ks_p"] = float(kstest(u.reshape(-1), "uniform").pvalue)
    res["u_mean"] = float(u.mean())
    res["u_sd"] = float(u.std())
    st = [rank_statistics(u[:, j]) for j in range(p)]
    for stat in STATISTICS:
        pv = np.array([s[stat] for s in st])
        res[f"{stat}_frac_below_0.05"] = float((pv < 0.05).mean())
    res["mean_var_z"] = float(np.mean([s["var_z"] for s in st]))

    ru, rn = radius_ranks(theta, draws, rng=rng)
    res["radius_ks_p"] = float(kstest(ru, "uniform").pvalue)
    res["radius_self_null_ks_p"] = float(kstest(rn, "uniform").pvalue)
    res["radius_mean"] = float(ru.mean())
    res["radius_self_null_mean"] = float(rn.mean())

    if verbose:
        print(f"[rank_stats.self_test] n_trials={n_trials} n_post={n_post} p={p}")
        print(f"  u uniformity KS p = {res['u_uniformity_ks_p']:.4f}  "
              f"mean {res['u_mean']:.4f} (0.5)  sd {res['u_sd']:.4f} (0.2887)")
        for stat in STATISTICS:
            print(f"  {stat:>6}: frac p<0.05 over {p} params = "
                  f"{res[f'{stat}_frac_below_0.05']:.3f} (expect ~0.05)")
        print(f"  radius KS p = {res['radius_ks_p']:.4f} mean {res['radius_mean']:.4f}")
        print(f"  radius SELF-NULL KS p = {res['radius_self_null_ks_p']:.4f} "
              f"mean {res['radius_self_null_mean']:.4f}")
    return res


if __name__ == "__main__":  # pragma: no cover
    self_test()
