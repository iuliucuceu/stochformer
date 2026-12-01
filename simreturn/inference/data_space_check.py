"""A reference-free calibration test whose test quantity lives in DATA space.

Construction, and why it is exactly calibrated where a posterior-predictive p-value
is not. For each test pair `(theta_i, x_i)` with posterior draws
`theta'_i^(k) ~ q(.|x_i)`:

    T(theta, x_i) = d( g(x_sim(theta; xi)), g(x_i) )

with `x_sim(.; xi)` a forward simulation using a FRESH, independent noise seed `xi`
for every evaluation, and `g` a summary. Then rank `T(theta_i, x_i)` among
`{T(theta'_i^(k), x_i)}_k`.

Under H0 (`q = p(.|x_i)`), Bayes gives `theta_i ~ p(theta|x_i)` too, so given `x_i`
the truth and the draws are i.i.d.; with an independent `xi` per evaluation the
`T` values are i.i.d. as well and the rank is EXACTLY uniform. This is why it is
built as SBC on a test quantity rather than as a posterior-predictive p-value: a
raw predictive p-value uses the data twice and is conservative by an unknown
amount, which is useless as a threshold.

The seed discipline that matters, stated precisely because the obvious version of
it is wrong. Sharing ONE noise seed across all evaluations within a trial is
HARMLESS: the truth and the draws are still exchangeable, the common noise just
reduces variance (`shared_seed=True` leaves the null uniform, pinned by
`test_shared_noise_seed_is_harmless`). The fatal error is different: a `simulate`
that reproduces `x_i` itself at `theta_i`, e.g. by reusing the seed the observation
was generated with. Then `T(theta_i) = 0` identically and the truth ranks lowest in
every trial.

And the SELF-NULL does NOT catch that one: with `leak_truth=True` the self-null
stays uniform while `mean u` falls below 0.05 (pinned by
`test_leak_is_reported_as_a_harness_fault`). The reason is structural: the
self-null substitutes a DRAW for the truth, so it validates the comparison SET and
the seed handling, and is blind to a bug that corrupts only the truth's own
statistic. What catches a leak is that `mean u` collapses towards 0 (or 1): no real
posterior puts the truth below every draw in every trial, so `mean_u < 0.05` or
`> 0.95` must be read as a harness fault, not a result. `data_space_check` says so
in its verdict.

What this buys. It is a JOINT, reference-free, simulator-based test that measures
discrepancy through the FORWARD MODEL, so it is sensitive to parameter directions a
parameter-space metric under-weights, and it needs no covariance estimate. It is
NOT a fundamentally better detector of a small tail contamination: a far-tail draw
still occupies exactly one rank position, so an eps-fraction of bad draws shifts
the rank distribution by O(eps) here just as it does in marginal SBC. That tail
blind spot of rank-based SBC is not closed by this; only a reference closes it.

Cost: `n_trials x (n_post + 1)` forward simulations, cheap at the producer's
simulation rate, but the simulator needs the `backgrounds` env, so this module is a
pure-numpy core and the caller supplies `simulate`. No script in the repo calls it;
`tests/test_data_space_check.py` runs it on a linear-Gaussian surrogate.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

__all__ = ["summary_l2", "data_space_ranks", "data_space_check", "self_test"]


def summary_l2(x_sim: np.ndarray, x_obs: np.ndarray,
               presence: np.ndarray | None = None) -> float:
    """Mean squared difference over the packed data block. The default summary.

    The packed block is already z-scored and dimensionless, so a plain mean square
    weights every (segment, channel, bin) equally and needs no extra scaling. When
    `presence` is given, absent chunks are excluded rather than counted as a
    perfect match: they are zero in BOTH arrays, which would otherwise dilute the
    statistic towards 0 in proportion to the gap length and make a gapped
    observation look better calibrated than a complete one.
    """
    a = np.asarray(x_sim, dtype=np.float64)
    b = np.asarray(x_obs, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"x_sim {a.shape} and x_obs {b.shape} must match")
    d2 = (a - b) ** 2
    if presence is None:
        return float(d2.mean())
    pres = np.asarray(presence, dtype=bool).reshape(-1)
    if pres.size != d2.shape[0]:
        raise ValueError(
            f"presence has {pres.size} entries but the leading data axis is "
            f"{d2.shape[0]}; presence must be per-segment"
        )
    if not pres.any():
        raise ValueError("presence excludes every segment")
    return float(d2[pres].mean())


def data_space_ranks(
    theta_true: np.ndarray,
    draws: np.ndarray,
    x_obs: Sequence[np.ndarray],
    simulate: Callable[[np.ndarray, int], np.ndarray],
    *,
    summary: Callable[..., float] = summary_l2,
    presence: Sequence[np.ndarray] | None = None,
    seed: int = 0,
    shared_seed: bool = False,
    leak_truth: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """`(u, u_self_null)`, each `(n_trials,)`.

    `simulate(theta, noise_seed) -> x` must use `noise_seed` and nothing else for
    its stochastic part, so two calls with different seeds are independent draws.

    `u_self_null` repeats the construction with a HELD-OUT DRAW standing in for the
    truth. It is exactly uniform by exchangeability whatever the posterior does, so
    a non-uniform self-null means the harness is broken and `u` must be discarded
    rather than interpreted. Report it always, but note what it does NOT cover: it
    validates the comparison set and the seed handling, and it is blind to a bug
    that corrupts only the truth's statistic (see the module docstring on
    `leak_truth`). The `mean_u` guard in `data_space_check` covers that case.

    `shared_seed=True` uses ONE noise seed for every evaluation in a trial. That is
    a variance-reduction choice, not an error: exchangeability survives it. It is
    exposed so the choice is explicit rather than accidental.

    `leak_truth=True` makes the truth's replicate reproduce `x_obs` exactly, which
    is the real failure mode this harness has to be able to detect. Never use it for
    a measurement; it exists so `self_test` and the tests can show that the
    self-null misses it and the `mean_u` guard in `data_space_check` catches it.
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
    if len(x_obs) != n_trials:
        raise ValueError(f"x_obs has {len(x_obs)} entries, expected {n_trials}")
    if n_post < 3:
        raise ValueError(f"need n_post >= 3 to hold one draw out; got {n_post}")

    rng = np.random.default_rng(seed)
    u = np.empty(n_trials)
    u_null = np.empty(n_trials)
    for i in range(n_trials):
        pres = None if presence is None else presence[i]
        base = int(rng.integers(0, 2**31 - 1))

        def T(theta, k):
            s = base if shared_seed else base + 1 + int(k)
            xs = simulate(np.asarray(theta, dtype=np.float64), s)
            return (summary(xs, x_obs[i], pres) if pres is not None
                    else summary(xs, x_obs[i]))

        # draw 0 is the self-null's pseudo-truth; the comparison set is 1..n_post-1
        t_truth = 0.0 if leak_truth else T(theta_true[i], 0)
        t_pseudo = T(draws[i, 0], 1)
        comp = np.array([T(draws[i, k], k + 1) for k in range(1, n_post)])
        m = comp.size
        u[i] = ((comp < t_truth).sum() + rng.random()) / (m + 1.0)
        u_null[i] = ((comp < t_pseudo).sum() + rng.random()) / (m + 1.0)
    return u, u_null


def data_space_check(
    theta_true: np.ndarray,
    draws: np.ndarray,
    x_obs: Sequence[np.ndarray],
    simulate: Callable[[np.ndarray, int], np.ndarray],
    **kw: Any,
) -> dict[str, Any]:
    """`data_space_ranks` plus the rank statistics and a plain-language verdict.

    THE DIRECTION COMES FROM `mean_u`, NOT FROM `var_z`, and that differs from
    theta-space SBC on purpose. `T` is a DISTANCE, so it is one-sided: an
    over-dispersed `q` pushes the truth's rank consistently DOWN (its replicate sits
    closer to `x_obs` than the draws' do) and an under-dispersed `q` pushes it
    consistently UP. Both concentrate `u` at ONE end, so both REDUCE `Var(u)`: the
    variance statistic cannot tell them apart here, and reading a direction off it
    gives the wrong answer for an under-dispersed `q` (at posterior scale 0.5
    `mean_z > 3` while `var_z < 0`, which reads "over-dispersed"; pinned by
    `test_direction_comes_from_the_mean_not_the_variance`). In theta space the two
    defects move the variance in opposite
    directions, which is why the same statistic works there and not here.

    So:  `mean_u < 0.5` -> OVER-dispersed;  `mean_u > 0.5` -> UNDER-dispersed.
    Significance from `z = (mean_u - 0.5) / sqrt(1 / (12 n_trials))`.
    """
    from .rank_stats import rank_statistics

    u, u_null = data_space_ranks(theta_true, draws, x_obs, simulate, **kw)
    st, stn = rank_statistics(u), rank_statistics(u_null)
    # The direction-carrying statistic for a one-sided test quantity.
    n = int(st["n_trials"])
    se_mean = float(np.sqrt((1.0 / 12.0) / max(n, 1)))
    mean_z = float((st["mean_u"] - 0.5) / se_mean) if se_mean > 0 else 0.0
    st["mean_z"] = mean_z
    st["mean_se"] = se_mean
    usable = stn["ks"] > 0.001
    # Thresholds at |mean_z| > 3, not at a one-sided p of 0.05. A 0.05 threshold
    # on a single realisation fires 5% of the time BY CONSTRUCTION, which on the
    # null produces a confident "UNDER-dispersed" verdict out of nothing. |z| > 3
    # is a ~0.1% event per direction, which is the right bar for a headline word.
    # The p-values are returned regardless; this string is a summary, not the test.
    if not usable:
        verdict = ("SELF-NULL FAILED -- the comparison set or the seed handling is "
                   "biased. DISCARD the numbers above.")
    elif not (0.05 < st["mean_u"] < 0.95):
        # No real posterior ranks the truth below (or above) essentially every draw
        # in essentially every trial. A `simulate` that reproduces x_obs at the
        # truth drives mean_u below 0.05 with a uniform self-null, so this guard,
        # not the self-null, is what catches that class of harness fault.
        verdict = (f"IMPLAUSIBLE mean_u = {st['mean_u']:.3f} -- almost certainly a "
                   "harness fault, not a posterior defect. Does `simulate` reproduce "
                   "x_obs at the truth (leaked seed)? Is the summary seeing the "
                   "truth? DISCARD and fix.")
    elif mean_z < -3.0:
        verdict = f"OVER-dispersed in data space (mean_z = {mean_z:+.1f})"
    elif mean_z > 3.0:
        verdict = (f"UNDER-dispersed / overconfident in data space "
                   f"(mean_z = {mean_z:+.1f})")
    elif min(st["ks"], st["chi2"]) < 0.001:
        verdict = "flagged (shape), direction unclear"
    else:
        verdict = f"clean (|mean_z| = {abs(mean_z):.1f} < 3, no shape flag at 0.001)"
    return {"u": u, "u_self_null": u_null, "stats": st, "self_null_stats": stn,
            "self_null_ok": bool(usable), "verdict": verdict}


def self_test(n_trials: int = 400, n_post: int = 32, p: int = 6,
              scale: float = 1.0, n_seeds: int = 12, shared_seed: bool = False,
              leak_truth: bool = False, seed: int = 0,
              verbose: bool = True) -> dict[str, Any]:
    """Null and power check on a linear-Gaussian surrogate, over MANY seeds.

    Multi-seed on purpose: a single realisation crosses any 0.05 threshold 5% of the
    time, so a one-seed "the null looks under-dispersed" reading is noise. What is
    asserted here is a REJECTION RATE.

    `x = A theta + noise`, exact posterior `N(mu_i, Sigma)`; `scale` multiplies the
    posterior width, so `scale=1` is the null.
    """
    rej_lo, rej_hi, null_bad, means = 0, 0, 0, []
    for sd in range(int(n_seeds)):
        rng = np.random.default_rng(seed + 977 * sd)
        A = rng.normal(size=(12, p))
        sig_n = prior_sd = 1.0
        Sigma = np.linalg.inv(A.T @ A / sig_n**2 + np.eye(p) / prior_sd**2)
        L = np.linalg.cholesky(Sigma)
        th = rng.normal(0.0, prior_sd, size=(n_trials, p))
        xs = [A @ th[i] + rng.normal(0.0, sig_n, size=12) for i in range(n_trials)]
        mus = [Sigma @ (A.T @ xs[i] / sig_n**2) for i in range(n_trials)]
        draws = np.stack([mus[i] + scale * (rng.normal(size=(n_post, p)) @ L.T)
                          for i in range(n_trials)])

        def simulate(theta, noise_seed, _A=A, _s=sig_n):
            r = np.random.default_rng(int(noise_seed))
            return _A @ np.asarray(theta) + r.normal(0.0, _s, size=12)

        out = data_space_check(th, draws, xs, simulate, seed=seed + 1 + sd,
                               shared_seed=shared_seed, leak_truth=leak_truth)
        # Direction from the MEAN, per the note in `data_space_check`.
        rej_lo += out["stats"]["mean_z"] < -3.0
        rej_hi += out["stats"]["mean_z"] > 3.0
        null_bad += not out["self_null_ok"]
        means.append(out["stats"]["mean_u"])
    res = {"n_seeds": int(n_seeds), "scale": float(scale),
           "frac_flag_over_dispersed": rej_lo / n_seeds,
           "frac_flag_under_dispersed": rej_hi / n_seeds,
           "frac_self_null_failed": null_bad / n_seeds,
           "mean_u": float(np.mean(means))}
    if verbose:
        print(f"[data_space.self_test] scale={scale} shared_seed={shared_seed} "
              f"leak_truth={leak_truth} over {n_seeds} seeds")
        print(f"  flags OVER-dispersed  {res['frac_flag_over_dispersed']:.2f}   "
              f"flags UNDER {res['frac_flag_under_dispersed']:.2f}   "
              f"self-null failed {res['frac_self_null_failed']:.2f}   "
              f"mean u {res['mean_u']:.4f}")
    return res


if __name__ == "__main__":  # pragma: no cover
    self_test(scale=1.0)
    print()
    self_test(scale=1.3)
    print()
    self_test(scale=1.6)
    print()
    self_test(scale=1.0, shared_seed=True)
    print()
    self_test(scale=1.0, leak_truth=True, n_seeds=4)
