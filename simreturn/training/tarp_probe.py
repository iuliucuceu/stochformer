"""In-training TARP: a cheap, scheduled calibration read. Logged only: the
trainer never stops on it (see `training/loop.py`).

Design
------

**Why TARP and not a truth-based score.** A metric that rewards the truth sitting
close to the posterior (density at truth, Mahalanobis, anything of that family)
is maximised by an over-confident posterior, which is exactly the FM/dual
failure mode. Truth can only ever be a guard, never an objective. TARP's
DRP coverage is the reference-free thing that is *not* gameable that way, and it
needs only prior draws plus the simulator, so it works identically on the rungs
that have no usable likelihood.

**The statistic is the per-parameter SBC RANK VARIANCE, not the signed coverage
area.** The signed DRP coverage area, inverted through `build_c_calibration`, is
valid only in the limit the calibration model assumes and false in the limit
real posteriors occupy.

The idealisation `_model_ranks` encodes is truth ~ N(0,I), ref ~ N(0,I),
posterior ~ N(0, c^2 I): the posterior is CENTRED AT ZERO and AS WIDE AS THE
PRIOR, i.e. zero information gain. Real posteriors are a small fraction of the
prior half-width. In that informative limit the DRP rank is

    rank = Phi(G / c),   G ~ N(0,1)

which is SYMMETRIC ABOUT 1/2 FOR EVERY c, so the signed area (= 1/2 - mean rank)
vanishes at leading order and the whole width signal is an O(sigma_post) crumb:
d(area)/dc falls roughly in proportion to the posterior width, and the map
compresses a wide range of true width factors into a sliver of `c_hat`
narrower than its own noise.

Consequences:
  * the area has essentially no power against a width error at any affordable
    trial count; the budget is not the problem.
  * the area IS strongly sensitive to a POSTERIOR-MEAN defect: a small
    shrinkage toward the prior centre moves it, so `c_hat` can read a small
    mean bias as a width factor, even with the wrong sign.
  * the rank variance, non-monotone and blind at s = 1 (s = posterior sigma
    over prior half-width), is monotone below s ~ 0.3, where it is the only one
    of the two that carries signal.

**What replaces it.** The SBC rank in coordinate j is exactly `Phi(G_j / c_j)`
whenever the marginal posterior and the truth-given-data are Gaussian with the
same mean: no isotropy assumption, no dependence on the other coordinates, no
dependence on how informative the posterior is. So `Var(u_j)` maps to `c_j`
through a calibration that is EXACT under a per-coordinate assumption instead of
approximate under a global one, and `build_var_calibration` is a 1-D quadrature
rather than a Monte-Carlo fit to a geometry that does not hold.

At the same trials and draws the rank variance has real power against width
errors where the area has none, and the per-parameter values catch a single
mis-scaled coordinate. The SE reported here is EMPIRICAL (the across-trial
scatter of each trial's own contribution), so its dependence on the
cross-parameter correlation is measured by the probe rather than assumed away.
It is somewhat optimistic when the coordinates are strongly correlated; treat
`k_sigma` as carrying that margin rather than as exact.

**What it is still not immune to.** A posterior-MEAN defect leaks in, far less
than through the area map but not zero. A width read cannot be made blind to
bias, so `c_min_param` / `c_max_param` are logged for every read, and a verdict
that moves without the width-vs-reference column moving is a bias signature,
not a width one.

**It is used as an ESTIMATOR, not a test.** The verdict reads `c_hat + k*SE`,
so low power means "still broad" rather than a false "calibrated".

**Cost.** Packing more draws into an existing batch axis is nearly free, while
vmapping over OBSERVATIONS (`sample_posterior_batched`, `obs_chunk`) builds a
wider program whose compile and execution both grow with it, so it is only
modestly faster than looping and a large `obs_chunk` is slower. It is kept
because it is correct and modestly faster. Either way a read costs minutes, a
small fraction of a run's wall time over a handful of scheduled reads.

**Sampler families.** `sample_posterior_batched` covers `score_sde` and
`velocity_ode` and raises for `epsilon_interpolant`; `_draw_posteriors` below
dispatches on the checkpoint's resolved sampler kind and loops
`sample_posterior` when the batched path cannot take it, and the caller in
`loop.py` prints probe failures instead of burying them in a JSONL column.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ALPHAS = np.linspace(0.0, 1.0, 21)


def drp_ranks(theta_true: np.ndarray, theta_post: np.ndarray,
              theta_ref: np.ndarray) -> np.ndarray:
    """DRP rank per trial: the fraction of posterior draws closer to the
    reference point than the truth is (Lemos et al. 2023, arXiv:2302.03026).

    Uniform on [0, 1] iff the estimator is the true posterior. All inputs are
    expected in the schema's normalised space so every axis weighs equally.
    """
    d_true = np.linalg.norm(theta_true - theta_ref, axis=-1)
    d_post = np.linalg.norm(theta_post - theta_ref[:, None, :], axis=-1)
    return (d_post < d_true[:, None]).mean(1)


def coverage_area(ranks: np.ndarray) -> float:
    """Signed area between the expected-coverage curve and the diagonal.

    > 0 : the posterior is too BROAD (conservative, under-confident).
    < 0 : too NARROW (over-confident; the FM failure mode).
    """
    r = np.asarray(ranks, dtype=float)
    cov = np.array([(r <= a).mean() for a in ALPHAS])
    return float(np.trapz(cov - ALPHAS, ALPHAS))


def _model_ranks(c: float, p: int, n_trials: int, n_post: int, rng) -> np.ndarray:
    """Ranks under the idealisation `q = N(0, c^2 I_p)`, `truth ~ N(0, I_p)`."""
    th = rng.normal(size=(n_trials, p))
    ref = rng.normal(size=(n_trials, p))
    post = rng.normal(size=(n_trials, n_post, p)) * float(c)
    return drp_ranks(th, post, ref)


def build_c_calibration(p: int, n_post: int, *, n_mc: int = 40_000,
                        seed: int = 0, grid=None):
    """`(areas, cs)` mapping the signed area to an implied width factor.

    The map is model-based (a pure isotropic width error in the whitened frame,
    around an uninformative posterior; see the module docstring for where that
    fails), and that is stated rather than hidden. `c_hat` is a readable summary
    of the area, not an independent measurement, and the raw `tarp_area` is
    logged alongside so nothing downstream depends on the model.
    """
    grid = np.linspace(0.6, 2.2, 33) if grid is None else np.asarray(grid)
    rng = np.random.default_rng(seed)
    areas = np.array([coverage_area(_model_ranks(c, p, n_mc, n_post, rng)) for c in grid])
    order = np.argsort(areas)
    return areas[order], np.asarray(grid)[order]


def c_from_area(area: float, cal) -> float:
    areas, cs = cal
    return float(np.interp(float(area), areas, cs))


def se_of_c(p: int, n_post: int, n_trials: int, cal, *, c_ref: float = 1.15,
            reps: int = 200, seed: int = 11) -> float:
    """Monte-Carlo SE of `c_hat` at this trial count. Cheap (no network)."""
    rng = np.random.default_rng(seed)
    v = [c_from_area(coverage_area(_model_ranks(c_ref, p, n_trials, n_post, rng)), cal)
         for _ in range(int(reps))]
    return float(np.std(v, ddof=1))


# ---------------------------------------------------------------------------
# The SBC rank-variance statistic (the one the verdict reads by default)
# ---------------------------------------------------------------------------

def sbc_uniforms(theta_true: np.ndarray, theta_post: np.ndarray, rng) -> np.ndarray:
    """Randomised SBC ranks, `(n_trials, theta_dim)`, uniform on [0,1] under H0.

    `(k + U) / (n_post + 1)` rather than `k / n_post`: the raw rank lives on a
    lattice of `n_post + 1` points, and every statistic that compares it to a
    CONTINUOUS uniform inherits a floor of ~1/(2(n_post+1)) from that. Same
    convention as `inference.rank_stats.rank_to_uniform`, so the in-training
    trajectory and the end-of-run diagnostic are on one scale.

    Rank-based, so it is invariant to any monotone per-coordinate map: raw or
    normalised theta give identical answers.
    """
    tt = np.asarray(theta_true, dtype=np.float64)
    tp = np.asarray(theta_post, dtype=np.float64)
    n_post = tp.shape[1]
    k = (tp < tt[:, None, :]).sum(axis=1)
    return (k + rng.random(k.shape)) / (float(n_post) + 1.0)


def _var_of_c(c: float, n_post: int, *, n_g: int = 4001) -> float:
    """`Var(u)` at width factor `c`, exactly, under `rank = Phi(G/c)`.

    Two stages, both closed form given the marginal rank probability
    `q = Phi(G/c)`:

        k | q  ~ Binomial(n_post, q)          the finite draw count
        u      = (k + U) / (n_post + 1)       the randomised tie-break

    so `Var(u) = [n E q(1-q) + 1/12 + n^2 Var q] / (n+1)^2`. The outer
    expectation over `G ~ N(0,1)` is a 1-D quadrature, not a Monte-Carlo fit, so
    the map carries no sampling noise of its own. At `c = 1`, `q ~ U(0,1)` and
    this returns 1/12 for every `n_post`, as it must.
    """
    from scipy.stats import norm

    g = np.linspace(-8.0, 8.0, int(n_g))
    w = norm.pdf(g)
    w = w / w.sum()
    q = norm.cdf(g / float(c))
    e_q = float((w * q).sum())
    var_q = float((w * (q - e_q) ** 2).sum())
    e_qq = float((w * q * (1.0 - q)).sum())
    n = float(n_post)
    return (n * e_qq + 1.0 / 12.0 + n * n * var_q) / (n + 1.0) ** 2


def build_var_calibration(n_post: int, grid=None):
    """`(vars, cs)` mapping the SBC rank variance to an implied width factor.

    `Var(u)` is strictly DECREASING in `c` (too broad -> ranks bunch toward the
    middle -> less spread), so the pair is returned in increasing-`vars` order
    for `np.interp`. Independent of `theta_dim` by construction: the map is
    per-coordinate.
    """
    grid = np.linspace(0.40, 3.00, 131) if grid is None else np.asarray(grid, float)
    v = np.array([_var_of_c(c, int(n_post)) for c in grid])
    order = np.argsort(v)
    return v[order], np.asarray(grid, float)[order]


def c_from_var(var: float, cal) -> float:
    vs, cs = cal
    return float(np.interp(float(var), vs, cs))


def _dvar_dc(c: float, n_post: int, h: float = 1e-3) -> float:
    """Local slope of the calibration, for turning SE(Var) into SE(c)."""
    return (_var_of_c(c + h, n_post) - _var_of_c(c - h, n_post)) / (2.0 * h)


def var_statistic(u: np.ndarray, n_post: int, cal) -> dict:
    """Pooled width factor + its EMPIRICAL SE, from the SBC uniforms `u`.

    The pooled statistic is the mean over coordinates of the unbiased
    per-coordinate variance. Its SE comes from the across-TRIAL scatter of each
    trial's own contribution `t_i = mean_j (u_ij - ubar_j)^2`, NOT from the
    per-coordinate null formula: the coordinates of one trial are correlated
    whenever the posterior is, and that correlation is exactly what decides
    whether p coordinates are worth p independent ranks or one. Measuring it
    costs nothing; assuming it away would make the error bar meaningless.
    """
    u = np.asarray(u, dtype=np.float64)
    n, p = u.shape
    t = ((u - u.mean(axis=0)) ** 2).mean(axis=1)          # (n_trials,)
    corr = n / (n - 1.0)                                   # unbiased
    v_bar = corr * float(t.mean())
    se_v = corr * float(t.std(ddof=1)) / np.sqrt(n)
    c_hat = c_from_var(v_bar, cal)
    slope = abs(_dvar_dc(c_hat, int(n_post)))
    se_c = se_v / slope if slope > 0 else float("inf")
    # per coordinate, so a single mis-scaled direction is visible
    v_j = u.var(axis=0, ddof=1)
    c_j = np.array([c_from_var(v, cal) for v in v_j])
    return {"var_mean": v_bar, "se_var": se_v, "c_hat": c_hat, "se_c": se_c,
            "c_per_param": c_j, "var_per_param": v_j}


@dataclass
class TarpResult:
    area: float
    c_hat: float
    se: float
    n_trials: int
    verdict: str          # "broad" | "calibrated" | "overconfident"
    stop: bool
    reason: str
    statistic: str = "area"         # which one drove `verdict`/`stop`
    var_mean: float = float("nan")  # pooled SBC rank variance
    c_hat_var: float = float("nan")  # width factor from the variance
    se_var: float = float("nan")     # its EMPIRICAL SE
    c_hat_area: float = float("nan")  # width factor from the signed area
    se_area: float = float("nan")     # its model SE (kept for continuity)
    c_min_param: float = float("nan")  # narrowest coordinate
    c_max_param: float = float("nan")  # broadest coordinate
    argmin_param: str = ""
    argmax_param: str = ""
    sampler_path: str = ""            # "batched" | "looped"
    excess_50: float = float("nan")   # DRP coverage(0.5) - 0.5, logged only
    excess_90: float = float("nan")   # DRP coverage(0.9) - 0.9, logged only

    def columns(self) -> dict:
        return {"tarp_area": self.area, "tarp_c_hat": self.c_hat,
                "tarp_se": self.se, "tarp_n_trials": int(self.n_trials),
                "tarp_verdict": self.verdict,
                "tarp_statistic": self.statistic,
                "tarp_var_mean": self.var_mean,
                "tarp_c_hat_var": self.c_hat_var,
                "tarp_se_var": self.se_var,
                "tarp_c_hat_area": self.c_hat_area,
                "tarp_se_area": self.se_area,
                "tarp_c_min_param": self.c_min_param,
                "tarp_c_max_param": self.c_max_param,
                # the plotter keys the calibration panel on `tarp_excess_50`;
                # emit the DRP excesses too so the trajectory is drawn without
                # `viz.diagnostics` needing to know about this module.
                "tarp_excess_50": self.excess_50,
                "tarp_excess_90": self.excess_90}


def _verdict(c: float, se: float, *, tol: float, k_sigma: float) -> tuple[str, bool, str]:
    """Shared decision shape: `(verdict, stop, reason)` from a width factor + SE.

    `stop` is True when the UPPER bound on the width factor is inside
    tolerance, `c_hat + k*SE < 1 + tol` (calibrated), or when
    `c_hat < 1 - tol` (over-confident). The `overconfident` verdict means
    something DIFFERENT from `calibrated` (it is an alarm, not a completion),
    and the reason string says so. The trainer logs the verdict and never acts
    on `stop`.
    """
    upper = c + float(k_sigma) * float(se)
    if c < 1.0 - float(tol):
        return ("overconfident", True,
                f"c_hat {c:.3f} +- {se:.3f}: OVER-CONFIDENT "
                f"(below 1 - tol = {1-tol:.3f})")
    if upper < 1.0 + float(tol):
        return ("calibrated", True,
                f"c_hat {c:.3f} +- {se:.3f}, upper bound {upper:.3f} "
                f"< {1+tol:.3f}: calibrated")
    return ("broad", False,
            f"c_hat {c:.3f} +- {se:.3f}, upper bound {upper:.3f}: still broad")


def decide(area: float, cal, se: float, *, tol: float, k_sigma: float) -> TarpResult:
    """LEGACY signed-area verdict. Kept so the old path stays reproducible.

    Do not read a run's calibration off this: see the module docstring for why
    the signed area has no power on an informative posterior.
    `run_tarp(statistic="var")` is the live path.
    """
    c = c_from_area(area, cal)
    verdict, stop, reason = _verdict(c, se, tol=tol, k_sigma=k_sigma)
    return TarpResult(area, c, se, 0, verdict, stop, reason, statistic="area",
                      c_hat_area=c, se_area=se)


def _draw_posteriors(ckpt, x_sel, n_post: int, *, obs_chunk: int, seed: int):
    """`(draws, path)` with `draws` shaped `(n_obs, n_post, theta_dim)`.

    Dispatches on the checkpoint's RESOLVED sampler family rather than assuming
    the batched path exists. `sample_posterior_batched` covers `score_sde` and
    `velocity_ode` and raises for `epsilon_interpolant`, which takes the looped
    fallback: somewhat slower and correct for every family, which is the right
    trade for a probe that runs a handful of times per run.

    The fallback is HERE and not inside `sample_posterior_batched`, deliberately:
    that function's contract is "fail loudly rather than silently loop", so a
    caller can never mistake a slow path for a fast one. This caller makes the
    choice explicitly and records which path it took in `sampler_path`.
    """
    import jax

    from ..inference.sampling import (
        _effective_sampler_kind, sample_posterior, sample_posterior_batched,
    )
    from .config import sampler_config_from_dict

    key = jax.random.PRNGKey(int(seed) + 5)
    if _effective_sampler_kind(ckpt) in ("score_sde", "velocity_ode"):
        return np.asarray(sample_posterior_batched(
            ckpt, x_sel, int(n_post), rng=key, obs_chunk=int(obs_chunk),
        )), "batched"

    # Only `epsilon_interpolant` (dual) reaches here. Keys are `fold_in(key, t)`
    # so this loop and the batched velocity path consume the SAME per-trial
    # stream, which is what makes their bit-parity testable.
    sc = sampler_config_from_dict((ckpt.training_config or {}).get("sampler"))
    out = []
    for t, x in enumerate(x_sel):
        ps = sample_posterior(
            ckpt, x_obs=x, n_samples=int(n_post),
            sampling_method=sc.method, num_steps=int(sc.num_steps),
            sampling_batch_size=int(sc.batch_size),
            resampling_steps=int(sc.resampling_steps),
            rng=jax.random.fold_in(key, t),
            **dict(sc.extras),
        )
        out.append(np.asarray(ps.theta))
    return np.stack(out, axis=0), "looped"


def run_tarp(
    ckpt: Any, *, data_root: Path, n_trials: int, n_post: int,
    obs_chunk: int = 32, seed: int = 0, cal=None, tol: float = 0.10,
    k_sigma: float = 1.0, max_seconds: float = 0.0,
    statistic: str = "var", var_cal=None,
) -> TarpResult | None:
    """Draw `n_trials` fresh (theta, x) pairs from the TEST shard and score them.

    Reads the test shard rather than simulating, so the probe never needs the
    simulator inside the trainer process. Returns `None` when the shard is
    missing or too small, which callers treat as "no verdict" rather than a
    failure: a probe must never be able to take a training run down.

    `statistic`:
      "var"  (default) the per-parameter SBC rank variance drives the verdict.
      "area" the legacy signed DRP coverage area (older configs); see the module
             docstring for why it has no power on an informative posterior.

    BOTH are always computed and logged from the same draws (they cost one
    array operation each on top of the sampling), so trajectories stay
    comparable whichever statistic drove the verdict.

    `max_seconds` is checked only after all draws are made, so it never
    shortens a read: an over-budget read is still scored in full.
    """
    import time

    from .probes import load_test_shard

    t0 = time.time()
    schema = ckpt.simulation_metadata.schema
    loaded = load_test_shard(Path(data_root), schema=schema)
    if loaded is None:
        return None
    theta_all, x_all = loaded
    n_have = int(np.asarray(theta_all).shape[0])
    if n_have < int(n_trials):
        return None

    rng = np.random.default_rng(seed)
    idx = rng.choice(n_have, int(n_trials), replace=False)
    theta_true = np.asarray(theta_all, dtype=np.float32)[idx]
    x_sel = [np.asarray(x_all)[i] for i in idx]

    post, path = _draw_posteriors(
        ckpt, x_sel, int(n_post), obs_chunk=int(obs_chunk), seed=int(seed))
    if max_seconds > 0 and (time.time() - t0) > max_seconds:
        # Over budget, but the draws are already made: score all of them.
        pass

    p = int(schema.theta_dim)

    # --- the live statistic: per-parameter SBC rank variance -----------------
    # Rank-based, so it runs on RAW theta: no normalisation is needed and none
    # is applied, which also removes any dependence on the prior bounds.
    u = sbc_uniforms(theta_true, post, rng)
    var_cal = build_var_calibration(int(n_post)) if var_cal is None else var_cal
    vs = var_statistic(u, int(n_post), var_cal)

    # --- the legacy statistic, logged only -----------------------------------
    # Normalised space, so each axis contributes equally regardless of prior scale.
    tn = np.asarray(schema.normalize(theta_true))
    pn = np.asarray(schema.normalize(
        post.reshape(-1, p).astype(np.float32))).reshape(post.shape)
    ref = rng.uniform(-1.0, 1.0, size=tn.shape).astype(np.float32)
    drp = drp_ranks(tn, pn, ref)
    area = coverage_area(drp)
    cal = build_c_calibration(p, int(n_post)) if cal is None else cal
    c_area = c_from_area(area, cal)
    se_area = se_of_c(p, int(n_post), int(n_trials), cal)

    if str(statistic) == "area":
        c_use, se_use = c_area, se_area
    else:
        c_use, se_use = vs["c_hat"], vs["se_c"]
    verdict, stop, reason = _verdict(c_use, se_use, tol=tol, k_sigma=k_sigma)

    names = list(getattr(schema, "names", [])) or [f"p{j}" for j in range(p)]
    c_j = vs["c_per_param"]
    jmin, jmax = int(np.argmin(c_j)), int(np.argmax(c_j))
    if str(statistic) != "area":
        reason += (f" [narrowest {names[jmin]} {c_j[jmin]:.2f}, "
                   f"broadest {names[jmax]} {c_j[jmax]:.2f}]")

    return TarpResult(
        area=area, c_hat=c_use, se=se_use, n_trials=int(n_trials),
        verdict=verdict, stop=stop, reason=reason,
        statistic=str(statistic),
        var_mean=vs["var_mean"], c_hat_var=vs["c_hat"], se_var=vs["se_c"],
        c_hat_area=c_area, se_area=se_area,
        c_min_param=float(c_j[jmin]), c_max_param=float(c_j[jmax]),
        argmin_param=names[jmin], argmax_param=names[jmax],
        sampler_path=path,
        excess_50=float(np.mean(drp <= 0.5) - 0.5),
        excess_90=float(np.mean(drp <= 0.9) - 0.9),
    )
