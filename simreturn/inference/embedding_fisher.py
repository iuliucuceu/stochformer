"""DEPRECATED (2026-11-06): Fisher information of a learned embedding, used only by the
misc/sec4_design study; last used by no run; known issues: none recorded. See
DEPRECATED.md.

Fisher information of a LEARNED embedding, and what it costs against the data.

The question this answers is the one a Fisher on the frequency series cannot:
not "how much information is in the periodogram" but "how much of it survives
the embedder", for the actual trained network, in the actual token space the
transformer sees.

Method
------
For a summary `t = E(x)` with `mu(theta) = E[t | theta]` and
`Sigma(theta) = Cov[t | theta]`, the Fisher of the Gaussian approximation to
`p(t | theta)` is

    I_ab = (d_a mu)^T Sigma^-1 (d_b mu)  +  1/2 tr(Sigma^-1 d_a Sigma Sigma^-1 d_b Sigma)

which is the MOPED / IMNN object (Heavens+ 2000; Charnock+ 2018; TopoFisher
arXiv:2605.07720). Two properties decide how to read it:

* its MEAN term is a LOWER bound on the true information in `t`: it uses only
  the first two moments, and the Gaussian minimises Fisher information at fixed
  second moment. So a ratio against the exact data Fisher over-states the loss
  if the token distribution is strongly non-Gaussian;
* the mean term is also bounded above by the exact data Fisher, because `t` is
  a function of `x`. A mean term that exceeds the data Fisher is proof the
  estimator has failed, not a discovery, and `report` says so. The total, mean
  plus covariance, carries no guarantee either way (it can exceed the exact
  data Fisher) and should not be checked that way.

Derivatives are PATHWISE, not finite-difference
-----------------------------------------------
The direct-Wishart simulator is a reparameterised sampler: `S = L(theta) A A^H
L(theta)^H / k` with `A` a Bartlett factor that depends only on the PRNG key.
So a fixed key makes `x` a smooth function of `theta`, `mu(theta) = E_key[t]`,
and `d mu / d theta = E_key[d t / d theta]` exactly. That kills the two things
that usually make this measurement useless:

* no step size to choose, and no truncation error;
* the variance of the estimator is the variance of a derivative, not the
  difference of two independent Monte Carlo means. A central difference without
  common random numbers would need orders of magnitude more draws for the same
  precision on `J`.

The same trick gives `d Sigma / d theta` for free from the same samples.

Why the Fisher is evaluated in a COMPRESSED basis
-------------------------------------------------
The direct form `J^T Sigma^-1 J` is unusable at a real summary dimension (`d`
around a thousand). On a trained embedder it reports sigma ratios below 1
against the exact Wishart Fisher, i.e. it claims the summary carries MORE
information than the periodogram it is computed from, and raising `n_cov` does
not cure it, which rules out simple sample-covariance bias: the token covariance
is severely ill-conditioned, the smallest sample eigenvalues are biased low, and
`Sigma^-1` amplifies exactly those directions. Hartlap corrects the Gaussian case
on average and does not rescue this.

So the estimator compresses first (Heavens, Jimenez & Lahav 2000, "MOPED"):
for ANY fixed `d x p` matrix `W`,

    (W^T J)^T (W^T Sigma W)^-1 (W^T J)   <=   J^T Sigma^-1 J

with equality iff `W = Sigma^-1 J`. Two things follow, and they are the whole
argument for doing it this way:

* the compressed form is a VALID LOWER BOUND however bad `W` is, so a noisy
  `W` costs tightness and can never manufacture information that is not there.
  That cuts both ways and the covariance term is where it bites: a linear
  compression to `q` directions keeps all of a low-rank covariance response but
  only `~q/d` of an isotropic one, so `F_cov` should be read as a floor and
  `diagnostics["cov_capture_min"]` says how tight it is. `F_mean` does not have
  this problem, because `W = Sigma^-1 J` is the exactly-lossless map for it;
* the covariance that actually gets inverted is `q x q`, with `q` at most
  `p (1 + cov_dirs)` (45 at p = 15 with the default `cov_dirs = 2`; `p` with
  the covariance term off), not `d x d`, so it is estimated from many draws per
  dimension instead of about one.

`W` is built as `Sigma_1^-1 J_a` (covariance split 1, Jacobian half A). The
covariance estimate that gets inverted, `Sigma_2` (as `W^T Sigma_2 W`), comes
from the independent split 2, so its noise is independent of `W` and of both
Jacobian halves. The numerator pairs half A with half B (`J_a^T W ... W^T J_b`);
`W` itself shares half A's noise.
`diagnostics["F_mean_uncompressed_trace_ratio"]` reports how far
the direct form disagrees, as a health check on `Sigma`, not as the answer.

Estimating the covariance, and why the two sample counts are separate
----------------------------------------------------------------------
`d = n_tokens * token_dim` is several hundred to about a thousand for a trained
embedder, so the sample covariance needs `n >> d`. A quadratic form in an
inverted sample covariance carries the Anderson / Hartlap factor
`(n - d - 2) / (n - 1)`, the exact correction for `E[J^T S^-1 J]` under Gaussian
sampling with `J` known and independent of `S`. The compressed `F_mean` applies
it with `n` the evaluation split's draws and `d` the compressed dimension
(`diagnostics["hartlap_compressed"]`); `SummaryFisherResult.hartlap` is the
uncompressed factor `(n_cov - d_eff - 2) / (n_cov - 1)`, which only the direct
form behind `F_mean_uncompressed_trace_ratio` uses.

At small `n/d` (e.g. `n/d = 3.6`, Hartlap 0.72) the residual bias after Hartlap
is not a percent-level nuisance: it drives sigma ratios below 1, which no
summary of the data can achieve.

The fix is to notice that the two objects have completely different costs:

* `Sigma` needs only the PRIMAL, one forward pass per draw;
* `J` needs the JACOBIAN, `1 + p` forward passes per draw (16 at p = 15).

So `n_cov` can be an order of magnitude larger than `n_sim` for the same wall
clock, which is exactly where the bias lives. `n_cov` defaults to `max(n_sim,
16 * d)`, giving an uncompressed Hartlap factor of ~0.94 instead of 0.72.
Drawing the two sets from INDEPENDENT key streams also removes the
`J`-`Sigma` correlation bias, which the Hartlap factor does not cover.

At `n_cov <= d + 2` the call warns. It raises, rather than returning a
confidently wrong number, once the correction is undefined: at
`n_cov <= d_eff + 2` (`d_eff` the effective rank after projection, see
`rank_rtol`), or when the evaluation split is too small for the compressed
dimension.

What this does NOT measure
--------------------------
It is local and Gaussian, so it says nothing about the part of the design that
exists for MARGINALISED TRANSIENTS. Under a marginalised glitch or MBHB there is
no finite-dimensional sufficient statistic at all and the relevant statistics
are matched-filter- and max-like rather than band-integral-like; a Fisher at a
fixed `theta0` cannot see whether the pooling kept that. Measure that separately
(a probe on the tokens for transient presence), and do not read a good Fisher
ratio as evidence about it.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .fisher_bundle import (  # noqa: F401  (re-exported for callers)
    FisherBundle,
    information_ratio,
    marginal_sigma,
    wishart_fisher,
)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class SummaryFisherResult:
    """Fisher of a summary, with the pieces kept separate on purpose."""

    F_mean: np.ndarray                 # (p, p) the d_mu term, Hartlap-corrected
    F_cov: np.ndarray                  # (p, p) the d_Sigma term (0 if disabled)
    mu: np.ndarray                     # (d,)
    Sigma: np.ndarray                  # (d, d)
    J: np.ndarray                      # (d, p)
    n_sim: int
    d: int
    hartlap: float
    param_names: list[str]
    diagnostics: dict = field(default_factory=dict)

    @property
    def F(self) -> np.ndarray:
        return self.F_mean + self.F_cov

    def report(
        self,
        F_reference: np.ndarray,
        prior_precision: np.ndarray | None = None,
    ) -> dict:
        """Per-parameter sigma ratio against a reference Fisher, plus flags."""
        ratio = information_ratio(self.F, F_reference, prior_precision)
        ratio_mean = information_ratio(self.F_mean, F_reference, prior_precision)
        s_sum = marginal_sigma(self.F, prior_precision)
        s_ref = marginal_sigma(F_reference, prior_precision)
        # Flag the MEAN term only. `F_mean + F_cov` is the Fisher of a Gaussian
        # approximation and is not bounded by the data Fisher; the mean term is.
        # A 1% tolerance keeps Monte Carlo noise from raising a false alarm.
        impossible = [
            n for n, r in zip(self.param_names, ratio_mean) if r < 0.99
        ]
        return {
            "param_names": list(self.param_names),
            "sigma_summary": s_sum,
            "sigma_reference": s_ref,
            "ratio": ratio,
            "ratio_mean_term": ratio_mean,
            "n_sim": self.n_sim,
            "d": self.d,
            "hartlap": self.hartlap,
            "cov_term_fraction": self.diagnostics.get("cov_term_fraction"),
            "ratio_below_one": impossible,
            "warning": (
                "the MEAN-term ratio is below 1, which no summary of the data "
                f"can achieve: the estimated Sigma^-1 is over-fitted for "
                f"{impossible}. Raise n_sim."
                if impossible else None
            ),
        }


# ---------------------------------------------------------------------------
# Core estimator
# ---------------------------------------------------------------------------

def _value_and_jacfwd(f: Callable, x: Any) -> tuple[Any, Any]:
    """`(f(x), df/dx)` in one forward-mode pass.

    `jax.jacfwd` throws the primal away and recomputing it would double the
    simulator cost, which here is the whole cost.
    """
    import jax
    import jax.numpy as jnp

    basis = jnp.eye(x.shape[0], dtype=x.dtype)
    y, jac = jax.vmap(
        lambda v: jax.jvp(f, (x,), (v,)), out_axes=(None, 1)
    )(basis)
    return y, jac


def summary_fisher(
    embed_sample: Callable,
    theta0: Sequence[float],
    *,
    n_sim: int = 8192,
    n_cov: int | None = None,
    seed: int = 0,
    batch: int = 256,
    cov_batch: int | None = None,
    include_cov_term: bool = True,
    ridge: float = 0.0,
    rank_rtol: float = 1e-10,
    cov_dirs: int = 2,
    jacobian_split: bool = True,
    param_names: Sequence[str] | None = None,
) -> SummaryFisherResult:
    """Fisher of `t = embed_sample(theta, key)` at `theta0`.

    Parameters
    ----------
    embed_sample : callable `(theta (p,), key) -> t (d,)`
        Must be differentiable in `theta` with the key held FIXED, i.e. a
        reparameterised sampler composed with the summary. `build_embed_sample`
        assembles the project's version of this.
    n_sim : int
        JACOBIAN draws, at `1 + p` forward passes each. Sets the precision of
        `J` and of the covariance-derivative term.
    n_cov : int, optional
        PRIMAL-only draws for `mu` and `Sigma`, at one forward pass each and
        from an independent key stream. Defaults to `max(n_sim, 16 * d)`.
        This is the number that controls the `Sigma^-1` bias, and it is roughly
        `(1 + p)` times cheaper per draw than `n_sim`, so raise it first.
    cov_batch : int, optional
        Batch size for the primal-only sweep. Defaults to `(1 + p) * batch`,
        since a primal pass costs `1 + p` times less memory than a Jacobian one.
    include_cov_term : bool
        Whether to add `1/2 tr(...)`. Kept on by default because assuming it is
        negligible is exactly the kind of thing that turns out not to be: the
        auto channels are log-power, whose sampling variance is `psi'(N_j)` and
        so theta-independent, but the coherence channels are not, and neither is
        anything downstream of a nonlinearity. `diagnostics["cov_term_fraction"]`
        reports how much it actually contributed.
    ridge : float
        Optional relative ridge on `Sigma` before inversion, as a fraction of
        `mean(diag(Sigma))`. Rarely needed, since rank deficiency is handled
        by projection (see `rank_rtol`); it remains for the case where the
        covariance is merely ill-conditioned rather than singular.
    cov_dirs : int
        Compression directions added PER PARAMETER for the covariance term (see
        the module docstring). Without them the covariance term vanishes for any
        summary whose mean does not move; 2 carries the dominant response
        without inflating the compressed dimension (`p * (1 + cov_dirs)`
        columns, 45 at p = 15, against `d` around a thousand). Use >= 1:
        `cov_dirs = 0` keeps EVERY direction, not none (the slice `[-0:]`).
    rank_rtol : float
        Eigenvalues of `Sigma` below `rank_rtol * max(eig)` are treated as a
        structural null space and projected out before inversion.

        This is NOT a numerical nicety, it is the common case. A token vector is
        `n_tokens * token_dim` long but is produced by a `Linear` from
        `K * n_stats * F` pooled numbers, so whenever the pooled budget is
        SMALLER than `token_dim` the token covariance is exactly singular by
        construction: at `K = 1, F = 32, token_dim = 192` with one pooled stat
        and 6 tokens, the 1152-dimensional token vector lives in a
        6 x 32 = 192-dimensional subspace. Ridging that would invent information
        out of round-off; projecting is exact, because the mean's
        theta-derivative `J` lies in the same subspace as the covariance (both
        are images of the same linear map; its bias only shifts the mean) so no
        information sits in the directions dropped. The
        estimator VERIFIES that rather than assuming it, and raises if any
        column of `J` has weight outside the retained subspace.
    jacobian_split : bool
        Estimate `J` from two disjoint halves of the draws and combine them as
        `sym(J_A^T Sigma^-1 J_B)`. ON by default, because the naive
        `J^T Sigma^-1 J` is biased UPWARDS by `tr(Sigma^-1 Cov(J_hat))`, which
        the Hartlap factor does not touch: Hartlap corrects `E[S^-1]` for a
        KNOWN `J`, and here `J` is estimated from the same draws. Since
        `Cov(J_A, J_B) = 0` the cross term has no such offset, and it costs
        nothing: both halves come out of the same sweep.

        On the toy bundle of `tests/test_embedding_fisher.py` the correction is
        small, and `diagnostics["jacobian_bias_fraction"]` reports it every
        time (`test_jacobian_split_is_reported_and_shrinks_with_n` pins that it
        is positive and shrinks with `n`). It is kept on because that toy has an
        almost deterministic Jacobian (a pure amplitude shifts the
        log-diagonals by a constant, so `dt/dtheta` barely varies between
        draws) and a real nonlinear embedder does not, while the bias grows
        with `d/n` and a real `d` is in the hundreds. It also pushes in the one
        direction that makes a lossy embedding look lossless.

        NOTE what this does NOT fix: the residual finite-`n` bias of the
        quadratic form itself. Hartlap is exact only for Gaussian `t`, and the
        token distribution is not Gaussian. On the same toy the total ratio
        converges to 1 from BELOW as `n` grows, i.e. the Fisher is
        over-estimated by a few percent at small `n`. Read a few-percent excess
        as "n_sim too small", not as a result.
    """
    import jax
    import jax.numpy as jnp

    theta0 = np.asarray(theta0, dtype=np.float64)
    p = int(theta0.shape[0])
    if param_names is None:
        param_names = [f"theta_{i}" for i in range(p)]
    param_names = list(param_names)

    th = jnp.asarray(theta0)

    def one(key):
        return _value_and_jacfwd(lambda z: embed_sample(z, key), th)

    batched = jax.jit(jax.vmap(one))

    key0 = jax.random.PRNGKey(int(seed))
    probe_t, probe_G = batched(jax.random.split(key0, 1))
    d = int(probe_t.shape[-1])
    if probe_G.shape[-2:] != (d, p):
        raise ValueError(
            f"embed_sample jacobian has shape {probe_G.shape[-2:]}, expected "
            f"({d}, {p})."
        )
    n_cov = int(n_cov) if n_cov is not None else max(int(n_sim), 16 * d)
    if n_cov <= d + 2:
        # `d` is the nominal token length. The inversion below uses the
        # EFFECTIVE rank, which can be much smaller, so this is only the fast
        # fail; the binding check is re-made once the rank is known.
        warnings.warn(
            f"n_cov={n_cov} does not exceed the nominal summary dimension "
            f"d={d}. That is fine only if the token covariance is structurally "
            "rank-deficient; otherwise the sample covariance is not invertible "
            "and the call will fail below.",
            stacklevel=2,
        )
    elif n_cov < 8 * d:
        warnings.warn(
            f"n_cov={n_cov} against d={d}: below ~8d ({8 * d}) the residual "
            "bias in Sigma^-1 after the Hartlap correction is not negligible "
            "([measured] sigma ratios of 0.52 at n/d = 3.6, i.e. below the "
            "value no summary can reach). Raise n_cov, which costs 1 forward "
            "pass per draw against the Jacobian's 1 + p.",
            stacklevel=2,
        )

    # Accumulate in float64 on the host: d = 1152 makes the (p, d, d) tensor for
    # the covariance derivative 159 MB at p = 15, which is fine, but summing it
    # in float32 over tens of thousands of draws is not.
    #
    # Pass 1, PRIMAL only: mu and Sigma, from an independent key stream.
    primal = jax.jit(jax.vmap(lambda k: embed_sample(th, k)))
    cb = int(cov_batch) if cov_batch else int(batch) * (1 + p)
    # TWO disjoint halves: one builds the compression `W`, the other evaluates
    # the covariance that gets inverted. Split inside each batch so both halves
    # see the same spread of keys.
    s1 = [np.zeros(d, dtype=np.float64), np.zeros(d, dtype=np.float64)]
    s2 = [np.zeros((d, d), dtype=np.float64), np.zeros((d, d), dtype=np.float64)]
    nh = [0, 0]
    done = 0
    key = jax.random.PRNGKey(int(seed) + 987654321)
    while done < n_cov:
        m = min(cb, n_cov - done)
        key, sub = jax.random.split(key)
        t_b = np.asarray(primal(jax.random.split(sub, m)), dtype=np.float64)
        cut = m // 2
        for h, sl in enumerate((slice(0, cut), slice(cut, m))):
            s1[h] += t_b[sl].sum(axis=0)
            s2[h] += t_b[sl].T @ t_b[sl]
            nh[h] += t_b[sl].shape[0]
        done += m
    nc = float(n_cov)
    mu = (s1[0] + s1[1]) / nc
    Sigma = (s2[0] + s2[1] - nc * np.outer(mu, mu)) / (nc - 1.0)
    Sig_h = []
    for h in range(2):
        nhh = float(nh[h])
        mh = s1[h] / nhh
        Sig_h.append((s2[h] - nhh * np.outer(mh, mh)) / (nhh - 1.0))

    # Pass 2, JACOBIAN: J, and the (t, G) pairs the covariance term needs.
    # Two disjoint J accumulators; the split is made INSIDE each batch so both
    # halves see the same spread of keys rather than the first and second halves
    # of the run.
    sj = [np.zeros((d, p), dtype=np.float64), np.zeros((d, p), dtype=np.float64)]
    nj = [0, 0]
    sgt = np.zeros((p, d, d), dtype=np.float64) if include_cov_term else None

    done = 0
    key = key0
    while done < n_sim:
        m = min(int(batch), n_sim - done)
        key, sub = jax.random.split(key)
        t_b, g_b = batched(jax.random.split(sub, m))
        t_b = np.asarray(t_b, dtype=np.float64)             # (m, d)
        g_b = np.asarray(g_b, dtype=np.float64)             # (m, d, p)
        cut = m // 2
        sj[0] += g_b[:cut].sum(axis=0)
        sj[1] += g_b[cut:].sum(axis=0)
        nj[0] += cut
        nj[1] += m - cut
        if sgt is not None:
            sgt += np.einsum("mda,me->ade", g_b, t_b)
        done += m

    n = float(n_sim)
    J = (sj[0] + sj[1]) / n
    if jacobian_split and min(nj) > 0:
        J_a, J_b = sj[0] / nj[0], sj[1] / nj[1]
    else:
        J_a = J_b = J

    if ridge > 0:
        Sigma = Sigma + float(ridge) * float(np.mean(np.diag(Sigma))) * np.eye(d)

    # Project onto the non-degenerate subspace of Sigma. See `rank_rtol`.
    evals, evecs = np.linalg.eigh(Sigma)
    keep = evals > float(rank_rtol) * float(evals.max())
    d_eff = int(keep.sum())
    if d_eff == 0:
        raise np.linalg.LinAlgError(
            "the token covariance is identically zero: the summary does not "
            "vary with the data at all."
        )
    Q = evecs[:, keep]                                   # (d, d_eff)
    lam = evals[keep]

    if d_eff < d:
        # Everything the summary carries must live inside the retained
        # subspace. If it does not, a direction with (near) zero variance has a
        # theta-dependent mean, which is a genuinely infinite-information
        # direction and NOT something to drop quietly.
        resid = J - Q @ (Q.T @ J)
        leak = float(np.linalg.norm(resid) / max(np.linalg.norm(J), 1e-300))
        if leak > 1e-6:
            raise np.linalg.LinAlgError(
                f"{d - d_eff} of {d} token directions have negligible variance, "
                f"but {100 * leak:.2g}% of the Jacobian's norm points into them. "
                "Those directions carry unbounded Fisher information and the "
                "result would be meaningless. Raise n_sim, or rank_rtol if the "
                "small eigenvalues are genuine."
            )

    Jq_a, Jq_b, Jq = Q.T @ J_a, Q.T @ J_b, Q.T @ J

    def solve(B: np.ndarray) -> np.ndarray:
        """`Sigma^+ B` for B already expressed in the retained subspace."""
        return B / lam[:, None]

    hartlap = (nc - d_eff - 2.0) / (nc - 1.0)
    if hartlap <= 0:
        raise ValueError(
            f"n_cov={n_cov} against an effective summary dimension of {d_eff}: "
            "the Hartlap factor (n_cov - d_eff - 2)/(n_cov - 1) is non-positive."
        )

    # --- compression basis -------------------------------------------------
    # W from split 1's covariance and half A's Jacobian. The covariance it is
    # contracted against comes from split 2, independent of W and of both
    # Jacobian halves; the numerator pairs half A (which W shares) with half B.
    Sig1 = Q.T @ Sig_h[0] @ Q
    Sig2 = Q.T @ Sig_h[1] @ Q
    w1, V1 = np.linalg.eigh(Sig1)
    k1 = w1 > float(rank_rtol) * float(w1.max())
    # `Wh^T Sig1 Wh = I`: the whitening the compression directions live in.
    Wh = V1[:, k1] / np.sqrt(w1[k1])[None, :]

    dSq = None
    cov_capture: list[float] = []
    cols = [Wh @ (Wh.T @ Jq_a)]                   # = Sig1^-1 J_a, the MOPED map
    if include_cov_term:
        # A LINEAR compression cannot represent the quadratic part of a Gaussian
        # score, so `W = Sigma^-1 J` alone throws the covariance term away
        # entirely: for a scale family (`mu` constant, `Sigma` theta-dependent)
        # it is exactly zero and `W^T Sigma W` is singular. Augment with the
        # leading generalised eigendirections of `dSigma_a` against `Sigma`,
        # which is where `dSigma_y = W^T dSigma W` keeps its weight.
        dSq = np.empty((p, d_eff, d_eff), dtype=np.float64)
        for a in range(p):
            A = sgt[a] / n - np.outer(J[:, a], mu)
            dSq[a] = Q.T @ (A + A.T) @ Q
            Ma = Wh.T @ dSq[a] @ Wh
            ea, Va = np.linalg.eigh(0.5 * (Ma + Ma.T))
            take = np.argsort(np.abs(ea))[-int(cov_dirs):]
            cols.append(Wh @ Va[:, take])
            # `F_cov[a, a] = 1/2 sum_i ea_i^2` in the UNcompressed basis, so the
            # fraction of that sum sitting on the retained directions bounds how
            # much of the covariance term survived compression. It is 1 when the
            # response is low rank and cov_dirs/d_eff when it is isotropic.
            tot = float(np.sum(ea ** 2))
            cov_capture.append(
                float(np.sum(ea[take] ** 2) / tot) if tot > 0 else 1.0
            )

    # Orthonormalise and drop dependent columns: `Sy` must be invertible, and a
    # duplicated direction (two parameters sharing a covariance response, or a
    # parameter the summary does not respond to at all) would make it singular.
    Wraw = np.concatenate(cols, axis=1)
    Qw, Rw = np.linalg.qr(Wraw)
    dg = np.abs(np.diag(Rw))
    good = dg > 1e-10 * max(float(dg.max()), 1e-300)
    W = Qw[:, good]                                          # (d_eff, q)
    q_dim = int(W.shape[1])
    if q_dim == 0:
        raise np.linalg.LinAlgError(
            "the compression basis is empty: the summary's mean and covariance "
            "are both independent of theta, so it carries no information."
        )

    Sy = W.T @ Sig2 @ W                                      # (q, q)
    Jy_a, Jy_b = W.T @ Jq_a, W.T @ Jq_b
    n_eval = float(nh[1])
    hartlap_c = (n_eval - q_dim - 2.0) / (n_eval - 1.0)
    if hartlap_c <= 0:
        raise ValueError(
            f"the evaluation split has {int(n_eval)} draws for a {q_dim}-"
            "dimensional compressed covariance; raise n_cov."
        )
    F_compressed = hartlap_c * (Jy_a.T @ np.linalg.solve(Sy, Jy_b))
    F_compressed = 0.5 * (F_compressed + F_compressed.T)
    # sym(J_A^T Sigma^-1 J_B). Symmetrising is required, not cosmetic: the cross
    # term is not symmetric sample by sample, and it is not guaranteed positive
    # semi-definite either (a small negative eigenvalue at low n_sim is a signal
    # that n_sim is too small, not something to clip away).
    F_direct = hartlap * (Jq_a.T @ solve(Jq_b))
    F_direct = 0.5 * (F_direct + F_direct.T)
    F_mean = F_compressed

    F_cov = np.zeros((p, p), dtype=np.float64)
    if dSq is not None:
        # `dSigma_a = A_a + A_a^T` with `A_a = E[G_a t^T] - J_a mu^T`, already
        # formed above when the compression directions were chosen. Compressed
        # for the same conditioning reason as the mean term: `W^T dSigma_a W` is
        # q x q and `Sy` is what gets inverted.
        # M_a = Sigma_y^-1 dSigma_y_a; then F_cov[a,b] = 1/2 tr(M_a M_b).
        M = np.stack(
            [np.linalg.solve(Sy, W.T @ dSq[a] @ W) for a in range(p)], axis=0
        )
        F_cov = 0.5 * np.einsum("aij,bji->ab", M, M)
        F_cov = 0.5 * (F_cov + F_cov.T)

    # Same compression, Jacobian NOT split, to price the split correction.
    Jy = W.T @ Jq
    F_mean_naive = hartlap_c * (Jy.T @ np.linalg.solve(Sy, Jy))
    F_mean_naive = 0.5 * (F_mean_naive + F_mean_naive.T)

    diagnostics = {
        "n_over_d": nc / d_eff,
        "n_cov": int(n_cov),
        "d_effective": d_eff,
        "hartlap_compressed": float(hartlap_c),
        "compressed_dim": q_dim,
        # Worst-parameter fraction of the covariance term's weight that the
        # compression retained. Near 1 means `cov_dirs` is enough; small means
        # the covariance response is spread over many token directions and
        # `F_cov` is a LOOSE lower bound. The mean term is unaffected either way.
        "cov_capture_min": (float(min(cov_capture)) if cov_capture else None),
        # How far the direct `J^T Sigma^-1 J` disagrees with the compressed
        # form. Near 1 means Sigma is well enough estimated that the two agree;
        # far above 1 means the direct form is inflating small eigendirections
        # and would have been reported as impossible information.
        "F_mean_uncompressed_trace_ratio": float(
            np.trace(F_direct) / max(abs(np.trace(F_compressed)), 1e-300)
        ),
        "jacobian_split": bool(jacobian_split),
        # How much the Jacobian-variance bias was worth, as a trace fraction.
        # Large values mean n_sim is marginal even with the correction.
        "jacobian_bias_fraction": float(
            (np.trace(F_mean_naive) - np.trace(F_mean))
            / max(abs(np.trace(F_mean)), 1e-300)
        ),
        "F_mean_min_eig": float(np.linalg.eigvalsh(F_mean).min()),
        "sigma_cond": float(np.linalg.cond(Sigma)),
        "token_std_min": float(np.sqrt(np.diag(Sigma)).min()),
        "token_std_max": float(np.sqrt(np.diag(Sigma)).max()),
        "n_dead_dims": int((np.diag(Sigma) < 1e-12 * np.mean(np.diag(Sigma))).sum()),
        "cov_term_fraction": (
            float(np.trace(F_cov) / max(np.trace(F_mean + F_cov), 1e-300))
            if include_cov_term else None
        ),
    }
    return SummaryFisherResult(
        F_mean=F_mean, F_cov=F_cov, mu=mu, Sigma=Sigma, J=J,
        n_sim=int(n_sim), d=d, hartlap=float(hartlap),
        param_names=param_names, diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# The project's `embed_sample`: draw -> whiten -> 9 channels -> z-score -> embed
# ---------------------------------------------------------------------------

def draw_wishart_factor(key, k_seg: np.ndarray, *, emulate_bartlett_clamp: bool = False):
    """`(n_cg, 3, 3)` complex `M` with `M_j ~ ComplexWishart_{k_j}(I, p=3)`.

    The Bartlett decomposition `A_ii^2 ~ Gamma(k - i)` used by
    `simulator/simulate_direct_wishart.py` is only valid for `k >= p`. That
    module clamps the shape at `max(k - i, 1)`, which at `k < 3` draws a
    FULL-RANK matrix where the complex Wishart is rank deficient, and biases it:
    `E[M]/k` is `diag(1, 2, 3)` at `k = 1` and `diag(1, 1, 1.5)` at `k = 2`
    instead of the identity, so `E[S]` overshoots `C` on each diagonal entry
    that mixes in an inflated `M_ii` (entries 2 and 3 at `k = 1`, entry 3 at
    `k = 2`), by an amount set by `C`'s Cholesky factor
    (`test_emulating_the_clamp_reproduces_the_measured_low_dof_bias` pins the
    ratios on its test covariance). At `k >= 3` the clamp never binds.

    So for `k < p` this uses the definition instead, `M = Z Z^H` with `Z` a
    `(p, k)` matrix of i.i.d. `CN(0, 1)`, which is exactly what
    `simulate_direct_wishart`'s own module docstring says the Bartlett form is
    equivalent to. It is unbiased and rank-correct at every `k`
    (`test_wishart_draw_is_unbiased_and_rank_correct_at_every_dof`: `E[S] = C`
    and rank `min(k, 3)`); Bartlett is kept at `k >= p` only because it needs 9
    scalars per bin instead of `3k` complex ones.

    `emulate_bartlett_clamp=True` reproduces the simulator's current behaviour,
    for measuring what the defect costs rather than working around it.
    """
    import jax
    import jax.numpy as jnp

    from ..simulator.simulate_direct_wishart import _bartlett_complex_wishart_chol

    k = np.asarray(k_seg, dtype=np.float64)
    n_cg = int(k.shape[0])
    A = _bartlett_complex_wishart_chol(key, jnp.asarray(k), n_cg)
    M = jnp.einsum("nij,nkj->nik", A, jnp.conjugate(A))
    lo = np.flatnonzero(k < 3.0)
    if emulate_bartlett_clamp or lo.size == 0:
        return M

    # `k` is static, so the low-DOF bins are a compile-time partition.
    k_lo = k[lo].astype(int)
    kmax = int(k_lo.max())
    key_r, key_i = jax.random.split(jax.random.fold_in(key, 0x5A17))
    z = (
        jax.random.normal(key_r, (lo.size, 3, kmax))
        + 1j * jax.random.normal(key_i, (lo.size, 3, kmax))
    ) * jnp.sqrt(0.5)
    # Zero the columns past each bin's own k, so a k=1 bin stays rank 1.
    valid = (np.arange(kmax)[None, :] < k_lo[:, None]).astype(np.float64)
    z = z * jnp.asarray(valid)[:, None, :]
    M_lo = jnp.einsum("nij,nkj->nik", z, jnp.conjugate(z))
    return M.at[jnp.asarray(lo)].set(M_lo)


def build_embed_sample(
    bundle: FisherBundle,
    embed_flat: Callable,
    *,
    channel_selection: Sequence[int] | None = None,
    emulate_bartlett_clamp: bool = False,
) -> Callable:
    """Assemble a differentiable `(theta, key) -> tokens_flat` for the bundle.

    The chain reproduces the TRAINING input path exactly, which is the only way
    the number means anything:

        C(theta)  ->  ridge + Cholesky        (simulator's own policy)
                  ->  S = L M L^H / k         (Wishart, key-only randomness)
                  ->  S~ = Li S Li^H          (the run's whitener)
                  ->  scale-free 9 channels   (log10 diag + coherences)
                  ->  per-channel z-score     (the run's sidecar)
                  ->  flatten, cast float32   (what the trainer feeds)
                  ->  embed_flat              (the network's own embedder)

    `C(theta)` is the bundle's first-order surrogate `C0 + dC . (theta - theta0)`.
    That is not an approximation for anything computed here: every quantity is a
    derivative at `theta0`, and the surrogate is exact to first order there by
    construction. It is also why this runs without `backgrounds`.

    The float32 cast is deliberate and load-bearing. `simreturn.simulator`'s
    package import flips `jax_enable_x64` on, so without it the embedder would
    be traced in float64 while the checkpoint's parameters are float32.

    The Wishart draw is `draw_wishart_factor`, which is CORRECT at every DOF
    rather than reproducing `simulate_direct_wishart`'s low-DOF clamp. That is
    required for the measurement to mean anything: `wishart_fisher` is the
    Fisher of the complex Wishart, so if the draw were not that distribution the
    ratio would not be a ratio of two Fishers of the same model, and it shows up
    exactly as summaries claiming more information than the data has. Pass
    `emulate_bartlett_clamp=True` to measure the defect instead of avoiding it.
    """
    import jax
    import jax.numpy as jnp

    from ..simulator.pack_device import _scale_free_9_jax

    n_cg = bundle.n_cg
    C0 = jnp.asarray(bundle.C0)
    dC = jnp.asarray(bundle.dC)
    th0 = jnp.asarray(bundle.theta0)
    Li = jnp.asarray(bundle.L_ref_inv)
    k_seg = jnp.asarray(bundle.k_seg, dtype=jnp.float64)
    eye3 = jnp.eye(3, dtype=jnp.complex128)
    eps_rel = float(bundle.regularization_eps)
    diag_floor = float(bundle.diag_floor)
    zm = jnp.asarray(bundle.zscore_mean)
    zs = jnp.asarray(bundle.zscore_std)
    sel = None if channel_selection is None else list(channel_selection)

    def embed_sample(theta, key):
        C = C0 + jnp.tensordot((theta - th0).astype(C0.dtype), dC, axes=(0, 0))
        trace = jnp.real(jnp.einsum("nii->n", C)) / 3.0
        eps = jnp.maximum(trace * eps_rel, 1e-100)
        L = jnp.linalg.cholesky(C + eps[:, None, None] * eye3[None])
        M = draw_wishart_factor(
            key, bundle.k_seg, emulate_bartlett_clamp=emulate_bartlett_clamp,
        )
        LH = jnp.conjugate(jnp.swapaxes(L, -1, -2))
        S = jnp.einsum("nij,njk->nik", jnp.einsum("nij,njk->nik", L, M), LH)
        S = S / k_seg[:, None, None]

        S_t = jnp.einsum("nij,njk,nlk->nil", Li, S, jnp.conjugate(Li))
        u = _scale_free_9_jax(S_t, diag_floor)                # (9, n_cg)
        u = (u - zm[:, None]) / zs[:, None]
        if sel is not None:
            u = u[jnp.asarray(sel), :]
        return embed_flat(u.reshape(-1).astype(jnp.float32))

    return embed_sample


def build_embed_flat_from_checkpoint(ckpt: Any) -> tuple[Callable, int]:
    """`(embed_flat, d)` for a trained checkpoint's own data embedder.

    Reuses `build_data_embedder_fn` and `embedding_extract._extract_embedder_params`,
    which are the same two pieces `data_embedding` uses for L-C2ST, so the
    embedder here is byte-for-byte the one the posterior network runs.
    """
    import jax
    import jax.numpy as jnp

    from ..model.score_network import build_data_embedder_fn
    from .embedding_extract import _extract_embedder_params

    tm = ckpt.token_metadata
    n_cg = int(ckpt.simulation_metadata.freq.n_cg)
    init_fn, apply_fn = build_data_embedder_fn(
        n_cg, tm.embedder_cls_name, tm.embedder_extra_kwargs, tm.token_dim,
    )
    n_data = sum(e - s for s, e in (tm.band_ranges or []))
    if n_data <= 0:
        from ..embedding import get_embedder_cls

        ek = dict(tm.embedder_extra_kwargs or {})
        ek.setdefault("n_cg", n_cg)
        ek["token_dim"] = tm.token_dim
        n_data = sum(
            e - s for s, e in get_embedder_cls(tm.embedder_cls_name).get_band_ranges(**ek)
        )
    skeleton = init_fn(jax.random.PRNGKey(0), jnp.zeros((1, n_data), jnp.float32))
    params = _extract_embedder_params(skeleton, ckpt.params)
    if params is None:
        raise ValueError(
            "the checkpoint's embedder parameters do not match the rebuilt "
            "embedder. That is a class / kwargs mismatch, not a numerical "
            "problem, and silently falling back to a band-moment summary "
            "(as `data_embedding` does) would measure the wrong object."
        )

    def embed_flat(flat):
        return apply_fn(params, flat[None, :])[0].reshape(-1)

    d = int(len(tm.band_ranges or []) * tm.token_dim)
    return embed_flat, d


def build_embed_flat_from_embedder(
    embedder_cls: Any,
    embedder_kwargs: dict,
    *,
    n_data: int,
    seed: int = 0,
    params: Any = None,
) -> Callable:
    """`embed_flat` for an UNTRAINED embedder, for architecture-only comparisons.

    A random-weight embedder still has a well-defined Fisher, and comparing two
    architectures at init measures what the pooling and the fixed front end can
    preserve before any training decides what to keep. It is a floor, not a
    prediction: the trained number is the one that matters, and the two can
    disagree.
    """
    import jax
    import jax.numpy as jnp

    from ..model.score_network import build_data_embedder_fn

    ek = dict(embedder_kwargs)
    token_dim = int(ek.pop("token_dim", 128))
    n_cg = int(ek.pop("n_cg"))
    init_fn, apply_fn = build_data_embedder_fn(n_cg, embedder_cls, ek, token_dim)
    if params is None:
        params = init_fn(
            jax.random.PRNGKey(int(seed)), jnp.zeros((1, int(n_data)), jnp.float32)
        )

    def embed_flat(flat):
        return apply_fn(params, flat[None, :])[0].reshape(-1)

    return embed_flat
