"""dynesty + eryn runner wrappers producing unified PosteriorSamples.

Both runners take a JAX-jittable, single-eval loglikelihood
`log_likelihood(theta, x_obs) -> log L` (the closure returned by
`reference.wishart.build_reference_loglikelihood`) and an explicit
`x_obs`. The eryn runner internally wraps it in
`jax.jit(jax.vmap(log_likelihood, in_axes=(0, None)))` so eryn's
`vectorize=True` flat batch is processed in one XLA call; this is the
canonical backgrounds tutorial pattern (see
`backgrounds/docs/source/notebooks/sgwb-inference-analytic-noise.ipynb`).

`x_obs` semantics depend on the run's `metadata.channels`:
  - single-channel ("X" / "A"): `(n_cg,)` log10 periodogram.
  - multi-channel ("XYZ" / "AET"): `(n_cg, 3, 3)` complex sample covariance.
The wishart builder dispatches on this internally; the runner is agnostic.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..core.contracts import PosteriorSamples
from ..core.parameters import ParameterSchema
from ..core.priors import unit_cube_to_theta

_logger = logging.getLogger(__name__)


def _eryn_prior_dists(schema: ParameterSchema) -> dict:
    """One eryn-compatible scalar distribution per theta slot, from the schema.

    `eryn.prior.ProbDistContainer` only needs `.rvs(size)` and `.logpdf(x)`, so
    a frozen `scipy.stats.truncnorm` drops straight in for a `prior="normal"`
    spec. Building the container from `prior_bounds_array` alone would sample a
    UNIFORM box over the truncation range: a silently wrong reference posterior
    on any `prior="normal"` parameter, e.g. the segmented schema's block levels,
    whose prior sd (0.2) is a fifth of that box's half-width (the default 5-sigma
    truncation).
    """
    from eryn.prior import uniform_dist

    dists: dict[int, Any] = {}
    for i, spec in enumerate(schema.specs):
        if spec.prior == "normal":
            from scipy.stats import truncnorm

            a = (float(spec.low) - float(spec.loc)) / float(spec.scale)
            b = (float(spec.high) - float(spec.loc)) / float(spec.scale)
            dists[i] = truncnorm(a, b, loc=float(spec.loc), scale=float(spec.scale))
        else:
            dists[i] = uniform_dist(float(spec.low), float(spec.high))
    return dists


def _autocorr_func_1d(x: np.ndarray) -> np.ndarray:
    """Normalised autocorrelation function of a 1-D series via FFT (emcee-style)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = 1
    while n < 2 * len(x):
        n <<= 1
    f = np.fft.fft(x, n=n)
    acf = np.fft.ifft(f * np.conjugate(f))[: len(x)].real
    if acf[0] == 0.0:
        return np.zeros_like(acf)  # constant chain
    return acf / acf[0]


def build_eryn_moves(spec: Any, schema: ParameterSchema) -> Any:
    """Turn a declarative move spec into an eryn move list, or None.

    `spec` is what a YAML `eryn.moves:` block holds, so it has to be plain data:
    a list of `{"kind": ..., "weight": ..., ...}` mappings. `None` or `[]` means
    "eryn's default", which is `StretchMove` alone, and returns None so the
    sampler gets eryn's default move set.

    Kinds:

      `stretch`        eryn's `StretchMove`, the affine-invariant ensemble move.
      `gaussian_flat`  a `GaussianMove` whose covariance is
                       `diag((iso_scale * sigma_prior)^2)` PLUS a prior-scale
                       rank-1 term along each of the schema's exactly-flat
                       likelihood directions (`core.parameters.
                       flat_likelihood_directions`). It exists for those
                       directions specifically: along one, the likelihood ratio
                       is exactly 1, so a proposal of ANY size is accepted on the
                       prior ratio alone, whereas an affine-invariant move cannot
                       re-expand along a direction its ensemble has collapsed in.
                       On a schema with NO flat direction it degrades to a plain
                       small isotropic Gaussian, which is harmless but pointless,
                       so it warns.
      `gaussian`       a plain `diag((iso_scale * sigma_prior)^2)` Gaussian.

    Weights are eryn's relative move weights and are normalised by eryn itself.

    The spec is VALIDATED and the covariances are built BEFORE eryn is imported,
    so a bad `moves:` block raises the actual error in either conda env rather
    than a `ModuleNotFoundError` in the one without eryn (which is also the env
    the CPU test set runs in). `eryn_move_plan` is the testable half.
    """
    if not spec:
        return None
    plan = eryn_move_plan(spec, schema)

    from eryn.moves import GaussianMove, StretchMove

    out: list[tuple[Any, float]] = []
    for kind, weight, cov in plan:
        if kind == "stretch":
            out.append((StretchMove(), weight))
        else:
            # eryn's GaussianMove takes a per-branch mapping, not a bare array.
            out.append((GaussianMove({"model_0": cov}), weight))
    return out


def eryn_move_plan(
    spec: Any, schema: ParameterSchema
) -> list[tuple[str, float, np.ndarray | None]]:
    """`[(kind, weight, cov_or_None), ...]`: the eryn-free half of `build_eryn_moves`.

    Separated so the spec grammar and the proposal covariances can be tested
    without eryn installed. See `build_eryn_moves` for the grammar.
    """
    import warnings

    from ..core.parameters import flat_likelihood_directions, prior_sigmas

    if isinstance(spec, dict):
        spec = [spec]
    sig = prior_sigmas(schema)
    flats = flat_likelihood_directions(schema)

    out: list[tuple[str, float, np.ndarray | None]] = []
    for entry in spec:
        if not isinstance(entry, dict) or "kind" not in entry:
            raise ValueError(
                f"eryn move entry must be a mapping with a `kind`; got {entry!r}"
            )
        kind = str(entry["kind"])
        weight = float(entry.get("weight", 1.0))
        iso = float(entry.get("iso_scale", 0.05))
        if weight <= 0.0:
            raise ValueError(f"eryn move weight must be > 0; got {weight} in {entry!r}")
        if kind == "stretch":
            out.append((kind, weight, None))
            continue
        if kind not in ("gaussian", "gaussian_flat"):
            raise ValueError(
                f"unknown eryn move kind {kind!r}; known: "
                "'stretch', 'gaussian', 'gaussian_flat'"
            )
        if iso <= 0.0:
            raise ValueError(f"eryn move iso_scale must be > 0; got {iso} in {entry!r}")
        cov = np.diag((iso * sig) ** 2)
        if kind == "gaussian_flat":
            if not flats:
                warnings.warn(
                    "eryn moves: `gaussian_flat` was requested but this schema has "
                    "no exactly-flat likelihood direction (it is not "
                    "`per_link: spline_offsets`), so the move degrades to a small "
                    "isotropic Gaussian. Use `gaussian` if that is what you meant.",
                    stacklevel=3,
                )
            for _comp, v in flats:
                # The prior's MARGINAL spread along v, which is the distance the
                # chain has to cover there. NOT the conditional spread (a fraction
                # of it): the proposal should be able to reach the whole
                # marginal, and an over-large step along an exactly-flat
                # direction costs only the prior ratio.
                s_v = float(np.sqrt(np.sum((sig * v) ** 2)))
                cov = cov + (s_v ** 2) * np.outer(v, v)
        out.append((kind, weight, cov))
    return out


def _jsonable(v: Any) -> Any:
    """Best-effort JSON-safe scalar/list, for the `extras` provenance fields."""
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return repr(v)


def _describe_moves(moves: Any) -> Any:
    """A JSON-safe description of an eryn move set.

    eryn accepts either a list of moves or a list of `(move, weight)` pairs, and
    the move objects are not serialisable, so record their class names and any
    weights. `None` means "eryn's default", which is `StretchMove` alone; it is
    recorded as such rather than as null so a chain's `extras` says what ran.
    """
    if moves is None:
        return "eryn-default (StretchMove)"
    out = []
    for m in moves if isinstance(moves, (list, tuple)) else [moves]:
        if isinstance(m, (list, tuple)) and len(m) == 2:
            out.append([type(m[0]).__name__, float(m[1])])
        else:
            out.append([type(m).__name__, None])
    return out


def _integrated_autocorr_time(chain_sw: np.ndarray, c: float = 5.0) -> float:
    """Integrated autocorrelation time tau for an ensemble chain.

    `chain_sw` is (n_steps, n_walkers) for ONE parameter. Averages the per-walker
    autocorrelation functions (the emcee/Goodman-Weare recipe), then applies
    Sokal automatic windowing (window M = first lag with M >= c*tau_est). Returns
    tau >= 1; for an IID series tau -> 1, so ESS = N / tau -> N.
    """
    chain_sw = np.asarray(chain_sw, dtype=np.float64)
    n_steps, n_walkers = chain_sw.shape
    if n_steps < 4:
        return 1.0
    acf = np.zeros(n_steps)
    for w in range(n_walkers):
        acf += _autocorr_func_1d(chain_sw[:, w])
    acf /= n_walkers
    taus = 1.0 + 2.0 * np.cumsum(acf[1:])  # tau estimate as a function of window M
    taus = np.concatenate([[1.0], taus])
    window = np.arange(len(taus))
    sel = window >= c * taus
    m = int(np.argmax(sel)) if sel.any() else len(taus) - 1
    tau = float(taus[m])
    return max(tau, 1.0)


def run_eryn_mcmc(
    schema: ParameterSchema,
    log_likelihood: Callable[[Any, Any], Any],
    x_obs: np.ndarray,
    *,
    n_walkers: int = 32,
    n_steps: int = 5000,
    burn_in: int = 500,
    n_temps: int = 10,
    seed: int = 0,
    source_label: str = "wishart-mcmc",
    progress: bool = True,
    backend_path: str | Path | None = None,
    backend_compression: str | None = "gzip",
    tempering_kwargs: dict[str, Any] | None = None,
    moves: Any = None,
    init_theta: np.ndarray | None = None,
    init_scale: float | np.ndarray = 0.1,
    init_cov: np.ndarray | None = None,
    pad_batch: int = 128,
) -> PosteriorSamples:
    """Ensemble parallel-tempering MCMC via eryn, with vmapped JAX likelihood.

    `log_likelihood` must be a JAX-jittable single-eval closure
    `(theta, x_obs) -> scalar log L`: the one returned by
    `reference.wishart.build_reference_loglikelihood`.

    The runner builds `loglike_batch = jax.jit(jax.vmap(log_likelihood,
    in_axes=(0, None)))` and hands it to eryn with `vectorize=True`. Eryn
    1.x dispatches the flat (n_temps × n_walkers, ndim) batch per step,
    so we run the entire chain through one XLA-compiled kernel. The
    `x_obs` array is constant over the chain and bound through the
    closure's second axis.

    `backend_path` is OPT-IN (default `None` = eryn's in-memory backend). When
    given, eryn's full state goes to that HDF5 file: all `n_temps` chains,
    log-likelihood, log-prior, the ladder and the per-move bookkeeping. It is off
    by default because it is expensive (gigabytes per observation at the
    standard 12 x 128 x 10000 settings), so turn it on
    for a run you intend to interrogate deeply. Failing to create the file is
    logged and downgraded, never raised: a diagnostics file must not be able to
    kill a reference run.

    What IS standard, backend or not, is the PER-MOVE acceptance written into
    `extras` (and hence into `posterior_mcmc_obs<i>.npz`): `accept_moves` maps each
    eryn move key to its cold-chain, all-rung and per-rung acceptance, alongside
    `swap_accept_per_rung`. See `_eryn_sampler_diagnostics`.

    `tempering_kwargs` and `moves`
    ------------------------------
    Both default to None: `tempering_kwargs={"ntemps": n_temps}` and eryn's
    default move set (`StretchMove` alone). They exist because neither default
    suits this likelihood:

    * **the default temperature ladder is mis-specified by orders of magnitude,
      and no feasible `ntemps` fixes it.** The swap barrier
      `d(beta) * sd(logL)` must be O(1) between rungs.
      `eryn.moves.tempering.make_ladder` builds the ladder for
      `effective_ndim = theta_dim`, i.e. assuming `sd(logL) ~ sqrt(ndim/2)`
      (3.94 at theta 31), but the LIKELIHOOD's effective dimension is set by
      the DATA (coarse bins x 9 real numbers), so `sd(logL)` is far larger and
      grows towards the hot rungs: a unit-barrier ladder would need of order a
      thousand rungs, and the thermodynamic evidence suffers accordingly. Note
      also that eryn's `adaptation_lag` defaults to **10000**, so the adaptive
      ladder has barely started even in a 10000-step run.
    * **a flat likelihood direction needs a non-affine-invariant move.** Model B
      (`per_link: spline_offsets`) is exactly invariant under
      `mean(eps_n) -> +a` with a uniform `-a` shift of every knot `c_n`, one such
      direction per component. `StretchMove` is affine-invariant, so once the
      ensemble contracts along such a direction during burn-in it cannot
      re-expand. A `GaussianMove` carrying prior-scale steps along those
      directions fixes it, because along an exactly-flat direction the
      likelihood ratio is exactly 1 and a proposal of ANY size is accepted on the
      prior ratio alone.

    Passing `ntemps` inside `tempering_kwargs` is REFUSED rather than silently
    preferred over `n_temps`: two sources of truth for the rung count is how a
    run ends up not being the run its config describes.

    `init_theta` / `init_scale`
    ---------------------------
    `init_theta=None` (the default) starts from prior draws
    (`logprior.rvs(...)`). When given a `(theta_dim,)`
    vector, every walker on every rung starts at
    `N(init_theta, (init_scale * sigma_prior)^2)`, CLIPPED into each spec's
    support so no walker starts at `logprior = -inf`.

    This turns the chain into a posterior-characterisation run rather than a
    search, which is the right trade when the truth is known by construction
    (a simulation study on one designed observation) and the question is the
    SHAPE of the posterior, not whether the sampler can find it. Two things it
    costs, both real: a chain started at the truth cannot report that the
    posterior is multimodal elsewhere, and it cannot be used as evidence that
    the mode is unique. Do not start a search this way.

    Note the ensemble still has to EXPAND from `init_scale` to the posterior
    width, and along a direction the data does not constrain that is a factor
    `1/init_scale`. `StretchMove` expands geometrically, so this is fast, but
    it means `burn_in` must not be zero and the per-parameter width trace over
    burn-in is worth looking at.

    `pad_batch`
    -----------
    Rows per likelihood call are rounded UP to a multiple of this, and the
    answer sliced back. eryn hands us a batch whose row count wanders (it skips
    walkers outside the prior), and each distinct count is a separate XLA
    compilation that stays resident, which can exhaust memory on a long chain
    (see the comment at the call site). `0` or `1` disables it.
    """
    # eryn (1.2.5) calls NumPy 1.x names that NumPy 2.x deprecates or removes
    # (np.in1d inside the sampler, np.trapz inside the evidence utils).
    # Shim them before importing so the sampler can run.
    if not hasattr(np, "in1d"):
        np.in1d = np.isin
    if not hasattr(np, "trapz"):
        np.trapz = np.trapezoid

    import jax
    import jax.numpy as jnp
    from eryn.ensemble import EnsembleSampler
    from eryn.prior import ProbDistContainer

    ndim = schema.theta_dim

    # One scalar distribution per slot, honouring each spec's ACTUAL prior kind
    # (uniform box, or truncated Gaussian for a `prior="normal"` spec).
    logprior = ProbDistContainer(_eryn_prior_dists(schema))

    rng = np.random.default_rng(seed)
    if init_theta is None:
        p0 = logprior.rvs(size=(n_temps, n_walkers))
    else:
        from ..core.parameters import prior_sigmas

        theta0 = np.asarray(init_theta, dtype=np.float64).reshape(-1)
        if theta0.shape[0] != ndim:
            raise ValueError(
                f"init_theta has {theta0.shape[0]} entries but the schema has "
                f"{ndim}; a mismatched start vector would silently misalign "
                "every walker."
            )
        if init_cov is not None:
            # A FULL start covariance. `init_scale` builds
            # an ISOTROPIC ball in units of the prior sd, which is the wrong
            # shape whenever the posterior is anisotropic or correlated: the
            # ensemble then has to both contract (in the measured directions) and
            # EXPAND (in the unmeasured ones), and an affine-invariant move
            # cannot re-expand once it has contracted. Handing the Laplace
            # covariance of the Fisher matrix instead starts the ensemble at the
            # right shape, so `StretchMove` has nothing to re-learn. `None` (the
            # default) keeps the isotropic ball.
            cov = np.asarray(init_cov, dtype=np.float64)
            if cov.shape != (ndim, ndim):
                raise ValueError(
                    f"init_cov must be ({ndim}, {ndim}); got {cov.shape}"
                )
            cov = 0.5 * (cov + cov.T)
            w, V = np.linalg.eigh(cov)
            if w.min() <= 0.0:
                # A Fisher-derived covariance can be indefinite at the 1e-16
                # level; floor rather than refuse, and say by how much.
                _logger.warning(
                    "run_eryn_mcmc: init_cov has %d non-positive eigenvalues "
                    "(min %.3e, max %.3e); flooring them at 1e-12 of the max.",
                    int((w <= 0).sum()), float(w.min()), float(w.max()),
                )
                w = np.clip(w, 1e-12 * float(w.max()), None)
            A = V * np.sqrt(w)[None, :]
            p0 = theta0[None, None, :] + rng.standard_normal(
                (n_temps, n_walkers, ndim)
            ) @ A.T
        else:
            # `init_scale` may be a scalar (isotropic) or a
            # (theta_dim,) vector of per-parameter scales, both in units of each
            # parameter's own prior sd.
            iscale = np.asarray(init_scale, dtype=np.float64).reshape(-1)
            if iscale.size not in (1, ndim):
                raise ValueError(
                    f"init_scale must be a scalar or have {ndim} entries; got "
                    f"{iscale.size}"
                )
            if not np.all(iscale > 0.0):
                raise ValueError(f"init_scale must be > 0; got {init_scale}")
            step = iscale * prior_sigmas(schema)
            p0 = theta0[None, None, :] + step[None, None, :] * rng.standard_normal(
                (n_temps, n_walkers, ndim)
            )
        # Clip INTO the support, not onto it: eryn's uniform prior returns -inf
        # at the closed bound for some dists, and a walker pinned exactly on a
        # truncation edge is a dead walker for the whole chain.
        lo = np.array([s.low for s in schema.specs], dtype=np.float64)
        hi = np.array([s.high for s in schema.specs], dtype=np.float64)
        pad = 1e-6 * (hi - lo)
        p0 = np.clip(p0, lo + pad, hi - pad)
        n_clipped = int(np.sum((p0 <= lo + 2 * pad) | (p0 >= hi - 2 * pad)))
        if n_clipped:
            _logger.warning(
                "run_eryn_mcmc: %d of %d initial coordinates were clipped onto "
                "a prior bound; init_theta may sit near the edge of the box.",
                n_clipped, p0.size,
            )

    loglike_batch = jax.jit(jax.vmap(log_likelihood, in_axes=(0, None)))
    x_obs_j = jnp.asarray(x_obs)

    # --- batch-shape bucketing ----------------------------------------------
    # eryn with `vectorize=True` does NOT hand us a constant batch: it evaluates
    # only the walkers of the current half whose PRIOR is finite, so the row
    # count wanders with the proposal acceptance. Every distinct row count is a
    # new shape, hence a new XLA compilation and a new resident executable, for
    # the whole length of the chain.
    #
    # On a long chain those resident executables can exhaust memory (`LLVM
    # compilation error: Cannot allocate memory`). It is not a leak in the usual
    # sense: it is tens of large fused CPU kernels, each compiled and kept.
    #
    # Rounding the row count up to a multiple of `pad_batch` and slicing the
    # answer back caps the number of distinct shapes at
    # `ceil(max_rows / pad_batch)` (12 at the default 128 for a 12 x 256
    # ladder, whose half-steps evaluate at most 12 x 128 = 1536 rows) for a
    # padding waste of at most `pad_batch - 1` rows. Padding rows are
    # copies of row 0, so they are always inside the prior and can never
    # introduce a non-finite value into the batch.
    #
    # `pad_batch=0` (or 1) disables the padding. Results are unchanged to
    # float64 rounding rather than bitwise: `vmap` maps rows independently and
    # the padded rows are sliced off, but XLA is free to vectorise a
    # differently-shaped batch differently.
    pad = int(pad_batch)

    def vector_loglike(theta_arr):
        t = np.asarray(theta_arr)
        n = int(t.shape[0])
        if pad > 1 and n > 0 and n % pad:
            m = ((n // pad) + 1) * pad
            t = np.concatenate([t, np.repeat(t[:1], m - n, axis=0)], axis=0)
            return np.asarray(loglike_batch(jnp.asarray(t), x_obs_j))[:n]
        return np.asarray(loglike_batch(jnp.asarray(t), x_obs_j))

    # --- persistent backend, OPT-IN ------------------------------------------
    # Eryn keeps the full state in the backend: all `n_temps` chains (not just the
    # cold one flattened below), log-likelihood, log-prior, the ladder and the
    # per-move acceptance bookkeeping. Persisting it costs gigabytes per
    # observation at the standard 12 x 128 x 10000 settings, so it is off unless
    # `eryn.save_backend` asks for it. The per-move acceptance, which is the part
    # worth having on every run, is harvested from the live sampler below instead
    # and costs nothing.
    #
    # `EnsembleSampler` resolves `backend`: None -> in-memory `Backend()`, a str
    # -> `HDFBackend(str)`, otherwise the object as given (`eryn/ensemble.py`).
    # So never pass `""` for "no file": it builds `HDFBackend("")`, which works
    # only because eryn touches the file lazily and is one h5py call away from
    # writing to a path named "".
    backend = None
    if backend_path:
        backend = _make_hdf_backend(backend_path, compression=backend_compression)
    # `ntemps` comes from `n_temps` and from nowhere else; see the docstring.
    extra_tk = dict(tempering_kwargs or {})
    # A hand-specified ladder arrives from YAML as a LIST, and eryn indexes it as
    # `betas[:, None]` inside `TemperatureControl`, which raises
    # `TypeError: list indices must be integers or slices, not tuple` before
    # step 1. Converting here rather than at every call site: a ladder is the
    # single most likely thing to be typed into a config by hand.
    if isinstance(extra_tk.get("betas"), (list, tuple)):
        extra_tk["betas"] = np.asarray(extra_tk["betas"], dtype=np.float64)
    if "ntemps" in extra_tk:
        raise ValueError(
            "run_eryn_mcmc: do not put `ntemps` in `tempering_kwargs`; it is "
            f"already the `n_temps` argument (= {n_temps}). Two sources of truth "
            "for the rung count is how a run ends up not being the run its "
            "config describes."
        )
    tk = {"ntemps": n_temps, **extra_tk}
    sampler_kwargs: dict[str, Any] = dict(tempering_kwargs=tk, vectorize=True)
    if moves is not None:
        sampler_kwargs["moves"] = moves
    sampler = EnsembleSampler(
        n_walkers, ndim, vector_loglike, logprior,
        backend=backend if backend is not None else None,
        **sampler_kwargs,
    )
    sampler.run_mcmc(p0, n_steps, burn=burn_in, progress=progress)
    chain = sampler.get_chain()["model_0"][:, 0, :, 0, :]   # (n_kept, n_walkers, ndim)
    theta = chain.reshape(-1, ndim)
    n_total = int(theta.shape[0])

    # Effective sample size: the chain is autocorrelated, so the raw count
    # overstates independence. Estimate tau per parameter from the cold
    # (n_steps, n_walkers) chain (BEFORE flattening, so walker-interleaving does
    # not corrupt the autocorrelation), take the worst (largest) tau, and report
    # ESS = n_total / tau. Downstream comparisons (e.g. the agreement-test C2ST)
    # cap their sample size at ESS so autocorrelated draws are not treated as IID.
    try:
        tau_max = max(
            _integrated_autocorr_time(chain[:, :, d]) for d in range(ndim)
        )
        ess = float(n_total / tau_max) if tau_max > 0 else float(n_total)
    except Exception:  # noqa: BLE001 — diagnostics must never break sampling
        tau_max, ess = float("nan"), float(n_total)

    extras: dict[str, Any] = {
        "n_walkers": int(n_walkers),
        "n_steps": int(n_steps),
        "burn_in": int(burn_in),
        "n_temps": int(n_temps),
        "n_total": n_total,
        "tau_max": float(tau_max),
        "ess": float(ess),
        # PERSISTED so a chain is self-describing: the ladder controls and the
        # move set are the two things most likely to differ between reruns, and
        # `swap_accept_per_rung` below is uninterpretable without them.
        "tempering_kwargs": {k: _jsonable(v) for k, v in tk.items()},
        "moves": _describe_moves(moves),
    }
    extras.update(_eryn_sampler_diagnostics(sampler))
    extras.update(_thermodynamic_log_evidence(sampler, n_temps))
    extras.update(_convergence_gate(n_steps, tau_max, ess))
    if backend_path:
        extras["backend_path"] = str(backend_path)
        try:
            extras["backend_bytes"] = int(Path(backend_path).stat().st_size)
        except OSError:
            pass
    return PosteriorSamples(
        theta=theta.astype(np.float32), schema=schema, source=source_label,
        extras=extras,
    )


#: Convergence gate thresholds. A reference chain that fails these is not
#: evidence, and it must not contribute to an aggregate silently.
#:
#: Chains at identical settings can differ by an order of magnitude in
#: `tau_max`, and a chain only tens of autocorrelation times long does not have
#: the near-independent draws a C2ST at n_samples 10000 assumes; without a gate
#: nothing in the pipeline would say so.
GATE_MIN_TAU_RATIO: float = 50.0     # n_steps / tau_max
GATE_MIN_ESS: float = 20_000.0       # >= 2x the largest consumer (C2ST at 10000)


def _convergence_gate(
    n_steps: int, tau_max: float, ess: float,
    *, min_tau_ratio: float = GATE_MIN_TAU_RATIO, min_ess: float = GATE_MIN_ESS,
) -> dict[str, Any]:
    """Verdict on whether this chain may be used as a reference.

    Returns `converged` plus the two ratios it rests on, so a reader of the npz
    can see WHY a chain was accepted or rejected without re-deriving it.
    """
    ratio = float(n_steps / tau_max) if (tau_max and np.isfinite(tau_max) and tau_max > 0) else float("nan")
    reasons: list[str] = []
    if not np.isfinite(ratio):
        reasons.append("tau_max could not be estimated")
    elif ratio < min_tau_ratio:
        reasons.append(
            f"only {ratio:.1f} autocorrelation times of chain "
            f"(n_steps/tau_max), need >= {min_tau_ratio:.0f}"
        )
    if not np.isfinite(ess) or ess < min_ess:
        reasons.append(f"ESS {ess:.0f} < {min_ess:.0f}")
    return {
        "gate_tau_ratio": ratio,
        "gate_min_tau_ratio": float(min_tau_ratio),
        "gate_min_ess": float(min_ess),
        "converged": not reasons,
        "gate_reasons": reasons,
    }


def _thermodynamic_log_evidence(sampler: Any, n_temps: int) -> dict[str, Any]:
    """log Z by thermodynamic integration over the temperature ladder.

    Free: the ladder is already being run for mixing, and eryn's own evidence
    utilities are already imported (the `np.trapz` shim at the top of
    `run_eryn_mcmc` exists for them). It gives the importance-sampling log Z
    something INDEPENDENT to be checked against, which turns "IS recovered the
    evidence" from an assertion into a measurement.

    Reported with its own caveat rather than as a number to trust blindly: TI on
    a finite, log-spaced ladder is biased, and the bias grows as the ladder
    thins. `n_temps` is recorded alongside so a reader can weigh it. Never
    raises: a failed evidence estimate must not take a reference run down.
    """
    out: dict[str, Any] = {"logz_ti": float("nan"), "logz_ti_err": float("nan"),
                           "logz_ti_n_temps": int(n_temps)}
    if int(n_temps) < 2:
        out["logz_ti_note"] = "single temperature: thermodynamic integration needs a ladder"
        return out
    try:
        betas = np.asarray(sampler.get_betas(), dtype=np.float64)
        if betas.ndim > 1:
            betas = betas[-1]
        # (n_kept, n_temps, n_walkers) cold-model log-likelihoods.
        logl = np.asarray(sampler.get_log_like())
        while logl.ndim > 3:
            logl = logl[..., 0]
        if logl.ndim != 3 or logl.shape[1] != betas.shape[0]:
            out["logz_ti_note"] = (
                f"unexpected log-like shape {logl.shape} against {betas.shape[0]} betas"
            )
            return out
        mean_logl = np.nanmean(logl, axis=(0, 2))            # <logL>_beta
        order = np.argsort(betas)                            # ascending beta
        b, m = betas[order], mean_logl[order]
        good = np.isfinite(b) & np.isfinite(m)
        b, m = b[good], m[good]
        if b.size < 2:
            out["logz_ti_note"] = "too few usable temperature rungs"
            return out
        logz = float(np.trapezoid(m, b) if hasattr(np, "trapezoid") else np.trapz(m, b))
        # Ladder-resolution error proxy: redo the integral on every OTHER rung
        # and report the difference. If halving the ladder moves log Z by more
        # than a few tenths of a nat, the ladder is the limiting factor.
        if b.size >= 4:
            b2, m2 = b[::2], m[::2]
            logz2 = float(np.trapezoid(m2, b2) if hasattr(np, "trapezoid") else np.trapz(m2, b2))
            out["logz_ti_err"] = abs(logz - logz2)
        out["logz_ti"] = logz
        out["logz_ti_betas"] = [float(x) for x in b]
    except Exception as e:  # noqa: BLE001 — never break a reference run
        out["logz_ti_note"] = f"{type(e).__name__}: {e}"
    return out


def _make_hdf_backend(path, *, compression: str | None = "gzip"):
    """`HDFBackend` at `path`, or `None` if it cannot be created.

    Never raises: a reference-posterior run must not die because a diagnostics
    file could not be opened. On failure the sampler falls back to eryn's
    in-memory backend and the run proceeds without a file.
    """
    from pathlib import Path as _P

    try:
        from eryn.backends import HDFBackend

        p = _P(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # A stale file from a killed run would make eryn append to a chain with a
        # different shape, so start clean. The caller's skip-if-exists resume gate
        # decides whether we get here at all.
        if p.exists():
            p.unlink()
        kw = {}
        if compression:
            kw = {"compression": compression, "compression_opts": 4}
        return HDFBackend(str(p), **kw)
    except Exception as exc:  # noqa: BLE001 — diagnostics must never break sampling
        print(f"[eryn] could not create HDF backend at {path} "
              f"({type(exc).__name__}: {exc}); falling back to the in-memory "
              "backend, so only the flattened cold chain will be kept",
              flush=True)
        return None


def _eryn_sampler_diagnostics(sampler) -> dict:
    """PER-MOVE acceptance (and swap acceptance) off the live `EnsembleSampler`.

    STANDARD for every run: written into `PosteriorSamples.extras` and hence
    into `posterior_mcmc_obs<i>.npz`.

    **Per move, not global.** `sampler.acceptance_fraction` is
    `backend.accepted / iteration` aggregated over every move the ladder ran, so a
    healthy-looking 0.44 can hide a stretch move at 0.6 and a differential-evolution
    move that never lands. Eryn already tracks each move separately:
    `sampler.all_moves` is `{"<ClassName>_<i>": move}` and every move carries
    `acceptance_fraction = accepted / num_proposals` with shape
    `(n_temps, n_walkers)` (`eryn/moves/move.py:419`). `track_moves` defaults to
    True, so this needs no sampler configuration.

    Recorded per move key:
      `cold`      acceptance averaged over the cold-chain walkers, which is the
                  rung the flattened posterior actually comes from;
      `all`       averaged over every rung and walker;
      `per_temp`  the `n_temps` rung means, so a dead rung is visible.

    Plus `swap_accept_per_rung` (`swaps_accepted / (iteration * n_walkers)`, the
    between-rung exchange rate that decides whether tempering is doing anything)
    and the single global number under `accept_global_mean` for continuity with
    older runs.

    Everything is individually wrapped: a diagnostics field missing on some other
    eryn version must not take a reference run down.
    """
    out: dict[str, Any] = {}

    # --- the headline: per-move acceptance ----------------------------------
    moves: dict[str, Any] = {}
    try:
        all_moves = dict(getattr(sampler, "all_moves", {}) or {})
        for key, mv in all_moves.items():
            try:
                npr = int(getattr(mv, "num_proposals", 0) or 0)
                if npr <= 0:
                    # A move with zero proposals (weight 0, or never scheduled)
                    # would divide by zero in eryn's property; record it as such
                    # rather than storing a nan that reads like a failure.
                    moves[key] = {"num_proposals": 0}
                    continue
                af = np.asarray(mv.acceptance_fraction, dtype=np.float64)
                af = np.atleast_2d(af)
                moves[key] = {
                    "cold": float(af[0].mean()),
                    "all": float(af.mean()),
                    "per_temp": [float(v) for v in af.mean(axis=1)],
                    "num_proposals": npr,
                }
            except Exception:  # noqa: BLE001 — one bad move must not lose the rest
                continue
    except Exception:  # noqa: BLE001
        pass
    if moves:
        out["accept_moves"] = moves
        out["move_keys"] = sorted(moves)

    # --- between-rung swaps -------------------------------------------------
    try:
        sw = np.asarray(sampler.swap_acceptance_fraction, dtype=np.float64)
        out["swap_accept_per_rung"] = [float(v) for v in np.atleast_1d(sw).ravel()]
        out["swap_accept_mean"] = float(np.nanmean(sw))
    except Exception:  # noqa: BLE001
        pass

    # --- the aggregate, kept for continuity with older chains ---------------
    try:
        af = np.asarray(sampler.acceptance_fraction, dtype=np.float64)
        af = np.atleast_2d(af)
        out["accept_global_mean"] = float(af.mean())
        out["accept_global_cold_mean"] = float(af[0].mean())
        out["accept_global_per_temp"] = [float(v) for v in af.mean(axis=1)]
    except Exception:  # noqa: BLE001
        pass

    try:
        betas = np.asarray(sampler.get_betas(), dtype=np.float64)
        out["betas_final"] = [float(v) for v in np.atleast_1d(betas[-1]).ravel()]
    except Exception:  # noqa: BLE001
        pass

    # --- per-rung logL spread, and the swap barrier it implies ---------------
    # `swap_accept_per_rung` says the ladder failed; these
    # say WHY, and are the only fields that let a reader check the ladder
    # against the O(1) criterion rather than take it on trust. The barrier
    # between rungs r and r+1 is `|beta_r - beta_{r+1}| * sd(logL)` at the
    # colder rung: it must be O(1) for exchanges to happen, and eryn's own
    # `make_ladder` sizes the ladder assuming `sd(logL) ~ sqrt(theta_dim/2)`,
    # which is far too small here because the likelihood's effective
    # dimension is set by the DATA, not by theta.
    try:
        ll = np.asarray(sampler.get_log_like(), dtype=np.float64)  # (steps, temps, walkers)
        if ll.ndim == 3:
            sd = ll.std(axis=(0, 2))
            out["logl_sd_per_rung"] = [float(v) for v in sd]
            out["logl_mean_per_rung"] = [float(v) for v in ll.mean(axis=(0, 2))]
            b = np.asarray(out.get("betas_final", []), dtype=np.float64)
            if b.size == sd.size and b.size > 1:
                out["swap_barrier_per_rung"] = [
                    float(abs(b[i] - b[i + 1]) * sd[i]) for i in range(b.size - 1)
                ]
    except Exception:  # noqa: BLE001
        pass
    return out


def run_dynesty_ns(
    schema: ParameterSchema,
    log_likelihood: Callable[[Any, Any], Any],
    x_obs: np.ndarray,
    *,
    n_live: int = 500,
    dlogz: float = 0.1,
    max_iter: int | None = None,
    seed: int = 0,
    source_label: str = "wishart-ns",
) -> PosteriorSamples:
    """Dynesty nested sampling on the same JAX loglikelihood.

    dynesty calls the loglikelihood one theta at a time, so we wrap it in
    a thin `jax.jit` (no vmap) and bind `x_obs` through the closure.
    Kept from earlier attempts; no current pipeline calls it.
    """
    try:
        from dynesty import NestedSampler
        from dynesty.utils import resample_equal
    except ImportError as e:
        raise ImportError(
            "dynesty not installed — `pip install dynesty` in the backgrounds env."
        ) from e

    import jax
    import jax.numpy as jnp

    ndim = schema.theta_dim

    def prior_transform(u):
        # Inverse-CDF per spec, NOT the affine box map: a `prior="normal"` slot
        # must come out Gaussian, not uniform over its truncation range.
        return unit_cube_to_theta(schema, np.asarray(u))

    rng = np.random.default_rng(seed)

    loglike_jit = jax.jit(log_likelihood)
    x_obs_j = jnp.asarray(x_obs)

    def loglike_np(theta):
        return float(loglike_jit(jnp.asarray(theta), x_obs_j))

    sampler = NestedSampler(loglike_np, prior_transform, ndim, nlive=n_live, rstate=rng)
    sampler.run_nested(dlogz=dlogz, maxiter=max_iter)
    res = sampler.results

    equal_samples = resample_equal(res.samples, np.exp(res.logwt - res.logz[-1]))
    return PosteriorSamples(
        theta=equal_samples.astype(np.float32),
        schema=schema,
        source=source_label,
        log_weights=None,
        extras={"logz": float(res.logz[-1]), "n_live": int(n_live)},
    )
