"""PAUSED (2026-11-06): post-hoc prior narrowing by simformer interval guidance (Sec
III); last used by a small test on run57 (2026-09-26); known issues: see
DEPRECATED.md (compile cost per chunk); resume: cluster/submit_prior_guidance_sec3.sh
is ready and was never submitted. See DEPRECATED.md.

Post-hoc prior narrowing by the simformer's own interval guidance.

Additive: nothing here runs unless a caller asks for it, and no existing
sampling path changes.

THE PROBLEM
-----------
A network is amortised over the TRAINING prior `pi`. After training we want the
posterior under a NARROWER prior `pi_new` (the physical statement being that a
flight instrument carries calibration constraints the training prior
deliberately did not assume). When `pi_new` is the TRUNCATION of `pi` to a box,

    p_new(theta | x)  prop  p_old(theta | x) * 1[theta in box]

exactly, because the prior ratio is `1[box] / Z` and cancels everywhere inside.
So there are two ways to get it and this module runs BOTH.

1. **Rejection.** Draw from the unguided posterior, keep what lands in the box.
   EXACT (up to the network's own error), free, and it needs no likelihood and
   no density. This is the ground truth and it must always be shown.
2. **Interval guidance** (simformer arXiv:2404.09636 section 3.4). Add
   `grad_x log sigma(-s(t) c(x))` to the score at the Tweedie point, one term
   per bound. APPROXIMATE. Its whole value is variance reduction in the regime
   where rejection's acceptance collapses, which is what narrowing many
   directions at once does (the prior-only acceptance is the product of the
   retained-mass fractions, reported as `prior_acceptance`).

So this module measures guidance AGAINST rejection while rejection still works,
and reports the acceptance rate at which it stops working.

WHAT AN INTERVAL DOES TO A NON-UNIFORM PRIOR, stated because it is easy to get
wrong: a `normal` prior is a TRUNCATED normal (the per-link contrasts carry
one), and an interval constraint truncates it further. It does NOT give a
narrower Gaussian. That is the right reading of a calibration bound
("|contrast| < X") and it is the only thing this mechanism can express; a
genuinely tighter Gaussian would need a quadratic tilt, which is a different
constraint function.

THREE DRAW SETS, and why the third one exists
---------------------------------------------
`guidance_report` produces:

* `production`: the unguided posterior through the PRODUCTION sampler
  (`sampling.sample_posterior` with the checkpoint's configured method).
  Rejection runs on this, because this is the distribution every unguided
  result is drawn from.
* `euler_control`: the unguided posterior through the IDENTICAL Euler-Maruyama
  map guidance uses, obtained by running the same `generalized_guidance` path
  with an all-False constraint mask. Not decoration: `generalized_guidance` is a
  hand-rolled fixed-grid Euler-Maruyama scan, NOT the production solver, so
  without this control a guided-vs-unguided difference mixes the constraint
  force with a solver change. With `a`/`b` finite the constraint's gradient is
  exactly zero under an all-False mask, so this is the same map with the force
  switched off and nothing else.
* `guided`: interval guidance.

The comparison then reads guided vs REJECTION (is guidance right?) and
euler_control vs production (did the solver swap matter?), each with the C2ST's
own null from `sample_compare.c2st_panel`.

NUMERICS
--------
* `a` and `b` must be `(n_nodes, 1)`, NOT `(n_nodes,)`. `log_step_fn` reshapes
  `x` to `(n_nodes, 1)` and `(n_nodes, 1) - (n_nodes,)` broadcasts to
  `(n_nodes, n_nodes)`: a silent outer product whose row sums are not the
  constraint
  (`test_bounds_must_be_column_shaped_or_the_force_is_an_outer_product`).
* the unconstrained slots carry FINITE sentinels (`_SENTINEL = 1e3` latent
  units, ~600 half-widths of a z-scored uniform prior box, sqrt(3)), and the
  reason is NOT numerical through `log_step_fn`: `+-inf` and `+-1e3` give
  identical values AND gradients there, inside and far outside the box
  (`test_a_finite_sentinel_is_equivalent_to_infinity`, at `scale` 3 and 1e8),
  because `jax.nn.log_sigmoid` is stable at `+inf` and the masked rows come out
  exactly 0 rather than `0 * inf`. What the finite value buys is safety outside
  `log_step_fn`: any arithmetic on the array (a difference, a mean) NaNs on an
  infinity, and so can the other `get_constraint_fn` families (`linear`,
  `polytope`), which multiply their arguments into the state (`x * a`,
  `x @ A.T`).
* the FORCE MAGNITUDE is large and self-limiting, and both halves matter. The
  raw constraint gradient on a violating coordinate is `scale` itself, i.e.
  **1e8** in latent units at `sigma_min = 1e-4`. It does not blow up because
  the reverse drift multiplies it by
  `g(t)^2 = 2 sigma(t)^2 log(sigma_max/sigma_min)` while
  `scaling_fn(t) = 1/sigma(t)^2`, so the product is the CONSTANT
  `2 log(sigma_max/sigma_min)` (23.03 at `sigma_max/sigma_min = 1e5`) at every
  t (`test_the_raw_constraint_gradient_is_scale_and_the_vesde_cancels_it`). A
  violating coordinate is therefore pushed 23.03 * dt latent units per step
  (0.115 at `num_steps = 200`, against a prior box half-width of ~1.7), which is
  why `default_scaling_fn_bias` is left at 0. On an SDE where that cancellation
  does not hold, the bias is the knob that restores it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..core.contracts import ModelCheckpoint, PosteriorSamples

#: Finite stand-in for "no bound here", in latent units (~600 prior-box
#: half-widths out). Equivalent to `+-inf` through `log_step_fn`, and kept
#: finite because any arithmetic on the array, and the `linear` / `polytope`
#: constraint families, can NaN on an infinity. See NUMERICS.
_SENTINEL: float = 1.0e3

#: `resampling_steps` for the guided path. models.py defaults it to 0; the
#: simformer's own `example/2_two_moons_example.ipynb` uses 5, and each round
#: costs ONE extra network evaluation (the re-noise is pure SDE algebra), so the
#: guided draw is `1 + r` = 6x an unguided UNCACHED one at this value.
#: Overridable everywhere.
DEFAULT_GUIDANCE_RESAMPLING: int = 5

#: Draws per guided solver call, when the caller does not say.
#:
#: NOT the checkpoint's `SamplerConfig.batch_size`, and the REASON is
#: device-independent while the NUMBER is not. `generalized_guidance` is a
#: `jax.lax.scan` over a `jax.vmap` of the whole joint vector (theta plus every
#: data node, e.g. 24 + 9 x 512 = 4632 nodes) and cannot use the data-embedder
#: cache, so every draw in the batch carries its own full embedder activations
#: at every step: a materially heavier per-draw footprint than the cached
#: production path the configured batch size is tuned for. Inheriting it is
#: therefore the wrong default whatever the device.
#:
#: 64 IS A CONSERVATIVE GUESS, NOT A MEASUREMENT, sized for a small CPU memory
#: budget; it says nothing about a large GPU, where a far larger batch is very
#: likely fine and worth having. So: measure it on the target device and pass
#: `sampling_batch_size` / `--batch-size`. The default only exists so that a
#: first run does not die on an inherited number that was tuned for a different
#: memory profile.
DEFAULT_GUIDANCE_BATCH: int = 64


# ---------------------------------------------------------------------------
# The narrowed box
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NarrowedBox:
    """A sub-box of the training prior, in every coordinate the samplers need.

    `lo_full` / `hi_full` are PHYSICAL and cover all `theta_dim` parameters
    (training bounds where nothing was narrowed), which is what rejection tests
    against. `a_latent` / `b_latent` are `(n_nodes, 1)` in the network's
    internal coordinate and are what the constraint function consumes.
    """

    names: tuple[str, ...]              # the narrowed parameters, config order
    idx: tuple[int, ...]                # their schema indices
    lo_full: np.ndarray                 # (theta_dim,) physical
    hi_full: np.ndarray                 # (theta_dim,) physical
    constraint_mask: np.ndarray         # (n_nodes,) bool, True on narrowed theta
    a_latent: np.ndarray                # (n_nodes, 1) float32
    b_latent: np.ndarray                # (n_nodes, 1) float32
    retained_mass: np.ndarray           # (len(idx),) per-parameter prior mass
    prior_acceptance: float             # prod(retained_mass)
    theta_dim: int
    n_nodes: int

    def describe(self) -> str:
        lines = [
            f"narrowed {len(self.idx)} of {self.theta_dim} parameters; "
            f"prior-only acceptance {self.prior_acceptance:.3e}"
        ]
        for k, (n, j) in enumerate(zip(self.names, self.idx)):
            lines.append(
                f"  {n:<20s} [{self.lo_full[j]:+.5g}, {self.hi_full[j]:+.5g}]"
                f"   retains {self.retained_mass[k]:.4f} of the prior"
            )
        return "\n".join(lines)

    def inside(self, theta_physical: np.ndarray) -> np.ndarray:
        """`(N,)` bool: which PHYSICAL draws lie in the narrowed box.

        Tested on every parameter, not only the narrowed ones, so a draw the
        network put outside its own TRAINING prior is rejected too: that is
        part of what "the exact truncated posterior" means, and railing
        posteriors do produce such draws.
        """
        th = np.atleast_2d(np.asarray(theta_physical, dtype=np.float64))
        return np.all((th >= self.lo_full) & (th <= self.hi_full), axis=1)


def _retained_prior_mass(spec: Any, lo: float, hi: float) -> float:
    """Fraction of `spec`'s prior mass inside `[lo, hi]`.

    Handled per prior kind because the answer is not the width ratio for a
    normal, and this number is the honest prediction of rejection's acceptance
    rate BEFORE the likelihood is folded in (`core/priors.py` is the authority
    on the three kinds).
    """
    kind = str(getattr(spec, "prior", "uniform"))
    LO, HI = float(spec.low), float(spec.high)
    if kind in ("uniform", "log_uniform"):
        return float((hi - lo) / (HI - LO))
    if kind == "normal":
        from ..core.priors import _normal_cdf

        loc, scale = float(spec.loc), float(spec.scale)
        num = float(_normal_cdf((hi - loc) / scale) - _normal_cdf((lo - loc) / scale))
        den = float(_normal_cdf((HI - loc) / scale) - _normal_cdf((LO - loc) / scale))
        return num / max(den, 1e-300)
    raise ValueError(
        f"unknown prior kind {kind!r} on {spec.name!r}; extend "
        "`_retained_prior_mass` before narrowing it."
    )


def resolve_narrowed_box(
    ckpt: ModelCheckpoint, bounds: dict[str, Sequence[float]]
) -> NarrowedBox:
    """Turn `{parameter name: [lo, hi]}` in PHYSICAL units into a `NarrowedBox`.

    Physical units on purpose: a calibration constraint is a statement about
    `c_oms_3`, not about a z-score. The mapping to the network's coordinate is
    `physical -> schema.normalize (iff preprocessing.normalize_params) ->
    ckpt.z_score`, both strictly increasing affine maps, so `lo -> a` and
    `hi -> b` keep their order. This is the trap `guided_flow._prior_box_latent`
    exists to handle and it is the same one here.

    REFUSES A WIDENING. `[lo, hi]` must sit inside the training bounds: guidance
    cannot create posterior mass in a region the network never saw, and a
    "narrowing" that leaks outside would silently be scored against a rejection
    baseline that can never accept there.
    """
    from .log_prob import _full_node_id, _params_are_normalized

    schema = ckpt.simulation_metadata.schema
    theta_dim = int(schema.theta_dim)
    node_id = np.asarray(_full_node_id(ckpt))
    n_nodes = int(node_id.shape[0])

    lo_full, hi_full = (np.asarray(a, dtype=np.float64) for a in schema.prior_low_high())
    lo_full, hi_full = lo_full.copy(), hi_full.copy()

    if not bounds:
        raise ValueError(
            "no narrowed parameters given. An empty box is not a prior change; "
            "run the plain sampler instead."
        )

    names: list[str] = []
    idx: list[int] = []
    mass: list[float] = []
    for name, pair in bounds.items():
        try:
            j = schema.index_of(str(name))
        except KeyError:
            raise ValueError(
                f"{name!r} is not a parameter of this checkpoint's schema. "
                f"Available: {', '.join(schema.names)}"
            ) from None
        vals = [float(v) for v in pair]
        if len(vals) != 2:
            raise ValueError(f"{name!r}: expected [lo, hi], got {pair!r}")
        lo, hi = vals
        spec = schema.specs[j]
        if not (lo < hi):
            raise ValueError(f"{name!r}: need lo < hi, got [{lo}, {hi}]")
        if lo < float(spec.low) - 1e-12 or hi > float(spec.high) + 1e-12:
            raise ValueError(
                f"{name!r}: [{lo}, {hi}] is not inside the TRAINING prior "
                f"[{spec.low}, {spec.high}]. Guidance can only narrow: the "
                "network was never shown the outside, and rejection could never "
                "accept there, so a widening has no reference to be scored "
                "against."
            )
        if j in idx:
            raise ValueError(f"{name!r} narrowed twice.")
        names.append(str(name))
        idx.append(j)
        mass.append(_retained_prior_mass(spec, lo, hi))
        lo_full[j], hi_full[j] = lo, hi

    # --- physical -> latent, exactly as the sampler's inverse does it --------
    if _params_are_normalized(ckpt):
        a_theta = np.asarray(schema.normalize(lo_full))
        b_theta = np.asarray(schema.normalize(hi_full))
    else:
        a_theta, b_theta = lo_full.copy(), hi_full.copy()
    z = ckpt.z_score
    tid = node_id[:theta_dim]
    mu = np.asarray(z.mean).reshape(-1)[tid]
    sd = np.asarray(z.std).reshape(-1)[tid]
    sd = np.maximum(sd, float(getattr(z, "min_std", 0.0) or 0.0))
    a_theta = (a_theta - mu) / sd
    b_theta = (b_theta - mu) / sd

    # Full-length, with FINITE sentinels off the constrained set (see NUMERICS).
    a = np.full(n_nodes, -_SENTINEL, dtype=np.float32)
    b = np.full(n_nodes, +_SENTINEL, dtype=np.float32)
    cmask = np.zeros(n_nodes, dtype=bool)
    for j in idx:
        a[j] = np.float32(a_theta[j])
        b[j] = np.float32(b_theta[j])
        cmask[j] = True

    order = np.argsort(idx)
    return NarrowedBox(
        names=tuple(names[k] for k in order),
        idx=tuple(int(idx[k]) for k in order),
        lo_full=lo_full, hi_full=hi_full,
        constraint_mask=cmask,
        # (n_nodes, 1): the shape `log_step_fn` needs. See NUMERICS.
        a_latent=a.reshape(-1, 1), b_latent=b.reshape(-1, 1),
        retained_mass=np.asarray([mass[k] for k in order], dtype=np.float64),
        prior_acceptance=float(np.prod([mass[k] for k in order])),
        theta_dim=theta_dim, n_nodes=n_nodes,
    )


def load_box_yaml(path: str | Path, ckpt: ModelCheckpoint | None = None) -> dict:
    """Read a narrowed-prior YAML file: `{narrow: {name: [lo, hi], ...}}`.

    A bare mapping of `name: [lo, hi]` is accepted too. Physical units, explicit
    intervals, one entry per narrowed parameter, no shrink factors and no
    presets: the file IS the record of what was assumed. Anything else in the
    file is returned under `"meta"` for provenance.
    """
    import yaml

    doc = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: expected a YAML mapping, got {type(doc).__name__}")
    narrow = doc.get("narrow", doc)
    if not isinstance(narrow, dict):
        raise ValueError(f"{path}: `narrow` must be a mapping of name -> [lo, hi]")
    out = {"narrow": {str(k): [float(v) for v in vs] for k, vs in narrow.items()}}
    meta = {k: v for k, v in doc.items() if k != "narrow"} if "narrow" in doc else {}
    out["meta"] = meta
    if ckpt is not None:
        resolve_narrowed_box(ckpt, out["narrow"])          # fail fast on a typo
    return out


# ---------------------------------------------------------------------------
# The three draw sets
# ---------------------------------------------------------------------------

def _require_score_sde(ckpt: ModelCheckpoint) -> None:
    """Guidance is a SCORE modification, so it needs a score-SDE checkpoint.

    Only checkpoints that resolve to `score_sde` pass (DSM, or the dual
    `score_sde` reuse). An FM checkpoint's network emits a velocity,
    `generalized_guidance` would add `grad log constraint` to it as if it were a
    score, and the result would be silently wrong rather than an error, so
    refuse here. An FM velocity-guidance branch is a new code item, not a
    configuration of this one.
    """
    from .sampling import _effective_sampler_kind

    kind = _effective_sampler_kind(ckpt)
    if kind != "score_sde":
        raise ValueError(
            f"interval guidance needs a score-SDE (DSM) checkpoint; this one "
            f"resolves to {kind!r}. `generalized_guidance` adds "
            "`grad log constraint` TO THE SCORE, and an FM checkpoint's network "
            "emits a velocity, so the sum would be meaningless rather than "
            "merely approximate. Use rejection on the FM arms (it is exact), or "
            "implement an FM velocity-guidance branch."
        )


def _guidance_kwargs(box: NarrowedBox, *, guided: bool, scaling_bias: float) -> dict:
    """The `sampling_kwargs` that drive scoresbibm's `generalized_guidance`.

    `guided=False` zeroes the CONSTRAINT MASK and nothing else, which is what
    makes `euler_control` the same discrete map with the force switched off:
    `log_step_fn` multiplies both log-sigmoid terms by the mask before summing,
    so with finite `a`/`b` the gradient is exactly 0.0 (not merely small).
    """
    import jax.numpy as jnp

    mask = box.constraint_mask if guided else np.zeros_like(box.constraint_mask)
    return {
        "constraint_name": "interval",
        "constraint_kwargs": {
            "a": jnp.asarray(box.a_latent), "b": jnp.asarray(box.b_latent),
        },
        "constraint_mask": jnp.asarray(mask),
        "default_scaling_fn_bias": float(scaling_bias),
    }


def guided_samples(
    ckpt: ModelCheckpoint,
    x_obs: np.ndarray,
    box: NarrowedBox,
    n_samples: int,
    *,
    guided: bool = True,
    num_steps: int | None = None,
    resampling_steps: int = DEFAULT_GUIDANCE_RESAMPLING,
    sampling_batch_size: int | None = None,
    scaling_bias: float = 0.0,
    rng: Any = None,
    theta_true: np.ndarray | None = None,
    verbose: bool = False,
) -> PosteriorSamples:
    """Interval-guided draws (`guided=True`) or the Euler control (`False`).

    Goes through the production `sampling.sample_posterior`, which already
    forwards `constraint_*` to `AllConditionalScoreModel.sample`, so this adds
    plumbing and no algorithm.

    `constraint_mask` flags THETA nodes only, which matters: `_sample` does
    `condition_mask = condition_mask & ~constraint_mask` ("if constrained we
    can't condition on it"), so a mask that ever touched a DATA node would
    silently unpin the observation. `resolve_narrowed_box` can only build a
    theta mask, and the assertion below pins that.
    """
    import jax

    from .sampling import sample_posterior

    _require_score_sde(ckpt)
    if bool(np.asarray(box.constraint_mask)[box.theta_dim:].any()):
        raise AssertionError(
            "the constraint mask touches a DATA node; scoresbibm would drop it "
            "from the condition mask and the observation would be unpinned."
        )
    if rng is None:
        rng = jax.random.PRNGKey(0)
    # The guided path does NOT inherit the checkpoint's production batch size:
    # see DEFAULT_GUIDANCE_BATCH.
    if sampling_batch_size is None:
        sampling_batch_size = DEFAULT_GUIDANCE_BATCH
    return sample_posterior(
        ckpt, x_obs=x_obs, n_samples=int(n_samples),
        sampling_method="generalized_guidance",
        num_steps=num_steps,
        sampling_batch_size=int(sampling_batch_size),
        rng=rng, theta_true=theta_true, verbose=verbose,
        resampling_steps=int(resampling_steps),
        cache_data_embedding=False,   # refused for guidance anyway; explicit here
        **_guidance_kwargs(box, guided=guided, scaling_bias=scaling_bias),
    )


def production_samples(
    ckpt: ModelCheckpoint,
    x_obs: np.ndarray,
    n_samples: int,
    *,
    num_steps: int | None = None,
    sampling_batch_size: int | None = None,
    rng: Any = None,
    theta_true: np.ndarray | None = None,
    verbose: bool = False,
) -> PosteriorSamples:
    """The unguided posterior through the run's OWN configured sampler."""
    import jax

    from .sampling import sample_posterior

    if rng is None:
        rng = jax.random.PRNGKey(1)
    return sample_posterior(
        ckpt, x_obs=x_obs, n_samples=int(n_samples), num_steps=num_steps,
        sampling_batch_size=sampling_batch_size, rng=rng,
        theta_true=theta_true, verbose=verbose,
    )


# ---------------------------------------------------------------------------
# The exact baseline
# ---------------------------------------------------------------------------

def rejection_baseline(theta: np.ndarray, box: NarrowedBox) -> dict[str, Any]:
    """Exact truncated posterior by rejection, plus the numbers that qualify it.

    `p_new prop p_old * 1[box]` holds identically for a truncation, so the kept
    draws ARE draws from the narrowed-prior posterior. The reported
    `acceptance` is the number that decides whether guidance was needed at all,
    and `mc_rel_error` (1/sqrt(n_kept), the error of a mean in units of the
    width) is what a claim about the narrowed posterior can actually support:
    at 40 kept draws that is ~16%, and a 1-sigma width itself is known to
    1/sqrt(2 n_kept), ~11%, which is the honest limit of the comparison, not a
    detail.

    `prior_acceptance` on the box is the same quantity with the LIKELIHOOD
    dropped; the ratio of the two says how much the data already agreed with the
    narrowed prior.
    """
    th = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    keep = box.inside(th)
    n_keep = int(keep.sum())
    return {
        "theta": th[keep],
        "keep_mask": keep,
        "n_total": int(th.shape[0]),
        "n_kept": n_keep,
        "acceptance": float(n_keep) / max(int(th.shape[0]), 1),
        "mc_rel_error": float("inf") if n_keep == 0 else 1.0 / np.sqrt(n_keep),
        "prior_acceptance": float(box.prior_acceptance),
        # Which single direction is doing the rejecting: the per-parameter
        # marginal acceptance. A box that is fine in every direction but one
        # reads completely differently from a uniformly tight one.
        "per_param_acceptance": {
            n: float(
                np.mean((th[:, j] >= box.lo_full[j]) & (th[:, j] <= box.hi_full[j]))
            )
            for n, j in zip(box.names, box.idx)
        },
    }


def guidance_report(
    ckpt: ModelCheckpoint,
    x_obs: np.ndarray,
    box: NarrowedBox,
    *,
    n_guided: int = 2000,
    n_unguided: int = 20000,
    num_steps: int | None = None,
    resampling_steps: int = DEFAULT_GUIDANCE_RESAMPLING,
    sampling_batch_size: int | None = None,
    scaling_bias: float = 0.0,
    seed: int = 2026,
    theta_true: np.ndarray | None = None,
    compare: bool = True,
    min_compare_n: int = 64,
    c2st_classifiers: Sequence[str] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """The whole measurement for ONE observation: three draw sets + validation.

    `n_unguided` is deliberately an order of magnitude larger than `n_guided`:
    the unguided sampler is `1 + r` = 6x cheaper per draw at
    `resampling_steps = 5` and its draws are what rejection has to survive on,
    so it is the one to spend samples on.

    Returns a dict of plain arrays and scalars, ready for `np.savez`.
    """
    import jax

    key = jax.random.PRNGKey(int(seed))
    k_prod, k_ctrl, k_guid = jax.random.split(key, 3)

    out: dict[str, Any] = {
        "param_names": list(ckpt.simulation_metadata.schema.names),
        "narrowed_names": list(box.names),
        "narrowed_idx": list(box.idx),
        "lo_full": box.lo_full, "hi_full": box.hi_full,
        "retained_mass": box.retained_mass,
        "prior_acceptance": float(box.prior_acceptance),
        "n_guided": int(n_guided), "n_unguided": int(n_unguided),
        "num_steps": num_steps, "resampling_steps": int(resampling_steps),
        "scaling_bias": float(scaling_bias), "seed": int(seed),
        "timings_seconds": {},
    }
    if theta_true is not None:
        out["theta_true"] = np.asarray(theta_true, dtype=np.float64)

    def _timed(tag, fn):
        t0 = time.time()
        ps = fn()
        out["timings_seconds"][tag] = float(time.time() - t0)
        return np.asarray(ps.theta, dtype=np.float64)

    out["production"] = _timed("production", lambda: production_samples(
        ckpt, x_obs, n_unguided, num_steps=num_steps,
        sampling_batch_size=sampling_batch_size, rng=k_prod,
        theta_true=theta_true, verbose=verbose,
    ))
    out["euler_control"] = _timed("euler_control", lambda: guided_samples(
        ckpt, x_obs, box, n_guided, guided=False, num_steps=num_steps,
        resampling_steps=resampling_steps, sampling_batch_size=sampling_batch_size,
        scaling_bias=scaling_bias, rng=k_ctrl, theta_true=theta_true, verbose=verbose,
    ))
    out["guided"] = _timed("guided", lambda: guided_samples(
        ckpt, x_obs, box, n_guided, guided=True, num_steps=num_steps,
        resampling_steps=resampling_steps, sampling_batch_size=sampling_batch_size,
        scaling_bias=scaling_bias, rng=k_guid, theta_true=theta_true, verbose=verbose,
    ))

    rej = rejection_baseline(out["production"], box)
    out["rejection_theta"] = rej["theta"]
    # `keep_mask` is `n_unguided` bools and travels as an ARRAY, not inside the
    # JSON metadata block: at 20000 draws the JSON form is ~100 kB of "true, ".
    out["rejection_keep_mask"] = rej["keep_mask"]
    out["rejection"] = {
        k: v for k, v in rej.items() if k not in ("theta", "keep_mask")
    }
    # How well guidance HONOURED the box, which is a separate question from
    # whether it got the shape right: a soft log-sigmoid wall leaks, and the
    # leak fraction is the price of the mollification.
    out["guided_in_box_frac"] = float(np.mean(box.inside(out["guided"])))
    out["euler_control_in_box_frac"] = float(np.mean(box.inside(out["euler_control"])))

    if compare:
        out["comparisons"] = compare_draw_sets(
            out, box, seed=seed, min_n=int(min_compare_n),
            c2st_classifiers=c2st_classifiers,
        )
    return out


def compare_draw_sets(
    report: dict[str, Any],
    box: NarrowedBox,
    *,
    seed: int = 2026,
    min_n: int = 64,
    c2st_classifiers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Guided vs rejection (is guidance right?) and control vs production (did
    the solver swap matter?), each C2ST reported WITH ITS OWN NULL.

    Restricted to the NARROWED coordinates. Including the untouched ones would
    dilute a real difference in the narrowed ones, and those are also the
    directions where the two draw sets are meant to agree.

    `min_n` refuses rather than reports: a C2ST between 2000 guided draws and 12
    surviving rejection draws is a statement about 12 draws, and its null is
    then so wide that "no difference" is uninformative. Below the floor the
    acceptance rate IS the result: that is the regime guidance exists for.
    """
    from .sample_compare import c2st_panel, posterior_divergences

    names = list(box.names)
    cols = list(box.idx)
    out: dict[str, Any] = {"compared_on": names, "min_n": int(min_n)}
    pairs = [
        ("guided_vs_rejection", "guided", "rejection_theta"),
        ("control_vs_production", "euler_control", "production"),
    ]
    for tag, ka, kb in pairs:
        a = np.asarray(report[ka], dtype=np.float64)[:, cols]
        b = np.asarray(report[kb], dtype=np.float64)[:, cols]
        n = min(len(a), len(b))
        if n < int(min_n):
            out[tag] = {
                "skipped": True, "n_a": int(len(a)), "n_b": int(len(b)),
                "reason": (
                    f"only {n} draws on the smaller side (< min_n = {min_n}); the "
                    "C2ST's null is wider than any difference it could resolve, "
                    "so the acceptance rate is the result here."
                ),
            }
            continue
        kw = {} if c2st_classifiers is None else {"classifiers": list(c2st_classifiers)}
        out[tag] = {
            "skipped": False, "n_a": int(len(a)), "n_b": int(len(b)),
            "c2st": c2st_panel(a, b, seed=seed, n_max=n, **kw),
            "divergences": posterior_divergences(a, b, names=names, seed=seed),
            # The blunt per-coordinate readout, in units of the REFERENCE set's
            # own sd, so it is comparable across parameters of wildly different
            # physical scale.
            "mean_shift_in_sd": {
                nm: float((a[:, k].mean() - b[:, k].mean()) / max(b[:, k].std(), 1e-30))
                for k, nm in enumerate(names)
            },
            "sd_ratio": {
                nm: float(a[:, k].std() / max(b[:, k].std(), 1e-30))
                for k, nm in enumerate(names)
            },
        }
    return out
