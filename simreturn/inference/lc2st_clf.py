"""PAUSED (2026-11-06): L-C2ST v2, out of the paper since 2026-10-09 (localised SBC
replaced it); last used by pass 1 on runs 55-62 and 68-75 (2026-09-23); known issues:
design A reuses design B's whitened class-Q draws, so only its null is analytic (it
is not L-C2ST-NF); the `corr` control rung is a no-op in whitened base space; resume:
pass 2 is built and was never submitted (cluster/submit_lc2st2_test.sh). See
DEPRECATED.md.

L-C2ST v2 classifier: a vmapped JAX tabular net, its three nulls, the statistic.

This is the model-and-null layer of L-C2ST v2. It knows nothing about
checkpoints, ODEs, embedders or the simulator: it consumes finished feature
matrices, which keeps the statistic unit-testable in isolation, exactly as
`sample_compare.lc2st_local` does for v1. v1 is untouched and is what
`cli.diagnostics` runs; v2 has no CLI and runs only through stand-alone drivers.

WHY A JAX NET RATHER THAN sklearn
---------------------------------
The `1 + n_null` fits see IDENTICAL training features and differ only in their
labels, so they are one vmapped call. That makes a large `n_null` cheap, so the
permutation resolution `p >= 1/(n_null+1)` stops being the binding constraint,
and it makes the replica axis (below) affordable.

THE THREE NULLS
---------------
* `"paired"`   the exchangeable one, and the default. Each conditioning summary
  `s_i` appears exactly once in each class by construction, so the exchangeable
  group is the per-pair swap `{0,1}^n`, not a global shuffle of all `2n` labels.
* `"global"`   v1's global shuffle. Kept ONLY so the comparison arm can be run.
  It is conservative: a global shuffle puts both copies of a given `s_i` into
  the same class with probability 1/2, so under the permuted labels `s` ALONE
  becomes predictive of the label, which the true labelling never is. That
  inflates the null median, which pushes the type I error far below nominal and
  costs power (`tests/test_lc2st2_null.py` pins the tied fraction in
  `test_global_shuffle_manufactures_a_summary_signal` and the direction of the
  inflation in `test_type_i_and_power_over_seeds`).
* `"analytic"` the L-C2ST-NF null. When class Q is analytic base-Gaussian
  draws, H0 says class JOINT is base-Gaussian too, so the null needs no
  permutation at all: replace class JOINT by fresh base draws and refit
  (Linhart et al. Algorithm 4). Exact and unlimited. Type I is NOT automatic here
  (the inverse-map error lands on class JOINT and not on class Q), which is why
  design A is a falsification probe and design B is the test. `lc2st2.run_test`
  runs design A on design B's whitened class-Q draws, so there only the null is
  analytic.

FIXED STEPS, NEVER FIXED EPOCHS
-------------------------------
`ClfConfig.steps` is a TOTAL gradient-step budget. At fixed epochs a larger n_cal
silently means more steps and more overfitting, which raises the null median and
makes any n_cal comparison meaningless. `meta["steps_actual"]` is returned so the
budget can be verified rather than assumed
(`test_total_steps_is_honoured_regardless_of_n_cal`).

WHAT THIS MODULE DELIBERATELY DOES NOT DO
-----------------------------------------
* No feature standardisation. The caller standardises the theta side by the
  ANALYTIC base Gaussian (so "departure from N(0,I)" is directly readable) and
  each s block prior-wide on the calibration set. Re-standardising here would
  undo that.
* No cross-fitting: it is the wrong tool here. The statistic is evaluated on
  draws at `x_o` which are never in the training set, so there is no leakage for
  a held-out fold to remove. A memorising classifier is confident off its
  training set too, which inflates the statistic AND the null together (type I
  survives, power dies). What actually fixes that is regularisation plus a
  modest fixed step budget, chosen on the H0 arm under the blinding rule. The
  replica axis is kept, because averaging the statistic over independent inits
  genuinely reduces its variance and hence raises power, provided every null
  realisation is averaged the same way.

Env: numpy in, numpy out. jax and optax are imported INSIDE the functions, per
this package's mixed-env convention, so the module imports where they are
missing and fails only when a fit is actually requested.
`scripts/run_cpu_tests.sh` runs in the simformer env, so these tests are in the
default CPU set.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np


NullKind = Literal["paired", "global", "analytic"]

# mean((d - 0.5)**2) with d a probability has range EXACTLY [0, 0.25]. Shared
# with v1 (`sample_compare.LC2ST_STAT_CEILING`) so the saturation reading rule is
# one rule, not two.
LC2ST_STAT_CEILING = 0.25
LC2ST_SATURATION_FRACTION = 0.5


@dataclass(frozen=True)
class ClfConfig:
    """Frozen classifier hyperparameters.

    FROZEN ON THE H0 ARM AND THE SYNTHETIC LADDER ONLY, never on the real-q
    column. Same blinding rule the paper runs under. Selecting on the H0 arm is
    legal because that arm replaces the true theta by a held-out q-draw, so it
    involves no truth; selecting on synthetic corruptions is legal because the
    corruption is ours. Selecting on the real-q rejection rate would be p-hacking.
    """

    arch: Literal["resnet", "mlp"] = "resnet"
    depth: int = 3            # resnet: residual blocks; mlp: hidden layers
    width: int = 128
    dropout: float = 0.1      # resnet only (the prototype's mlp had none)
    lr: float = 1e-3
    wd: float = 1e-4
    batch: int = 4096
    steps: int = 2000         # TOTAL gradient steps, not epochs
    n_null: int = 500
    n_replicas: int = 4
    fit_chunk: int = 128      # vmap width; a pure memory knob
    seed: int = 0

    def n_fits(self) -> int:
        return (1 + int(self.n_null)) * int(self.n_replicas)


# ---------------------------------------------------------------------------
# network
# ---------------------------------------------------------------------------

def _init_params(key, d_in: int, n_out: int, cfg: ClfConfig) -> list[dict]:
    """Parameter pytree for either architecture.

    `mlp` reproduces the prototype classifier exactly (plain GELU MLP, He-scaled
    hidden layers, head scaled 0.01, zero biases, no LayerNorm, no dropout). It
    exists so a port check can compare this code against the prototype's
    recorded numbers rather than against itself.

    `resnet` is a pre-LN residual MLP. Note for this repo specifically: the MAIN
    transformer is NOT pre-LN (probjax taps the residual AFTER the LayerNorm, so
    there is no clean identity path through depth). This classifier is a separate
    object and is plainly pre-LN, which is the whole point of using it.
    """
    import jax
    import jax.numpy as jnp

    w = int(cfg.width)
    if cfg.arch == "mlp":
        ks = jax.random.split(key, int(cfg.depth) + 1)
        ps: list[dict] = []
        din = int(d_in)
        for i in range(int(cfg.depth)):
            ps.append({
                "W": jax.random.normal(ks[i], (din, w)) * np.sqrt(2.0 / din),
                "b": jnp.zeros((w,)),
            })
            din = w
        ps.append({"W": jax.random.normal(ks[-1], (din, n_out)) * 0.01,
                   "b": jnp.zeros((n_out,))})
        return ps

    ks = jax.random.split(key, 2 * int(cfg.depth) + 2)
    ps = [{"W": jax.random.normal(ks[0], (int(d_in), w)) * np.sqrt(2.0 / d_in),
           "b": jnp.zeros((w,))}]
    for i in range(int(cfg.depth)):
        ps.append({
            "g": jnp.ones((w,)), "beta": jnp.zeros((w,)),
            "W1": jax.random.normal(ks[1 + 2 * i], (w, w)) * np.sqrt(2.0 / w),
            "b1": jnp.zeros((w,)),
            # Zero-init the block's OUTPUT projection so the net starts as the
            # exact identity through depth. Under H0 the target function IS
            # constant, so starting at a constant is the right prior and it keeps
            # the null median low, which is the power budget.
            "W2": jnp.zeros((w, w)), "b2": jnp.zeros((w,)),
        })
    ps.append({"g": jnp.ones((w,)), "beta": jnp.zeros((w,)),
               "W": jax.random.normal(ks[-1], (w, n_out)) * 0.01,
               "b": jnp.zeros((n_out,))})
    return ps


def _layernorm(x, g, beta, eps: float = 1e-5):
    import jax.numpy as jnp

    mu = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps) * g + beta


def _forward(ps: list[dict], x, cfg: ClfConfig, *, key=None):
    """Logits. `key=None` means evaluation mode (dropout off)."""
    import jax
    import jax.numpy as jnp

    if cfg.arch == "mlp":
        h = x
        for lay in ps[:-1]:
            h = jax.nn.gelu(h @ lay["W"] + lay["b"])
        return h @ ps[-1]["W"] + ps[-1]["b"]

    h = x @ ps[0]["W"] + ps[0]["b"]
    keys = (None if key is None
            else jax.random.split(key, int(cfg.depth)))
    for i, lay in enumerate(ps[1:-1]):
        r = _layernorm(h, lay["g"], lay["beta"])
        r = jax.nn.gelu(r @ lay["W1"] + lay["b1"])
        if key is not None and cfg.dropout > 0:
            keep = 1.0 - float(cfg.dropout)
            mask = jax.random.bernoulli(keys[i], keep, r.shape)
            r = jnp.where(mask, r / keep, 0.0)
        r = r @ lay["W2"] + lay["b2"]
        h = h + r
    out = ps[-1]
    h = _layernorm(h, out["g"], out["beta"])
    return h @ out["W"] + out["b"]


# ---------------------------------------------------------------------------
# training: one fit, built to be vmapped over (key, labels)
# ---------------------------------------------------------------------------

def _make_fit(cfg: ClfConfig, n_rows: int, loss_kind: str):
    """Return `fit(key, X, Y, Feval) -> probs`, and the honoured step count.

    `loss_kind`:
      "binary" : X (n, d), Y (n,) in {0,1}; Feval (K, M, d) -> probs (K, M)
      "slots"  : X (n, S, d), Y (n,) slot index; Feval (K, T, S, d)
                 -> softmax probs (K, T, S)

    The epoch/minibatch structure matches the prototype (a fresh permutation per
    epoch, `n // batch` minibatches per epoch) so the port check compares like
    with like; the epoch count is derived from the TOTAL step budget.

    Pure in its arguments, so `_run_realisations` can build the labels (and, for
    the analytic null, the data) INSIDE the vmap from a fit index. Materialising
    them outside does not scale: at n_cal 16384 with n_null 500 and 4 replicas
    the labels alone are 262 MB (2004 fits x 32768 rows in float32), and a
    per-fit feature stack would be about 15 GB at theta_dim 17.
    """
    import jax
    import jax.numpy as jnp
    import optax

    bs = min(int(cfg.batch), int(n_rows))
    nb = max(int(n_rows) // bs, 1)
    n_ep = max(1, -(-int(cfg.steps) // nb))
    budget = int(cfg.steps)
    steps_actual = budget

    def loss_fn(ps, xb, yb, key):
        if loss_kind == "binary":
            lo = _forward(ps, xb, cfg, key=key)[:, 0]
            return optax.sigmoid_binary_cross_entropy(lo, yb).mean()
        B, S, dd = xb.shape
        sc = _forward(ps, xb.reshape(B * S, dd), cfg, key=key)[:, 0].reshape(B, S)
        return optax.softmax_cross_entropy_with_integer_labels(sc, yb).mean()

    opt = optax.adamw(float(cfg.lr), weight_decay=float(cfg.wd))

    def fit(key, X, Y, Feval):
        d_in = X.shape[-1]
        ps = _init_params(key, d_in, 1, cfg)
        st = opt.init(ps)

        def epoch(carry, ek):
            ps, st, done = carry
            kperm, kdrop = jax.random.split(ek)
            perm = jax.random.permutation(kperm, int(n_rows))[: nb * bs].reshape(nb, bs)

            def step(c, sk):
                ps, st, done = c
                idx, dk = sk
                g = jax.grad(loss_fn)(ps, X[idx], Y[idx], dk)
                up, st_new = opt.update(g, st, ps)
                ps_new = optax.apply_updates(ps, up)
                # EXACT step budget. `n_ep * nb` overshoots `cfg.steps` whenever
                # the budget is not a whole number of epochs, and the overshoot
                # DEPENDS ON n_cal through nb (60 requested at batch 64 is 4
                # epochs of 16 minibatches = 64 at n_cal 512, against exactly 60
                # at n_cal 128; `test_total_steps_is_honoured_regardless_of_n_cal`).
                # That is the n_cal-dependent training difference the fixed-steps
                # rule exists to remove, so the tail steps are masked out of BOTH
                # the parameters and the optimiser state rather than merely zeroed.
                live = done < budget
                ps = jax.tree_util.tree_map(
                    lambda a, b: jnp.where(live, b, a), ps, ps_new)
                st = jax.tree_util.tree_map(
                    lambda a, b: jnp.where(live, b, a), st, st_new)
                return (ps, st, done + 1), None

            (ps, st, done), _ = jax.lax.scan(
                step, (ps, st, done), (perm, jax.random.split(kdrop, nb)))
            return (ps, st, done), None

        (ps, st, _done), _ = jax.lax.scan(
            epoch, (ps, st, jnp.asarray(0, jnp.int32)), jax.random.split(key, n_ep))

        if loss_kind == "binary":
            flat = Feval.reshape(-1, Feval.shape[-1])
            pr = jax.nn.sigmoid(_forward(ps, flat, cfg)[:, 0])
            return pr.reshape(Feval.shape[:-1])
        K, T, S, dd = Feval.shape
        sc = _forward(ps, Feval.reshape(-1, dd), cfg)[:, 0].reshape(K, T, S)
        return jax.nn.softmax(sc, axis=-1)

    return fit, steps_actual


@functools.lru_cache(maxsize=32)
def _build_vmapped(
    cfg_key: ClfConfig, n_rows: int, loss_kind: str, null_kind: str,
    n_pairs: int, d_theta: int, n_rep: int, n_slots: int,
):
    """Build and cache the jitted, vmapped fit.

    CACHED ON PURPOSE, and the cache key deliberately EXCLUDES the seed. The seed
    enters as a traced argument (`key0`), so one compiled program serves every
    seed. With `cfg.seed` as a closure constant every call would build a fresh
    closure, i.e. a fresh XLA compile of the same program, and the controls
    stage runs hundreds of such calls.

    `slot0` cannot be a closure constant for the same reason, so the slot labels
    are derived from a traced `aux` array instead.
    """
    import jax
    import jax.numpy as jnp

    fit, steps_actual = _make_fit(cfg_key, n_rows, loss_kind)

    if loss_kind == "slots":
        label_fn = _slot_label_fn_traced(n_slots)
    else:
        label_fn = _binary_label_fn(n_pairs, null_kind)  # type: ignore[arg-type]
    data_fn = (_analytic_data_fn(n_pairs, d_theta)
               if (loss_kind == "binary" and null_kind == "analytic") else None)

    def one(i, X, Feval, key0, aux):
        k_fit, k_lab, k_dat = jax.random.split(key0, 3)
        real = i // int(n_rep)
        is_null = real > 0
        Y = label_fn(jax.random.fold_in(k_lab, real), is_null, aux)
        Xi = X if data_fn is None else data_fn(
            X, jax.random.fold_in(k_dat, real), is_null)
        return fit(jax.random.fold_in(k_fit, i), Xi, Y, Feval)

    return jax.jit(jax.vmap(one, in_axes=(0, None, None, None, None))), steps_actual


def _run_realisations(
    cfg: ClfConfig, X, Feval, loss_kind: str, key0,
    *, null_kind: str, n_real: int, n_rep: int, n_pairs: int, d_theta: int,
    aux=None, n_slots: int = 0,
):
    """Run `n_real x n_rep` fits, everything per-fit derived from a flat index.

    Fit `i` belongs to realisation `i // n_rep` and replica `i % n_rep`. All
    replicas of one realisation SHARE its labels: the replica average must average
    over inits at a FIXED null draw, otherwise it silently mixes different nulls
    together and the p-value stops meaning anything.

    `fit_chunk` bounds peak memory (activations scale as
    `batch x width x depth x fit_chunk`) and changes nothing statistically. The
    last short chunk is PADDED so one compiled program serves every chunk.
    """
    import jax
    import jax.numpy as jnp

    vone, steps_actual = _build_vmapped(
        replace(cfg, seed=0), int(X.shape[0]), loss_kind, str(null_kind),
        int(n_pairs), int(d_theta), int(n_rep), int(n_slots),
    )
    aux = jnp.zeros((1,), jnp.int32) if aux is None else aux
    n_fits = int(n_real) * int(n_rep)
    ch = max(1, min(int(cfg.fit_chunk), n_fits))
    outs = []
    for s in range(0, n_fits, ch):
        e = min(s + ch, n_fits)
        idx = jnp.arange(s, e)
        if e - s < ch:
            idx = jnp.concatenate([idx, jnp.full((ch - (e - s),), e - 1)])
            outs.append(vone(idx, X, Feval, key0, aux)[: e - s])
        else:
            outs.append(vone(idx, X, Feval, key0, aux))
    return jnp.concatenate(outs, axis=0), steps_actual


# ---------------------------------------------------------------------------
# labels and nulls
# ---------------------------------------------------------------------------

def _binary_labels(key, n: int, kind: NullKind, n_null: int):
    """(1 + n_null, 2n) labels, EAGER. Diagnostics and tests only.

    Row ordering of the feature matrix is [class JOINT (n rows); class Q (n rows)]
    and row `i` of each block shares the same conditioning summary `s_i`, which is
    what makes the paired swap the exchangeable group.

    The production path does NOT call this: it builds each realisation's labels
    inside the vmap (`_binary_label_fn`), because every fit's labels, materialised,
    are 262 MB at n_cal 16384 with n_null 500 and 4 replicas.
    """
    import jax
    import jax.numpy as jnp

    y0 = jnp.concatenate([jnp.ones(n), jnp.zeros(n)])
    if n_null <= 0:
        return y0[None, :]
    if kind == "paired":
        f = jax.random.bernoulli(key, 0.5, (int(n_null), int(n)))
        Yn = jnp.concatenate([jnp.where(f, 0.0, 1.0), jnp.where(f, 1.0, 0.0)], axis=1)
    elif kind == "global":
        Yn = jax.vmap(lambda k: jax.random.permutation(k, y0))(
            jax.random.split(key, int(n_null)))
    elif kind == "analytic":
        # The labels do not move under design A's null; the DATA moves (class
        # JOINT is redrawn from the base Gaussian). See `_analytic_data_fn`.
        Yn = jnp.repeat(y0[None, :], int(n_null), axis=0)
    else:
        raise ValueError(f"unknown null kind {kind!r}")
    return jnp.concatenate([y0[None, :], Yn], axis=0)


def _binary_label_fn(n: int, kind: NullKind):
    """`label_fn(label_key, is_null, aux) -> (2n,)`, traceable inside the vmap.

    `aux` is unused here; the signature is uniform with the slot version so the
    cached vmapped program has one shape.
    """
    import jax
    import jax.numpy as jnp

    y0 = jnp.concatenate([jnp.ones(int(n)), jnp.zeros(int(n))])

    if kind == "paired":
        def label_fn(key, is_null, aux=None):  # noqa: ARG001
            # `& is_null` makes realisation 0 the identity, so the observed fit
            # sees the true labels without a separate code path.
            f = jax.random.bernoulli(key, 0.5, (int(n),)) & is_null
            return jnp.concatenate([jnp.where(f, 0.0, 1.0), jnp.where(f, 1.0, 0.0)])
    elif kind == "global":
        def label_fn(key, is_null, aux=None):  # noqa: ARG001
            return jnp.where(is_null, jax.random.permutation(key, y0), y0)
    elif kind == "analytic":
        def label_fn(key, is_null, aux=None):  # noqa: ARG001 (uniform signature)
            return y0
    else:
        raise ValueError(f"unknown null kind {kind!r}")
    return label_fn


def _analytic_data_fn(n: int, p: int):
    """Design A's null: redraw class JOINT from the base Gaussian, in-vmap.

    Legal because the features are standardised by the ANALYTIC base upstream, so
    "a base-Gaussian draw" is exactly `N(0, I)` here. If that standardisation is
    ever skipped this null becomes wrong, which is why the caller standardises by
    the whitener's `base_mean` / `base_std` rather than empirically.

    The summary block is SLICED OUT OF `X` rather than closed over, so nothing
    array-valued enters the compile cache key.
    """
    import jax
    import jax.numpy as jnp

    def data_fn(X, key, is_null):
        zj = jax.random.normal(key, (int(n), int(p)))
        s_cal = X[: int(n), int(p):]
        Xj = jnp.where(is_null, jnp.concatenate([zj, s_cal], axis=1), X[: int(n)])
        return jnp.concatenate([Xj, X[int(n):]], axis=0)

    return data_fn


def _slot_label_fn_traced(n_slots: int):
    """`label_fn(key, is_null, slot0)`: the true slot, or a uniform slot.

    Exact by construction: under H0 all `S` whitened slots are iid, so the true
    slot is uniform and relabelling uniformly samples the null exactly. No
    permutation of features is involved. `slot0` arrives as a TRACED array so it
    does not fragment the compile cache.
    """
    import jax
    import jax.numpy as jnp

    def label_fn(key, is_null, slot0):
        r = jax.random.randint(key, slot0.shape, 0, int(n_slots))
        return jnp.where(is_null, r, slot0)

    return label_fn


def s_only_label_balance(n: int, labels) -> dict[str, float]:
    """Diagnostic: is the conditioning summary alone predictive of the label?

    Under the TRUE labelling and under the paired swap, each `s_i` carries exactly
    one label-1 row and one label-0 row, so ANY function of `s` alone has AUROC
    exactly 0.5. Under a global shuffle it does not, and that spurious signal is
    what inflates v1's null. This checks the property DETERMINISTICALLY (count the
    pairs whose two labels are equal) instead of fitting a classifier to
    rediscover it.

    Returns `tied_fraction` (0.0 for an exchangeable null, ~0.5 for a global
    shuffle) and the implied `s_only_auroc_is_exactly_half` flag.
    """
    lab = np.asarray(labels).reshape(-1)
    if lab.size != 2 * int(n):
        raise ValueError(f"expected {2 * n} labels, got {lab.size}")
    tied = float(np.mean(lab[:n] == lab[n:]))
    return {"tied_fraction": tied, "s_only_auroc_is_exactly_half": tied == 0.0}


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

def _stat_binary(pr):
    """pr (F, K, M) -> (F, K). The L-C2ST statistic, mean over evaluation draws."""
    import jax.numpy as jnp

    return jnp.mean((pr - 0.5) ** 2, axis=-1)


def _stat_slots(pp):
    """pp (F, K, T, S) -> (F, K). Reduces to (d - 0.5)^2 at S = 2."""
    import jax.numpy as jnp

    S = pp.shape[-1]
    return jnp.mean(jnp.sum((pp - 1.0 / S) ** 2, axis=-1), axis=-1)


def _reduce_replicas(stat, n_real: int, n_rep: int):
    """(n_real*n_rep, K) -> (n_real, K) by averaging the replica axis.

    Replicas are laid out as realisation-major so that realisation r owns fits
    `[r*n_rep, (r+1)*n_rep)`, and every null realisation is averaged over the
    same number of independent inits as the observed one. Averaging only the
    observed statistic would bias the p-value low.
    """
    import jax.numpy as jnp

    return jnp.mean(stat.reshape(int(n_real), int(n_rep), -1), axis=1)


def _pvalues(stat_obs, null_stats) -> np.ndarray:
    n_null = null_stats.shape[0]
    return (np.sum(np.asarray(null_stats) >= np.asarray(stat_obs)[None, :], axis=0)
            + 1.0) / (n_null + 1.0)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def binary_test(
    z_joint: np.ndarray,
    z_q: np.ndarray,
    s_cal: np.ndarray,
    z_obs: np.ndarray,
    s_obs: np.ndarray,
    *,
    cfg: ClfConfig | None = None,
    null: NullKind = "paired",
    base_rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Binary L-C2ST v2 at one or more observations.

    z_joint : (n, p) class-JOINT theta-side features, row-aligned with `z_q`
    z_q     : (n, p) class-Q theta-side features
    s_cal   : (n, ds) the shared conditioning summary of each pair
    z_obs   : (K, M, p) theta-side features of M q-draws at each of K observations
    s_obs   : (K, ds) the summary of each observation
    null    : "paired" (default, exchangeable), "global" (v1, for comparison
              only), "analytic" (design A; `z_joint` must already be the whitened
              truth and `z_q` analytic base draws)

    Returns `stat`, `p_value`, `null_stats`, `probs_at_obs`, `null_median`,
    `saturated`, `meta`. `probs_at_obs` is P(class 1) and class 1 is the TRUE
    joint, so d = p/(p+q): **d > 0.5 means q UNDER-populates that region** and an
    over-confident (too narrow) posterior shows d > 0.5 in the TAILS. Same
    convention as v1, pinned there by
    `tests/test_c2st_audit.py::test_lc2st_probability_map_points_the_right_way`.
    """
    import jax
    import jax.numpy as jnp

    cfg = cfg or ClfConfig()
    z_joint = np.asarray(z_joint, dtype=np.float32)
    z_q = np.asarray(z_q, dtype=np.float32)
    s_cal = np.asarray(s_cal, dtype=np.float32)
    z_obs = np.asarray(z_obs, dtype=np.float32)
    s_obs = np.asarray(s_obs, dtype=np.float32)

    n = z_joint.shape[0]
    if z_q.shape[0] != n or s_cal.shape[0] != n:
        raise ValueError(
            f"class JOINT ({z_joint.shape[0]}), class Q ({z_q.shape[0]}) and the "
            f"summary ({s_cal.shape[0]}) must be row-aligned: the paired-swap null "
            "IS that alignment, and a mismatch silently makes the null "
            "non-exchangeable."
        )
    if z_obs.ndim != 3 or s_obs.ndim != 2 or z_obs.shape[0] != s_obs.shape[0]:
        raise ValueError(
            f"z_obs must be (K, M, p) and s_obs (K, ds) with matching K; got "
            f"{z_obs.shape} and {s_obs.shape}"
        )

    n_real = 1 + int(cfg.n_null)
    n_rep = int(cfg.n_replicas)
    key = jax.random.PRNGKey(int(cfg.seed))

    X0 = jnp.asarray(np.concatenate(
        [np.concatenate([z_joint, s_cal], 1), np.concatenate([z_q, s_cal], 1)], 0))
    K, M, _ = z_obs.shape
    Feval = jnp.asarray(np.concatenate(
        [z_obs, np.repeat(s_obs[:, None, :], M, axis=1)], axis=2))

    pr, steps_actual = _run_realisations(
        cfg, X0, Feval, "binary", key, null_kind=str(null),
        n_real=n_real, n_rep=n_rep, n_pairs=n, d_theta=int(z_joint.shape[1]),
    )

    stat_all = _reduce_replicas(_stat_binary(pr), n_real, n_rep)   # (n_real, K)
    stat_obs = np.asarray(stat_all[0])
    null_stats = np.asarray(stat_all[1:])
    probs = np.asarray(jnp.mean(pr.reshape(n_real, n_rep, K, M), axis=1)[0]).T  # (M, K)

    null_median = (np.median(null_stats, axis=0) if null_stats.size
                   else np.full(K, np.nan))
    # One eagerly-drawn null label row, for the exchangeability readout only:
    # 0.0 means every conditioning summary still carries exactly one label-1 row
    # (so any function of s alone has AUROC exactly 0.5); ~0.5 is the global
    # shuffle's spurious s-signal.
    tied = s_only_label_balance(
        n, np.asarray(_binary_labels(
            jax.random.fold_in(key, 7), n, null, 1)[-1]))["tied_fraction"]
    return {
        "stat": stat_obs,
        "p_value": _pvalues(stat_obs, null_stats) if null_stats.size else np.full(K, np.nan),
        "null_stats": null_stats,
        "probs_at_obs": probs,
        "null_median": null_median,
        "saturated": null_median > LC2ST_SATURATION_FRACTION * LC2ST_STAT_CEILING,
        "meta": {
            "null": str(null), "n_cal": int(n), "n_obs": int(K), "n_obs_draws": int(M),
            "d_theta": int(z_joint.shape[1]), "d_s": int(s_cal.shape[1]),
            "n_null": int(cfg.n_null), "n_replicas": n_rep,
            "steps_actual": int(steps_actual), "arch": str(cfg.arch),
            "label_tied_fraction": float(tied),
        },
    }


def slot_test(
    z_joint: np.ndarray,
    z_q_slots: np.ndarray,
    s_cal: np.ndarray,
    z_obs_tuples: np.ndarray,
    s_obs: np.ndarray,
    *,
    cfg: ClfConfig | None = None,
) -> dict[str, Any]:
    """Multiclass (slot) L-C2ST, Yao and Domke's Example 4, localised.

    z_joint      : (n, p) the whitened true theta
    z_q_slots    : (n, M, p) M whitened q-draws at the same x, DISJOINT from
                   everything that built `s_cal` (see `sweep_draws.DrawSlices`)
    z_obs_tuples : (K, T, S, p) T tuples of S = M+1 all-q draws per observation
    s_obs        : (K, ds)

    One shared separable scorer `f(z_j, s)` is applied per slot with a softmax
    across slots, so the local version works: under H0 the optimal
    `f = log p - log q + const` is constant in theta, hence the softmax over
    all-q slots is EXACTLY uniform pointwise. The null relabels the true slot
    uniformly, which is exact by construction.

    Flagged as OUR EXTENSION: the local form is not in the literature and is
    licensed only by its own H0 arm.
    """
    import jax
    import jax.numpy as jnp

    cfg = cfg or ClfConfig()
    z_joint = np.asarray(z_joint, dtype=np.float32)
    z_q_slots = np.asarray(z_q_slots, dtype=np.float32)
    s_cal = np.asarray(s_cal, dtype=np.float32)
    z_obs_tuples = np.asarray(z_obs_tuples, dtype=np.float32)
    s_obs = np.asarray(s_obs, dtype=np.float32)

    n, M, p = z_q_slots.shape
    S = M + 1
    if z_joint.shape != (n, p) or s_cal.shape[0] != n:
        raise ValueError(
            f"shapes: z_joint {z_joint.shape}, z_q_slots {z_q_slots.shape}, "
            f"s_cal {s_cal.shape}"
        )
    if z_obs_tuples.shape[-2] != S:
        raise ValueError(
            f"z_obs_tuples has {z_obs_tuples.shape[-2]} slots but the calibration "
            f"construction has S = M + 1 = {S}; the softmax dimension must match"
        )

    key = jax.random.PRNGKey(int(cfg.seed))
    k_slot, k_run = jax.random.split(key)
    slot0 = jax.random.randint(k_slot, (n,), 0, S)

    def place(true_th, qs, s):
        # roll puts element 0 (the TRUE theta) at index s; the q-draws rotate
        # around it, which is legitimate because they are exchangeable.
        return jnp.roll(jnp.concatenate([true_th[None, :], qs], 0), s, axis=0)

    tup = jax.vmap(place)(jnp.asarray(z_joint), jnp.asarray(z_q_slots), slot0)
    X = jnp.concatenate(
        [tup, jnp.repeat(jnp.asarray(s_cal)[:, None, :], S, axis=1)], axis=2)

    K, T, S_, _ = z_obs_tuples.shape
    Feval = jnp.concatenate(
        [jnp.asarray(z_obs_tuples),
         jnp.broadcast_to(jnp.asarray(s_obs)[:, None, None, :],
                          (K, T, S_, s_obs.shape[1]))], axis=3)

    n_real = 1 + int(cfg.n_null)
    n_rep = int(cfg.n_replicas)
    pp, steps_actual = _run_realisations(
        cfg, X, Feval, "slots", k_run, null_kind="slot-uniform",
        n_real=n_real, n_rep=n_rep, n_pairs=n, d_theta=int(p),
        aux=slot0, n_slots=S,
    )
    stat_all = _reduce_replicas(_stat_slots(pp), n_real, n_rep)
    stat_obs = np.asarray(stat_all[0])
    null_stats = np.asarray(stat_all[1:])
    null_median = np.median(null_stats, axis=0)
    # The slot statistic's ceiling is ||e_j - 1/S||^2 = (S-1)/S, not 0.25.
    ceiling = (S - 1.0) / S
    return {
        "stat": stat_obs,
        "p_value": _pvalues(stat_obs, null_stats),
        "null_stats": null_stats,
        "null_median": null_median,
        "saturated": null_median > LC2ST_SATURATION_FRACTION * ceiling,
        "meta": {
            "null": "slot-uniform", "n_cal": int(n), "n_obs": int(K),
            "n_slots": int(S), "n_tuples": int(T), "d_theta": int(p),
            "d_s": int(s_cal.shape[1]), "n_null": int(cfg.n_null),
            "n_replicas": n_rep, "steps_actual": int(steps_actual),
            "arch": str(cfg.arch), "stat_ceiling": float(ceiling),
        },
    }


def projected_panel(
    z_joint: np.ndarray,
    z_q: np.ndarray,
    s_cal: np.ndarray,
    z_obs: np.ndarray,
    s_obs: np.ndarray,
    *,
    cfg: ClfConfig | None = None,
    null: NullKind = "paired",
    names: Any = None,
) -> dict[str, Any]:
    """One 1-D test per theta coordinate, plus Holm across the panel.

    The joint statistic aggregates over 17 to 27 dimensions, so a defect confined
    to one parameter is diluted by the rest. A per-coordinate test is a legal
    PROJECTED divergence (Yao and Domke: compression cannot break type I error,
    only power) and its null floor is far lower because the feature space is tiny.

    Run this in THETA space, not base space: base coordinates carry no physical
    meaning, so a per-`z_j` panel cannot localise a defect to `log_A_gal`.
    """
    cfg = cfg or ClfConfig()
    p = np.asarray(z_joint).shape[1]
    stats, pvals, medians = [], [], []
    for j in range(p):
        out = binary_test(
            np.asarray(z_joint)[:, j: j + 1], np.asarray(z_q)[:, j: j + 1], s_cal,
            np.asarray(z_obs)[:, :, j: j + 1], s_obs,
            cfg=replace(cfg, seed=int(cfg.seed) + 1000 + j), null=null,
        )
        stats.append(out["stat"])
        pvals.append(out["p_value"])
        medians.append(out["null_median"])
    P = np.asarray(pvals)                               # (p, K)
    holm = np.empty_like(P)
    for k in range(P.shape[1]):
        order = np.argsort(P[:, k])
        adj = np.maximum.accumulate((P.shape[0] - np.arange(P.shape[0])) * P[order, k])
        holm[order, k] = np.minimum(adj, 1.0)
    return {
        "stat": np.asarray(stats), "p_value": P, "p_holm": holm,
        "null_median": np.asarray(medians),
        "names": tuple(names) if names is not None else tuple(f"theta_{j}" for j in range(p)),
    }
