"""SBI calibration diagnostics on top of a trained model.

- `compute_rank_statistics(ckpt, task, n_trials)`: SBC ranks per parameter.
- `expected_coverage(ckpt, task, n_trials, n_posterior_samples, alphas)`: TARP,
  centred on the posterior mean; `expected_coverage_random_ref`: TARP with
  random reference points.
- `posterior_summary(samples)`: mean / median / CI per param.
- `cross_observation_divergences(sim_sets, ref_sets)`: kNN-KL / JSD against a
  reference and across observations (kernels in `sample_compare`).
- `lc2st_diagnostic(ckpt, theta_test, x_test, x_obs)`: L-C2ST at one or more
  observations.

The SBC and TARP functions consume a ModelCheckpoint and a Task (the
env-neutral `simreturn.core.task.Task`), so the simulator stays callable.
"""

from __future__ import annotations

import numpy as np

from typing import Any

from ..core.contracts import ModelCheckpoint
from ..core.task import Task
from .sampling import sample_posterior


def _sample_kwargs_from(sampler_cfg, num_steps_override):
    """Build the kwargs fed to `sample_posterior` from a SamplerConfig + override."""
    kw: dict = {}
    if sampler_cfg is not None:
        kw["sampling_method"] = sampler_cfg.method
        kw["num_steps"] = int(sampler_cfg.num_steps)
        kw["sampling_batch_size"] = int(sampler_cfg.batch_size)
        kw["resampling_steps"] = int(sampler_cfg.resampling_steps)
        kw.update(sampler_cfg.extras)
    if num_steps_override is not None:
        kw["num_steps"] = int(num_steps_override)
    return kw


def compute_rank_statistics(
    ckpt: ModelCheckpoint,
    task: Task,
    n_trials: int,
    n_posterior_samples: int = 500,
    num_steps: int | None = None,
    sampler: Any = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-parameter SBC ranks.

    Returns (ranks, ks_p_values). `ranks` is (n_trials, theta_dim) integer;
    `ks_p_values` (theta_dim,) p-values for uniformity of each column.

    `sampler` (SamplerConfig | None) overrides the ckpt's stored sampler
    for this SBC run; `num_steps` overrides just the integration step
    count (convenient for running SBC with a faster method than
    production inference).

    NOTE: `task.simulate(theta_true, seeds=...)` MUST invoke the actual
    simulator on each call. SBC validity is broken if `task` returns
    cached/pre-stored data: the (theta_true, x) pairs need to be
    independent draws from the joint to make the rank statistic meaningful.
    """
    import jax
    from scipy.stats import kstest

    schema = task.schema
    theta_dim = schema.theta_dim
    rng = np.random.default_rng(seed)

    from ..core.priors import sample_prior
    theta_true = sample_prior(schema, n_trials, rng)
    x_true = task.simulate(theta_true, seeds=rng.integers(0, 2**31 - 1, size=n_trials))

    sample_kwargs = _sample_kwargs_from(sampler, num_steps)
    ranks = np.empty((n_trials, theta_dim), dtype=np.int64)
    for t in range(n_trials):
        key = jax.random.PRNGKey(seed + 17 + t)
        ps = sample_posterior(
            ckpt, x_obs=x_true[t], n_samples=n_posterior_samples,
            rng=key, **sample_kwargs,
        )
        for j in range(theta_dim):
            ranks[t, j] = int((ps.theta[:, j] < theta_true[t, j]).sum())

    ks = np.empty(theta_dim)
    for j in range(theta_dim):
        u = ranks[:, j] / float(n_posterior_samples)
        ks[j] = kstest(u, "uniform").pvalue
    return ranks, ks


def expected_coverage(
    ckpt: ModelCheckpoint,
    task: Task,
    n_trials: int,
    n_posterior_samples: int = 500,
    num_steps: int | None = None,
    sampler: Any = None,
    alphas: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """TARP expected-coverage curve, **centred (posterior-mean reference)**
    variant.

    For each trial: reference point = posterior mean; coverage at α =
    fraction of trials where the true θ lies inside the ball of radius
    d_α := α-quantile of `||θ_post_i - θ_mean||`. Self-consistent when
    posteriors are unimodal and roughly isotropic; can mis-flag
    well-calibrated posteriors that are multimodal or strongly anisotropic.

    For the variant with stronger asymptotic guarantees (Lemos et al. 2023
    §3.1), see `expected_coverage_random_ref` below.

    `sampler` / `num_steps` same semantics as `compute_rank_statistics`.
    """
    import jax

    alphas = np.asarray(alphas) if alphas is not None else np.linspace(0.0, 1.0, 21)
    rng = np.random.default_rng(seed)

    from ..core.priors import sample_prior
    schema = task.schema
    theta_true = sample_prior(schema, n_trials, rng)
    x_true = task.simulate(theta_true, seeds=rng.integers(0, 2**31 - 1, size=n_trials))

    sample_kwargs = _sample_kwargs_from(sampler, num_steps)
    trial_distances_true = np.zeros(n_trials)
    sample_distances = []
    for t in range(n_trials):
        key = jax.random.PRNGKey(seed + 37 + t)
        ps = sample_posterior(
            ckpt, x_obs=x_true[t], n_samples=n_posterior_samples,
            rng=key, **sample_kwargs,
        )
        mean = ps.theta.mean(axis=0)
        d_true = np.linalg.norm(theta_true[t] - mean)
        d_samples = np.linalg.norm(ps.theta - mean[None, :], axis=-1)
        trial_distances_true[t] = d_true
        sample_distances.append(d_samples)

    # Per-trial empirical coverage: for α, fraction of samples with distance > d_true
    # averaged across trials = 1 - EC(α).
    # Standard TARP formula.
    coverage = np.zeros_like(alphas)
    for i, a in enumerate(alphas):
        inside = []
        for t in range(n_trials):
            # Distance threshold at α-quantile of sample distances.
            d_cut = np.quantile(sample_distances[t], a)
            inside.append(int(trial_distances_true[t] <= d_cut))
        coverage[i] = float(np.mean(inside))
    return alphas, coverage


def expected_coverage_random_ref(
    ckpt: ModelCheckpoint,
    task: Task,
    n_trials: int,
    n_posterior_samples: int = 500,
    num_steps: int | None = None,
    sampler: Any = None,
    alphas: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """TARP expected-coverage curve with **random reference points** (Lemos
    et al. 2023, "TARP: Sampling-Based Test for Posterior Estimators",
    arXiv:2302.03026 §3.1).

    Recipe (per trial t = 1..n_trials):
      1. Draw θ_true_t ~ prior; simulate x_true_t = task.simulate(θ_true_t).
      2. Draw a *random reference point* θ_ref_t from the prior
         (`sample_prior`: uniform on the box for uniform priors). Lemos: any
         auxiliary distribution with the same support works; the prior is the
         simplest choice.
      3. Sample n_posterior_samples θ_post from the posterior at x_true_t.
      4. Distances are computed in the schema's normalised [-1, 1] space so
         each axis contributes equally regardless of prior scale.
      5. Rank r_t = #{i : ||θ_post_i - θ_ref_t|| < ||θ_true_t - θ_ref_t||}
         / n_posterior_samples ∈ [0, 1].
    Coverage at α = fraction of trials with r_t ≤ α; calibrated posteriors
    give coverage(α) = α (the diagonal). Has stronger asymptotic guarantees
    than the centred (posterior-mean) variant in `expected_coverage`.

    Returns (alphas, coverage), both shape (len(alphas),).
    """
    import jax

    alphas = np.asarray(alphas) if alphas is not None else np.linspace(0.0, 1.0, 21)
    rng = np.random.default_rng(seed)

    from ..core.priors import sample_prior
    schema = task.schema

    theta_true = sample_prior(schema, n_trials, rng)
    x_true = task.simulate(theta_true, seeds=rng.integers(0, 2**31 - 1, size=n_trials))
    theta_refs = sample_prior(schema, n_trials, rng)

    # Distances in normalised [-1, 1] space: each axis weighed equally.
    theta_true_n = np.asarray(schema.normalize(theta_true.astype(np.float32)))
    theta_refs_n = np.asarray(schema.normalize(theta_refs.astype(np.float32)))

    sample_kwargs = _sample_kwargs_from(sampler, num_steps)
    ranks = np.empty(n_trials, dtype=np.float64)
    for t in range(n_trials):
        key = jax.random.PRNGKey(seed + 47 + t)
        ps = sample_posterior(
            ckpt, x_obs=x_true[t], n_samples=n_posterior_samples,
            rng=key, **sample_kwargs,
        )
        # ps.theta is in physical units (`sample_posterior` denormalises when
        # normalize_params is set); re-normalise to [-1, 1] for the distance calc.
        theta_post_n = np.asarray(schema.normalize(ps.theta.astype(np.float32)))
        ref_n = theta_refs_n[t]
        d_post = np.linalg.norm(theta_post_n - ref_n[None, :], axis=-1)
        d_true = float(np.linalg.norm(theta_true_n[t] - ref_n))
        ranks[t] = float(np.mean(d_post < d_true))

    coverage = np.zeros_like(alphas, dtype=np.float64)
    for i, a in enumerate(alphas):
        coverage[i] = float(np.mean(ranks <= float(a)))
    return alphas, coverage


def posterior_summary(samples: np.ndarray) -> dict:
    """Per-parameter summary statistics for a (N, theta_dim) posterior array."""
    s = np.asarray(samples)
    return {
        "mean": s.mean(axis=0).tolist(),
        "median": np.median(s, axis=0).tolist(),
        "std": s.std(axis=0).tolist(),
        "ci68": np.stack([np.quantile(s, 0.16, axis=0), np.quantile(s, 0.84, axis=0)], axis=-1).tolist(),
        "ci95": np.stack([np.quantile(s, 0.025, axis=0), np.quantile(s, 0.975, axis=0)], axis=-1).tolist(),
    }


# ---------------------------------------------------------------------------
# Sample-comparison diagnostics (checkpoint-aware orchestrators).
#
# The numerical kernels live in `inference.sample_compare` (array-only, no
# checkpoint/JAX). These wrappers feed them the right samples + the network's
# x-embedding for L-C2ST.
# ---------------------------------------------------------------------------

def cross_observation_divergences(
    sim_sets: list[np.ndarray],
    ref_sets: list[np.ndarray] | None,
    *,
    names: list[str] | None = None,
    labels: list[Any] | None = None,
    k: int = 5,
    bins: int = 50,
) -> dict[str, Any]:
    """KL/JSD cross-checks between simformer posteriors and a reference set.

    Produces, per observation: symmetric kNN-KL and mean per-parameter JSD
    between the simformer posterior and the cached reference (eryn) posterior;
    plus the simformer obs-vs-obs symmetric-KL matrix (so a saturated single
    metric can never hide real cross-observation structure).

    `ref_sets[i]` may be None (no reference cached for that obs); the per-obs
    row is then divergence-free but the obs-vs-obs matrix still uses the
    simformer set. Returns a dict ready for CSV + a heatmap.
    """
    from .sample_compare import divergence_matrix, posterior_divergences

    rows: list[dict] = []
    if ref_sets is not None:
        for i, (s, r) in enumerate(zip(sim_sets, ref_sets)):
            label = labels[i] if labels is not None else i
            if r is None:
                rows.append({"obs": label, "sym_kl_knn": float("nan"), "jsd_mean": float("nan")})
                continue
            d = posterior_divergences(s, r, names=names, k=k, bins=bins)
            rows.append({
                "obs": label, "sym_kl_knn": d["sym_kl_knn"], "jsd_mean": d["jsd_mean"],
                **{f"jsd_{n}": float(v) for n, v in zip(d["param_names"], d["jsd_per_param"])},
            })
    sim_matrix = divergence_matrix(sim_sets, k=k) if len(sim_sets) > 1 else np.zeros((len(sim_sets),) * 2)
    return {"rows": rows, "sim_kl_matrix": sim_matrix, "labels": labels}


def lc2st_diagnostic(
    ckpt: Any,
    theta_test: np.ndarray,
    x_test: np.ndarray,
    x_obs: np.ndarray,
    *,
    z_obs: np.ndarray | None = None,
    n_cal: int = 128,
    n_obs_draws: int = 400,
    n_null: int = 50,
    x_dim: int = 16,
    use_embedder: bool = True,
    seed: int = 0,
    sampler: Any = None,
    log: Any = None,
    z_q: np.ndarray | None = None,
) -> dict[str, Any]:
    """L-C2ST local calibration test at one observation `x_obs`.

    Likelihood-free (Linhart et al. 2023): the "true joint" class is the cached
    test pairs `(theta_test, x_test) ~ p(theta, x)`; the "q" class draws one
    `theta ~ q(.|x_i)` per cal point from the trained posterior. The classifier
    conditions on the network's PCA-reduced x-embedding (`x_dim` dims), so the
    statistic is local in observation space and the per-theta map says WHERE in
    parameter space the posterior is over/under-confident at `x_obs`.

    `z_obs` (the posterior draws at `x_obs`) may be passed in to reuse a cached
    posterior; otherwise `n_obs_draws` fresh draws are sampled. Only the `n_cal`
    q-draws at the cal points are unavoidably fresh; keep `n_cal` modest for a
    cheap demo run (the full sweep is a separate, heavier job).

    Returns the `lc2st_local` dict plus run metadata.
    """
    import jax

    from sklearn.decomposition import PCA

    from .embedding_extract import data_embedding
    from .sample_compare import lc2st_local
    from .sampling import sample_posterior

    schema = ckpt.simulation_metadata.schema
    rng = np.random.default_rng(seed)
    z_q_was_supplied = z_q is not None

    # `z_q` may be SUPPLIED. That is the whole cost of this diagnostic: class Q is
    # "one draw theta' ~ q(.|x_i) per test pair", and the post-training SBC pass
    # already draws n_post samples at every one of those same x_i, so draw 0 of
    # each SBC trial IS a valid class-Q sample, and reusing it makes L-C2ST
    # essentially free instead of the heaviest item in the suite. When supplied it
    # must be aligned row-for-row with `theta_test` / `x_test` (NaN rows where no
    # draw exists); the cal points are then the first `n_cal` rows with finite
    # draws rather than a random permutation, because a permutation would break
    # that alignment.
    if z_q is not None:
        z_q = np.asarray(z_q, dtype=np.float32)
        if len(z_q) != len(theta_test):
            raise ValueError(
                f"z_q has {len(z_q)} rows but theta_test has {len(theta_test)}; the "
                "supplied class-Q draws must be aligned row-for-row with the test "
                "pairs (one q-draw per pair)."
            )
        finite = np.isfinite(z_q).all(1)
        idx = np.flatnonzero(finite)[: int(n_cal)]
        if idx.size < 2:
            raise ValueError(
                f"only {idx.size} finite supplied q-draw(s); need at least 2."
            )
        n_cal = int(idx.size)
        th_cal = np.asarray(theta_test)[idx]
        x_cal = np.asarray(x_test)[idx]
        z_q = z_q[idx]
        if log:
            log(f"[lc2st] REUSING {n_cal} supplied q-draws (no fresh sampling)")
        sample_kwargs = _sample_kwargs_from(sampler, None)
    else:
        n_cal = int(min(n_cal, len(theta_test)))
        idx = rng.permutation(len(theta_test))[:n_cal]
        th_cal = np.asarray(theta_test)[idx]
        x_cal = np.asarray(x_test)[idx]

        sample_kwargs = _sample_kwargs_from(sampler, None)

        # One q draw per cal point (the only unavoidably-fresh sampling).
        if log:
            log(f"[lc2st] sampling q at {n_cal} cal points (1 draw each)")
        z_q = np.empty((n_cal, schema.theta_dim), dtype=np.float32)
        for t in range(n_cal):
            key = jax.random.PRNGKey(seed + 101 + t)
            ps = sample_posterior(ckpt, x_obs=x_cal[t], n_samples=1, rng=key,
                                  **sample_kwargs)
            z_q[t] = np.asarray(ps.theta[0], dtype=np.float32)
            if log and (t + 1) % 32 == 0:
                log(f"[lc2st]   q-draw {t + 1}/{n_cal}")

    # `x_obs` / `z_obs` accept EITHER one observation or a list of them. Batching
    # is not a convenience: the calibration set, the PCA and above all the
    # `n_null` permutation classifier fits are IDENTICAL for every observation,
    # since only the evaluation features depend on x_o. Looping the whole function
    # per observation therefore repeats the entire cost N times.
    _batched = isinstance(x_obs, (list, tuple))
    x_obs_all = list(x_obs) if _batched else [x_obs]

    # Network embedding of cal x + obs x, PCA-reduced to a common low-dim space.
    emb_cal_res = data_embedding(ckpt, list(x_cal), use_embedder=use_embedder)
    emb_cal = emb_cal_res["embedding"]
    emb_obs = data_embedding(ckpt, list(x_obs_all), use_embedder=use_embedder)["embedding"]
    d_eff = int(min(x_dim, emb_cal.shape[1], emb_cal.shape[0]))
    pca = PCA(n_components=d_eff, random_state=seed).fit(emb_cal)
    X_cal = pca.transform(emb_cal)
    x_obs_summaries = list(pca.transform(emb_obs))

    # Posterior draws at each x_obs (reuse cached if available).
    z_obs_all = list(z_obs) if (_batched and z_obs is not None) else (
        [z_obs] if z_obs is not None else [None] * len(x_obs_all))
    if len(z_obs_all) != len(x_obs_all):
        raise ValueError(
            f"z_obs has {len(z_obs_all)} entries but x_obs has {len(x_obs_all)}"
        )
    for k, (zo, xo) in enumerate(zip(z_obs_all, x_obs_all)):
        if zo is None:
            key = jax.random.PRNGKey(seed + 77 + k)
            zo = sample_posterior(
                ckpt, x_obs=xo, n_samples=int(n_obs_draws), rng=key, **sample_kwargs,
            ).theta
        z_obs_all[k] = np.asarray(zo, dtype=np.float32)

    # The batched statistic is a mean over draws, so unequal counts would give the
    # null a different variance per observation. Truncate to the common minimum
    # and SAY so, rather than let the p-values quietly stop being comparable.
    n_draw = min(len(z) for z in z_obs_all)
    if _batched and any(len(z) != n_draw for z in z_obs_all):
        if log:
            log(f"[lc2st] truncating all observations to {n_draw} q-draws so the "
                f"per-observation p-values stay comparable")
        z_obs_all = [z[:n_draw] for z in z_obs_all]

    # Z features = theta normalised to [-1, 1] (each axis weighted equally).
    Z_joint = np.asarray(schema.normalize(th_cal.astype(np.float32)))
    Z_q = np.asarray(schema.normalize(z_q))
    Z_obs = [np.asarray(schema.normalize(z)) for z in z_obs_all]

    out = lc2st_local(
        Z_joint, X_cal, Z_q, X_cal,
        Z_obs if _batched else Z_obs[0],
        x_obs_summaries if _batched else x_obs_summaries[0],
        n_null=int(n_null), seed=seed,
    )
    out.update({
        "n_cal": n_cal, "x_dim": d_eff, "n_obs_draws": int(n_draw),
        "embedding_kind": emb_cal_res["kind"],
        "z_q_reused": bool(z_q_was_supplied),
    })
    return out
