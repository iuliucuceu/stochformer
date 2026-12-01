"""ONE posterior sweep that feeds SBC, TARP and the population width table.

WHY THIS EXISTS
---------------
`cli/diagnostics`' legacy mode (`--sweep-mode legacy`) samples twice:
`_sbc_cached` loops `sample_posterior` once per trial keyed
`PRNGKey(seed + 17 + t)` and `_tarp_trial_counts` loops it again keyed
`PRNGKey(seed + 47 + t)`, both on prefixes of the same test-pair permutation,
so the second sweep buys a second Monte-Carlo realisation of the same
observations and nothing else, at the full cost again. This module is the
shared mode, and it does two things.

**1. Draw once.** SBC needs, per trial, the truth's rank among the draws. TARP
needs, per trial, distances from the same draws to the truth and to a prior
reference point. The population width table needs the draws' marginal sd. All
three are reductions of ONE `(n_post, theta_dim)` draw block. Sharing it halves
the sweep. The statistics become dependent, which is worth saying out loud in the
report, but they were already dependent through the shared (theta, x) pairs, so
what is added is Monte-Carlo dependence on top of data dependence, not a new
class of correlation. SBC and TARP are each "necessary but not sufficient"
anyway; L-C2ST is the necessary-and-sufficient one and it is a different pass.

**2. Batch it.** `sample_posterior` recompiles on every call (scoresbibm passes
fresh drift/diffusion closures as `static_argnums`), so its cost is flat in
draws and a trial loop pays one compile per trial. `sample_posterior_batched`
vmaps over observations (score-SDE and velocity-ODE families) and compiles once
per block.

The per-trial cost is a property of the weights, the network and the sampler
family, so do not assume one: `scripts/sweep_timing.py` measures s/trial per
`obs_chunk` on the actual checkpoint, discarding the first block as the compile.
Size the array from that.

WHAT MAKES A CHUNKED SWEEP THE SAME MEASUREMENT
-----------------------------------------------
`cli/diag_chunk` splits the trial range across jobs, so the draws must not depend
on where the split falls. The looped path keys each trial on its GLOBAL index,
which is trivially split-invariant. A vmapped path cannot: `sample_posterior_
batched` folds its key on the offset WITHIN the list it is handed and builds its
vmaps over that list, so both the key and the program width depend on how the
caller sliced.

The slicing itself is therefore global. `block_tiling` cuts [0, n_trials) into
fixed blocks of `obs_chunk`, numbered from 0, ONCE, independently of the
chunking. A chunk is a contiguous run of WHOLE blocks; every block is passed to
`sample_posterior_batched` on its own, exactly `obs_chunk` wide (the final block
is short, but it is the same short block in every run), and keyed on its GLOBAL
block index. So block 37's draws are block 37's draws whether it ran alone, as
part of a 16-way split, or in a monolithic sweep
(`tests/test_sweep_equivalence.py::test_chunked_sweep_equals_monolithic`).

The batched draws are not the looped ones: a vmapped program does not reproduce
a looped one's RNG. It is the same ESTIMATOR at a different Monte-Carlo seed.
`use_batched=False` reproduces the legacy per-trial SBC draws bit for bit
(`test_unbatched_sweep_reproduces_the_legacy_sbc_draws_bit_for_bit`, same file),
which makes it the referee for the batched path; no test compares the two
distributionally.

TARP's reference points (and its jitter vectors) come from
`cli.diagnostics._tarp_refs_and_jitter`, drawn at full length; `run_sweep` takes
the full-length `theta_refs` and slices it by the block tiling, so the
references do not depend on the chunking either.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "SWEEP_KEY_BASE",
    "block_tiling",
    "blocks_for_chunk",
    "draw_block",
    "reduce_block",
    "run_sweep",
    "concat_sweeps",
]

#: Base offset of the sweep's PRNG stream. Deliberately the SBC loop's own
#: `seed + 17` (`cli.diagnostics._sbc_cached`), so `use_batched=False`
#: reproduces the legacy SBC draws trial for trial and an old sweep can be
#: re-reduced without re-sampling.
SWEEP_KEY_BASE: int = 17


# ---------------------------------------------------------------------------
# the global block tiling
# ---------------------------------------------------------------------------

def block_tiling(n_trials: int, obs_chunk: int) -> list[tuple[int, int]]:
    """Fixed global blocks of `obs_chunk` trials. Never depends on the chunking."""
    n_trials, obs_chunk = int(n_trials), int(obs_chunk)
    if n_trials <= 0:
        raise ValueError(f"n_trials must be positive, got {n_trials}")
    if obs_chunk <= 0:
        raise ValueError(f"obs_chunk must be positive, got {obs_chunk}")
    return [(lo, min(lo + obs_chunk, n_trials))
            for lo in range(0, n_trials, obs_chunk)]


def blocks_for_chunk(n_blocks: int, n_chunks: int, chunk: int) -> tuple[int, int]:
    """Half-open range of BLOCK ids owned by `chunk`. Tiles [0, n_blocks) exactly.

    Splitting on blocks rather than trials is what keeps a chunk boundary from
    ever falling inside a vmapped block, which is the only way the draws could
    depend on the split.
    """
    n_blocks, n_chunks, chunk = int(n_blocks), int(n_chunks), int(chunk)
    if not 0 <= chunk < n_chunks:
        raise ValueError(f"chunk {chunk} out of range for n_chunks={n_chunks}")
    base, rem = divmod(n_blocks, n_chunks)
    lo = chunk * base + min(chunk, rem)
    return lo, lo + base + (1 if chunk < rem else 0)


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def draw_block(
    ckpt: Any, x_block: np.ndarray, *, n_post: int, seed: int, block_id: int,
    obs_chunk: int, use_batched: bool = True, trial_offset: int = 0,
) -> np.ndarray:
    """Posterior draws `(n_block, n_post, theta_dim)` in PHYSICAL units.

    `block_id` is the GLOBAL block index and is the only thing besides the data
    that the draws depend on. `trial_offset` is used only by the unbatched
    reference path, where the key is per trial.
    """
    import jax

    from ..training.config import sampler_config_from_dict

    sampler_cfg = sampler_config_from_dict((ckpt.training_config or {}).get("sampler"))
    schema = ckpt.simulation_metadata.schema
    n = int(np.asarray(x_block).shape[0])

    if use_batched:
        from .sampling import sample_posterior_batched

        key = jax.random.fold_in(jax.random.PRNGKey(int(seed) + SWEEP_KEY_BASE),
                                 int(block_id))
        out = sample_posterior_batched(
            ckpt, list(np.asarray(x_block)), int(n_post),
            sampling_method=sampler_cfg.method,
            num_steps=int(sampler_cfg.num_steps),
            obs_chunk=int(obs_chunk), rng=key,
        )
        return np.asarray(out, dtype=np.float32)

    from .sampling import sample_posterior

    draws = np.empty((n, int(n_post), schema.theta_dim), dtype=np.float32)
    for t in range(n):
        key = jax.random.PRNGKey(int(seed) + SWEEP_KEY_BASE + int(trial_offset) + t)
        ps = sample_posterior(
            ckpt, x_obs=x_block[t], n_samples=int(n_post),
            sampling_method=sampler_cfg.method,
            num_steps=int(sampler_cfg.num_steps),
            sampling_batch_size=int(sampler_cfg.batch_size),
            rng=key,
            **dict(sampler_cfg.extras),
        )
        draws[t] = np.asarray(ps.theta[: int(n_post)], dtype=np.float32)
    return draws


# ---------------------------------------------------------------------------
# reductions: pure numpy, so they can be redone offline from stored draws
# ---------------------------------------------------------------------------

def reduce_block(
    draws: np.ndarray, theta_true: np.ndarray, theta_refs_norm: np.ndarray,
    theta_true_norm: np.ndarray, *, schema: Any,
) -> dict[str, np.ndarray]:
    """Every per-trial quantity SBC, TARP and the width table need.

    `draws` are physical; `*_norm` are already in the schema's normalised space,
    which is where TARP's random-reference distance has to be taken so that every
    axis weighs equally.
    """
    draws = np.asarray(draws)
    n, n_post, p = draws.shape

    ranks = (draws < np.asarray(theta_true)[:, None, :]).sum(axis=1).astype(np.int64)

    # Centred (posterior-mean) TARP, SPLIT-HALF. The mean must come from draws
    # that are NOT the ones the truth is ranked against: sharing them deflates the
    # draws' distances toward a centre they helped define while leaving the
    # truth's alone, so coverage reads low by ~1/n_post. Identical to
    # `cli.diagnostics._tarp_trial_counts`.
    half = max(int(n_post) // 2, 1)
    mean = draws[:, :half, :].mean(axis=1)
    d_true_c = np.linalg.norm(np.asarray(theta_true) - mean, axis=-1)
    d_post_c = np.linalg.norm(draws[:, half:, :] - mean[:, None, :], axis=-1)
    centred_count = (d_post_c < d_true_c[:, None]).sum(axis=1).astype(np.int64)
    centred_size = np.full(n, d_post_c.shape[1], dtype=np.int64)

    # Lemos random-reference TARP, in NORMALISED space.
    flat = np.asarray(schema.normalize(draws.reshape(-1, p).astype(np.float32)))
    draws_n = np.asarray(flat, dtype=np.float64).reshape(n, n_post, p)
    d_true_r = np.linalg.norm(np.asarray(theta_true_norm) - np.asarray(theta_refs_norm),
                              axis=-1)
    d_post_r = np.linalg.norm(draws_n - np.asarray(theta_refs_norm)[:, None, :], axis=-1)
    random_ref_count = (d_post_r < d_true_r[:, None]).sum(axis=1).astype(np.int64)

    return {
        "ranks": ranks,
        "centred_count": centred_count,
        "centred_size": centred_size,
        "random_ref_count": random_ref_count,
        # The population width table: per-trial posterior mean and sd (and the
        # first draw), free because the draws are already here.
        "post_mean": draws.mean(axis=1).astype(np.float32),
        "post_sd": draws.std(axis=1, ddof=1).astype(np.float32),
        "q_draw0": draws[:, 0, :].astype(np.float32),
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def run_sweep(
    ckpt: Any, theta_true: np.ndarray, x_true: np.ndarray, theta_refs: np.ndarray,
    *, n_post: int, seed: int, obs_chunk: int = 32, use_batched: bool = True,
    block_lo: int = 0, block_hi: int | None = None, n_trials_total: int | None = None,
    keep_draws: bool = False, progress_every: int = 8, verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Sweep the blocks `[block_lo, block_hi)` of the GLOBAL tiling.

    `theta_true`, `x_true` and `theta_refs` are the FULL-length arrays; the slice
    is taken here from the block tiling so a caller cannot accidentally shift the
    global block numbering by pre-slicing. `n_trials_total` defaults to
    `len(theta_true)`.
    """
    import time

    schema = ckpt.simulation_metadata.schema
    n_total = int(n_trials_total if n_trials_total is not None else theta_true.shape[0])
    blocks = block_tiling(n_total, obs_chunk)
    block_hi = len(blocks) if block_hi is None else int(block_hi)
    if not 0 <= block_lo <= block_hi <= len(blocks):
        raise ValueError(
            f"block range [{block_lo}, {block_hi}) outside [0, {len(blocks)})")

    theta_n_all = np.asarray(schema.normalize(np.asarray(theta_true, dtype=np.float32)))
    refs_n_all = np.asarray(schema.normalize(np.asarray(theta_refs, dtype=np.float32)))

    parts: list[dict[str, np.ndarray]] = []
    kept: list[np.ndarray] = []
    t0 = time.time()
    for b in range(block_lo, block_hi):
        lo, hi = blocks[b]
        draws = draw_block(
            ckpt, x_true[lo:hi], n_post=n_post, seed=seed, block_id=b,
            obs_chunk=obs_chunk, use_batched=use_batched, trial_offset=lo,
        )
        parts.append(reduce_block(
            draws, theta_true[lo:hi], refs_n_all[lo:hi], theta_n_all[lo:hi],
            schema=schema,
        ))
        if keep_draws:
            kept.append(np.asarray(draws, dtype=np.float32))
        done = b - block_lo + 1
        if verbose and progress_every and done % int(progress_every) == 0:
            el = time.time() - t0
            per = el / max(hi - blocks[block_lo][0], 1)
            print(f"[sweep] block {b} ({hi}/{n_total} trials) "
                  f"{el / 60.0:.1f} min elapsed, {per:.2f} s/trial", flush=True)

    out = concat_sweeps(parts)
    out["trial_lo"] = np.int64(blocks[block_lo][0] if block_hi > block_lo else 0)
    out["trial_hi"] = np.int64(blocks[block_hi - 1][1] if block_hi > block_lo else 0)
    out["seconds"] = np.float64(time.time() - t0)
    if keep_draws and kept:
        out["draws"] = np.concatenate(kept, axis=0)
    return out


def concat_sweeps(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate per-block (or per-chunk) reductions along the trial axis."""
    if not parts:
        return {}
    keys = [k for k in parts[0] if np.asarray(parts[0][k]).ndim >= 1]
    return {k: np.concatenate([np.asarray(p[k]) for p in parts], axis=0) for k in keys}
