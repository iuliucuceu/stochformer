"""The SHARED sweep: one draw set feeding SBC, TARP and the width table.

Two things have to hold before a shared sweep can be reported as the same
measurement the two separate sweeps were.

**1. The reductions must be IDENTICAL to the ones the legacy code computes.**
`reduce_block` recomputes SBC ranks and both TARP counts from draws. If it drifts
from `_sbc_cached` / `_tarp_trial_counts` by so much as an off-by-one in the
split-half boundary or a missing schema.normalize on the random-reference
distance, every number downstream shifts and nothing errors. So the tests below
hand the SAME draws to both implementations and demand equality.

**2. A chunked sweep must not depend on where the chunks fall.** This is harder
than it was for the looped path. `sample_posterior_batched` folds its RNG key on
the offset WITHIN the list it is handed and compiles a program as wide as that
list, so a chunk boundary inside a vmapped block would change both the draws and
the program. `inference.sweep` fixes a GLOBAL block tiling from (n_trials,
obs_chunk) once and keys each block on its global index; a chunk owns whole
blocks. The tests assert that, and assert that a MIS-KEYED block is detectable:
without that last one the parity test could pass on a stub that ignores its key.

The sampler is stubbed with a deterministic function of the key and the data, so
this file is CPU-cheap and tests the plumbing, which is where these failure modes
live.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


def _schema():
    from simreturn.core.parameters import ParameterSchema, ParameterSpec, normal_spec

    return ParameterSchema([
        ParameterSpec(name="a", group="g1", low=-2.0, high=3.0),
        ParameterSpec(name="b", group="g1", low=0.5, high=1.5),
        ParameterSpec(name="c", group="g2", low=-1.0, high=1.0),
        normal_spec("d", "g2", loc=0.0, scale=0.2),
    ])


class _Md:
    def __init__(self, schema):
        self.schema = schema


class _Ckpt:
    def __init__(self, schema):
        self.simulation_metadata = _Md(schema)
        self.training_config = {
            "sampler": {"method": "sde", "num_steps": 3, "batch_size": 8, "extras": {}},
        }


class _PS:
    def __init__(self, theta):
        self.theta = theta


def _key_seed(rng) -> int:
    import jax

    return int(jax.random.key_data(rng)[-1]) if hasattr(jax.random, "key_data") \
        else int(np.asarray(rng)[-1])


def _draws_for(seed: int, x_obs, n_samples: int, p: int) -> np.ndarray:
    g = np.random.default_rng(abs(seed) % (2 ** 31)
                              + int(abs(float(np.sum(x_obs)))))
    return np.asarray(g.normal(size=(int(n_samples), p)), dtype=np.float32)


@pytest.fixture()
def patched(monkeypatch):
    """Stub BOTH entry points, each keyed on its rng AND its data."""
    import simreturn.inference.sampling as sampling

    schema = _schema()
    p = schema.theta_dim

    def sample_posterior(ckpt, *, x_obs, n_samples, rng, **kw):
        return _PS(_draws_for(_key_seed(rng), x_obs, n_samples, p))

    def sample_posterior_batched(ckpt, x_obs_list, n_samples, *, rng=None,
                                 obs_chunk=16, **kw):
        # Mirrors the real function's key discipline: ONE key per call, folded on
        # the position within the list. With whole-block calls that position is
        # always 0, which is exactly the property the tiling relies on.
        import jax

        out = []
        for start in range(0, len(x_obs_list), int(obs_chunk)):
            k = jax.random.fold_in(rng, start)
            for x in x_obs_list[start:start + int(obs_chunk)]:
                out.append(_draws_for(_key_seed(k), x, n_samples, p))
        return np.stack(out, axis=0)

    monkeypatch.setattr(sampling, "sample_posterior", sample_posterior)
    monkeypatch.setattr(sampling, "sample_posterior_batched", sample_posterior_batched)

    rng = np.random.default_rng(0)
    n = 37                                   # deliberately not a multiple of any chunk
    theta = np.asarray(rng.uniform(-1, 1, size=(n, p)), dtype=np.float32)
    x = np.asarray(rng.normal(size=(n, 5)), dtype=np.float32)
    return _Ckpt(schema), schema, theta, x, n


# ---------------------------------------------------------------------------
# the global tiling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_trials,obs_chunk", [(37, 8), (16384, 32), (100, 32), (5, 32)])
def test_block_tiling_covers_exactly_once(n_trials, obs_chunk):
    from simreturn.inference.sweep import block_tiling

    blocks = block_tiling(n_trials, obs_chunk)
    assert blocks[0][0] == 0 and blocks[-1][1] == n_trials
    for (a, b), (c, _d) in zip(blocks, blocks[1:]):
        assert b == c and b > a
    assert all(b - a <= obs_chunk for a, b in blocks)


@pytest.mark.parametrize("n_blocks,n_chunks", [(512, 16), (5, 16), (7, 3), (1, 1)])
def test_blocks_for_chunk_tiles_exactly(n_blocks, n_chunks):
    from simreturn.inference.sweep import blocks_for_chunk

    cursor = 0
    for c in range(n_chunks):
        lo, hi = blocks_for_chunk(n_blocks, n_chunks, c)
        assert lo == cursor
        cursor = hi
    assert cursor == n_blocks


# ---------------------------------------------------------------------------
# the reductions must equal the legacy ones on the SAME draws
# ---------------------------------------------------------------------------

def test_unbatched_sweep_reproduces_the_legacy_sbc_draws_bit_for_bit(patched):
    """`use_batched=False` must BE the old SBC loop, so it can referee the new one."""
    from simreturn.cli.diagnostics import _sbc_cached
    from simreturn.inference.sweep import SWEEP_KEY_BASE, draw_block, reduce_block

    ckpt, _schema, theta, x, n = patched
    n_post, seed = 8, 11
    assert SWEEP_KEY_BASE == 17, "the sweep must reuse the legacy SBC key offset"
    ranks_legacy, _ks, draws_legacy = _sbc_cached(
        ckpt, theta, x, n_post=n_post, seed=seed, keep_draws=True, statistics=False)
    draws_sweep = draw_block(ckpt, x, n_post=n_post, seed=seed, block_id=0,
                             obs_chunk=n, use_batched=False, trial_offset=0)
    assert np.array_equal(draws_sweep, draws_legacy)
    zeros = np.zeros_like(theta)
    red = reduce_block(draws_legacy, theta, zeros, zeros, schema=ckpt.simulation_metadata.schema)
    assert np.array_equal(red["ranks"], ranks_legacy), "SBC rank reduction drifted"


def test_tarp_reduction_matches_legacy_on_IDENTICAL_draws(monkeypatch, patched):
    """The reduction formula, isolated from which draws it is fed.

    The legacy TARP keyed its own posteriors on `seed + 47 + t` while SBC used
    `seed + 17 + t`, so the two sweeps drew DIFFERENT realisations of the same
    observations, which is precisely the duplication the shared sweep removes,
    and precisely why the counts cannot be compared directly. Pinning the sampler
    to one fixed draw set makes the comparison a test of the arithmetic:
    the split-half boundary, which half defines the centre, and the fact that the
    random-reference distance is taken in NORMALISED space.
    """
    import simreturn.inference.sampling as sampling
    from simreturn.cli.diagnostics import _tarp_refs_and_jitter, _tarp_trial_counts
    from simreturn.inference.sweep import reduce_block

    ckpt, schema, theta, x, n = patched
    n_post, seed = 8, 11
    p = schema.theta_dim
    fixed = np.asarray(np.random.default_rng(7).normal(size=(n, n_post, p)),
                       dtype=np.float32)
    order = {float(np.sum(x[i])): i for i in range(n)}

    def constant_sampler(ck, *, x_obs, n_samples, rng, **kw):
        return _PS(fixed[order[float(np.sum(x_obs))]][:n_samples])

    monkeypatch.setattr(sampling, "sample_posterior", constant_sampler)

    refs, _jrr, _jc = _tarp_refs_and_jitter(schema, n, seed)
    counts_legacy = _tarp_trial_counts(ckpt, theta, x, refs, n_post=n_post,
                                       seed=seed, trial_offset=0)
    refs_n = np.asarray(schema.normalize(np.asarray(refs, dtype=np.float32)))
    theta_n = np.asarray(schema.normalize(np.asarray(theta, dtype=np.float32)))
    red = reduce_block(fixed, theta, refs_n, theta_n, schema=schema)

    for k in ("centred_count", "centred_size", "random_ref_count"):
        assert np.array_equal(red[k], counts_legacy[k]), f"{k} reduction drifted"


def test_reduce_block_width_columns_are_the_draws_own_moments(patched):
    from simreturn.inference.sweep import reduce_block

    _ckpt, schema, theta, _x, n = patched
    p = schema.theta_dim
    g = np.random.default_rng(3)
    draws = g.normal(size=(n, 16, p)).astype(np.float32)
    zeros = np.zeros((n, p), dtype=np.float32)
    red = reduce_block(draws, theta, zeros, zeros, schema=schema)
    assert np.allclose(red["post_mean"], draws.mean(axis=1), atol=1e-6)
    assert np.allclose(red["post_sd"], draws.std(axis=1, ddof=1), atol=1e-6)
    assert np.array_equal(red["q_draw0"], draws[:, 0, :])


# ---------------------------------------------------------------------------
# chunked == monolithic, on the BATCHED path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_chunks", [1, 2, 4, 5])
@pytest.mark.parametrize("obs_chunk", [4, 8])
def test_chunked_sweep_equals_monolithic(patched, n_chunks, obs_chunk):
    from simreturn.inference.sweep import (
        block_tiling, blocks_for_chunk, concat_sweeps, run_sweep,
    )

    ckpt, schema, theta, x, n = patched
    n_post, seed = 8, 11
    refs, _jrr, _jc = __import__(
        "simreturn.cli.diagnostics", fromlist=["_tarp_refs_and_jitter"]
    )._tarp_refs_and_jitter(schema, n, seed)

    mono = run_sweep(ckpt, theta, x, refs, n_post=n_post, seed=seed,
                     obs_chunk=obs_chunk, use_batched=True, keep_draws=True,
                     verbose=False)

    n_blocks = len(block_tiling(n, obs_chunk))
    parts = []
    for c in range(n_chunks):
        lo, hi = blocks_for_chunk(n_blocks, n_chunks, c)
        if lo == hi:
            continue
        parts.append(run_sweep(ckpt, theta, x, refs, n_post=n_post, seed=seed,
                               obs_chunk=obs_chunk, use_batched=True,
                               block_lo=lo, block_hi=hi, n_trials_total=n,
                               keep_draws=True, verbose=False))
    got = concat_sweeps(parts)

    for k in ("ranks", "centred_count", "centred_size", "random_ref_count",
              "post_mean", "post_sd", "q_draw0", "draws"):
        assert np.array_equal(np.asarray(mono[k]), np.asarray(got[k])), (
            f"{k} differs at n_chunks={n_chunks}, obs_chunk={obs_chunk}")


def test_a_misassigned_block_id_is_detectable(patched):
    """Guard on the guard: if the stub ignored its key, parity would be vacuous.

    Drawing block 1's data under block 0's id must produce DIFFERENT draws, or
    the parity test above proves nothing.
    """
    from simreturn.inference.sweep import block_tiling, draw_block

    ckpt, _schema, _theta, x, n = patched
    blocks = block_tiling(n, 8)
    lo, hi = blocks[1]
    right = draw_block(ckpt, x[lo:hi], n_post=8, seed=11, block_id=1, obs_chunk=8)
    wrong = draw_block(ckpt, x[lo:hi], n_post=8, seed=11, block_id=0, obs_chunk=8)
    assert not np.array_equal(right, wrong), (
        "the stub sampler is not key-sensitive, so the parity tests above cannot "
        "see a mis-keyed block; fix the stub before trusting them")


def test_obs_chunk_changes_the_tiling_and_therefore_the_sweep(patched):
    """obs_chunk is part of the measurement, which is why the merge pins it.

    Two sweeps at different obs_chunk are different Monte-Carlo realisations of
    the same estimator. Pooling their chunks would be silent and wrong, so
    `_merge_sweep` refuses when the chunks disagree on it; this test is what
    says that refusal is necessary rather than defensive.
    """
    from simreturn.inference.sweep import run_sweep
    from simreturn.cli.diagnostics import _tarp_refs_and_jitter

    ckpt, schema, theta, x, n = patched
    refs, _a, _b = _tarp_refs_and_jitter(schema, n, 11)
    a = run_sweep(ckpt, theta, x, refs, n_post=8, seed=11, obs_chunk=4,
                  use_batched=True, keep_draws=True, verbose=False)
    b = run_sweep(ckpt, theta, x, refs, n_post=8, seed=11, obs_chunk=8,
                  use_batched=True, keep_draws=True, verbose=False)
    assert not np.array_equal(a["draws"], b["draws"])
