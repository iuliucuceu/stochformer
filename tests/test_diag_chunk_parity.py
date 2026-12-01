"""A CHUNKED SBC / TARP sweep must equal the monolithic one bit-for-bit.

`simreturn.cli.diag_chunk` splits the trial loop of the two expensive
diagnostics across jobs (a full sweep can outlast a partition's wall-clock cap).
That is only reportable as the SAME measurement if the split changes nothing, and
three separate things could break it, each silently:

1. **The per-trial PRNG key.** SBC uses `PRNGKey(seed + 17 + t)` and TARP
   `PRNGKey(seed + 47 + t)`. If `t` were the index WITHIN a chunk, chunk 1 would
   redraw chunk 0's posteriors: the sweep would still look fine (right shape,
   plausible ranks) while containing `n_chunks` copies of the same trials.

2. **TARP's rng stream.** The reference points and BOTH jitter vectors come from
   one `default_rng(seed + 999)`. The looped form draws the reference points, then
   a jitter per trial inside the loop, then a jitter per trial in a second loop.
   `_tarp_refs_and_jitter` hoists all three into full-length draws, which is
   stream-identical only because `rng.random(n)` returns exactly the n doubles
   that n scalar calls would: asserted below, not assumed.

3. **The statistics.** `rank_to_uniform` (seed + 1) and `radius_ranks`
   (seed + 2) randomise ONCE over the whole rank matrix, so a per-chunk
   statistic is a different (and wrong) quantity. Chunks pass
   `statistics=False`; the merge computes them from the concatenation.

The sampler is stubbed with a deterministic function of the PRNG key and the
observation, so these tests are CPU-cheap and test the plumbing, which is where
the failure modes above live.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


# ---------------------------------------------------------------------------
# a tiny run: 4 parameters, a stub sampler keyed on (PRNGKey, x_obs)
# ---------------------------------------------------------------------------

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
            "sampler": {"method": "sde", "num_steps": 3, "batch_size": 8,
                        "extras": {}},
        }


class _PS:
    def __init__(self, theta):
        self.theta = theta


def _stub_sampler():
    """Draws that depend on the PRNG KEY and on x_obs, so a mis-keyed trial shows."""
    import jax

    def sample_posterior(ckpt, *, x_obs, n_samples, rng, **kw):
        seed = int(jax.random.key_data(rng)[-1]) if hasattr(jax.random, "key_data") \
            else int(np.asarray(rng)[-1])
        g = np.random.default_rng(abs(seed) % (2**31) + int(abs(float(np.sum(x_obs)))))
        d = ckpt.simulation_metadata.schema.theta_dim
        return _PS(np.asarray(g.normal(size=(int(n_samples), d)), dtype=np.float32))

    return sample_posterior


@pytest.fixture()
def _patched(monkeypatch):
    import simreturn.inference.sampling as sampling

    monkeypatch.setattr(sampling, "sample_posterior", _stub_sampler())
    schema = _schema()
    ckpt = _Ckpt(schema)
    rng = np.random.default_rng(0)
    n = 37                                  # deliberately not divisible by n_chunks
    theta = np.asarray(rng.uniform(-1, 1, size=(n, schema.theta_dim)),
                       dtype=np.float32)
    x = np.asarray(rng.normal(size=(n, 5)), dtype=np.float32)
    return ckpt, schema, theta, x, n


# ---------------------------------------------------------------------------
# the stream-order assumption the whole refactor rests on
# ---------------------------------------------------------------------------

def test_vector_draw_equals_scalar_draws():
    a = np.random.default_rng(4242)
    scalars = np.array([a.random() for _ in range(11)])
    b = np.random.default_rng(4242)
    assert np.array_equal(scalars, b.random(11)), (
        "hoisting the per-trial jitter out of the loop is only valid because "
        "rng.random(n) == n scalar rng.random() calls"
    )


# ---------------------------------------------------------------------------
# TARP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_chunks", [1, 4, 37])
def test_tarp_chunked_equals_monolithic(_patched, n_chunks):
    from simreturn.cli.diag_chunk import _bounds
    from simreturn.cli.diagnostics import (
        _tarp_cached, _tarp_reduce, _tarp_refs_and_jitter, _tarp_trial_counts,
    )

    ckpt, schema, theta, x, n = _patched
    n_post, seed = 8, 11
    mono = _tarp_cached(ckpt, theta, x, n_post=n_post, seed=seed)

    refs, jit_rr, jit_c = _tarp_refs_and_jitter(schema, n, seed)
    parts = []
    for c in range(n_chunks):
        lo, hi = _bounds(n, n_chunks, c)
        parts.append(_tarp_trial_counts(
            ckpt, theta[lo:hi], x[lo:hi], refs[lo:hi],
            n_post=n_post, seed=seed, trial_offset=lo,
        ))
    counts = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    got = _tarp_reduce(counts, jit_rr, jit_c, n_post=n_post)

    for key in ("alphas", "coverage_centred", "coverage_random_ref",
                "random_ref_ranks", "centred_ranks"):
        assert np.array_equal(mono[key], got[key]), f"{key} differs at {n_chunks} chunks"


def test_tarp_chunk_without_global_offset_is_detected(_patched):
    """Guard on failure mode 1: local trial indices must NOT reproduce the sweep."""
    from simreturn.cli.diagnostics import (
        _tarp_cached, _tarp_reduce, _tarp_refs_and_jitter, _tarp_trial_counts,
    )

    ckpt, schema, theta, x, n = _patched
    n_post, seed = 8, 11
    mono = _tarp_cached(ckpt, theta, x, n_post=n_post, seed=seed)
    refs, jit_rr, jit_c = _tarp_refs_and_jitter(schema, n, seed)
    half = n // 2
    parts = [
        _tarp_trial_counts(ckpt, theta[:half], x[:half], refs[:half],
                           n_post=n_post, seed=seed, trial_offset=0),
        # the bug: offset left at 0 for the second half
        _tarp_trial_counts(ckpt, theta[half:], x[half:], refs[half:],
                           n_post=n_post, seed=seed, trial_offset=0),
    ]
    counts = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    bad = _tarp_reduce(counts, jit_rr, jit_c, n_post=n_post)
    assert not np.array_equal(mono["centred_ranks"], bad["centred_ranks"]), (
        "the stub sampler is not key-sensitive, so these tests cannot see a "
        "mis-keyed chunk; fix the stub before trusting the parity tests"
    )


# ---------------------------------------------------------------------------
# SBC
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_chunks", [1, 5])
def test_sbc_chunked_ranks_and_statistics_equal_monolithic(_patched, n_chunks):
    from simreturn.cli.diag_chunk import _bounds
    from simreturn.cli.diagnostics import _sbc_cached, _sbc_extra_statistics

    ckpt, schema, theta, x, n = _patched
    n_post, seed = 8, 11
    r_mono, ks_mono, d_mono = _sbc_cached(
        ckpt, theta, x, n_post=n_post, seed=seed, keep_draws=True)

    ranks, draws = [], []
    for c in range(n_chunks):
        lo, hi = _bounds(n, n_chunks, c)
        r, ks, d = _sbc_cached(ckpt, theta[lo:hi], x[lo:hi], n_post=n_post,
                               seed=seed, keep_draws=True, trial_offset=lo,
                               statistics=False)
        assert np.all(np.isnan(ks)), "a chunk must not compute rank statistics"
        ranks.append(r)
        draws.append(d)
    r_got = np.concatenate(ranks, axis=0)
    d_got = np.concatenate(draws, axis=0)

    assert np.array_equal(r_mono, r_got)
    assert np.array_equal(d_mono, d_got)

    # ... and the statistics computed once over the concatenation reproduce the
    # monolithic per-parameter KS exactly (same seed + 1 stream, same matrix).
    extra = _sbc_extra_statistics(r_got, n_post, list(schema.names), schema=schema,
                                  seed=seed, theta_true=theta, draws=d_got)
    assert np.allclose(np.asarray(extra["arrays"]["ks_pvalues"]), ks_mono,
                       rtol=0, atol=0)
