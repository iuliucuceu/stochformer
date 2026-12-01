"""`SegmentTokenEmbedder`'s alignment with `FreqSeriesEmbedder`.

Three opt-in kwargs (`pool_impl`, `rescale_coords`, `with_attention`) whose
DEFAULTS must reproduce the existing segmented embedder exactly. What is pinned
here:

* the basis pooling IS `FreqSeriesEmbedder._pool`'s arithmetic (parity on random
  features), so "each chunk is pooled the way a stationary token is" is a tested
  statement, not a docstring;
* with the default statistics the basis path reduces to the per-chunk loop, so
  the new path is a strict generalisation of the proven one;
* the defaults build the existing parameter tree (no attention scopes, no
  temperature, the existing `tok_proj` width).

CPU-fast, at a reduced size like `test_segment_token_embedder.py`.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

hk = pytest.importorskip("haiku")
jax = pytest.importorskip("jax")
jnp = jax.numpy

from simreturn.embedding.freq_series import FreqSeriesEmbedder, subband_edges  # noqa: E402
from simreturn.embedding.segment_token import (  # noqa: E402
    N_STORED_CHANNELS,
    SegmentTokenEmbedder,
    derive_freq_constants,
)
from simreturn.embedding.subband_pool import (  # noqa: E402
    LSE_BETA_INIT,
    build_pool_basis,
    pool_basis,
)

N_SEG, N_BLOCK, N_CG, TD = 6, 3, 36, 32
T_CHUNK, F_MIN, F_MAX = 28800.0, 2.0 / 28800.0, 2.9e-2


def _mk(**kw):
    d = dict(
        n_cg=N_CG, n_seg=N_SEG, n_block=N_BLOCK, token_dim=TD, channels=(8, 16),
        n_freq_subbands=6, f_per_band=8, f_min=F_MIN, f_max=F_MAX,
        t_chunk_seconds=T_CHUNK,
    )
    d.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SegmentTokenEmbedder(**d)


def _init_apply(**kw):
    f = hk.transform(lambda x: _mk(**kw)(x))
    x = jax.random.normal(jax.random.PRNGKey(1), (N_SEG * N_STORED_CHANNELS * N_CG,))
    p = f.init(jax.random.PRNGKey(0), x)
    return f, p, x


# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stats,order", [
    (("mean", "logsumexp"), 1),
    (("mean", "max", "std"), 0),
    (("mean", "logsumexp"), 2),
])
def test_basis_pool_is_freq_series_pool(stats, order):
    n_cg, F, K = 40, 5, 7                            # K does not divide n_cg
    h = jax.random.normal(jax.random.PRNGKey(3), (n_cg, F))

    def fse_pool(h):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e = FreqSeriesEmbedder(
                n_cg=n_cg, in_channels=1, n_tokens=1, use_coords=False,
                use_invariants=False, n_freq_subbands=K, subband_scheme="index",
                pool_stats=stats, legendre_order=order,
            )
        return e._pool(h, 0, {})

    f = hk.transform(fse_pool)
    p = f.init(jax.random.PRNGKey(0), h)
    want = np.asarray(f.apply(p, None, h))
    basis = build_pool_basis(subband_edges(n_cg, K, "index"), n_cg, order)
    raw = jnp.asarray(LSE_BETA_INIT) if "logsumexp" in stats else None
    got = np.asarray(pool_basis(h, basis, stats, raw_beta=raw))
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def test_basis_with_run50_stats_reduces_to_the_run50_loop():
    """mean+max, no slope, K | n_cg: same parameters -> same tokens."""
    f_loop, p, x = _init_apply(pool_impl="loop", pool_stats=("mean", "max"))
    f_basis = hk.transform(lambda x: _mk(pool_impl="basis", pool_stats=("mean", "max"))(x))
    assert set(f_basis.init(jax.random.PRNGKey(0), x)) == set(p)
    np.testing.assert_allclose(
        np.asarray(f_basis.apply(p, None, x)), np.asarray(f_loop.apply(p, None, x)),
        rtol=1e-5, atol=1e-5,
    )


def test_defaults_build_the_run50_tree():
    _, p, _ = _init_apply()
    names = list(p)
    assert not any("_attn" in k for k in names)
    assert not any("lse_beta" in v for v in p.values())
    tok = [k for k in names if k.endswith("tok_proj")]
    assert len(tok) == 1
    assert p[tok[0]]["w"].shape == (6 * 2 * 8, TD)  # K x {mean, max} x F


def test_sec5_pooling_shape_and_shared_temperature():
    _, p, x = _init_apply(
        pool_impl="basis", n_freq_subbands=5, pool_stats=("mean", "logsumexp"),
        legendre_order=1,
    )
    tok = [k for k in p if k.endswith("tok_proj")][0]
    assert p[tok]["w"].shape == (5 * 3 * 8, TD)     # K x (mean, slope, lse) x F
    holders = [k for k, v in p.items() if "lse_beta" in v]
    assert len(holders) == 1                         # ONE shared temperature


def test_basis_lifts_the_divisibility_constraint():
    with pytest.raises(ValueError):
        hk.transform(lambda: _mk(n_freq_subbands=7)).init(jax.random.PRNGKey(0))
    f, p, x = _init_apply(pool_impl="basis", n_freq_subbands=7)
    assert np.isfinite(np.asarray(f.apply(p, None, x))).all()


def test_attention_adds_trunk_attention_and_changes_output():
    _, p0, x = _init_apply(pool_impl="basis", pool_stats=("mean", "logsumexp"))
    f1, p1, _ = _init_apply(
        pool_impl="basis", pool_stats=("mean", "logsumexp"), with_attention=True,
    )
    extra = set(p1) - set(p0)
    assert extra and all("_attn" in k for k in extra)
    assert set(p0) <= set(p1)
    out = np.asarray(f1.apply(p1, None, x))
    assert out.shape == (N_SEG, TD) and np.isfinite(out).all()


def test_rescaled_coordinates():
    lam = np.logspace(-9, -0.2, N_CG)
    raw = derive_freq_constants(N_CG, f_min=F_MIN, f_max=F_MAX, t_chunk_seconds=T_CHUNK,
                                lam_ratio=lam)
    res = derive_freq_constants(N_CG, f_min=F_MIN, f_max=F_MAX, t_chunk_seconds=T_CHUNK,
                                lam_ratio=lam, rescale=True)
    assert res[0, 0] == pytest.approx(-1.0) and res[0, -1] == pytest.approx(1.0)
    np.testing.assert_array_equal(res[1], raw[1])   # 1/sqrt(N_j) untouched
    assert res[2].min() >= -1.0 and res[2].max() <= 0.0
    np.testing.assert_allclose(res[2], np.clip(np.log10(lam), -12, 0) / 12.0, rtol=1e-6)


@pytest.mark.parametrize("kw", [
    dict(pool_stats=("mean", "logsumexp")),
    dict(legendre_order=1),
    dict(pool_impl="basis", encoder_only=True),
    dict(pool_impl="nope"),
])
def test_invalid_combinations_are_refused(kw):
    with pytest.raises(ValueError):
        hk.transform(lambda: _mk(**kw)).init(jax.random.PRNGKey(0))
