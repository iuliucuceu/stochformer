"""`FreqSeriesEmbedder`: parity, front end, pooling, and the 1/3/6/9 rungs.

The parity tests are the load-bearing ones: they are what lets
`inference/embedding_fisher.py` load a trained earlier embedder into this
class and measure the *change* a design knob makes, rather than comparing two
unrelated networks.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import haiku as hk  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from simreturn.embedding import (  # noqa: E402
    FreqSeriesEmbedder,
    XYZAutoGlobalUNet1DEmbedder,
    XYZGlobalUNet1DEmbedder,
    default_channel_groups,
    subband_edges,
)
from simreturn.embedding.freq_series import (  # noqa: E402
    derive_grid_constants,
    dof_per_bin,
    freq_series_band_ranges,
    zscore_channel_stats,
)

N_CG = 60
THIN = (8, 16, 32)


def _transform(fn):
    return hk.without_apply_rng(hk.transform(fn))


def _run(build, x, seed=0):
    f = _transform(build)
    key = jax.random.PRNGKey(seed)
    p = f.init(key, x)
    return p, f.apply(p, x)


# ---------------------------------------------------------------------------
# Layout contract
# ---------------------------------------------------------------------------

def test_default_channel_groups_covers_the_four_rungs():
    assert default_channel_groups(1, 1) == ((0,),)
    assert default_channel_groups(3, 3) == ((0,), (1,), (2,))
    assert default_channel_groups(9, 6) == ((0,), (1,), (2,), (3, 4), (5, 6), (7, 8))
    assert default_channel_groups(9, 9) == tuple((i,) for i in range(9))
    assert default_channel_groups(9, 3) == ((0, 1, 2), (3, 4, 5), (6, 7, 8))
    with pytest.raises(ValueError, match="no default channel grouping"):
        default_channel_groups(9, 4)


def test_band_ranges_match_the_xyz_contract():
    """9 -> 6 must reproduce `_xyz_band_ranges` exactly, or shards mis-slice."""
    got = FreqSeriesEmbedder.get_band_ranges(n_cg=N_CG, in_channels=9, n_tokens=6)
    assert got == XYZGlobalUNet1DEmbedder.get_band_ranges(n_cg=N_CG)
    assert got[-1][1] == 9 * N_CG
    starts = [s for s, _ in got]
    assert starts == sorted(starts)


def test_band_ranges_partition_without_gaps():
    for in_ch, n_tok in ((1, 1), (3, 3), (9, 6), (9, 9), (9, 3)):
        br = FreqSeriesEmbedder.get_band_ranges(
            n_cg=N_CG, in_channels=in_ch, n_tokens=n_tok
        )
        assert len(br) == n_tok
        assert br[0][0] == 0 and br[-1][1] == in_ch * N_CG
        for (_, e), (s, _) in zip(br[:-1], br[1:]):
            assert e == s


def test_shard_channel_selection_matches_the_existing_rungs():
    assert FreqSeriesEmbedder.shard_channel_selection(in_channels=9) is None
    assert FreqSeriesEmbedder.shard_channel_selection(in_channels=3) == (0, 1, 2)
    assert (
        FreqSeriesEmbedder.shard_channel_selection(in_channels=3)
        == XYZAutoGlobalUNet1DEmbedder.shard_channel_selection()
    )
    assert FreqSeriesEmbedder.shard_channel_selection(in_channels=1) == (0,)


def test_bad_group_specs_are_refused():
    with pytest.raises(ValueError, match="consecutive"):
        FreqSeriesEmbedder.get_band_ranges(
            n_cg=N_CG, in_channels=3, n_tokens=3, channel_groups=((2,), (0,), (1,))
        )
    with pytest.raises(ValueError, match="n_tokens"):
        FreqSeriesEmbedder.get_band_ranges(
            n_cg=N_CG, in_channels=3, n_tokens=2, channel_groups=((0,), (1,), (2,))
        )


# ---------------------------------------------------------------------------
# Parity with the classes this replaces
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "in_ch,n_tok,old_cls",
    [(9, 6, XYZGlobalUNet1DEmbedder), (3, 3, XYZAutoGlobalUNet1DEmbedder)],
)
def test_parity_mode_reproduces_the_existing_embedder(in_ch, n_tok, old_cls):
    """Same parameter names AND same output on the same weights.

    Agreement is to float32 rounding rather than bit-exact: the pooling is one
    matmul here against a Python loop of slice-means there, so the additions
    reassociate. That is the only difference; in float64 they agree to 1e-14.
    """
    K = 5
    def new(x):
        return FreqSeriesEmbedder(
            n_cg=N_CG, in_channels=in_ch, n_tokens=n_tok, channels=THIN,
            token_dim=32, use_coords=False, use_invariants=False,
            n_freq_subbands=K, pool_stats=("mean",), name="emb",
        )(x)

    def old(x):
        return old_cls(
            n_cg=N_CG, channels=THIN, token_dim=32,
            n_freq_subbands=K, pool_stats=("mean",), name="emb",
        )(x)

    x = jax.random.normal(jax.random.PRNGKey(1), (in_ch * N_CG,))
    f_new, f_old = _transform(new), _transform(old)
    p_new = f_new.init(jax.random.PRNGKey(0), x)
    p_old = f_old.init(jax.random.PRNGKey(0), x)
    assert sorted(p_new) == sorted(p_old)
    for k in p_new:
        assert {n: v.shape for n, v in p_new[k].items()} == {
            n: v.shape for n, v in p_old[k].items()
        }
    t_new = f_new.apply(p_old, x)
    t_old = f_old.apply(p_old, x)
    assert t_new.shape == (n_tok, 32)
    assert np.allclose(np.asarray(t_new), np.asarray(t_old), rtol=0, atol=1e-5)


def test_parity_is_exact_in_float64():
    """The float32 gap really is reassociation, not a different computation."""
    jax.config.update("jax_enable_x64", True)
    try:
        K = 5
        def new(x):
            return FreqSeriesEmbedder(
                n_cg=N_CG, in_channels=9, n_tokens=6, channels=THIN, token_dim=32,
                use_coords=False, use_invariants=False, n_freq_subbands=K,
                pool_stats=("mean",), name="emb")(x)

        def old(x):
            return XYZGlobalUNet1DEmbedder(
                n_cg=N_CG, channels=THIN, token_dim=32, n_freq_subbands=K,
                pool_stats=("mean",), name="emb")(x)

        x = jax.random.normal(jax.random.PRNGKey(1), (9 * N_CG,), dtype=jnp.float64)
        f_new, f_old = _transform(new), _transform(old)
        p = f_old.init(jax.random.PRNGKey(0), x)
        d = float(jnp.abs(f_new.apply(p, x) - f_old.apply(p, x)).max())
        assert d < 1e-12, d
    finally:
        jax.config.update("jax_enable_x64", False)


# ---------------------------------------------------------------------------
# Fixed front end
# ---------------------------------------------------------------------------

def _encode_scale_free(S, mean, std):
    """Numpy reference for the shard representation the embedder consumes.

    Mirrors `data/whitening.MatrixWhitening.to_scale_free_9channel` in BAND
    order, then applies the writer's per-channel z-score.
    """
    n = S.shape[0]
    u = np.empty((9, n))
    diag = np.real(np.einsum("fkk->fk", S))
    u[0:3] = np.log10(diag).T
    for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        g = S[:, i, j] / np.sqrt(diag[:, i] * diag[:, j])
        u[3 + 2 * k] = np.real(g)
        u[4 + 2 * k] = np.imag(g)
    return (u - np.asarray(mean)[:, None]) / np.asarray(std)[:, None]


def _random_hpd(n, rng, scale_decades=6.0):
    A = rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3))
    S = A @ np.conjugate(np.transpose(A, (0, 2, 1))) + 3 * np.eye(3)[None]
    # Give the diagonals a wide per-bin scale spread, which is the regime that
    # overflows a naive determinant in float32.
    s = 10.0 ** rng.uniform(-scale_decades / 2, scale_decades / 2, size=n)
    return S * s[:, None, None]


def test_invariants_match_numpy_over_a_wide_dynamic_range():
    rng = np.random.default_rng(7)
    S = _random_hpd(N_CG, rng, scale_decades=8.0)
    mean = np.array([1.0, 0.5, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    std = np.array([2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    u = _encode_scale_free(S, mean, std)

    tr = np.real(np.einsum("fkk->f", S))
    tr_S2 = np.real(np.einsum("fij,fji->f", S, S))
    want = np.stack(
        [
            np.log10(tr),
            0.5 * (tr ** 2 - tr_S2) / tr ** 2,
            np.real(np.linalg.det(S)) / tr ** 3,
        ],
        axis=-1,
    )

    def build(x):
        emb = FreqSeriesEmbedder(
            n_cg=N_CG, in_channels=9, n_tokens=6, channels=THIN, token_dim=8,
            use_coords=False, use_invariants=True,
            zscore_mean=mean.tolist(), zscore_std=std.tolist(), name="emb",
        )
        h = jnp.transpose(x.reshape(9, N_CG), (1, 0))
        return emb._front_end(h)

    f = _transform(build)
    x = jnp.asarray(u.reshape(-1), dtype=jnp.float32)
    got = np.asarray(f.apply(f.init(jax.random.PRNGKey(0), x), x))
    assert got.shape == (N_CG, 12)          # 9 data + 3 invariants, no coords
    # log10 tr spans 8 decades here, so compare it in absolute dex.
    assert np.abs(got[:, 9] - want[:, 0]).max() < 1e-3
    assert np.abs(got[:, 10] - want[:, 1]).max() < 1e-4
    assert np.abs(got[:, 11] - want[:, 2]).max() < 1e-5
    # Bounds that hold for ANY HPD 3x3, which is why these are the invariants a
    # generic embedder may always switch on.
    assert (got[:, 10] >= -1e-6).all() and (got[:, 10] <= 1 / 3 + 1e-6).all()
    assert (got[:, 11] >= -1e-6).all() and (got[:, 11] <= 1 / 27 + 1e-6).all()


def test_invariants_are_invariant_under_unitary_rotation():
    """The point of calling them invariants: a change of TDI basis must not move
    them. This is what makes them safe to hand a network that may be fed XYZ or
    AET, and it is a real check on the rebuild-from-coherence path."""
    rng = np.random.default_rng(11)
    S = _random_hpd(N_CG, rng, scale_decades=2.0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    S_rot = q.conj().T[None] @ S @ q[None]
    mean = np.zeros(9)
    std = np.ones(9)

    def probe(Smat):
        u = _encode_scale_free(Smat, mean, std)

        def build(x):
            emb = FreqSeriesEmbedder(
                n_cg=N_CG, in_channels=9, n_tokens=6, channels=THIN, token_dim=8,
                use_coords=False, use_invariants=True,
                zscore_mean=mean.tolist(), zscore_std=std.tolist(), name="emb")
            return emb._front_end(jnp.transpose(x.reshape(9, N_CG), (1, 0)))

        f = _transform(build)
        x = jnp.asarray(u.reshape(-1), dtype=jnp.float32)
        return np.asarray(f.apply(f.init(jax.random.PRNGKey(0), x), x))[:, 9:12]

    a, b = probe(S), probe(S_rot)
    assert np.abs(a - b).max() < 1e-4


def test_auto_rung_gets_trace_only():
    mean, std = np.zeros(3), np.ones(3)
    rng = np.random.default_rng(3)
    log_d = rng.uniform(-4, 4, size=(3, N_CG))

    def build(x):
        emb = FreqSeriesEmbedder(
            n_cg=N_CG, in_channels=3, n_tokens=3, channels=THIN, token_dim=8,
            use_coords=False, use_invariants=True,
            zscore_mean=mean.tolist(), zscore_std=std.tolist(), name="emb")
        return emb._front_end(jnp.transpose(x.reshape(3, N_CG), (1, 0)))

    f = _transform(build)
    x = jnp.asarray(log_d.reshape(-1), dtype=jnp.float32)
    got = np.asarray(f.apply(f.init(jax.random.PRNGKey(0), x), x))
    assert got.shape == (N_CG, 4)
    want = np.log10(np.power(10.0, log_d).sum(axis=0))
    assert np.abs(got[:, 3] - want).max() < 1e-3


def test_single_channel_rung_drops_the_invariant_block():
    """tr IS the one channel there, so the block would be a duplicate."""
    emb_kwargs = dict(
        n_cg=N_CG, in_channels=1, n_tokens=1, channels=THIN, token_dim=8,
        use_coords=False, use_invariants=True,
        zscore_mean=[0.0], zscore_std=[1.0],
    )
    holder = {}

    def build(x):
        emb = FreqSeriesEmbedder(name="emb", **emb_kwargs)
        holder["n"] = emb.n_input_features
        return emb(x)

    x = jax.random.normal(jax.random.PRNGKey(0), (N_CG,))
    _, tok = _run(build, x)
    assert holder["n"] == 1
    assert tok.shape == (1, 8)


def test_invariants_without_zscore_stats_warn_and_disable():
    def build(x):
        emb = FreqSeriesEmbedder(
            n_cg=N_CG, in_channels=9, n_tokens=6, channels=THIN, token_dim=8,
            use_coords=False, use_invariants=True, name="emb")
        assert emb.use_invariants is False
        return emb(x)

    x = jax.random.normal(jax.random.PRNGKey(0), (9 * N_CG,))
    with pytest.warns(UserWarning, match="invariant channels are DISABLED"):
        _run(build, x)


def test_template_contractions_are_scale_free_and_correct():
    rng = np.random.default_rng(5)
    S = _random_hpd(N_CG, rng, scale_decades=4.0)
    t = rng.normal(size=(3,)) + 1j * rng.normal(size=(3,))
    B = np.broadcast_to(np.outer(t, np.conjugate(t)), (1, N_CG, 3, 3)).copy()
    mean, std = np.zeros(9), np.ones(9)
    u = _encode_scale_free(S, mean, std)

    tr = np.real(np.einsum("fkk->f", S))
    num = np.real(np.einsum("ij,fij->f", np.conjugate(B[0, 0]), S))
    nrm = np.sqrt(np.real(np.sum(np.abs(B[0, 0]) ** 2)))
    want = num / (nrm * tr)

    def build(x):
        emb = FreqSeriesEmbedder(
            n_cg=N_CG, in_channels=9, n_tokens=6, channels=THIN, token_dim=8,
            use_coords=False, use_invariants=False, extra_contractions=B,
            zscore_mean=mean.tolist(), zscore_std=std.tolist(), name="emb")
        return emb._front_end(jnp.transpose(x.reshape(9, N_CG), (1, 0)))

    f = _transform(build)
    x = jnp.asarray(u.reshape(-1), dtype=jnp.float32)
    got = np.asarray(f.apply(f.init(jax.random.PRNGKey(0), x), x))
    assert got.shape == (N_CG, 10)
    assert np.abs(got[:, 9] - want).max() < 1e-4


def test_template_contractions_need_the_full_matrix():
    with pytest.raises(ValueError, match="in_channels=9"):
        def build(x):
            return FreqSeriesEmbedder(
                n_cg=N_CG, in_channels=3, n_tokens=3, channels=THIN, token_dim=8,
                use_invariants=False, use_coords=False,
                extra_contractions=np.zeros((1, N_CG, 3, 3)),
                zscore_mean=[0.0] * 3, zscore_std=[1.0] * 3, name="emb")(x)

        _run(build, jax.random.normal(jax.random.PRNGKey(0), (3 * N_CG,)))


# ---------------------------------------------------------------------------
# Coordinate channels
# ---------------------------------------------------------------------------

def test_grid_constants_are_derived_from_json_safe_scalars():
    c = derive_grid_constants(
        N_CG, f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, cg_scheme="log"
    )
    assert c.shape == (2, N_CG)
    assert np.isclose(c[0, 0], -1.0) and np.isclose(c[0, -1], 1.0)
    assert np.all(np.diff(c[0]) > 0)
    dof = dof_per_bin(
        N_CG, f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, cg_scheme="log"
    )
    assert dof.min() >= 1.0
    assert np.allclose(1.0 / np.sqrt(dof), c[1], atol=1e-6)


def test_dof_channel_is_flat_on_a_log_grid_and_spread_on_a_hybrid_one():
    """The reason the DOF channel is worth its bin is `hybrid_fourier`.

    A geomspace fine grid under a geomspace coarse grid gives every coarse bin
    the same fine-bin COUNT, which is the DOF convention `reference/whittle.py`
    uses, so on `cg_scheme="log"` this channel is essentially a constant. On the
    hybrid grid it runs from 1 in the linear head to
    hundreds in the log tail, and an unweighted pool over a sub-band spanning
    that range is not an estimator of anything.
    """
    kw = dict(f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6)
    d_log = dof_per_bin(N_CG, cg_scheme="log", **kw)
    d_hyb = dof_per_bin(N_CG, cg_scheme="hybrid_fourier", **kw)
    # Exactly constant across the interior; the two end bins are half-width
    # because the coarse edges are geometric midpoints, so they carry half.
    assert d_log[1:-1].max() / d_log[1:-1].min() == 1.0
    assert d_hyb.min() == 1.0
    assert d_hyb.max() / d_hyb.min() > 100


def test_missing_grid_scalars_warn_and_zero_the_coordinates():
    with pytest.warns(UserWarning, match="coordinate channels are zeroed"):
        c = derive_grid_constants(N_CG)
    assert np.all(c == 0.0)


def test_coordinate_channels_reach_the_front_end():
    def build(x):
        emb = FreqSeriesEmbedder(
            n_cg=N_CG, in_channels=3, n_tokens=3, channels=THIN, token_dim=8,
            use_coords=True, use_invariants=False,
            f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, cg_scheme="log",
            name="emb")
        assert emb.n_input_features == 5
        return emb._front_end(jnp.transpose(x.reshape(3, N_CG), (1, 0)))

    f = _transform(build)
    x = jnp.zeros((3 * N_CG,))
    got = np.asarray(f.apply(f.init(jax.random.PRNGKey(0), x), x))
    want = derive_grid_constants(
        N_CG, f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, cg_scheme="log"
    )
    assert np.allclose(got[:, 3], want[0], atol=1e-6)
    assert np.allclose(got[:, 4], want[1], atol=1e-6)


# ---------------------------------------------------------------------------
# Sub-band edges
# ---------------------------------------------------------------------------

def test_index_scheme_matches_equal_width_when_it_divides():
    e = subband_edges(60, 5, "index")
    assert list(e) == [0, 12, 24, 36, 48, 60]


def test_index_scheme_does_not_require_divisibility():
    """The existing embedders refuse `n_cg % K != 0`; this one must not."""
    e = subband_edges(500, 7, "index")
    assert e[0] == 0 and e[-1] == 500
    assert np.all(np.diff(e) >= 1)
    assert len(e) == 8


def test_equal_dof_puts_equal_statistical_weight_in_each_slot():
    # A production grid size, because equal-dof is granularity-limited: it can
    # only equalise down to the largest single coarse bin's DOF.
    n_cg, K = 500, 10
    dof = dof_per_bin(
        n_cg, f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6,
        cg_scheme="hybrid_fourier",
    )
    e_idx = subband_edges(n_cg, K, "index")
    e_dof = subband_edges(n_cg, K, "equal_dof", dof=dof)
    tot_idx = np.array([dof[a:b].sum() for a, b in zip(e_idx[:-1], e_idx[1:])])
    tot_dof = np.array([dof[a:b].sum() for a, b in zip(e_dof[:-1], e_dof[1:])])
    # Equal-index slots differ in underlying Fourier-bin count by more than two
    # orders of magnitude on the hybrid grid; equal-dof slots agree to 5%.
    assert tot_idx.max() / tot_idx.min() > 100
    assert tot_dof.max() / tot_dof.min() < 1.1


def test_subband_schemes_never_produce_an_empty_slot():
    dof = dof_per_bin(
        N_CG, f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6,
        cg_scheme="hybrid_fourier",
    )
    lf = derive_grid_constants(
        N_CG, f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, cg_scheme="log"
    )[0].astype(np.float64)
    for scheme, kw in (
        ("index", {}), ("log_f", {"log_f": lf}), ("equal_dof", {"dof": dof}),
    ):
        # K = 20 at n_cg = 60 is the case that caught the monotonicity-repair
        # bug: the forward pass walked the LAST edge past n_cg and the backward
        # repair then left four empty trailing sub-bands.
        for K in (1, 2, 7, 20, 31, N_CG - 1, N_CG):
            e = subband_edges(N_CG, K, scheme, **kw)
            assert len(e) == K + 1
            assert e[0] == 0 and e[-1] == N_CG, (scheme, K)
            assert np.all(np.diff(e) >= 1), (scheme, K)
            assert e.max() <= N_CG and e.min() >= 0, (scheme, K)


def test_subband_scheme_falls_back_when_the_grid_is_absent():
    with pytest.warns(UserWarning, match="falling back to 'index'"):
        e = subband_edges(N_CG, 5, "equal_dof", dof=None)
    assert list(e) == list(subband_edges(N_CG, 5, "index"))


# ---------------------------------------------------------------------------
# Pooling
# ---------------------------------------------------------------------------

def _pool_of(features, **kw):
    """Apply the pooling stage alone to a known `(n_cg, F)` feature map."""
    F = features.shape[1]
    defaults = dict(
        n_cg=N_CG, in_channels=9, n_tokens=6, channels=THIN, token_dim=8,
        use_coords=False, use_invariants=False, f_per_band=F,
    )
    defaults.update(kw)

    def build(h):
        return FreqSeriesEmbedder(name="emb", **defaults)._pool(h, 0)

    f = _transform(build)
    h = jnp.asarray(features, dtype=jnp.float32)
    return np.asarray(f.apply(f.init(jax.random.PRNGKey(0), h), h))


def test_mean_pool_is_the_subband_mean():
    rng = np.random.default_rng(2)
    h = rng.normal(size=(N_CG, 4))
    got = _pool_of(h, n_freq_subbands=6, pool_stats=("mean",))
    e = subband_edges(N_CG, 6, "index")
    want = np.concatenate([h[a:b].mean(axis=0) for a, b in zip(e[:-1], e[1:])])
    assert np.allclose(got, want, atol=1e-5)


def test_dof_weighted_mean_is_the_precision_weighted_mean():
    rng = np.random.default_rng(4)
    h = rng.normal(size=(N_CG, 3))
    kw = dict(
        f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, cg_scheme="log",
        n_freq_subbands=5, pool_stats=("mean",), pool_weights="dof",
    )
    got = _pool_of(h, **kw)
    dof = dof_per_bin(N_CG, f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6)
    e = subband_edges(N_CG, 5, "index")
    want = np.concatenate([
        (h[a:b] * dof[a:b, None]).sum(axis=0) / dof[a:b].sum()
        for a, b in zip(e[:-1], e[1:])
    ])
    assert np.allclose(got, want, atol=1e-5)
    # And it is genuinely different from the unweighted mean on a log grid.
    plain = _pool_of(h, n_freq_subbands=5, pool_stats=("mean",))
    assert np.abs(got - plain).max() > 1e-3


def test_legendre_modes_are_slope_and_curvature():
    """Mode 0 = weighted mean, mode 1 = slope, mode 2 = curvature, and modes
    above the feature's own degree are EXACTLY zero.

    The last part is the reason these are weighted-least-squares coefficients
    and not projections onto `P_p(xi)`: the Legendre polynomials are orthogonal
    under an integral, not under an n-point sum, so a naive mode 2 leaks a term
    proportional to the sub-band mean (7% of it at n = 15).
    """
    K = 4
    idx = np.arange(N_CG, dtype=np.float64)
    h = np.stack([idx, np.ones_like(idx)], axis=-1)
    got = _pool_of(h, n_freq_subbands=K, pool_stats=("mean",), legendre_order=2)
    got = got.reshape(K, 3, 2)          # (K, [mean, slope, curvature], F)
    e = subband_edges(N_CG, K, "index")
    for k, (a, b) in enumerate(zip(e[:-1], e[1:])):
        seg = idx[a:b]
        assert np.isclose(got[k, 0, 0], seg.mean(), atol=1e-3)
        # xi spans [-1, 1] over the sub-band, so d(idx)/d(xi) is its half-range.
        assert np.isclose(got[k, 1, 0], 0.5 * (seg[-1] - seg[0]), rtol=1e-4)
        assert abs(got[k, 2, 0]) < 1e-3          # linear feature, no curvature
        # The constant feature has no slope and no curvature either.
        assert np.isclose(got[k, 0, 1], 1.0, atol=1e-5)
        assert abs(got[k, 1, 1]) < 1e-4 and abs(got[k, 2, 1]) < 1e-4


def test_legendre_mode_2_recovers_a_known_curvature():
    K = 3
    e = subband_edges(N_CG, K, "index")
    idx = np.arange(N_CG, dtype=np.float64)
    xi = np.zeros(N_CG)
    for a, b in zip(e[:-1], e[1:]):
        xi[a:b] = np.linspace(-1.0, 1.0, b - a)
    h = (2.0 + 3.0 * xi + 5.0 * xi ** 2)[:, None]
    got = _pool_of(h, n_freq_subbands=K, pool_stats=("mean",), legendre_order=2)
    got = got.reshape(K, 3, 1)
    assert np.allclose(got[:, 1, 0], 3.0, rtol=1e-4)
    assert np.allclose(got[:, 2, 0], 5.0, rtol=1e-4)


def test_shape_modes_are_zero_where_a_subband_is_too_narrow():
    """A one-bin sub-band cannot carry a slope; the mode must be zero, not a
    least-squares fit to a single point."""
    got = _pool_of(
        np.arange(N_CG, dtype=np.float64)[:, None],
        n_freq_subbands=N_CG, pool_stats=("mean",), legendre_order=1,
    ).reshape(N_CG, 2, 1)
    assert np.allclose(got[:, 0, 0], np.arange(N_CG), atol=1e-3)
    assert np.abs(got[:, 1, 0]).max() == 0.0


def test_max_pool_finds_a_single_bin_spike_that_the_mean_dilutes():
    K = 4
    h = np.zeros((N_CG, 1))
    h[7, 0] = 10.0
    m = _pool_of(h, n_freq_subbands=K, pool_stats=("mean",))
    x = _pool_of(h, n_freq_subbands=K, pool_stats=("max",))
    width = N_CG // K
    assert np.isclose(m[0], 10.0 / width, atol=1e-5)     # diluted by the width
    assert np.isclose(x[0], 10.0, atol=1e-5)             # not diluted


def test_logsumexp_is_bracketed_by_mean_and_max_and_has_a_gradient():
    K = 3
    rng = np.random.default_rng(9)
    h = rng.normal(size=(N_CG, 1)) * 2.0
    m = _pool_of(h, n_freq_subbands=K, pool_stats=("mean",))
    x = _pool_of(h, n_freq_subbands=K, pool_stats=("max",))
    l = _pool_of(h, n_freq_subbands=K, pool_stats=("logsumexp",))
    assert np.all(l >= m - 1e-4) and np.all(l <= x + 1e-4)

    # `max` has zero gradient except at the argmax; logsumexp does not, which is
    # the reason it is the default spike statistic for a score network.
    def grads(stat):
        def build(hh):
            return FreqSeriesEmbedder(
                n_cg=N_CG, in_channels=9, n_tokens=6, channels=THIN, token_dim=8,
                use_coords=False, use_invariants=False, f_per_band=1,
                n_freq_subbands=K, pool_stats=(stat,), name="emb")._pool(hh, 0).sum()
        f = _transform(build)
        hh = jnp.asarray(h, dtype=jnp.float32)
        p = f.init(jax.random.PRNGKey(0), hh)
        return np.asarray(jax.grad(lambda z: f.apply(p, z))(hh))

    g_max, g_lse = grads("max"), grads("logsumexp")
    assert (np.abs(g_max) > 1e-12).sum() == K            # one live bin per slot
    assert (np.abs(g_lse) > 1e-12).sum() == N_CG         # every bin


def test_std_pool_reports_within_subband_scatter():
    K = 3
    rng = np.random.default_rng(6)
    h = rng.normal(size=(N_CG, 2))
    got = _pool_of(h, n_freq_subbands=K, pool_stats=("std",)).reshape(K, 2)
    e = subband_edges(N_CG, K, "index")
    want = np.stack([h[a:b].std(axis=0) for a, b in zip(e[:-1], e[1:])])
    assert np.allclose(got, want, atol=1e-4)


def test_pool_stat_order_is_k_major():
    """K-major is what makes single-stat parity a weight-transferable layout."""
    K = 3
    rng = np.random.default_rng(8)
    h = rng.normal(size=(N_CG, 2))
    got = _pool_of(h, n_freq_subbands=K, pool_stats=("mean", "max"))
    e = subband_edges(N_CG, K, "index")
    want = np.concatenate([
        np.concatenate([h[a:b].mean(axis=0), h[a:b].max(axis=0)])
        for a, b in zip(e[:-1], e[1:])
    ])
    assert np.allclose(got, want, atol=1e-5)


def test_pooling_with_nothing_selected_is_refused():
    def build(x):
        return FreqSeriesEmbedder(
            n_cg=N_CG, in_channels=9, n_tokens=6, channels=THIN, pool_stats=(),
            legendre_order=0, attn_pool_heads=0, use_coords=False,
            use_invariants=False, name="emb",
        )(x)

    with pytest.raises(ValueError, match="would emit nothing"):
        _run(build, jax.random.normal(jax.random.PRNGKey(0), (9 * N_CG,)))


# ---------------------------------------------------------------------------
# Full forward, every rung and every optional stage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("in_ch,n_tok", [(1, 1), (3, 3), (9, 6), (9, 9)])
def test_forward_shapes_across_the_rungs(in_ch, n_tok):
    def build(x):
        return FreqSeriesEmbedder(
            n_cg=N_CG, in_channels=in_ch, n_tokens=n_tok, channels=THIN,
            token_dim=16, use_coords=True, use_invariants=False,
            f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6,
            n_freq_subbands=5, pool_stats=("mean", "max"), name="emb")(x)

    x = jax.random.normal(jax.random.PRNGKey(0), (in_ch * N_CG,))
    _, tok = _run(build, x)
    assert tok.shape == (n_tok, 16)
    assert np.all(np.isfinite(np.asarray(tok)))


@pytest.mark.parametrize("trunk", ["unet", "encoder"])
def test_everything_on_forward(trunk):
    mean, std = np.zeros(9).tolist(), np.ones(9).tolist()

    def build(x):
        return FreqSeriesEmbedder(
            n_cg=N_CG, in_channels=9, n_tokens=6, channels=THIN, token_dim=16,
            trunk=trunk, use_coords=True, use_invariants=True,
            zscore_mean=mean, zscore_std=std,
            f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6,
            n_freq_subbands=5, subband_scheme="equal_dof",
            pool_stats=("mean", "std", "max", "logsumexp"), legendre_order=2,
            pool_weights="dof", attn_pool_heads=2, attn_pool_dim=8,
            shared_token_head=True, name="emb")(x)

    x = jax.random.normal(jax.random.PRNGKey(0), (9 * N_CG,)) * 0.1
    p, tok = _run(build, x)
    assert tok.shape == (6, 16)
    assert np.all(np.isfinite(np.asarray(tok)))
    names = set(p)
    assert any("group_id" in n for n in names)
    assert any("attn_query" in k for n in names for k in p[n])
    # One shared head, not six.
    assert sum("tok_proj" in n for n in names) == 1
    assert not any("tok0_proj" in n for n in names)


def test_encoder_trunk_is_cheaper_and_still_pools_the_full_band():
    def count(trunk):
        def build(x):
            return FreqSeriesEmbedder(
                n_cg=N_CG, in_channels=9, n_tokens=6, channels=THIN,
                token_dim=16, trunk=trunk, use_coords=False,
                use_invariants=False, n_freq_subbands=5, name="emb")(x)

        p, tok = _run(build, jax.random.normal(jax.random.PRNGKey(0), (9 * N_CG,)))
        assert tok.shape == (6, 16)
        return sum(v.size for m in p.values() for v in m.values())

    n_unet, n_enc = count("unet"), count("encoder")
    assert n_enc < n_unet


def test_shared_token_head_is_size_independent():
    """The 1/3/6/9 family as one set of weights: only the group-ID table grows."""
    def n_params(n_tok, in_ch):
        def build(x):
            return FreqSeriesEmbedder(
                n_cg=N_CG, in_channels=in_ch, n_tokens=n_tok, channels=THIN,
                token_dim=16, use_coords=False, use_invariants=False,
                n_freq_subbands=5, shared_token_head=True, name="emb")(x)

        p, _ = _run(build, jax.random.normal(jax.random.PRNGKey(0), (in_ch * N_CG,)))
        return {k: {n: v.shape for n, v in m.items()} for k, m in p.items()}

    a, b = n_params(3, 3), n_params(6, 9)
    shared = set(a) & set(b)
    changed = {k for k in shared if a[k] != b[k]}
    # Only the input conv (3 vs 9 channels), the per-token feature expansion and
    # the group-ID table may change shape.
    assert changed <= {"emb/init_conv", "emb/output_proj", "emb/group_id"}, changed


def test_tokens_depend_on_every_frequency_bin():
    """Guard against a pooling bug that silently drops a slice of the band."""
    def build(x):
        return FreqSeriesEmbedder(
            n_cg=N_CG, in_channels=3, n_tokens=3, channels=THIN, token_dim=8,
            use_coords=False, use_invariants=False, n_freq_subbands=5,
            pool_stats=("mean",), name="emb")(x).sum()

    f = _transform(build)
    x = jax.random.normal(jax.random.PRNGKey(0), (3 * N_CG,))
    p = f.init(jax.random.PRNGKey(0), x)
    g = np.asarray(jax.grad(lambda z: f.apply(p, z))(x)).reshape(3, N_CG)
    assert (np.abs(g) > 0).all()


def test_kwargs_round_trip_through_json():
    """Everything the embedder needs must survive `embedder_extra_kwargs`."""
    import json

    kwargs = dict(
        n_cg=N_CG, in_channels=9, n_tokens=6, channels=list(THIN), token_dim=16,
        use_coords=True, use_invariants=True,
        zscore_mean=[0.0] * 9, zscore_std=[1.0] * 9,
        f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, cg_scheme="log",
        n_freq_subbands=5, subband_scheme="equal_dof",
        pool_stats=["mean", "max"], legendre_order=1, pool_weights="dof",
    )
    restored = json.loads(json.dumps(kwargs))

    def build(x):
        return FreqSeriesEmbedder(name="emb", **restored)(x)

    x = jax.random.normal(jax.random.PRNGKey(0), (9 * N_CG,)) * 0.1
    _, tok = _run(build, x)
    assert tok.shape == (6, 16)
    assert FreqSeriesEmbedder.get_band_ranges(**restored) == freq_series_band_ranges(
        N_CG, default_channel_groups(9, 6)
    )


# ---------------------------------------------------------------------------
# Z-score expansion
# ---------------------------------------------------------------------------

def test_zscore_channel_stats_expands_the_six_writer_nodes_to_nine_channels():
    class _ZS:
        mean = np.array([0.0, 0.0, 10.0, 11.0, 12.0, 20.0, 21.0, 22.0])
        std = np.array([1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])

    groups = default_channel_groups(9, 6)
    m, s = zscore_channel_stats(_ZS(), theta_dim=2, groups=groups)
    assert m == [10.0, 11.0, 12.0, 20.0, 20.0, 21.0, 21.0, 22.0, 22.0]
    assert s == [2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 6.0, 7.0, 7.0]
    # Auto-only rung slices the same expansion.
    m3, s3 = zscore_channel_stats(
        _ZS(), theta_dim=2, groups=groups, channel_selection=(0, 1, 2)
    )
    assert m3 == [10.0, 11.0, 12.0] and s3 == [2.0, 3.0, 4.0]


def test_zscore_channel_stats_refuses_a_mismatched_sidecar():
    class _ZS:
        mean = np.zeros(4)
        std = np.ones(4)

    with pytest.raises(ValueError, match="different band layout"):
        zscore_channel_stats(_ZS(), theta_dim=2, groups=default_channel_groups(9, 6))


def test_embedder_builds_inside_a_jit_trace():
    """Constructing the module inside `jax.jit` must work, with every optional
    stage on.

    Not hypothetical: `inference/embedding_fisher.summary_fisher` jits the whole
    draw-and-embed call, so the embedder's `__init__` runs under a trace. Reading
    `self._log_f` back off `self._coords` after `jnp.asarray` stages a `device_put` and
    yields a TRACER (`TracerArrayConversionError`). The plain `hk.transform` tests do
    not catch it because they never trace the construction.
    """
    kwargs = dict(
        n_cg=N_CG, in_channels=9, n_tokens=6, channels=THIN, token_dim=16,
        use_coords=True, use_invariants=True,
        zscore_mean=[0.0] * 9, zscore_std=[1.0] * 9,
        f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, cg_scheme="hybrid_fourier",
        n_freq_subbands=5, subband_scheme="equal_dof", pool_weights="dof",
        pool_stats=("mean", "logsumexp"), legendre_order=1,
        attn_pool_heads=2, attn_pool_dim=8,
    )

    def build(x):
        return FreqSeriesEmbedder(name="emb", **kwargs)(x)

    f = _transform(build)
    x = jax.random.normal(jax.random.PRNGKey(0), (9 * N_CG,)) * 0.1
    p = f.init(jax.random.PRNGKey(0), x)
    # The construction happens inside the traced function, both here...
    tok = jax.jit(lambda pp, xx: f.apply(pp, xx))(p, x)
    assert tok.shape == (6, 16)
    assert np.all(np.isfinite(np.asarray(tok)))
    # ...and under vmap+jit, which is how the Fisher harness calls it.
    xs = jnp.stack([x, 2 * x])
    toks = jax.jit(jax.vmap(lambda xx: f.apply(p, xx)))(xs)
    assert toks.shape == (2, 6, 16)


# ---------------------------------------------------------------------------
# Weighted contractions and extended grid constants
# ---------------------------------------------------------------------------
# `extra_contraction_weights` is THE matched-filter knob. Unweighted, a
# contraction channel is `Re tr(B^H S)/(||B||_F tr S)`, in which any frequency
# envelope in B cancels EXACTLY, so the channel carries only B's direction in
# the 9-real-dim Hermitian space. Weighted and sum-normalised, it becomes the
# per-bin integrand of an incoherent matched filter, so a sub-band mean is a
# partial rho^2. That is what lets one fixed direction plus E weights be a bank
# over a transient's shape parameter (a shapelet glitch on a fixed MOSA has one
# direction and a beta-dependent envelope).
#
# Both knobs default to the unweighted behaviour; `test_exact_parity_*` above is
# what guarantees that, and these only pin the new paths.

def _herm_basis(n_extra, n_cg, seed=0):
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(n_extra, n_cg, 3, 3)) + 1j * rng.normal(size=(n_extra, n_cg, 3, 3))
    return B + np.conjugate(np.swapaxes(B, -1, -2))


def _front_end_channels(n_cg, extra, weights, grid_constants, x):
    """The front-end output, so the contraction channels can be read directly."""
    import haiku as hk
    import jax
    import jax.numpy as jnp

    from simreturn.embedding.freq_series import FreqSeriesEmbedder

    def f(v):
        e = FreqSeriesEmbedder(
            n_cg=n_cg, in_channels=9, n_tokens=6, channels=[4, 8], token_dim=16,
            use_coords=True, use_invariants=True,
            zscore_mean=[0.0] * 9, zscore_std=[1.0] * 9,
            n_freq_subbands=4, pool_stats=["mean"],
            grid_constants=grid_constants,
            extra_contractions=extra, extra_contraction_weights=weights,
        )
        return e._front_end(jnp.transpose(v.reshape(9, n_cg), (1, 0)))

    t = hk.without_apply_rng(hk.transform(f))
    return np.asarray(t.apply(t.init(jax.random.PRNGKey(0), x), x))


def test_a_weight_row_of_ones_reproduces_the_unweighted_channel_exactly():
    """The property that lets ONE array carry weighted and unweighted entries.

    Max-normalisation is what buys this: `w = 1` normalises to `w = 1`, so the
    weighted channel is bit-identical to the unweighted one. It is why the
    physics contraction block can put the 10 plain direction channels and the weighted
    matched-filter banks in a single `extra_contractions` array.
    """
    import jax.numpy as jnp

    n_cg, n_extra = 24, 3
    rng = np.random.default_rng(11)
    B = _herm_basis(n_extra, n_cg)
    gc = np.stack([np.linspace(-1, 1, n_cg), np.linspace(0.2, 1.0, n_cg)])
    x = jnp.asarray(rng.normal(size=(9 * n_cg,)).astype(np.float32))
    ones = _front_end_channels(n_cg, B, np.ones((n_extra, n_cg)), gc, x)
    none = _front_end_channels(n_cg, B, None, gc, x)
    assert np.array_equal(ones, none), f"max |diff| = {np.max(np.abs(ones - none))}"


def test_weighted_contraction_is_exactly_the_unweighted_channel_times_the_weight():
    """The defining identity, and it must hold BIT-EXACTLY."""
    import jax.numpy as jnp

    n_cg, n_extra = 24, 3
    rng = np.random.default_rng(1)
    B = _herm_basis(n_extra, n_cg)
    W = rng.uniform(0.1, 2.0, size=(n_extra, n_cg))
    gc = np.stack([np.linspace(-1, 1, n_cg), np.linspace(0.2, 1.0, n_cg)])
    x = jnp.asarray(rng.normal(size=(9 * n_cg,)).astype(np.float32))

    with_w = _front_end_channels(n_cg, B, W, gc, x)[:, -n_extra:]
    no_w = _front_end_channels(n_cg, B, None, gc, x)[:, -n_extra:]
    w_norm = (W / W.max(axis=1, keepdims=True)).T.astype(np.float32)
    assert np.array_equal(with_w, no_w * w_norm), (
        f"max |diff| = {np.max(np.abs(with_w - no_w * w_norm))}"
    )


def test_weights_are_max_normalised_so_their_overall_scale_is_irrelevant():
    """`W` and `c * W` must give bit-identical channels for any c > 0.

    Normalising inside the embedder rather than trusting the caller is what
    keeps the "a sub-band mean is a partial rho^2 up to one constant" reading
    true however the bank was built.
    """
    import jax.numpy as jnp

    n_cg, n_extra = 24, 3
    rng = np.random.default_rng(2)
    B = _herm_basis(n_extra, n_cg)
    W = rng.uniform(0.1, 2.0, size=(n_extra, n_cg))
    gc = np.stack([np.linspace(-1, 1, n_cg), np.linspace(0.2, 1.0, n_cg)])
    x = jnp.asarray(rng.normal(size=(9 * n_cg,)).astype(np.float32))

    a = _front_end_channels(n_cg, B, W, gc, x)
    b = _front_end_channels(n_cg, B, 7.0 * W, gc, x)
    assert np.array_equal(a, b)


def test_extra_grid_constant_rows_become_coordinate_channels():
    """`lam_ratio` and a template's log10 support ride along as extra rows."""
    import haiku as hk
    import jax
    import jax.numpy as jnp

    from simreturn.embedding.freq_series import FreqSeriesEmbedder

    n_cg = 24
    rng = np.random.default_rng(3)
    gc2 = np.stack([np.linspace(-1, 1, n_cg), np.linspace(0.2, 1.0, n_cg)])
    gc4 = np.vstack([gc2, rng.uniform(size=(2, n_cg))])

    def n_feat(gc):
        def g(v):
            e = FreqSeriesEmbedder(
                n_cg=n_cg, in_channels=9, n_tokens=6, channels=[4, 8], token_dim=16,
                use_coords=True, use_invariants=True,
                zscore_mean=[0.0] * 9, zscore_std=[1.0] * 9,
                n_freq_subbands=4, pool_stats=["mean"], grid_constants=gc,
            )
            return jnp.asarray(e.n_input_features)
        t = hk.without_apply_rng(hk.transform(g))
        z = jnp.zeros((9 * n_cg,))
        return int(np.asarray(t.apply(t.init(jax.random.PRNGKey(0), z), z)))

    assert n_feat(gc2) == 9 + 2 + 3
    assert n_feat(gc4) == 9 + 4 + 3, "extra grid-constant rows must be counted"

    # and row 0 must still be the log10 f the `log_f` sub-band scheme reads
    def edges(gc):
        def g(v):
            e = FreqSeriesEmbedder(
                n_cg=n_cg, in_channels=9, n_tokens=6, channels=[4, 8], token_dim=16,
                use_coords=True, use_invariants=False, n_freq_subbands=4,
                subband_scheme="log_f", pool_stats=["mean"], grid_constants=gc,
            )
            return jnp.asarray([a for a, _ in e._edges])
        t = hk.without_apply_rng(hk.transform(g))
        z = jnp.zeros((9 * n_cg,))
        return np.asarray(t.apply(t.init(jax.random.PRNGKey(0), z), z))

    assert np.array_equal(edges(gc2), edges(gc4))


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"extra_contraction_weights": np.ones((3, 24))}, "nothing to weight"),
        ({"extra_contractions": _herm_basis(3, 24),
          "extra_contraction_weights": np.ones((3, 5))}, "must be"),
        ({"extra_contractions": _herm_basis(3, 24),
          "extra_contraction_weights": -np.ones((3, 24))}, "non-negative"),
        ({"extra_contractions": _herm_basis(3, 24),
          "extra_contraction_weights": np.zeros((3, 24))}, "positive"),
        ({"grid_constants": np.linspace(-1, 1, 24)[None, :]}, r"k >= 2"),
    ],
)
def test_weight_and_grid_constant_validation(kw, match):
    import haiku as hk
    import jax
    import jax.numpy as jnp

    from simreturn.embedding.freq_series import FreqSeriesEmbedder

    n_cg = 24
    base = dict(
        n_cg=n_cg, in_channels=9, n_tokens=6, channels=[4, 8], token_dim=16,
        use_coords=True, use_invariants=True,
        zscore_mean=[0.0] * 9, zscore_std=[1.0] * 9,
        n_freq_subbands=4, pool_stats=["mean"],
        grid_constants=np.stack(
            [np.linspace(-1, 1, n_cg), np.linspace(0.2, 1.0, n_cg)]
        ),
    )
    base.update(kw)

    def f(v):
        return FreqSeriesEmbedder(**base)(v)

    t = hk.without_apply_rng(hk.transform(f))
    with pytest.raises(ValueError, match=match):
        t.init(jax.random.PRNGKey(0), jnp.zeros((9 * n_cg,)))
