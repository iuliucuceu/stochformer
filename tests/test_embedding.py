"""Embedding module tests (simformer env only: requires Haiku)."""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import haiku as hk  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402


def test_embedder_registry():
    from simreturn.embedding import (
        EMBEDDER_REGISTRY,
        GlobalUNet1DEmbedder,
        MultiBandCNNEmbedder,
        XYZGlobalUNet1DEmbedder,
    )

    assert "GlobalUNet1DEmbedder" in EMBEDDER_REGISTRY
    assert EMBEDDER_REGISTRY["GlobalUNet1DEmbedder"] is GlobalUNet1DEmbedder
    assert "MultiBandCNNEmbedder" in EMBEDDER_REGISTRY
    assert EMBEDDER_REGISTRY["MultiBandCNNEmbedder"] is MultiBandCNNEmbedder
    assert "XYZGlobalUNet1DEmbedder" in EMBEDDER_REGISTRY
    assert EMBEDDER_REGISTRY["XYZGlobalUNet1DEmbedder"] is XYZGlobalUNet1DEmbedder


def _embedder_forward_case(name, extra_kwargs, expected_bands):
    from simreturn.embedding import get_embedder_cls

    cls = get_embedder_cls(name)
    n_cg, token_dim = 64, 32

    def fwd(x):
        return cls(n_cg=n_cg, token_dim=token_dim, **extra_kwargs)(x)

    t = hk.transform(fwd)
    x = jnp.ones((n_cg,), dtype=jnp.float32)
    params = t.init(jax.random.PRNGKey(0), x)
    out = t.apply(params, jax.random.PRNGKey(0), x)
    assert out.shape == (expected_bands, token_dim)


def test_multiband_cnn_embedder_forward():
    _embedder_forward_case("MultiBandCNNEmbedder", {"n_bands": 4}, 4)


def test_global_unet1d_embedder_forward():
    _embedder_forward_case("GlobalUNet1DEmbedder", {"channels": (8, 16, 32)}, 1)


# ---------------------------------------------------------------------------
# XYZGlobalUNet1DEmbedder: 9-channel input, 6 tokens
# ---------------------------------------------------------------------------

def test_xyz_global_unet1d_band_ranges_shape():
    """Band layout: 3 auto bands of size n_cg + 3 cross bands of size 2·n_cg."""
    from simreturn.embedding import XYZGlobalUNet1DEmbedder

    n_cg = 64
    bands = XYZGlobalUNet1DEmbedder.get_band_ranges(n_cg=n_cg)
    assert len(bands) == 6
    sizes = [e - s for s, e in bands]
    assert sizes == [n_cg, n_cg, n_cg, 2 * n_cg, 2 * n_cg, 2 * n_cg]
    # Bands cover [0, 9·n_cg) with no gaps and no overlaps.
    assert bands[0][0] == 0
    assert bands[-1][1] == 9 * n_cg
    for (s0, e0), (s1, e1) in zip(bands[:-1], bands[1:]):
        assert e0 == s1


def test_xyz_global_unet1d_forward_shape():
    """Forward pass: flat (9·n_cg,) input -> (6, token_dim) output."""
    from simreturn.embedding import XYZGlobalUNet1DEmbedder

    # Variant A: n_cg must be divisible by n_freq_subbands (default K=5).
    n_cg, token_dim, K = 60, 32, 5

    def fwd(x):
        return XYZGlobalUNet1DEmbedder(
            n_cg=n_cg, token_dim=token_dim, channels=(8, 16, 32),
            n_freq_subbands=K,
        )(x)

    t = hk.transform(fwd)
    x = jnp.ones((9 * n_cg,), dtype=jnp.float32)
    params = t.init(jax.random.PRNGKey(0), x)
    out = t.apply(params, jax.random.PRNGKey(0), x)
    assert out.shape == (6, token_dim), out.shape


def test_xyz_global_unet1d_init_conv_shape():
    """init_conv has 9 input channels (vs 1 for the X-channel embedder)."""
    from simreturn.embedding import XYZGlobalUNet1DEmbedder

    n_cg, token_dim = 60, 32

    def fwd(x):
        return XYZGlobalUNet1DEmbedder(
            n_cg=n_cg, token_dim=token_dim, channels=(8, 16, 32),
        )(x)

    t = hk.transform(fwd)
    x = jnp.ones((9 * n_cg,), dtype=jnp.float32)
    params = t.init(jax.random.PRNGKey(0), x)
    init_conv_w = params["xyz_global_unet1d_embedder/init_conv"]["w"]
    # Haiku Conv1D weight shape: (kernel, in_channels, out_channels) = (7, 9, 8)
    assert init_conv_w.shape == (7, 9, 8), init_conv_w.shape


def test_xyz_global_unet1d_six_token_heads():
    """Variant A: all six tok{ti}_proj heads exist; their input dim is
    K·F_per_band (the concatenated freq-sub-band pool), NOT project_to.
    output_proj is the 1x1 conv that expands C[0] to project_to·F_per_band.
    """
    from simreturn.embedding import XYZGlobalUNet1DEmbedder

    n_cg, token_dim, K = 60, 32, 5
    C0 = 8
    F_per_band = C0  # default

    def fwd(x):
        return XYZGlobalUNet1DEmbedder(
            n_cg=n_cg, token_dim=token_dim, channels=(C0, 16, 32),
            n_freq_subbands=K,
        )(x)

    t = hk.transform(fwd)
    x = jnp.ones((9 * n_cg,), dtype=jnp.float32)
    params = t.init(jax.random.PRNGKey(0), x)

    for ti in range(6):
        key = f"xyz_global_unet1d_embedder/tok{ti}_proj"
        assert key in params, f"missing {key}"
        # tok{ti}_proj input is the K·F_per_band concatenated pool, output
        # is token_dim. Haiku Linear weight shape: (in, out).
        assert params[key]["w"].shape == (K * F_per_band, token_dim), (
            f"tok{ti}_proj should map (K*F_per_band={K * F_per_band}) -> "
            f"token_dim={token_dim}; got {params[key]['w'].shape}"
        )

    # output_proj is a 1x1 Conv1D from C[0] to project_to · F_per_band.
    op_w = params["xyz_global_unet1d_embedder/output_proj"]["w"]
    assert op_w.shape == (1, C0, 6 * F_per_band), op_w.shape


def test_xyz_global_unet1d_rejects_global_pool_antipattern():
    """Embedder sticking point: K=1 collapses freq → enforce K >= 2."""
    import pytest

    from simreturn.embedding import XYZGlobalUNet1DEmbedder

    # hk.Module __init__ runs inside a transform, so wrap the rejection.
    def fwd(x):
        return XYZGlobalUNet1DEmbedder(n_cg=64, n_freq_subbands=1)(x)

    t = hk.transform(fwd)
    with pytest.raises(ValueError, match="n_freq_subbands must be >= 2"):
        t.init(jax.random.PRNGKey(0), jnp.ones((9 * 64,), dtype=jnp.float32))


def test_xyz_global_unet1d_rejects_indivisible_n_cg():
    import pytest

    from simreturn.embedding import XYZGlobalUNet1DEmbedder

    # n_cg=65, K=5 → 65 % 5 == 0 (oops). Use 63 instead and K=5 → 63 % 5 != 0.
    def fwd(x):
        return XYZGlobalUNet1DEmbedder(n_cg=63, n_freq_subbands=5)(x)

    t = hk.transform(fwd)
    with pytest.raises(ValueError, match="must be divisible"):
        t.init(jax.random.PRNGKey(0), jnp.ones((9 * 63,), dtype=jnp.float32))


def test_xyz_auto_global_unet1d_three_token_heads():
    """Variant A auto-only: 3 tokens, K·F input dim, output_proj 3·F-wide."""
    from simreturn.embedding import XYZAutoGlobalUNet1DEmbedder

    n_cg, token_dim, K = 60, 32, 5
    C0 = 8
    F_per_band = C0

    def fwd(x):
        return XYZAutoGlobalUNet1DEmbedder(
            n_cg=n_cg, token_dim=token_dim, channels=(C0, 16, 32),
            n_freq_subbands=K,
        )(x)

    t = hk.transform(fwd)
    x = jnp.ones((3 * n_cg,), dtype=jnp.float32)
    params = t.init(jax.random.PRNGKey(0), x)
    out = t.apply(params, jax.random.PRNGKey(0), x)
    assert out.shape == (3, token_dim), out.shape

    for ti in range(3):
        key = f"xyz_auto_global_unet1d_embedder/tok{ti}_proj"
        assert key in params, f"missing {key}"
        assert params[key]["w"].shape == (K * F_per_band, token_dim)

    op_w = params["xyz_auto_global_unet1d_embedder/output_proj"]["w"]
    assert op_w.shape == (1, C0, 3 * F_per_band), op_w.shape


def test_xyz_channel_token_embedder_full_xyz_shape():
    """Variant B: per-channel-band Linear, no Unet, no mean pool."""
    from simreturn.embedding import XYZChannelTokenEmbedder

    n_cg, token_dim = 64, 256

    def fwd(x):
        return XYZChannelTokenEmbedder(
            n_cg=n_cg, auto_only=False, token_dim=token_dim,
            n_smooth_layers=0,  # disable smoother for shape clarity
        )(x)

    t = hk.transform(fwd)
    x = jnp.ones((9 * n_cg,), dtype=jnp.float32)
    params = t.init(jax.random.PRNGKey(0), x)
    out = t.apply(params, jax.random.PRNGKey(0), x)
    assert out.shape == (6, token_dim), out.shape

    # Auto-band tok0_proj sees a (n_cg,) vector; cross-pair tok3_proj sees a
    # (2·n_cg,) vector.
    assert params["xyz_channel_token_embedder/tok0_proj"]["w"].shape == (n_cg, token_dim)
    assert params["xyz_channel_token_embedder/tok3_proj"]["w"].shape == (2 * n_cg, token_dim)


def test_xyz_channel_token_embedder_auto_only_shape():
    from simreturn.embedding import XYZChannelTokenEmbedder

    n_cg, token_dim = 64, 128

    def fwd(x):
        return XYZChannelTokenEmbedder(
            n_cg=n_cg, auto_only=True, token_dim=token_dim,
            n_smooth_layers=0,
        )(x)

    t = hk.transform(fwd)
    x = jnp.ones((3 * n_cg,), dtype=jnp.float32)
    params = t.init(jax.random.PRNGKey(0), x)
    out = t.apply(params, jax.random.PRNGKey(0), x)
    assert out.shape == (3, token_dim), out.shape


def test_xyz_freq_token_embedder_is_skeleton():
    """Variant C is a forward-looking placeholder; instantiation OK but
    `__call__` raises NotImplementedError (see module docstring)."""
    import pytest

    from simreturn.embedding import XYZFreqTokenEmbedder

    def fwd(x):
        return XYZFreqTokenEmbedder(n_cg=64, freq_chunk_size=8)(x)

    t = hk.transform(fwd)
    x = jnp.ones((9 * 64,), dtype=jnp.float32)
    with pytest.raises(NotImplementedError, match="forward-looking skeleton"):
        t.init(jax.random.PRNGKey(0), x)


def test_xyz_global_unet1d_rejects_non_default_in_channels():
    from simreturn.embedding import XYZGlobalUNet1DEmbedder

    def fwd(x):
        return XYZGlobalUNet1DEmbedder(n_cg=16, in_channels=3, token_dim=8)(x)

    t = hk.transform(fwd)
    import pytest
    with pytest.raises(ValueError, match="9 input channels"):
        t.init(jax.random.PRNGKey(0), jnp.ones((48,), dtype=jnp.float32))


def test_xyz_global_unet1d_separate_haiku_scope_from_x_embedder():
    """X- and XYZ-embedder weights live in DIFFERENT Haiku scopes."""
    from simreturn.embedding import GlobalUNet1DEmbedder, XYZGlobalUNet1DEmbedder

    # Variant A: n_cg must be divisible by K=2 (smallest valid).
    n_cg, K = 32, 2

    def fwd_x(x):
        return GlobalUNet1DEmbedder(n_cg=n_cg, token_dim=16, channels=(8, 16))(x)

    def fwd_xyz(x):
        return XYZGlobalUNet1DEmbedder(
            n_cg=n_cg, token_dim=16, channels=(8, 16), n_freq_subbands=K,
        )(x)

    t_x = hk.transform(fwd_x)
    t_xyz = hk.transform(fwd_xyz)

    params_x = t_x.init(jax.random.PRNGKey(0), jnp.ones((n_cg,), dtype=jnp.float32))
    params_xyz = t_xyz.init(
        jax.random.PRNGKey(0), jnp.ones((9 * n_cg,), dtype=jnp.float32)
    )

    # Scope keys must be disjoint: no accidental cross-loading.
    x_scopes = {k.split("/")[0] for k in params_x}
    xyz_scopes = {k.split("/")[0] for k in params_xyz}
    assert x_scopes == {"global_unet1d_embedder"}
    assert xyz_scopes == {"xyz_global_unet1d_embedder"}
    assert x_scopes & xyz_scopes == set()


# ---------------------------------------------------------------------------
# Band permutation utilities (env-neutral; live in simreturn.data.whitening)
# ---------------------------------------------------------------------------

def test_band_permutation_round_trip():
    """to_band_order / from_band_order are inverses; permutation is bijective."""
    import numpy as np
    from simreturn.data import (
        BAND_PERMUTATION,
        INVERSE_BAND_PERMUTATION,
        from_band_order,
        to_band_order,
    )

    assert tuple(sorted(BAND_PERMUTATION)) == tuple(range(9))
    rng = np.random.default_rng(0)
    u_natural = rng.standard_normal((4, 9, 32)).astype(np.float32)
    u_banded = to_band_order(u_natural)
    assert u_banded.shape == u_natural.shape
    assert np.array_equal(from_band_order(u_banded), u_natural)
    # Sanity: log_diag channels (0, 1, 2) stay in place.
    for k in range(3):
        assert np.array_equal(u_banded[:, k], u_natural[:, k])
    # Cross channel pairs (re, im) become adjacent in band order.
    # Natural channels for cross: re_off=(3,4,5), im_off=(6,7,8). After
    # permutation, banded positions 3-8 should be re_XY, im_XY, re_XZ,
    # im_XZ, re_YZ, im_YZ -> i.e. banded[3]=natural[3], banded[4]=natural[6].
    assert np.array_equal(u_banded[:, 3], u_natural[:, 3])  # re_XY
    assert np.array_equal(u_banded[:, 4], u_natural[:, 6])  # im_XY
    assert np.array_equal(u_banded[:, 5], u_natural[:, 4])  # re_XZ
    assert np.array_equal(u_banded[:, 6], u_natural[:, 7])  # im_XZ
    assert np.array_equal(u_banded[:, 7], u_natural[:, 5])  # re_YZ
    assert np.array_equal(u_banded[:, 8], u_natural[:, 8])  # im_YZ


def test_band_permutation_rejects_wrong_shape():
    import numpy as np
    import pytest
    from simreturn.data import to_band_order

    with pytest.raises(ValueError, match="9, n_cg"):
        to_band_order(np.zeros((5, 32)))


# --- multi-statistic sub-band pooling (pool_stats) ---------------------------

def test_xyz_pool_stats_default_is_mean_only_and_shape_compatible():
    """Default pool_stats=("mean",) must keep the mean-only parameter shapes
    (tok proj input K*F) so existing checkpoints load unchanged."""
    from simreturn.embedding import XYZGlobalUNet1DEmbedder

    n_cg, token_dim, K, C0 = 60, 32, 5, 8

    def fwd(x):
        return XYZGlobalUNet1DEmbedder(
            n_cg=n_cg, token_dim=token_dim, channels=(C0, 16, 32),
            n_freq_subbands=K,
        )(x)

    t = hk.transform(fwd)
    x = jnp.ones((9 * n_cg,), dtype=jnp.float32)
    params = t.init(jax.random.PRNGKey(0), x)
    w = params["xyz_global_unet1d_embedder/tok0_proj"]["w"]
    assert w.shape == (K * C0, token_dim), w.shape


def test_xyz_pool_stats_mean_max_widens_tok_proj_and_keeps_output_shape():
    from simreturn.embedding import XYZGlobalUNet1DEmbedder

    n_cg, token_dim, K, C0 = 60, 32, 5, 8

    def fwd(x):
        return XYZGlobalUNet1DEmbedder(
            n_cg=n_cg, token_dim=token_dim, channels=(C0, 16, 32),
            n_freq_subbands=K, pool_stats=("mean", "max"),
        )(x)

    t = hk.transform(fwd)
    x = jnp.linspace(0.0, 1.0, 9 * n_cg, dtype=jnp.float32)
    params = t.init(jax.random.PRNGKey(0), x)
    w = params["xyz_global_unet1d_embedder/tok0_proj"]["w"]
    assert w.shape == (K * 2 * C0, token_dim), w.shape
    out = t.apply(params, jax.random.PRNGKey(0), x)
    assert out.shape == (6, token_dim), out.shape
    assert jnp.all(jnp.isfinite(out))


def test_xyz_pool_stats_max_is_spike_sensitive_where_mean_dilutes():
    """A localized spike in one sub-band must change the mean+max tokens by
    much more than the same spike changes mean-only tokens: the
    rationale (mean pooling dilutes a shapelet glitch ~sub_w times)."""
    from simreturn.embedding import XYZGlobalUNet1DEmbedder

    n_cg, token_dim, K, C0 = 60, 16, 5, 8

    def make(pool_stats):
        def fwd(x):
            return XYZGlobalUNet1DEmbedder(
                n_cg=n_cg, token_dim=token_dim, channels=(C0, 16),
                n_freq_subbands=K, with_attention=False, pool_stats=pool_stats,
            )(x)
        return hk.transform(fwd)

    x0 = jnp.zeros((9 * n_cg,), dtype=jnp.float32)
    x1 = x0.at[7].set(25.0)  # one hot bin in band 0, sub-band 0

    deltas = {}
    for stats in (("mean",), ("mean", "max")):
        t = make(stats)
        params = t.init(jax.random.PRNGKey(0), x0)
        d = t.apply(params, None, x1) - t.apply(params, None, x0)
        deltas[stats] = float(jnp.abs(d).max())
    # Both react (the conv trunk sees the spike), but the max-pool path must
    # amplify the response relative to mean-only at matched init scale.
    assert deltas[("mean", "max")] > deltas[("mean",)]


def test_xyz_pool_stats_validation_errors():
    import pytest
    from simreturn.embedding import XYZGlobalUNet1DEmbedder

    def build(**kw):
        def fwd(x):
            return XYZGlobalUNet1DEmbedder(
                n_cg=60, token_dim=8, channels=(8, 16), n_freq_subbands=5, **kw,
            )(x)
        return hk.transform(fwd).init(
            jax.random.PRNGKey(0), jnp.ones((9 * 60,), dtype=jnp.float32)
        )

    with pytest.raises(ValueError, match="pool_stats entries"):
        build(pool_stats=("mean", "median"))
    with pytest.raises(ValueError, match="at least one"):
        build(pool_stats=())
    with pytest.raises(ValueError, match="duplicates"):
        build(pool_stats=("mean", "mean"))
