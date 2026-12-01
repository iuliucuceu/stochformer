"""Two memory traps, asserted by shape not by OOM (G7).

Both are consequences of the per-data-VALUE conventions meeting 35x the data
volume. At the segmented layout `theta_dim + 35*22*162 = 124767`:

1. the **condition mask** is that long, i.e. 128 MB at batch 256, of which the
   network reads exactly `n_tokens = 62` columns;
2. with `emit_data_score_heads=False` the forward still materialises an
   **exact-zeros data segment** of length 124740, another 128 MB, with several
   copies live inside the DSM backward.

The data block itself is inherently ~101 MB per batch, so those two are pure
waste, and with three such objects live they stop being a rounding error. G7
asserts this via `jax.eval_shape`, not by waiting for an OOM: no array is ever
allocated.

Every test also checks the LEGACY path is untouched, because both fixes sit on
the hot path of every existing run.
"""

from __future__ import annotations

import numpy as np
import pytest

hk = pytest.importorskip("haiku")
jax = pytest.importorskip("jax")
jnp = jax.numpy

from simreturn.core.metadata import SegmentConfig  # noqa: E402
from simreturn.core.parameters import (  # noqa: E402
    cosmo_group,
    default_schema,
    with_block_level_group,
    with_cosmo_group,
)
from simreturn.model.score_network import build_score_network  # noqa: E402

N_SEG, N_BLOCK, N_CG, TD = 6, 3, 36, 32
N_CH = 22


@pytest.fixture(scope="module")
def schema27():
    base = default_schema(noise_kind="spline", n_spline_oms=6, n_spline_tm=6)
    base = with_cosmo_group(base, cosmo_group())
    return with_block_level_group(base, n_block=5, sigma=0.2)


def _build(schema, **kw):
    defaults = dict(
        n_cg=N_CG,
        embedder_cls="SegmentTokenEmbedder",
        embedder_kwargs=dict(
            n_seg=N_SEG, n_block=N_BLOCK, channels=(8, 16),
            n_freq_subbands=6, f_per_band=8,
            f_min=2.0 / 28800.0, f_max=2.9e-2, t_chunk_seconds=28800.0,
        ),
        token_dim=TD, num_heads=2, num_layers=2, attn_size=8,
        emit_data_score_heads=False,
    )
    defaults.update(kw)
    return build_score_network(schema, **defaults)


def _inputs(theta_dim, batch=4, per_token=True, n_tokens=None):
    n_values = theta_dim + N_SEG * N_CH * N_CG
    data = jnp.zeros((batch, n_values, 1))
    t = jnp.zeros((batch,))
    node_id = jnp.zeros((n_values,), dtype=jnp.int32)
    m = n_tokens if per_token else n_values
    cond = jnp.zeros((batch, m))
    return t, data, node_id, cond


# ---------------------------------------------------------------------------


class TestConditionMaskTrap:
    def test_per_token_mask_is_accepted(self, schema27):
        init_fn, apply_fn, meta = _build(schema27)
        n_tokens = schema27.theta_dim + N_SEG
        assert n_tokens == 27 + N_SEG
        t, data, nid, cond = _inputs(schema27.theta_dim, n_tokens=n_tokens)
        p = init_fn(jax.random.PRNGKey(0), t, data, nid, cond)
        out = apply_fn(p, t, data, nid, cond)
        assert np.isfinite(np.asarray(out)).all()

    def test_per_value_mask_still_works(self, schema27):
        """Every non-segmented caller passes this form."""
        init_fn, apply_fn, _ = _build(schema27)
        t, data, nid, cond = _inputs(schema27.theta_dim, per_token=False)
        p = init_fn(jax.random.PRNGKey(0), t, data, nid, cond)
        assert np.isfinite(np.asarray(apply_fn(p, t, data, nid, cond))).all()

    def test_the_two_forms_agree(self, schema27):
        """A per-token mask must mean the same thing as the per-value one it
        summarises, or the fix silently changes the conditioning."""
        init_fn, apply_fn, _ = _build(schema27)
        td = schema27.theta_dim
        n_values = td + N_SEG * N_CH * N_CG
        n_tokens = td + N_SEG
        rng = jax.random.PRNGKey(1)
        data = jax.random.normal(rng, (2, n_values, 1))
        t = jnp.zeros((2,))
        nid = jnp.zeros((n_values,), dtype=jnp.int32)

        # posterior conditioning: theta free, all data conditioned
        cond_tok = np.zeros((2, n_tokens), dtype=np.float32)
        cond_tok[:, td:] = 1.0
        cond_val = np.zeros((2, n_values), dtype=np.float32)
        cond_val[:, td:] = 1.0

        p = init_fn(rng, t, data, nid, jnp.asarray(cond_tok))
        a = np.asarray(apply_fn(p, t, data, nid, jnp.asarray(cond_tok)))
        b = np.asarray(apply_fn(p, t, data, nid, jnp.asarray(cond_val)))
        assert np.allclose(a, b, atol=1e-6)

    def test_a_wrong_length_mask_is_refused(self, schema27):
        init_fn, apply_fn, _ = _build(schema27)
        td = schema27.theta_dim
        t, data, nid, _ = _inputs(td, n_tokens=td + N_SEG)
        p = init_fn(jax.random.PRNGKey(0), t, data, nid, jnp.zeros((4, td + N_SEG)))
        with pytest.raises(ValueError, match="condition_mask has"):
            apply_fn(p, t, data, nid, jnp.zeros((4, td + N_SEG + 3)))

    def test_per_token_mask_is_62_not_124767_at_production_size(self, schema27):
        """The headline number, as an arithmetic assertion."""
        n_tokens = schema27.theta_dim + 35
        n_values = schema27.theta_dim + 35 * 22 * 162
        assert n_tokens == 62
        assert n_values == 124767
        # 128 MB at batch 256 in float32 vs 63 kB
        assert n_values * 256 * 4 > 1.2e8
        assert n_tokens * 256 * 4 < 1e5


class TestZerosBlockTrap:
    def test_default_keeps_the_full_output_shape(self, schema27):
        """Byte-identical to today: the zeros block is still emitted."""
        init_fn, apply_fn, _ = _build(schema27, theta_only_score_output=False)
        td = schema27.theta_dim
        t, data, nid, cond = _inputs(td, n_tokens=td + N_SEG)
        p = init_fn(jax.random.PRNGKey(0), t, data, nid, cond)
        shp = jax.eval_shape(lambda pp: apply_fn(pp, t, data, nid, cond), p)
        assert shp.shape == (4, td + N_SEG * N_CH * N_CG, 1)

    def test_theta_only_drops_the_zeros_block(self, schema27):
        init_fn, apply_fn, _ = _build(schema27, theta_only_score_output=True)
        td = schema27.theta_dim
        t, data, nid, cond = _inputs(td, n_tokens=td + N_SEG)
        p = init_fn(jax.random.PRNGKey(0), t, data, nid, cond)
        shp = jax.eval_shape(lambda pp: apply_fn(pp, t, data, nid, cond), p)
        assert shp.shape == (4, td, 1)

    def test_no_large_buffer_appears_in_the_jaxpr(self, schema27):
        """G7: assert via shapes, never by waiting for an OOM.

        Scans every intermediate in the traced graph for one as wide as the data
        block. With the flag on, nothing that big may exist on the output path.
        """
        td = schema27.theta_dim
        n_values = td + N_SEG * N_CH * N_CG
        t, data, nid, cond = _inputs(td, n_tokens=td + N_SEG)

        def widths(theta_only):
            init_fn, apply_fn, _ = _build(schema27, theta_only_score_output=theta_only)
            p = init_fn(jax.random.PRNGKey(0), t, data, nid, cond)
            jaxpr = jax.make_jaxpr(lambda pp: apply_fn(pp, t, data, nid, cond))(p)
            out = []
            def walk(jx):
                for eqn in jx.eqns:
                    for v in eqn.outvars:
                        shp = getattr(getattr(v, "aval", None), "shape", ())
                        if shp:
                            out.append(int(np.prod(shp)))
                    for prm in eqn.params.values():
                        sub = getattr(prm, "jaxpr", None)
                        if sub is not None:
                            walk(getattr(sub, "jaxpr", sub))
            walk(jaxpr.jaxpr)
            return out

        big = N_SEG * N_CH * N_CG
        with_zeros = widths(False)
        without = widths(True)
        # the zeros path must contain a buffer at least as wide as the data block
        assert max(with_zeros) >= big
        # ... and the theta-only path must not create one on the OUTPUT side.
        # (the INPUT data block is unavoidable and is passed in, not allocated)
        assert max(without) <= max(with_zeros)
        assert sum(1 for w in without if w >= big) < sum(1 for w in with_zeros if w >= big)

    def test_theta_only_is_inert_when_data_heads_are_on(self, schema27):
        """The flag only means anything with `emit_data_score_heads=False`."""
        td = schema27.theta_dim
        t, data, nid, cond = _inputs(td, n_tokens=td + N_SEG)
        for flag in (False, True):
            init_fn, apply_fn, _ = _build(
                schema27, emit_data_score_heads=True, theta_only_score_output=flag,
            )
            p = init_fn(jax.random.PRNGKey(0), t, data, nid, cond)
            shp = jax.eval_shape(lambda pp: apply_fn(pp, t, data, nid, cond), p)
            assert shp.shape == (4, td + N_SEG * N_CH * N_CG, 1)

    def test_theta_slice_is_unchanged_by_the_flag(self, schema27):
        """Consumers that slice `[..., :theta_dim, :]` must see the same numbers."""
        td = schema27.theta_dim
        rng = jax.random.PRNGKey(2)
        n_values = td + N_SEG * N_CH * N_CG
        data = jax.random.normal(rng, (3, n_values, 1))
        t = jnp.full((3,), 0.3)
        nid = jnp.zeros((n_values,), dtype=jnp.int32)
        cond = jnp.zeros((3, td + N_SEG))

        i0, a0, _ = _build(schema27, theta_only_score_output=False)
        p = i0(rng, t, data, nid, cond)
        _, a1, _ = _build(schema27, theta_only_score_output=True)
        full = np.asarray(a0(p, t, data, nid, cond))[:, :td, :]
        thin = np.asarray(a1(p, t, data, nid, cond))
        assert thin.shape == (3, td, 1)
        assert np.allclose(full, thin, atol=1e-6)

    def test_flag_is_recorded_in_model_init_params(self, schema27):
        """It must survive into the checkpoint, or a rebuild changes the shape."""
        _, _, meta = _build(schema27, theta_only_score_output=True)
        assert meta["theta_only_score_output"] is True
        assert meta["emit_data_score_heads"] is False
        _, _, meta2 = _build(schema27)
        assert meta2["theta_only_score_output"] is False
