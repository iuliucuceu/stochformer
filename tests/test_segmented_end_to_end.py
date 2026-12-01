"""The segmented pipeline composes: theta -> sim -> pack -> shard -> gate -> net.

`@pytest.mark.backgrounds`.

Every piece of the segmented pipeline has its own focused tests, but they all
exercise one module against synthetic neighbours. This file is the one that runs
the REAL chain end to end and would catch a composition bug: a shape convention that two
modules disagree about, a whitener handed the wrong grid, a channel order that
flips between the packer and the embedder. Those are exactly the failures that
unit tests on isolated modules cannot see.

The chain, in the order the producer will run it:

```
prior draw -> segmented simulator (S_bar, z)
           -> device packer (pooled 22ch, amplitude 6ch)
           -> DatasetShard save / load / validate
           -> cold-path gate
           -> embedder -> (n_seg, token_dim) tokens
           -> both reference likelihoods on the SAME draw
```

Deliberately small (`n_seg = 6`, `n_block = 3`, a 1 h chunk) so it runs in
seconds; the shapes and conventions are what is under test, not the physics,
which the per-module tests cover at full size.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

ORBITS_ROOT = "tests/fixtures/orbits"
N_SAMPLES = 3
N_SEG, N_BLOCK, N_CG = 6, 3, 24
T_CHUNK = 3600.0


@pytest.fixture(scope="module")
def run():
    """One small but REAL segmented run, built exactly as the producer would."""
    import jax
    import yaml

    jax.config.update("jax_enable_x64", True)
    from simreturn.cli.common import materialise_metadata
    from simreturn.simulator.physics_channels import build_segmented_channel_bases
    from simreturn.simulator.simulate_segmented import (
        build_segmented_simulator_context,
    )
    from simreturn.simulator.templates import make_noise_signal_models

    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run45_segmented.yaml"))
    cfg["segments"].update(n_seg=N_SEG, n_block=N_BLOCK, t_chunk_seconds=T_CHUNK)
    cfg["freq"].update(
        t_obs_seconds=T_CHUNK, f_min=2.0 / T_CHUNK, f_max=2.0e-2, n_cg=N_CG,
    )
    cfg["glitch"]["rate_hz"] = 1.0 / T_CHUNK          # ~1 glitch per chunk
    cfg["glitch"]["n_max"] = 2
    cfg["glitch"]["params"]["prior"]["tau_high"] = T_CHUNK
    meta = materialise_metadata(cfg)
    models = make_noise_signal_models(meta, orbits_root=ORBITS_ROOT)
    ctx = build_segmented_simulator_context(models, meta)
    bases = build_segmented_channel_bases(models, meta)
    return dict(cfg=cfg, meta=meta, models=models, ctx=ctx, bases=bases)


@pytest.fixture(scope="module")
def drawn(run):
    """Simulate with glitches, keeping both the pooled and amplitude products."""
    import jax

    from simreturn.core.priors import sample_prior
    from simreturn.simulator.simulate_segmented import (
        sample_segmented_glitch_inputs,
        simulate_batch_segmented_jax,
    )

    meta, ctx = run["meta"], run["ctx"]
    rng = np.random.default_rng(0)
    theta = sample_prior(meta.schema, N_SAMPLES, rng).astype(np.float64)
    gi = sample_segmented_glitch_inputs(ctx, np.random.default_rng(1), N_SAMPLES)
    S, z = simulate_batch_segmented_jax(
        jax.random.PRNGKey(0), theta, ctx, glitch_inputs=gi, return_amplitudes=True,
    )
    return dict(theta=theta, glitch=gi, S=np.asarray(S), z=np.asarray(z))


@pytest.fixture(scope="module")
def packed(run, drawn):
    """Through the jitted device packer, exactly as the producer will."""
    import jax.numpy as jnp

    from simreturn.simulator.pack_device import (
        build_device_pack_context,
        pack_segmented_jax,
    )

    wc, bc = run["bases"]["coarse"]
    wf, _ = run["bases"]["fine"]
    pctx = build_device_pack_context(wc, bc, whitening_fine=wf)
    presence = np.ones((N_SAMPLES, N_SEG), dtype=bool)
    presence[0, 2] = False                            # one gap
    x, z_amp = pack_segmented_jax(
        jnp.asarray(drawn["S"]), pctx, jnp.asarray(drawn["z"]),
        presence=jnp.asarray(presence), apply_zscore=False,
    )
    return dict(x=np.asarray(x), z_amp=np.asarray(z_amp), presence=presence, pctx=pctx)


# ---------------------------------------------------------------------------


class TestChainShapes:
    def test_simulator_output(self, run, drawn):
        ctx = run["ctx"]
        assert drawn["S"].shape == (N_SAMPLES, N_SEG, N_CG, 3, 3)
        assert drawn["z"].shape == (N_SAMPLES, N_SEG, ctx.n_fine, 3)
        assert drawn["glitch"].mask.shape == (N_SAMPLES, N_SEG, 2)
        assert drawn["glitch"].params.shape == (N_SAMPLES, N_SEG, 2, 4)
        assert np.isfinite(drawn["S"]).all() and np.isfinite(drawn["z"]).all()

    def test_glitches_actually_fired(self, drawn):
        """A no-glitch run would make half this file vacuous."""
        assert drawn["glitch"].mask.any()

    def test_packer_output(self, run, packed):
        ctx = run["ctx"]
        assert packed["x"].shape == (N_SAMPLES, N_SEG, 22, N_CG)
        assert packed["z_amp"].shape == (N_SAMPLES, N_SEG, 6, ctx.n_fine)
        assert packed["x"].dtype == np.float32
        assert packed["z_amp"].dtype == np.float16
        assert np.isfinite(packed["x"]).all()
        assert np.isfinite(packed["z_amp"].astype(np.float64)).all()

    def test_the_gap_is_zeroed_in_both_blocks(self, packed):
        assert np.all(packed["x"][0, 2] == 0.0)
        assert np.all(packed["z_amp"][0, 2] == 0.0)
        assert np.abs(packed["x"][0, 0]).max() > 0


class TestShardRoundTrip:
    def test_save_load_validate(self, run, packed, drawn, tmp_path):
        from simreturn.core.contracts import DatasetShard

        meta = run["meta"]
        shard = DatasetShard(
            theta=meta.schema.normalize(drawn["theta"].astype(np.float32)),
            x=packed["x"], seed=0, channel="XYZ", p_glitch_applied=0.5,
            data_layout="amplitude6_xyz_seg",
            presence=packed["presence"],
            glitch_mask=drawn["glitch"].mask,
            glitch_params=drawn["glitch"].params.astype(np.float32),
            z_amp=packed["z_amp"],
        )
        shard.validate(meta)
        p = tmp_path / "000000.npz"
        shard.save(p)
        rt = DatasetShard.load(p)
        rt.validate(meta)
        assert np.array_equal(rt.x, shard.x)
        assert np.array_equal(rt.z_amp, shard.z_amp)
        assert np.array_equal(rt.presence, shard.presence)
        assert np.array_equal(rt.glitch_mask, shard.glitch_mask)

    def test_the_pooled_only_layout_also_validates(self, run, packed, drawn):
        """The amplitude layout is the pooled layout PLUS one array."""
        from simreturn.core.contracts import DatasetShard

        meta = run["meta"]
        DatasetShard(
            theta=meta.schema.normalize(drawn["theta"].astype(np.float32)),
            x=packed["x"], seed=0, channel="XYZ", p_glitch_applied=0.5,
            data_layout="matrix9_xyz_seg", presence=packed["presence"],
        ).validate(meta)


class TestGateOnRealPackedData:
    def test_gate_passes_and_writes_a_summary(self, run, packed, tmp_path):
        import warnings

        from simreturn.simulator.segment_checks import (
            enforce,
            run_segment_checks,
            write_summary,
        )

        wc, bc = run["bases"]["coarse"]
        results, summary = run_segment_checks(
            run["meta"], run["ctx"], wc, bc, run["bases"]["C_noise_coarse"],
            n_prior_draws=8, packed_x=packed["x"], seed=0,
        )
        assert summary["n_structural_failed"] == 0, [
            r.name for r in results if r.kind == "structural" and not r.passed
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            enforce(results)
        p = write_summary(tmp_path / "checks" / "summary.json", summary)
        assert p.exists()

    def test_mosaic_statistics_are_quiet_on_a_correct_run(self, run, packed, drawn):
        """The block-stripe residual mosaic, on REAL data rather than synthetic.

        The residual is against the per-block MODEL mean derived from `C_bar`, so
        a theta-to-model bug would show. Only the glitch-free, present chunks are
        scored: a glitch is real structure and would legitimately trip the
        detectors.
        """
        import jax.numpy as jnp

        from simreturn.data.physics_channels import to_22channel
        from simreturn.simulator.simulate_segmented import block_C_bar_jax
        from simreturn.viz.segment_figures import mosaic_alerts, mosaic_residual_statistics

        ctx = run["ctx"]
        wc, bc = run["bases"]["coarse"]
        # a clean draw at a single theta, so the only structure is the block level
        import jax

        from simreturn.simulator.simulate_segmented import simulate_batch_segmented_jax

        th = drawn["theta"][0]
        S = np.asarray(simulate_batch_segmented_jax(
            jax.random.PRNGKey(99), th[None, :], ctx,
        ))[0]
        x = to_22channel(wc.whiten(S), wc, bc)                # (n_seg, 22, n_cg)

        # the MODEL mean: E[log10 diag] under C_bar for this chunk's block
        C_bar = np.asarray(block_C_bar_jax(jnp.asarray(th), ctx))
        model = np.zeros_like(x)
        bos = ctx.block_of_segment
        for c in range(ctx.n_seg):
            model[c] = to_22channel(wc.whiten(C_bar[bos[c]]), wc, bc)

        stats = mosaic_residual_statistics(x - model, bos)
        assert np.isfinite(list(stats.values())).all()
        # a duplicated chunk would be the killer bug; assert it is NOT present
        assert stats["max_row_correlation_z"] < 30.0, (
            f"chunk rows are suspiciously correlated: {stats}"
        )
        del mosaic_alerts


class TestEmbedderInputContract:
    """The packed shapes must be exactly what the embedders declare.

    Haiku lives in the simformer env and `backgrounds` does not have it, so the
    embedders cannot be CONSTRUCTED here, and even IMPORTING
    `simreturn.embedding.segment_token` fails: the package `__init__` pulls in the
    other embedders, which import haiku. That is exactly why the layout helpers
    live in `simreturn.data.segment_layout` (env-neutral) and the embedders
    re-export them. What can be checked without them (and
    what would actually catch a composition bug) is the flat-length and
    band-range contract, which is pure arithmetic over the declared layout. The
    embedder forward passes are covered in `test_segment_token_embedder.py` and
    `test_segment_amplitude_embedder.py`.
    """

    def test_pooled_flat_length_matches_the_declared_bands(self, run, packed):
        from simreturn.data.segment_layout import segment_band_ranges

        br = segment_band_ranges(N_SEG, N_CG)
        flat = packed["x"][0].reshape(-1)
        assert br[-1][1] == flat.size
        assert len(br) == N_SEG
        # each band is one chunk's 22 x n_cg block, contiguous
        for c, (lo, hi) in enumerate(br):
            assert np.array_equal(flat[lo:hi], packed["x"][0, c].reshape(-1))

    def test_amplitude_flat_length_and_interleaving(self, run, packed):
        from simreturn.data.segment_layout import (
            amplitude_band_ranges,
            flatten_amplitude_layout,
        )

        ctx = run["ctx"]
        flat = flatten_amplitude_layout(
            packed["x"][0], packed["z_amp"][0].astype(np.float32)
        )
        br = amplitude_band_ranges(N_SEG, N_CG, ctx.n_fine)
        assert br[-1][1] == flat.size
        w_pool = 22 * N_CG
        for c, (lo, hi) in enumerate(br):
            chunk = flat[lo:hi]
            assert np.array_equal(
                chunk[:w_pool], packed["x"][0, c].reshape(-1)
            ), f"chunk {c} pooled part is not where the embedder will look"
            assert np.array_equal(
                chunk[w_pool:],
                packed["z_amp"][0, c].astype(np.float32).reshape(-1),
            ), f"chunk {c} amplitude part is misplaced"

    def test_the_two_layouts_share_the_pooled_bytes(self, run, packed):
        """G10's precondition: the pooled block is the SAME array either way."""
        from simreturn.data.segment_layout import flatten_amplitude_layout

        ctx = run["ctx"]
        flat = flatten_amplitude_layout(
            packed["x"][0], packed["z_amp"][0].astype(np.float32)
        )
        w = 22 * N_CG + 6 * ctx.n_fine
        recovered = np.stack([
            flat[c * w: c * w + 22 * N_CG].reshape(22, N_CG) for c in range(N_SEG)
        ])
        assert np.array_equal(recovered, packed["x"][0])


class TestBothReferencesOnTheSameDraw:
    def test_they_agree_about_which_theta_is_better(self, run):
        """Different statistics, same conclusion: the useful consistency check.

        The Wishart eats `S_bar` and the Whittle eats `z`; they are not equal on
        this grid (`N_j > 1` in most bins), but a displaced theta must be worse
        under BOTH or one of them is wired wrong.

        Run on a GLITCH-FREE draw. Both references model the background only, so
        against glitched data a louder noise model genuinely fits better and the
        true theta is NOT the maximum: that misspecification is deliberate, but
        it makes this particular check vacuous.
        """
        import jax
        import jax.numpy as jnp

        from simreturn.reference.whittle_segmented import (
            build_segmented_whittle_loglikelihood,
        )
        from simreturn.reference.wishart_segmented import (
            build_segmented_wishart_loglikelihood,
        )

        from simreturn.simulator.simulate_segmented import simulate_batch_segmented_jax

        meta, ctx = run["meta"], run["ctx"]
        wi, _ = build_segmented_wishart_loglikelihood(meta, ORBITS_ROOT, ctx=ctx)
        wh, _ = build_segmented_whittle_loglikelihood(meta, ORBITS_ROOT, ctx=ctx)

        th = np.zeros(meta.schema.theta_dim)
        for i, s in enumerate(meta.schema.specs):
            th[i] = s.loc if s.prior == "normal" else 0.5 * (s.low + s.high)
        th[0], th[1], th[2] = -42.5, -2.7, -2.7
        S_arr, z_arr = simulate_batch_segmented_jax(
            jax.random.PRNGKey(7), th[None, :], ctx, return_amplitudes=True,
        )
        S = jnp.asarray(np.asarray(S_arr)[0])
        z = jnp.asarray(np.asarray(z_arr)[0])
        base_wi = float(wi(jnp.asarray(th), S))
        base_wh = float(wh(jnp.asarray(th), z))
        assert np.isfinite(base_wi) and np.isfinite(base_wh)

        bad = th.copy()
        bad[ctx.oms_theta_idx] += 0.5
        assert float(wi(jnp.asarray(bad), S)) < base_wi
        assert float(wh(jnp.asarray(bad), z)) < base_wh

    def test_presence_is_honoured_by_both(self, run, drawn, packed):
        import jax.numpy as jnp

        from simreturn.reference.whittle_segmented import (
            build_segmented_whittle_loglikelihood,
        )
        from simreturn.reference.wishart_segmented import (
            build_segmented_wishart_loglikelihood,
        )

        meta, ctx = run["meta"], run["ctx"]
        wi, _ = build_segmented_wishart_loglikelihood(meta, ORBITS_ROOT, ctx=ctx)
        wh, _ = build_segmented_whittle_loglikelihood(meta, ORBITS_ROOT, ctx=ctx)
        th = jnp.asarray(drawn["theta"][0].astype(np.float64))
        pres = jnp.asarray(packed["presence"][0])
        a = float(wi(th, jnp.asarray(drawn["S"][0]), pres))
        b = float(wh(th, jnp.asarray(drawn["z"][0]), None, pres))
        full_a = float(wi(th, jnp.asarray(drawn["S"][0])))
        full_b = float(wh(th, jnp.asarray(drawn["z"][0])))
        assert np.isfinite(a) and np.isfinite(b)
        assert a != full_a and b != full_b
