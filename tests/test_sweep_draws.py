"""`sweep_draws` must refuse to pool chunks that are not one sweep, and the
L-C2ST v2 draw slices must be disjoint by construction.

Both properties guard real failure modes:

* one run directory can hold two checkpoints (a mid-cooldown best and a fully
  annealed final) that are different posteriors; pooling their draws would
  silently build a calibration set from two networks.
* a sweep can be left with chunks missing, so the incomplete-tiling branch is a
  real case that changes n_cal.
* building s(x) from the same draws that supply class Q breaks class
  exchangeability and inflates the type I error far above nominal.

numpy only, no jax, no checkpoint: fast enough to run on every sweep.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.inference.sweep_draws import (
    DrawSlices,
    draw_slices,
    list_cached_sweeps,
    load_sweep_draws,
    summary_width_block,
)


# ---------------------------------------------------------------------------
# a synthetic chunk tree
# ---------------------------------------------------------------------------

def _write_tree(
    root, *, run="run99", route="sde", n_chunks=4, per=8, n_post=16, theta_dim=3,
    skip=(), ckpt_sha="abc123", ckpt_name="checkpoint_final.pkl",
    sha_overrides=None, n_post_overrides=None, dup_test_idx=False,
):
    """Write a sweep chunk tree that mirrors `cli.diag_chunk`'s own layout."""
    run_dir = root / "runs" / run
    chunks = run_dir / "checkpoints" / "diagnostics" / route / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    n_total = n_chunks * per
    for c in range(n_chunks):
        if c in skip:
            continue
        lo, hi = c * per, (c + 1) * per
        idx = np.arange(lo, hi)
        if dup_test_idx and c == 1:
            idx = np.arange(0, per)          # collides with chunk 0
        np.savez(
            chunks / f"sweep_c{c:03d}_of{n_chunks:03d}.npz",
            draws=rng.standard_normal((per, n_post, theta_dim)).astype(np.float32),
            post_mean=rng.standard_normal((per, theta_dim)).astype(np.float32),
            post_sd=np.abs(rng.standard_normal((per, theta_dim))).astype(np.float32),
            test_idx=idx.astype(np.int64),
            param_names=np.array([f"p{j}" for j in range(theta_dim)]),
            which="sweep", chunk=np.int64(c), n_chunks=np.int64(n_chunks),
            global_lo=np.int64(lo), global_hi=np.int64(hi),
            n_trials_total=np.int64(n_total),
            n_post=np.int64((n_post_overrides or {}).get(c, n_post)),
            seed=np.int64(2026), obs_chunk=np.int64(4),
            ckpt_sha=np.array((sha_overrides or {}).get(c, ckpt_sha)),
            ckpt_name=np.array(ckpt_name),
            sampler_method=np.array(route),
        )
    # the test shard the sweep's `test_idx` indexes into
    shard = run_dir / "shards" / "test"
    shard.mkdir(parents=True, exist_ok=True)
    np.savez(
        shard / "test_000.npz",
        theta=rng.standard_normal((n_total, theta_dim)).astype(np.float32),
        x=rng.standard_normal((n_total, 2, 5)).astype(np.float32),
    )
    return run_dir


def test_loads_and_sorts_by_test_idx(tmp_path):
    run_dir = _write_tree(tmp_path)
    sd = load_sweep_draws(run_dir, "sde", verify_checkpoint=False)
    assert sd.n_trials == 32 and sd.n_post == 16 and sd.theta_dim == 3
    assert sd.complete
    assert np.array_equal(sd.test_idx, np.arange(32))
    assert sd.theta_true is not None and sd.theta_true.shape == (32, 3)
    assert sd.x is None, "x must stay off by default (295 MB on the XYZ shard)"
    assert sd.provenance["run"] == "run99"
    assert sd.provenance["chunks_missing"] == []


def test_with_x_and_n_max(tmp_path):
    run_dir = _write_tree(tmp_path)
    sd = load_sweep_draws(run_dir, "sde", with_x=True, n_max=10,
                          verify_checkpoint=False)
    assert sd.n_trials == 10
    assert sd.x is not None and sd.x.shape == (10, 2, 5)
    # n_max must be a deterministic PREFIX after sorting, not a random subset:
    # a smoke run has to be a subset of the full run, not a different set.
    assert np.array_equal(sd.test_idx, np.arange(10))


def test_incomplete_tiling_raises_then_warns(tmp_path):
    """A partly tiled sweep is a real case, so both branches are load-bearing."""
    run_dir = _write_tree(tmp_path, skip=(3,))
    with pytest.raises(ValueError, match="INCOMPLETE"):
        load_sweep_draws(run_dir, "sde", verify_checkpoint=False)
    with pytest.warns(RuntimeWarning, match="INCOMPLETE"):
        sd = load_sweep_draws(run_dir, "sde", require_complete=False,
                              verify_checkpoint=False)
    assert not sd.complete
    assert sd.n_trials == 24
    assert sd.provenance["chunks_missing"] == [3]


def test_checkpoint_disagreement_refuses(tmp_path):
    run_dir = _write_tree(tmp_path, sha_overrides={2: "deadbeef"})
    with pytest.raises(ValueError, match="disagree on 'ckpt_sha'"):
        load_sweep_draws(run_dir, "sde", verify_checkpoint=False)


def test_n_post_disagreement_refuses(tmp_path):
    run_dir = _write_tree(tmp_path, n_post_overrides={1: 8})
    with pytest.raises(ValueError, match="disagree on 'n_post'"):
        load_sweep_draws(run_dir, "sde", verify_checkpoint=False)


def test_repeated_test_idx_refuses(tmp_path):
    """The block tiling partitions the shard; a repeat would double-count an
    observation in the calibration set."""
    run_dir = _write_tree(tmp_path, dup_test_idx=True)
    with pytest.raises(ValueError, match="repeats across chunks"):
        load_sweep_draws(run_dir, "sde", verify_checkpoint=False)


def test_on_disk_checkpoint_mismatch_refuses(tmp_path):
    run_dir = _write_tree(tmp_path)
    ckpt = run_dir / "checkpoints" / "checkpoint_final.pkl"
    ckpt.write_bytes(b"not the network the chunks came from")
    with pytest.raises(ValueError, match="different networks"):
        load_sweep_draws(run_dir, "sde")


def test_missing_chunks_message_names_the_fix(tmp_path):
    run_dir = _write_tree(tmp_path, n_chunks=4, skip=(0,))
    with pytest.raises(ValueError) as exc:
        load_sweep_draws(run_dir, "sde", verify_checkpoint=False)
    assert "simreturn.cli.diag_chunk sweep" in str(exc.value)


def test_no_chunks_points_at_the_sweep(tmp_path):
    (tmp_path / "runs" / "run98").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="simreturn.cli.diag_chunk sweep"):
        load_sweep_draws(tmp_path / "runs" / "run98", "ode")


def test_list_cached_sweeps_discovers_pairs(tmp_path):
    _write_tree(tmp_path, run="run99", route="sde")
    _write_tree(tmp_path, run="run99", route="ode", n_chunks=4, skip=(3,))
    _write_tree(tmp_path, run="run97", route="ode")
    rows = list_cached_sweeps(tmp_path / "runs")
    got = {(r["run"], r["route"]): r for r in rows}
    assert set(got) == {("run99", "sde"), ("run99", "ode"), ("run97", "ode")}
    assert got[("run99", "sde")]["complete"] is True
    assert got[("run99", "ode")]["complete"] is False
    assert got[("run99", "ode")]["chunks_missing"] == [3]
    assert got[("run97", "ode")]["theta_dim"] == 3


def test_fingerprint_matches_diag_chunk(tmp_path):
    """The `ckpt_sha` in the chunks was written by `cli.diag_chunk`; our local
    copy of the hash must be the same convention or every provenance check is
    vacuous."""
    from simreturn.inference.sweep_draws import ckpt_fingerprint

    p = tmp_path / "blob.pkl"
    p.write_bytes(b"x" * (1 << 20) + b"tail")
    mine = ckpt_fingerprint(p)
    assert len(mine) == 16 and all(c in "0123456789abcdef" for c in mine)
    theirs = pytest.importorskip(
        "simreturn.cli.diag_chunk", reason="simformer env only")._ckpt_fingerprint
    assert mine == theirs(p)


# ---------------------------------------------------------------------------
# the draw-slice discipline
# ---------------------------------------------------------------------------

def test_slices_are_disjoint_and_cover_their_roles():
    sl = draw_slices(256, seed=3, n_summary=64, n_slots=15)
    sl.assert_disjoint()
    assert sl.summary.size == 64 and sl.slots.size == 15
    assert sl.total_used() == 80
    allidx = np.concatenate([sl.summary, [sl.class_q], sl.slots])
    assert len(np.unique(allidx)) == 80


def test_overlapping_slices_raise():
    """The assertion is the point: this is the failure that cost type I 0.41."""
    bad = DrawSlices(summary=np.arange(10), class_q=5, slots=np.arange(20, 25),
                     n_post=256)
    with pytest.raises(ValueError, match="breaks class exchangeability"):
        bad.assert_disjoint()
    bad2 = DrawSlices(summary=np.arange(10), class_q=50,
                      slots=np.array([3, 60]), n_post=256)
    with pytest.raises(ValueError, match="overlap"):
        bad2.assert_disjoint()


def test_slices_differ_across_seeds():
    """Per-seed permutation is what makes the >= 12 seed replicates of the
    control harness near-independent; one fixed split would correlate them
    through the summary block."""
    a = draw_slices(256, seed=0)
    b = draw_slices(256, seed=1)
    assert not np.array_equal(np.sort(a.summary), np.sort(b.summary))
    assert draw_slices(256, seed=0).class_q == a.class_q, "must be reproducible"


def test_slices_refuse_to_overcommit():
    with pytest.raises(ValueError, match="n_post=64"):
        draw_slices(64, seed=0, n_summary=64, n_slots=15)


def test_summary_width_block_uses_only_the_summary_slice():
    rng = np.random.default_rng(0)
    draws = rng.standard_normal((5, 256, 3)).astype(np.float32)
    sl = draw_slices(256, seed=0, n_summary=64, n_slots=15)
    got = summary_width_block(draws, sl)
    want = np.log(draws[:, sl.summary, :].std(axis=1) + 1e-12)
    assert got.shape == (5, 3)
    np.testing.assert_allclose(got, want, rtol=1e-6)
    # and it must NOT be the all-draws sd, which is the bug that broke type I
    allsd = np.log(draws.std(axis=1) + 1e-12)
    assert not np.allclose(got, allsd)
