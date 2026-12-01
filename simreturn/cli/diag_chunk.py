"""Chunked SBC / TARP sweeps: run a slice of the trials, merge the slices later.

WHY THIS EXISTS
---------------
SBC and TARP are the two expensive diagnostics and they are both a flat loop over
independent trials, one `sample_posterior` call each. The cost per call is
compile/launch dominated (seconds per CALL, flat in `n_post`), so a sweep costs
`n_trials` calls, and batching does not fix it: widening an EXISTING batch axis is
free, but vmapping over OBSERVATIONS buys little, because a new vmap axis builds a
wider program whose compile AND execution grow with it. A full sweep therefore runs
for hours on one GPU, against a partition time cap. Splitting the trial loop across
jobs is the lever that moves the wall clock.

WHAT MAKES THE SPLIT LEGITIMATE
-------------------------------
A chunk is not an approximation. Both sweeps are restructured so that every
rng-derived quantity comes from the GLOBAL trial index or from a full-length draw
that is then sliced, and every statistic is computed at MERGE time from the
concatenated per-trial results:

  SBC   per-trial `PRNGKey(seed + 17 + t)` with `t` global; ranks are per-trial and
        exact. `rank_to_uniform` randomises the whole rank matrix from one
        `default_rng(seed + 1)` stream and the joint radius statistics use one
        `default_rng(seed + 2 + 100 k)` stream per ordering, so BOTH run once, at
        the merge, over all trials.
        A chunk therefore refuses to compute any statistic (`statistics=False`).

  TARP  the reference points and both jitter vectors come from one
        `default_rng(seed + 999)` stream drawn at FULL length and sliced
        (`_tarp_refs_and_jitter`); a chunk emits only integer counts, and
        `_tarp_reduce` turns counts + jitter into the credibility values. Per-trial
        `PRNGKey(seed + 47 + t)` with `t` global.

`tests/test_diag_chunk_parity.py` asserts chunked == monolithic bit-for-bit for
both sweeps (SBC and TARP), which is what lets a chunked result be reported as the same
measurement rather than as a variant of it.

WHAT A CHUNK REFUSES TO DO
--------------------------
Merging chunks drawn from different weights, different sampler routes or different
trial budgets would silently fabricate a sweep that was never run. Every chunk
records the checkpoint's sha256 and filename, the sampler method, batch size and
time grid, the seed, `n_trials_total`, `n_post` and `n_chunks`. The merge refuses
unless the chunks agree on the sha256, sampler method, time grid, seed and sizes,
with each other AND with the checkpoint on disk and the merge's own config, and
tile the trials exactly. The batch size is recorded, not checked.

THE `sweep` MODE SUPERSEDES `sbc` + `tarp`
------------------------------------------
The separate `sbc` and `tarp` sweeps take their trials from the SAME
`perm[:n_trials]` prefix and sample posteriors twice, so the second sweep buys a
second Monte-Carlo realisation of the same observations at full cost. `sweep`
draws ONCE, through `sample_posterior_batched` (score-SDE and velocity-ODE
samplers; `scripts/sweep_timing.py` measures its cost on given weights), and
reduces the same draws into SBC ranks, TARP counts AND the population width
table. See `simreturn.inference.sweep`.

The price, stated rather than buried: SBC and TARP become Monte-Carlo dependent
as well as data dependent, and the draws are NOT bit-identical to the looped
`sbc` / `tarp` sweeps, which are kept for exactly that comparison.

Chunks are cut on a GLOBAL BLOCK grid of `--obs-chunk` trials rather than on
trials, because a vmapped call's key and program width both depend on the list it
is handed; whole blocks keyed on their global index are split-invariant.

USAGE
-----
    # one array task per chunk (0-based, matches SLURM_ARRAY_TASK_ID)
    python -m simreturn.cli.diag_chunk sweep --save-dir ... --config ... \
        --checkpoint checkpoint_final.pkl --diag-subdir sde \
        --obs-chunk 32 --chunk 3 --n-chunks 16

    # then, once, on CPU
    python -m simreturn.cli.diag_chunk merge --save-dir ... --config ... \
        --checkpoint checkpoint_final.pkl --diag-subdir sde \
        --obs-chunk 32 --which sweep --n-chunks 16

    # the legacy two-sweep form, for the equivalence check only
    python -m simreturn.cli.diag_chunk sbc  ... --chunk 3 --n-chunks 16
    python -m simreturn.cli.diag_chunk tarp ... --chunk 3 --n-chunks 16
    python -m simreturn.cli.diag_chunk merge ... --which both --n-chunks 16

The `sweep` merge writes exactly the files the main driver already knows how to
reuse (`sbc_ranks.npz`, `sbc_statistics.json`, `joint_statistics.json`,
`tarp_centred.npz`, `tarp_random_ref.npz`, `tarp_statistics.json`,
`sweep_summary.npz`, plus `figs/sbc_ranks.png`, `figs/joint_ecp.png` and
`figs/tarp.png`), so the finishing stage is the ordinary driver with
`--skip-sbc --skip-tarp`. The legacy `sbc` / `tarp` merges write their subsets
(without `tarp_statistics.json`, the joint files or `sweep_summary.npz`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .diagnostics import (
    DiagnosticsConfig,
    _find_checkpoint,
    _load_test_pairs,
    _print_sbc_verdict,
    _print_tarp_verdict,
    _sbc_cached,
    _sbc_extra_statistics,
    _sigma_frac_from_sweep,
    _tarp_reduce,
    _tarp_refs_and_jitter,
    _tarp_trial_counts,
    parse_diagnostics_config,
    tarp_statistics,
)

_CHUNK_FMT = "{which}_c{chunk:03d}_of{n:03d}.npz"


# ---------------------------------------------------------------------------
# shared setup: must match `run_diagnostics` exactly
# ---------------------------------------------------------------------------

def _ckpt_fingerprint(path: Path) -> str:
    """sha256 of the checkpoint bytes, truncated to 16 hex digits (cheap).

    The guard that matters most here: two checkpoints of one run (say a
    `checkpoint_best.pkl` taken mid-cooldown and the fully annealed
    `checkpoint_final.pkl`) are different networks, and their chunks must never
    be pooled.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


class _Setup:
    """Everything the driver derives before its SBC/TARP block, derived the same way."""

    def __init__(self, args: argparse.Namespace, *, need_pairs: bool = True) -> None:
        from ..training.checkpoint import load_checkpoint

        self.save_dir = Path(args.save_dir)
        self.diag_dir = self.save_dir / "diagnostics"
        if args.diag_subdir:
            self.diag_dir = self.diag_dir / str(args.diag_subdir)
        self.figs_dir = self.save_dir / "figs"
        self.chunk_dir = self.diag_dir / "chunks"
        self.diag_dir.mkdir(parents=True, exist_ok=True)
        self.figs_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_dir.mkdir(parents=True, exist_ok=True)

        self.ckpt_path = _find_checkpoint(self.save_dir, getattr(args, "checkpoint", None))
        self.ckpt_sha = _ckpt_fingerprint(self.ckpt_path)
        print(f"[chunk] checkpoint {self.ckpt_path.name}  sha256:{self.ckpt_sha}",
              flush=True)
        self.ckpt = load_checkpoint(self.ckpt_path)

        # Sampler overrides, applied the same way and for the same reason as in
        # `run_diagnostics`: every sampling site reads them off the checkpoint.
        tc = dict(self.ckpt.training_config or {})
        sblk = dict(tc.get("sampler") or {})
        if args.sampler_batch_size is not None:
            sblk["batch_size"] = int(args.sampler_batch_size)
        if args.sampler_method is not None:
            sblk["method"] = str(args.sampler_method)
        # The velocity-ODE time grid (`inference.time_grids`). getattr: a caller
        # that builds the namespace by hand may not set the flag.
        if getattr(args, "sampler_time_grid", None) is not None:
            sblk["time_grid"] = str(args.sampler_time_grid)
        tc["sampler"] = sblk
        self.ckpt.training_config = tc
        self.sampler_method = str(sblk.get("method"))
        self.sampler_batch = int(sblk.get("batch_size", 0))
        self.sampler_time_grid = str(sblk.get("time_grid") or "uniform")
        print(f"[chunk] sampler.method={self.sampler_method}  "
              f"sampler.batch_size={self.sampler_batch}  "
              f"sampler.time_grid={self.sampler_time_grid}", flush=True)

        self.schema = self.ckpt.simulation_metadata.schema
        self.seed = int(args.seed)

        # Diagnostics sizes: the train YAML is the source of truth, flags win.
        base = DiagnosticsConfig()
        if args.config:
            import yaml

            with open(args.config) as fh:
                doc = yaml.safe_load(fh) or {}
            blk = ((doc.get("training") or {}).get("diagnostics")) or {}
            if not blk:
                raise SystemExit(
                    f"--config {args.config}: no `training.diagnostics:` block. "
                    "Point it at the run's TRAIN yaml."
                )
            base = parse_diagnostics_config(blk)
        self.cfg = replace(
            base,
            sbc=replace(base.sbc,
                        n_trials=int(args.n_trials_sbc or base.sbc.n_trials),
                        n_post=int(args.n_post_sbc or base.sbc.n_post)),
            tarp=replace(base.tarp,
                         n_trials=int(args.n_trials_tarp or base.tarp.n_trials),
                         n_post=int(args.n_post_tarp or base.tarp.n_post)),
        )

        data_root = args.data_root or (self.ckpt.training_config or {}).get("data_root")
        if not data_root:
            raise SystemExit("--data-root not given and the checkpoint has none.")
        self.data_root = Path(data_root)

        self.theta_all = self.x_all = None
        if need_pairs:
            pairs = _load_test_pairs(self.data_root, self.schema)
            if pairs is None:
                raise SystemExit(
                    f"no test shard at {self.data_root}/shards/test/test_000.npz; "
                    "SBC and TARP both read cached (theta, x) pairs from it."
                )
            self.theta_all, self.x_all = pairs
            self.n_avail = int(self.theta_all.shape[0])
            # SAME permutation, same prefix rule, as the driver. Both sweeps take
            # `perm[:n_trials]`, so equal budgets select the identical trials.
            self.perm = np.random.default_rng(self.seed).permutation(self.n_avail)

    def sweep_sizes(self, which: str) -> tuple[int, int, np.ndarray]:
        if which == "sweep":
            # ONE draw set for both. `idx_sbc` and `idx_tarp` are prefixes of the
            # same permutation, so the longer one contains the shorter EXACTLY and
            # each diagnostic slices its own prefix off the merged sweep.
            if int(self.cfg.sbc.n_post) != int(self.cfg.tarp.n_post):
                raise SystemExit(
                    f"a shared sweep needs one draw set, so sbc.n_post "
                    f"({self.cfg.sbc.n_post}) and tarp.n_post "
                    f"({self.cfg.tarp.n_post}) must agree."
                )
            n_trials = min(max(int(self.cfg.sbc.n_trials), int(self.cfg.tarp.n_trials)),
                           int(self.n_avail))
            return n_trials, int(self.cfg.sbc.n_post), self.perm[:n_trials]
        sub = self.cfg.sbc if which == "sbc" else self.cfg.tarp
        n_trials = min(int(sub.n_trials), int(self.n_avail))
        return n_trials, int(sub.n_post), self.perm[:n_trials]


def _bounds(n_trials: int, n_chunks: int, chunk: int) -> tuple[int, int]:
    """Contiguous even split of `range(n_trials)`; the same rule as np.array_split."""
    if not 0 <= chunk < n_chunks:
        raise SystemExit(f"--chunk {chunk} out of range for --n-chunks {n_chunks}")
    q, r = divmod(int(n_trials), int(n_chunks))
    lo = chunk * q + min(chunk, r)
    hi = lo + q + (1 if chunk < r else 0)
    return lo, hi


def _provenance(setup: _Setup, which: str, n_trials: int, n_post: int,
                n_chunks: int, chunk: int, lo: int, hi: int) -> dict:
    return {
        "which": np.array(which),
        "chunk": np.int64(chunk), "n_chunks": np.int64(n_chunks),
        "global_lo": np.int64(lo), "global_hi": np.int64(hi),
        "n_trials_total": np.int64(n_trials), "n_post": np.int64(n_post),
        "seed": np.int64(setup.seed),
        "ckpt_sha": np.array(setup.ckpt_sha),
        "ckpt_name": np.array(setup.ckpt_path.name),
        "sampler_method": np.array(setup.sampler_method),
        "sampler_batch_size": np.int64(setup.sampler_batch),
        "sampler_time_grid": np.array(setup.sampler_time_grid),
    }


# ---------------------------------------------------------------------------
# compute one chunk
# ---------------------------------------------------------------------------

def _run_sbc_chunk(setup: _Setup, chunk: int, n_chunks: int) -> Path:
    n_trials, n_post, idx = setup.sweep_sizes("sbc")
    lo, hi = _bounds(n_trials, n_chunks, chunk)
    sel = idx[lo:hi]
    print(f"[chunk] SBC chunk {chunk}/{n_chunks}: global trials [{lo}, {hi}) "
          f"= {hi - lo} of {n_trials}, n_post={n_post}", flush=True)
    # keep_draws is unconditional: the joint radius statistic and its self-null
    # need the draws, L-C2ST needs draw 0, and both are computed at the merge.
    ranks, _ks, draws = _sbc_cached(
        setup.ckpt, setup.theta_all[sel], setup.x_all[sel],
        n_post=n_post, seed=setup.seed, keep_draws=True,
        trial_offset=lo, statistics=False,
    )
    out = setup.chunk_dir / _CHUNK_FMT.format(which="sbc", chunk=chunk, n=n_chunks)
    np.savez(out, ranks=ranks, draws=np.asarray(draws, dtype=np.float32),
             test_idx=np.asarray(sel, dtype=np.int64),
             param_names=np.array(list(setup.schema.names)),
             **_provenance(setup, "sbc", n_trials, n_post, n_chunks, chunk, lo, hi))
    print(f"[chunk] wrote {out}", flush=True)
    return out


def _run_sweep_chunk(setup: _Setup, chunk: int, n_chunks: int, obs_chunk: int) -> Path:
    """One chunk of the SHARED sweep: SBC ranks + TARP counts + widths, one draw set.

    Chunks are cut on the GLOBAL BLOCK grid, not on trials, which is the whole
    reason a vmapped sweep can be split at all: `sample_posterior_batched` folds
    its key on the offset within the list it is handed and compiles a program
    whose width is that list's length, so a chunk boundary falling inside a block
    would change both. `inference.sweep.block_tiling` fixes the blocks once from
    `n_trials` and `obs_chunk`; a chunk owns whole blocks and each block is keyed
    on its GLOBAL index.
    """
    from ..inference.sweep import block_tiling, blocks_for_chunk, run_sweep

    n_trials, n_post, idx = setup.sweep_sizes("sweep")
    blocks = block_tiling(n_trials, int(obs_chunk))
    b_lo, b_hi = blocks_for_chunk(len(blocks), n_chunks, chunk)
    if b_lo == b_hi:
        raise SystemExit(
            f"chunk {chunk}/{n_chunks} owns no blocks: {len(blocks)} blocks at "
            f"obs_chunk {obs_chunk}. Use fewer chunks or a smaller --obs-chunk."
        )
    lo, hi = blocks[b_lo][0], blocks[b_hi - 1][1]
    print(f"[chunk] SWEEP chunk {chunk}/{n_chunks}: blocks [{b_lo}, {b_hi}) = "
          f"global trials [{lo}, {hi}) = {hi - lo} of {n_trials}, "
          f"n_post={n_post}, obs_chunk={obs_chunk}", flush=True)

    theta_refs, _jrr, _jc = _tarp_refs_and_jitter(setup.schema, n_trials, setup.seed)
    out = run_sweep(
        setup.ckpt, setup.theta_all[idx], setup.x_all[idx], theta_refs,
        n_post=n_post, seed=setup.seed, obs_chunk=int(obs_chunk), use_batched=True,
        block_lo=b_lo, block_hi=b_hi, n_trials_total=n_trials, keep_draws=True,
    )
    path = setup.chunk_dir / _CHUNK_FMT.format(which="sweep", chunk=chunk, n=n_chunks)
    np.savez(
        path,
        ranks=out["ranks"], centred_count=out["centred_count"],
        centred_size=out["centred_size"], random_ref_count=out["random_ref_count"],
        post_mean=out["post_mean"], post_sd=out["post_sd"],
        draws=np.asarray(out["draws"], dtype=np.float32),
        test_idx=np.asarray(idx[lo:hi], dtype=np.int64),
        param_names=np.array(list(setup.schema.names)),
        obs_chunk=np.int64(int(obs_chunk)),
        block_lo=np.int64(b_lo), block_hi=np.int64(b_hi),
        **_provenance(setup, "sweep", n_trials, n_post, n_chunks, chunk, lo, hi),
    )
    print(f"[chunk] wrote {path}  ({float(out['seconds']) / 60.0:.1f} min, "
          f"{float(out['seconds']) / max(hi - lo, 1):.2f} s/trial)", flush=True)
    return path


def _plot_joint_ecp(joint: dict, figs_dir: Path) -> None:
    """Expected-coverage curves for the three joint orderings, on one axis.

    This is the PRIMARY object; the `c_hat` in joint_statistics.json is a summary
    of it. Convention follows Hermans et al. 2021 (arXiv:2110.06581): a curve
    ABOVE the diagonal is a conservative (too broad) estimator, below it is
    overconfident. Each ordering's own SELF-NULL is drawn faintly beside it: a
    self-null that departs from the diagonal means that ordering is biased and
    its curve carries no information.
    """
    if not joint or "alphas" not in joint:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = np.asarray(joint["alphas"], dtype=float)
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    ax.plot(a, a, "k-", lw=1.0, label="perfect calibration")
    for kind, colour in zip(("pooled", "per_trial", "knn"),
                            ("tab:blue", "tab:orange", "tab:green")):
        rec = joint.get(kind)
        if not rec or "ecp" not in rec:
            continue
        lab = kind
        if "c_hat" in rec:
            lab += f"  c={rec['c_hat']:.3f}+-{rec['c_hat_se']:.3f}"
        if not rec.get("self_null_usable", True):
            lab += "  [SELF-NULL FAILED]"
        ax.plot(a, np.asarray(rec["ecp"], dtype=float), "-o", ms=3,
                color=colour, label=lab)
        ax.plot(a, np.asarray(rec["ecp_self_null"], dtype=float), ":",
                lw=1.0, color=colour, alpha=0.55)
    ax.set_xlabel("credibility level")
    ax.set_ylabel("expected coverage probability")
    ax.set_title("Joint coverage: above the diagonal = conservative\n"
                 "(dotted = each ordering's own self-null)", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(figs_dir / "joint_ecp.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _merge_sweep(setup: _Setup, n_chunks: int) -> None:
    """Reduce the shared sweep into everything the finishing driver reuses."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..viz.coverage import plot_coverage, plot_rank_histogram
    from ..viz.segment_posterior import (
        per_block_sbc_statistics, plot_per_block_sbc, theta_groups,
    )

    loaded = _load_chunks(setup, "sweep", n_chunks)
    n_shared, n_post, idx = setup.sweep_sizes("sweep")
    n_sbc = min(int(setup.cfg.sbc.n_trials), int(setup.n_avail))
    n_tarp = min(int(setup.cfg.tarp.n_trials), int(setup.n_avail))

    # obs_chunk is READ FROM THE CHUNKS, never from this process's flags. The
    # block tiling is derived from it, so the merge must use whatever the sweep
    # actually used; a chained job never has to be told twice, which is one fewer
    # way for a submitted DAG to go wrong.
    obs_chunks = {int(d["obs_chunk"]) for d in loaded}
    if len(obs_chunks) != 1:
        raise SystemExit(
            f"sweep: chunks disagree on obs_chunk {sorted(obs_chunks)}. The block "
            "tiling is derived from it, so these are different sweeps."
        )
    print(f"[merge] obs_chunk={obs_chunks.pop()} (read from the chunk files, "
          f"not from --obs-chunk)", flush=True)
    cat = {k: np.concatenate([d[k] for d in loaded], axis=0)
           for k in ("ranks", "centred_count", "centred_size", "random_ref_count",
                     "post_mean", "post_sd", "draws", "test_idx")}
    if not np.array_equal(cat["test_idx"], idx):
        raise SystemExit(
            "sweep: the merged trial order does not match the driver's "
            "`perm[:n_trials]`. Same --seed, same test shard?"
        )
    print(f"[merge] sweep: {cat['ranks'].shape[0]} trials x n_post {n_post} "
          f"(SBC uses {n_sbc}, TARP uses {n_tarp})", flush=True)

    # ---- SBC, over its own prefix ----------------------------------------
    ranks = cat["ranks"][:n_sbc]
    draws = cat["draws"][:n_sbc]
    extra = _sbc_extra_statistics(
        ranks, n_post, list(setup.schema.names), schema=setup.schema,
        seed=setup.seed, families=dict(setup.cfg.sbc.families) or None,
        theta_true=setup.theta_all[idx[:n_sbc]], draws=draws,
    )
    ks = np.asarray(extra["arrays"]["ks_pvalues"]) if "ks_pvalues" in extra["arrays"] \
        else np.full(len(setup.schema.names), np.nan)
    _explicit = {"ranks", "ks_pvalues", "param_names", "n_post", "q_draw0", "test_idx"}
    np.savez(
        setup.diag_dir / "sbc_ranks.npz", ranks=ranks, ks_pvalues=ks,
        param_names=np.array(list(setup.schema.names)), n_post=int(n_post),
        q_draw0=np.asarray(draws[:, 0, :], dtype=np.float32),
        test_idx=np.asarray(idx[:n_sbc], dtype=np.int64),
        **{k: v for k, v in extra["arrays"].items() if k not in _explicit},
    )
    with open(setup.diag_dir / "sbc_statistics.json", "w") as fh:
        json.dump(extra["json"], fh, indent=1)
    # The joint block gets its OWN file as well as living inside
    # sbc_statistics.json: its self-nulls are the first thing to read, and it has
    # a different audience from the per-parameter table.
    if extra["json"].get("joint"):
        with open(setup.diag_dir / "joint_statistics.json", "w") as fh:
            json.dump(extra["json"]["joint"], fh, indent=1)
    _print_sbc_verdict(extra["json"], list(setup.schema.names))

    fig = plot_rank_histogram(ranks, list(setup.schema.names), n_post=int(n_post),
                              pvalues=list(np.asarray(ks)))
    fig.savefig(setup.figs_dir / "sbc_ranks.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    _plot_joint_ecp(extra["json"].get("joint") or {}, setup.figs_dir)
    if theta_groups(setup.schema).is_segmented:
        pb = per_block_sbc_statistics(ranks, list(setup.schema.names), int(n_post))
        fig = plot_per_block_sbc(ranks, list(setup.schema.names), int(n_post), pb)
        fig.savefig(setup.figs_dir / "sbc_per_block.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        (setup.diag_dir / "sbc_per_block.json").write_text(json.dumps(pb, indent=1))

    # ---- TARP, over its own prefix ---------------------------------------
    _r, jit_rr, jit_c = _tarp_refs_and_jitter(setup.schema, n_tarp, setup.seed)
    tarp = _tarp_reduce(
        {k: cat[k][:n_tarp]
         for k in ("centred_count", "centred_size", "random_ref_count")},
        jit_rr, jit_c, n_post=n_post,
    )
    np.savez(setup.diag_dir / "tarp_centred.npz", alphas=tarp["alphas"],
             coverage=tarp["coverage_centred"], ranks=tarp["centred_ranks"])
    np.savez(setup.diag_dir / "tarp_random_ref.npz", alphas=tarp["alphas"],
             coverage=tarp["coverage_random_ref"], ranks=tarp["random_ref_ranks"])
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    plot_coverage(tarp["alphas"], tarp["coverage_centred"], ax=ax,
                  label="centred (post-mean)")
    ax.plot(tarp["alphas"], tarp["coverage_random_ref"], marker="o",
            label="random-ref (Lemos)")
    ax.legend(fontsize=8)
    fig.savefig(setup.figs_dir / "tarp.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    sfrac = _sigma_frac_from_sweep({"post_sd": cat["post_sd"][:n_tarp]}, setup.schema)
    tstats = tarp_statistics(tarp, n_post=int(n_post),
                             theta_dim=int(setup.schema.theta_dim),
                             sigma_frac=sfrac, seed=setup.seed)
    with open(setup.diag_dir / "tarp_statistics.json", "w") as fh:
        json.dump(tstats, fh, indent=1)
    _print_tarp_verdict(tstats)

    # ---- the population width table --------------------------------------
    np.savez(
        setup.diag_dir / "sweep_summary.npz",
        test_idx=np.asarray(idx, dtype=np.int64),
        theta_true=np.asarray(setup.theta_all[idx], dtype=np.float32),
        post_mean=cat["post_mean"], post_sd=cat["post_sd"],
        ranks=cat["ranks"], centred_count=cat["centred_count"],
        centred_size=cat["centred_size"], random_ref_count=cat["random_ref_count"],
        param_names=np.array(list(setup.schema.names)), n_post=np.int64(int(n_post)),
    )
    print(f"[merge] sweep -> sbc_ranks.npz, sbc_statistics.json, tarp_*.npz, "
          f"tarp_statistics.json, sweep_summary.npz in {setup.diag_dir}", flush=True)


def _run_tarp_chunk(setup: _Setup, chunk: int, n_chunks: int) -> Path:
    n_trials, n_post, idx = setup.sweep_sizes("tarp")
    lo, hi = _bounds(n_trials, n_chunks, chunk)
    sel = idx[lo:hi]
    print(f"[chunk] TARP chunk {chunk}/{n_chunks}: global trials [{lo}, {hi}) "
          f"= {hi - lo} of {n_trials}, n_post={n_post}", flush=True)
    # Full-length draw, then slice: `sample_prior` consumes the rng column-block
    # wise, so this is the same reference set the monolithic sweep would use.
    theta_refs, _jit_rr, _jit_c = _tarp_refs_and_jitter(
        setup.schema, n_trials, setup.seed)
    counts = _tarp_trial_counts(
        setup.ckpt, setup.theta_all[sel], setup.x_all[sel], theta_refs[lo:hi],
        n_post=n_post, seed=setup.seed, trial_offset=lo,
    )
    out = setup.chunk_dir / _CHUNK_FMT.format(which="tarp", chunk=chunk, n=n_chunks)
    np.savez(out, test_idx=np.asarray(sel, dtype=np.int64), **counts,
             **_provenance(setup, "tarp", n_trials, n_post, n_chunks, chunk, lo, hi))
    print(f"[chunk] wrote {out}", flush=True)
    return out


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------

def _load_chunks(setup: _Setup, which: str, n_chunks: int) -> list[dict]:
    """Load and VALIDATE every chunk of a sweep. Raises on any inconsistency."""
    loaded: list[dict] = []
    missing: list[int] = []
    for c in range(n_chunks):
        p = setup.chunk_dir / _CHUNK_FMT.format(which=which, chunk=c, n=n_chunks)
        if not p.exists():
            missing.append(c)
            continue
        with np.load(p, allow_pickle=False) as npz:
            loaded.append({k: npz[k] for k in npz.files} | {"_path": p})
    if missing:
        raise SystemExit(
            f"{which}: {len(missing)} of {n_chunks} chunks missing: {missing}. "
            f"Re-run those array tasks; nothing is merged from a partial sweep."
        )

    ref = loaded[0]
    for key in ("n_trials_total", "n_post", "seed", "n_chunks"):
        vals = {int(d[key]) for d in loaded}
        if len(vals) != 1:
            raise SystemExit(f"{which}: chunks disagree on {key}: {sorted(vals)}")
    for key in ("ckpt_sha", "sampler_method"):
        vals = {str(d[key]) for d in loaded}
        if len(vals) != 1:
            raise SystemExit(
                f"{which}: chunks disagree on {key}: {sorted(vals)}. These are "
                "different measurements and must not be pooled."
            )
    if str(ref["ckpt_sha"]) != setup.ckpt_sha:
        raise SystemExit(
            f"{which}: chunks were computed on checkpoint "
            f"{str(ref['ckpt_name'])} sha256:{str(ref['ckpt_sha'])}, but "
            f"{setup.ckpt_path.name} on disk now is sha256:{setup.ckpt_sha}. "
            "Merging would report a sweep of weights that no longer exist."
        )
    if str(ref["sampler_method"]) != setup.sampler_method:
        raise SystemExit(
            f"{which}: chunks are on the {str(ref['sampler_method'])!r} route but "
            f"this merge is configured for {setup.sampler_method!r}. Pass the same "
            "--sampler-method / --diag-subdir the chunks used."
        )
    # A chunk without a grid stamp was drawn on the uniform grid (the stamp is
    # newer than the format). Chunk files persist between submissions (missing
    # array tasks are re-run into the same directory), so without this check a
    # re-run on another grid could pool old uniform-grid chunks with new ones.
    grids = {str(d["sampler_time_grid"]) if "sampler_time_grid" in d else "uniform"
             for d in loaded}
    if len(grids) != 1 or grids != {setup.sampler_time_grid}:
        raise SystemExit(
            f"{which}: chunks were drawn on time grid(s) {sorted(grids)} but this "
            f"merge is configured for {setup.sampler_time_grid!r}. Pass the same "
            "--sampler-time-grid the chunks used, into its own --diag-subdir."
        )
    n_trials = int(ref["n_trials_total"])
    if int(ref["n_post"]) != setup.sweep_sizes(which)[1] or \
            n_trials != setup.sweep_sizes(which)[0]:
        raise SystemExit(
            f"{which}: chunks were sized n_trials={n_trials} n_post="
            f"{int(ref['n_post'])}, this merge's config says "
            f"{setup.sweep_sizes(which)[0]} / {setup.sweep_sizes(which)[1]}."
        )

    loaded.sort(key=lambda d: int(d["global_lo"]))
    cursor = 0
    for d in loaded:
        lo, hi = int(d["global_lo"]), int(d["global_hi"])
        if lo != cursor:
            raise SystemExit(
                f"{which}: chunk boundaries do not tile [0, {n_trials}): expected "
                f"{cursor}, got {lo} in {d['_path'].name}"
            )
        cursor = hi
    if cursor != n_trials:
        raise SystemExit(
            f"{which}: chunks cover {cursor} of {n_trials} trials")
    return loaded


def _merge_sbc(setup: _Setup, n_chunks: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..viz.coverage import plot_rank_histogram
    from ..viz.segment_posterior import (
        per_block_sbc_statistics, plot_per_block_sbc, theta_groups,
    )

    loaded = _load_chunks(setup, "sbc", n_chunks)
    n_trials, n_post, idx = setup.sweep_sizes("sbc")
    ranks = np.concatenate([d["ranks"] for d in loaded], axis=0)
    draws = np.concatenate([d["draws"] for d in loaded], axis=0)
    test_idx = np.concatenate([d["test_idx"] for d in loaded], axis=0)
    if not np.array_equal(test_idx, idx):
        raise SystemExit(
            "SBC: the merged trial order does not match the driver's "
            "`perm[:n_trials]`. Same --seed, same test shard?"
        )
    print(f"[merge] SBC: {ranks.shape[0]} trials x n_post {n_post}", flush=True)

    # Every rank statistic, computed ONCE over all trials. This is the whole
    # reason a chunk refuses to compute them: `rank_to_uniform` and the radius
    # statistic each randomise from a single rng stream over the full matrix.
    extra = _sbc_extra_statistics(
        ranks, n_post, list(setup.schema.names), schema=setup.schema,
        seed=setup.seed, families=dict(setup.cfg.sbc.families) or None,
        theta_true=setup.theta_all[idx], draws=draws,
    )
    ks = np.asarray(extra["arrays"]["ks_pvalues"]) if "ks_pvalues" in extra["arrays"] \
        else np.full(len(setup.schema.names), np.nan)

    _explicit = {"ranks", "ks_pvalues", "param_names", "n_post", "q_draw0", "test_idx"}
    np.savez(
        setup.diag_dir / "sbc_ranks.npz", ranks=ranks, ks_pvalues=ks,
        param_names=np.array(list(setup.schema.names)), n_post=int(n_post),
        q_draw0=np.asarray(draws[:, 0, :], dtype=np.float32),
        test_idx=np.asarray(idx, dtype=np.int64),
        **{k: v for k, v in extra["arrays"].items() if k not in _explicit},
    )
    with open(setup.diag_dir / "sbc_statistics.json", "w") as fh:
        json.dump(extra["json"], fh, indent=1)
    _print_sbc_verdict(extra["json"], list(setup.schema.names))

    fig = plot_rank_histogram(ranks, list(setup.schema.names), n_post=int(n_post),
                              pvalues=list(np.asarray(ks)))
    fig.savefig(setup.figs_dir / "sbc_ranks.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    if theta_groups(setup.schema).is_segmented:
        pb = per_block_sbc_statistics(ranks, list(setup.schema.names), int(n_post))
        fig = plot_per_block_sbc(ranks, list(setup.schema.names), int(n_post), pb)
        fig.savefig(setup.figs_dir / "sbc_per_block.png", dpi=150,
                    bbox_inches="tight")
        plt.close(fig)
        (setup.diag_dir / "sbc_per_block.json").write_text(json.dumps(pb, indent=1))
    print(f"[merge] SBC -> {setup.diag_dir}/sbc_ranks.npz + sbc_statistics.json",
          flush=True)


def _merge_tarp(setup: _Setup, n_chunks: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..viz.coverage import plot_coverage

    loaded = _load_chunks(setup, "tarp", n_chunks)
    n_trials, n_post, idx = setup.sweep_sizes("tarp")
    test_idx = np.concatenate([d["test_idx"] for d in loaded], axis=0)
    if not np.array_equal(test_idx, idx):
        raise SystemExit(
            "TARP: the merged trial order does not match the driver's "
            "`perm[:n_trials]`. Same --seed, same test shard?"
        )
    counts = {
        k: np.concatenate([d[k] for d in loaded], axis=0)
        for k in ("centred_count", "centred_size", "random_ref_count")
    }
    print(f"[merge] TARP: {counts['centred_count'].size} trials x n_post {n_post}",
          flush=True)
    _refs, jit_rr, jit_c = _tarp_refs_and_jitter(setup.schema, n_trials, setup.seed)
    tarp = _tarp_reduce(counts, jit_rr, jit_c, n_post=n_post)

    np.savez(setup.diag_dir / "tarp_centred.npz",
             alphas=tarp["alphas"], coverage=tarp["coverage_centred"])
    np.savez(setup.diag_dir / "tarp_random_ref.npz",
             alphas=tarp["alphas"], coverage=tarp["coverage_random_ref"],
             ranks=tarp["random_ref_ranks"])

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    plot_coverage(tarp["alphas"], tarp["coverage_centred"], ax=ax,
                  label="centred (post-mean)")
    ax.plot(tarp["alphas"], tarp["coverage_random_ref"], marker="o",
            label="random-ref (Lemos)")
    ax.legend(fontsize=8)
    fig.savefig(setup.figs_dir / "tarp.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # The headline numbers, printed so the merge log is self-contained. Both are
    # SIGNED: a bare max|excess| hides the direction, and the direction is the
    # actionable half. They still need a null before they are read as a verdict
    # (`tarp_statistics`, which the `sweep` merge runs).
    a = tarp["alphas"]
    for name, cov in (("centred", tarp["coverage_centred"]),
                      ("random-ref", tarp["coverage_random_ref"])):
        exc = cov - a
        j = int(np.argmax(np.abs(exc)))
        # Trapezoid by hand: this module runs in the FROZEN simformer env
        # (numpy 1.26), where `np.trapezoid` does not exist yet.
        area = float(np.sum(0.5 * (exc[1:] + exc[:-1]) * np.diff(a)))
        print(f"[merge] TARP {name:>11}: excess@0.5 {float(np.interp(0.5, a, cov)) - 0.5:+.4f}  "
              f"excess@0.9 {float(np.interp(0.9, a, cov)) - 0.9:+.4f}  "
              f"signed area {area:+.5f}  "
              f"max|excess| {exc[j]:+.4f} at alpha {a[j]:.2f}", flush=True)
    print(f"[merge] TARP -> {setup.diag_dir}/tarp_centred.npz + tarp_random_ref.npz",
          flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Chunked SBC / TARP sweeps for simreturn diagnostics.")
    p.add_argument("mode", choices=("sweep", "sbc", "tarp", "merge"))
    p.add_argument("--save-dir", required=True, help="Path to <run>/checkpoints/.")
    p.add_argument("--data-root", default=None)
    p.add_argument("--checkpoint", default=None,
                   help="Pin one checkpoint file, e.g. 'checkpoint_final.pkl'. "
                        "Its sha256 is stamped into every chunk and the merge "
                        "refuses to pool chunks that disagree.")
    p.add_argument("--obs-chunk", type=int, default=32,
                   help="sweep mode: vmap width AND the global block size the "
                        "chunking is cut on. Must be identical across every chunk "
                        "of a sweep and its merge; the merge enforces it.")
    p.add_argument("--config", default=None,
                   help="Train YAML whose training.diagnostics block sets the "
                        "sweep sizes (flags still win).")
    p.add_argument("--diag-subdir", default=None,
                   help="diagnostics/<SUBDIR>/, e.g. 'sde' or 'ode'. Must match "
                        "the finishing driver run.")
    p.add_argument("--chunk", type=int, default=None,
                   help="0-based chunk index (SLURM_ARRAY_TASK_ID).")
    p.add_argument("--n-chunks", type=int, required=True)
    p.add_argument("--which", default="both", choices=("sweep", "sbc", "tarp", "both"),
                   help="merge mode only: which sweep(s) to reduce. 'sweep' "
                        "reduces the SHARED sweep and writes every artifact the "
                        "separate 'sbc' and 'tarp' merges would.")
    p.add_argument("--sampler-method", default=None)
    p.add_argument("--sampler-batch-size", type=int, default=None)
    p.add_argument("--sampler-time-grid", default=None, choices=("uniform", "lnsigma"),
                   help="Override the checkpoint's sampler.time_grid (velocity-ODE "
                        "arms; inert for the score-SDE). 'uniform' is what every "
                        "sweep before 2026-10-09 used and broadens posterior "
                        "directions narrower than ~0.01 network units; 'lnsigma' "
                        "does not. Stamped into every chunk, and the merge refuses "
                        "a mixture, so give each grid its own --diag-subdir.")
    p.add_argument("--n-trials-sbc", type=int, default=None)
    p.add_argument("--n-post-sbc", type=int, default=None)
    p.add_argument("--n-trials-tarp", type=int, default=None)
    p.add_argument("--n-post-tarp", type=int, default=None)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args(argv)

    if args.mode in ("sweep", "sbc", "tarp") and args.chunk is None:
        # The array-task id is the one thing that must never be guessed: a
        # defaulted 0 would silently recompute chunk 0 in every task.
        env = __import__("os").environ.get("SLURM_ARRAY_TASK_ID")
        if env is None:
            raise SystemExit("--chunk is required (or set SLURM_ARRAY_TASK_ID).")
        args.chunk = int(env)

    setup = _Setup(args)
    if args.mode == "sweep":
        _run_sweep_chunk(setup, int(args.chunk), int(args.n_chunks),
                         int(args.obs_chunk))
    elif args.mode == "sbc":
        _run_sbc_chunk(setup, int(args.chunk), int(args.n_chunks))
    elif args.mode == "tarp":
        _run_tarp_chunk(setup, int(args.chunk), int(args.n_chunks))
    else:
        if args.which == "sweep":
            _merge_sweep(setup, int(args.n_chunks))
        else:
            if args.which in ("sbc", "both"):
                _merge_sbc(setup, int(args.n_chunks))
            if args.which in ("tarp", "both"):
                _merge_tarp(setup, int(args.n_chunks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
