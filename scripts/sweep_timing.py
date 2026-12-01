#!/usr/bin/env python
"""Measure s/trial of the shared sweep at several `obs_chunk`, on ONE arm's weights.

    python scripts/sweep_timing.py --run-dir runs/run57 --route sde

WHY THIS IS NOT OPTIONAL. The best `obs_chunk` depends on the arm's weights and on
its program (channels, data tokens), and it is not transferable between arms.
Guessing wrong costs either a ~2x slowdown or an OOM hours into an array.
Measuring costs ~10 minutes.

What the sweep actually pays for is `n_trials / obs_chunk` compiles plus the
execution, so the curve is not monotone: a wider vmap amortises the compile over
more observations but builds a bigger program whose execution grows too. Pick the
minimum of the measured s/trial, not the largest chunk that fits.

Writes `<run-dir>/checkpoints/diagnostics/<route>/sweep_timing.json` and
prints a table.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))



#: A width may only be chosen if its measured peak sat below this fraction of the
#: device. THE FASTEST IS NOT ALWAYS SAFE: run56/ode measured obs_chunk 64 as
#: fastest (1.06 s/trial) and then OOM'd in the sweep at 61 GiB, because the
#: timing runs ONE block in a fresh process while the sweep runs sixteen on a
#: device whose memory is differently fragmented. An OOM inside XLA arrives as a
#: SEGFAULT, so it cannot be caught and retried -- the margin has to be taken up
#: front.
PEAK_FRACTION_CAP = 0.5


def _device_memory() -> tuple[int | None, int | None]:
    """(peak_bytes_in_use, device_total) for device 0, or (None, None) on CPU."""
    try:
        import jax

        d = jax.local_devices()[0]
        st = d.memory_stats() or {}
        total = st.get("bytes_limit") or st.get("bytes_reservable_limit")
        return int(st.get("peak_bytes_in_use", 0)) or None, int(total) if total else None
    except Exception:                                        # noqa: BLE001
        return None, None


def select_obs_chunk(rows: list[dict]) -> int:
    """The obs_chunk a sweep should use: fastest one that also LEAVES HEADROOM.

    Rules, in order:
      1. only widths that actually completed;
      2. of those, only ones whose measured peak stayed under
         `PEAK_FRACTION_CAP` of the device (widths with no memory reading are
         treated as unknown-but-allowed, so a CPU timing still yields a choice);
      3. the fastest survivor; and if none survives, the SMALLEST width measured,
         because a slow sweep finishes and an OOM one does not.
    """
    ok = [r for r in rows if "s_per_trial" in r]
    if not ok:
        return 32
    safe = [r for r in ok
            if r.get("peak_frac") is None or r["peak_frac"] <= PEAK_FRACTION_CAP]
    if not safe:
        return int(min(ok, key=lambda r: r["obs_chunk"])["obs_chunk"])
    return int(min(safe, key=lambda r: r["s_per_trial"])["obs_chunk"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--route", default=None, choices=(None, "sde", "ode"),
                    help="Sampler route. Default: whatever the checkpoint stores.")
    ap.add_argument("--checkpoint", default="checkpoint_final.pkl")
    ap.add_argument("--obs-chunks", default="4,8,16,32,64",
                    help="Comma-separated vmap widths to time.")
    ap.add_argument("--n-post", type=int, default=64)
    ap.add_argument("--blocks-per-point", type=int, default=2,
                    help="Blocks timed at each width. The FIRST is discarded as "
                         "the compile; only the rest are timed, which is what "
                         "makes this a steady-state rate and not a compile time.")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    from simreturn.cli.diagnostics import _find_checkpoint, _load_test_pairs
    from simreturn.inference.sweep import draw_block
    from simreturn.training.checkpoint import load_checkpoint

    run_dir = Path(args.run_dir)
    save_dir = run_dir / "checkpoints"
    ckpt_path = _find_checkpoint(save_dir, args.checkpoint)
    ckpt = load_checkpoint(ckpt_path)
    if args.route:
        tc = dict(ckpt.training_config or {})
        blk = dict(tc.get("sampler") or {})
        blk["method"] = args.route
        tc["sampler"] = blk
        ckpt.training_config = tc

    pairs = _load_test_pairs(run_dir, ckpt.simulation_metadata.schema)
    if pairs is None:
        raise SystemExit(f"no test shard under {run_dir}/shards/test/")
    theta_all, x_all = pairs
    schema = ckpt.simulation_metadata.schema
    widths = [int(w) for w in str(args.obs_chunks).split(",") if w.strip()]

    print(f"[timing] {ckpt_path.name} step {getattr(ckpt, 'step', '?')}  "
          f"theta_dim {schema.theta_dim}  route "
          f"{(ckpt.training_config or {}).get('sampler', {}).get('method')}  "
          f"n_post {args.n_post}", flush=True)
    print(f"[timing] {'obs_chunk':>10} {'s/trial':>10} {'s/block':>10} "
          f"{'16384 trials':>14} {'peak mem':>9}", flush=True)

    out_dir = save_dir / "diagnostics" / (args.route or "default")
    out_dir.mkdir(parents=True, exist_ok=True)

    def out_path():
        return out_dir / "sweep_timing.json"

    def payload(rows):
        return {"checkpoint": ckpt_path.name, "step": int(getattr(ckpt, "step", -1)),
                "theta_dim": int(schema.theta_dim), "n_post": int(args.n_post),
                "route": args.route, "rows": rows}

    def _write(path, obj):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2))
        tmp.replace(path)            # atomic, so a crash mid-write cannot corrupt it

    rows = []
    for w in widths:
        try:
            per_block = []
            for b in range(int(args.blocks_per_point) + 1):
                lo = b * w
                t0 = time.time()
                draw_block(ckpt, x_all[lo:lo + w], n_post=int(args.n_post),
                           seed=int(args.seed), block_id=b, obs_chunk=w,
                           use_batched=True)
                per_block.append(time.time() - t0)
            steady = float(np.median(per_block[1:]))       # drop the compile
            per_trial = steady / w
            peak, total = _device_memory()
            rows.append({"obs_chunk": w, "s_per_block": steady,
                         "s_per_trial": per_trial,
                         "compile_s": float(per_block[0]),
                         "peak_bytes": peak, "total_bytes": total,
                         "peak_frac": (peak / total) if (peak and total) else None,
                         "hours_16384": per_trial * 16384 / 3600.0})
            frac = (peak / total) if (peak and total) else float("nan")
            print(f"[timing] {w:>10} {per_trial:>10.3f} {steady:>10.1f} "
                  f"{per_trial * 16384 / 3600.0:>13.2f}h {frac:>9.0%}", flush=True)
        except Exception as exc:                             # OOM is a RESULT here
            rows.append({"obs_chunk": w, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[timing] {w:>10}   FAILED: {type(exc).__name__}: "
                  f"{str(exc)[:120]}", flush=True)
        # PERSIST AFTER EVERY WIDTH. A GPU OOM does not always surface as a
        # Python exception: run59's timing job segfaulted inside XLA at
        # obs_chunk 64 (it tried to allocate 61 GiB) and took the process with
        # it, losing four perfectly good measurements at 4/8/16/32 that had
        # already printed. Writing incrementally means the widths that DID fit
        # survive, and the sweep can pick the best of them.
        _write(out_path(), payload(rows))

    ok = [r for r in rows if "s_per_trial" in r]
    if ok:
        best = select_obs_chunk(rows)
        best = next(r for r in ok if r["obs_chunk"] == best)
        print(f"[timing] BEST obs_chunk = {best['obs_chunk']} at "
              f"{best['s_per_trial']:.3f} s/trial -> {best['hours_16384']:.2f} h "
              f"for a 16384-trial sweep, "
              f"{best['hours_16384'] * 60 / 16:.0f} min per task at 16 chunks",
              flush=True)
        if best["hours_16384"] > 30.0:
            print("[timing] WARNING: a monolithic sweep would exceed the 36 h "
                  "partition cap. Chunk it (that is what N_CHUNKS is for) and "
                  "keep each task's --time well inside 36 h.", flush=True)

    _write(out_path(), payload(rows))
    print(f"[timing] wrote {out_path()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
