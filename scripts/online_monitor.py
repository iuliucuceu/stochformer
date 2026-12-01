#!/usr/bin/env python
"""Live dashboard for a concurrent online training run (dual-GPU, one node).

Reads the two telemetry streams the producer and trainer append under
`<data_root>/telemetry/` and prints a combined, refreshing view so you can see
where the dual-GPU pipeline spends its time:

  - producer:  train/val shards-per-sec, samples-per-sec, pending buffers,
               back-pressure fraction (producer idling because the trainer is
               behind), GPU memory, tmpfs usage.
  - trainer:   step, consume rate, STARVATION fraction (trainer idling waiting
               for shards because the producer is behind), GPU memory.
  - verdict:   producer-bound vs consumer-bound vs balanced, so you know which
               knob to turn (sim throughput / sim_chunk_size / batch / buffers).

Stdlib only (runs on the login node, CPU). `nvidia-smi` is used opportunistically
for per-GPU utilisation if available.

Usage:
    python scripts/online_monitor.py <data_root> [--interval 3]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path


def _last_json_line(path: Path) -> dict | None:
    if not path.exists():
        return None
    last = None
    try:
        with path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    last = line
    except OSError:
        return None
    if last is None:
        return None
    try:
        return json.loads(last)
    except json.JSONDecodeError:
        return None


def _nvidia_smi() -> list[dict]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5.0,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            rows.append({
                "index": parts[0], "util": parts[1],
                "mem_used": parts[2], "mem_total": parts[3],
            })
    return rows


def _fmt(v, suffix="", nd=2):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}{suffix}"
    return f"{v}{suffix}"


def render(data_root: Path) -> str:
    tele = data_root / "telemetry"
    prod = _last_json_line(tele / "producer.jsonl")
    train = _last_json_line(tele / "trainer_online.jsonl")
    lines = []
    lines.append("=" * 78)
    lines.append(f" online monitor  data_root={data_root}  {time.strftime('%H:%M:%S')}")
    lines.append("=" * 78)

    if prod is None:
        lines.append(" producer : (no telemetry yet)")
    else:
        lines.append(
            " producer : "
            f"train={prod.get('train_total')} ({_fmt(prod.get('train_rate_shards_s'),'/s')})  "
            f"val={prod.get('val_total')} ({_fmt(prod.get('val_rate_shards_s'),'/s')})  "
            f"samples={_fmt(prod.get('samples_rate_s'),'/s',0)}"
        )
        # Byte-capped bank (run-42+) vs legacy shard-count buffer.
        bank_gb = prod.get("max_pending_train_gb")
        if bank_gb is not None:
            bank_str = (
                f"bank={_fmt((prod.get('tmpfs_train_mb') or 0)/1024.0,'',1)}/"
                f"{_fmt(bank_gb,'GB',0)} ({prod.get('train_pending')} shards)"
            )
        else:
            bank_str = (
                f"pending train={prod.get('train_pending')}/{prod.get('max_pending_train')}"
            )
        lines.append(
            "            "
            f"{bank_str} "
            f"val={prod.get('val_pending')}/{prod.get('max_pending_val')}  "
            f"backpressure={_fmt((prod.get('backpressure_frac') or 0)*100,'%',0)}  "
            f"gpu_util={_fmt(prod.get('gpu_util_pct'),'%',0)}  "
            f"gpu_mem={_fmt(prod.get('gpu_mem_mb'),'MiB',0)}  "
            f"tmpfs={_fmt((prod.get('tmpfs_train_mb') or 0)+(prod.get('tmpfs_val_mb') or 0),'MiB',0)}"
        )
        lines.append(
            "            "  # per-shard attribution: sim/GPU-bound vs write/host-bound
            f"per-shard: sim={_fmt(prod.get('t_sim_mean_s'),'s')} "
            f"write={_fmt(prod.get('t_write_mean_s'),'s')} "
            f"(write {_fmt((prod.get('write_frac') or 0)*100,'%',0)})"
        )

    if train is None:
        lines.append(" trainer  : (no telemetry yet)")
    else:
        lines.append(
            " trainer  : "
            f"step={train.get('step')}  "
            f"consume={_fmt(train.get('train_consume_rate_shards_s'),'/s')}  "
            f"starvation={_fmt((train.get('train_starvation_frac') or 0)*100,'%',0)}  "
            f"read={_fmt((train.get('train_read_frac') or 0)*100,'%',0)}  "
            f"gpu={_fmt(train.get('gpu_mem_used_mb') or train.get('gpu_mem_mb'),'MiB',0)}"
        )
        # Bounded-replay panel (run-42+; keys absent on pre-replay telemetry).
        if train.get("train_reservoir_shards") is not None:
            lines.append(
                "            "
                f"replay={_fmt((train.get('train_replay_frac') or 0)*100,'%',0)} of samples  "
                f"reservoir={train.get('train_reservoir_shards')} shards "
                f"({_fmt((train.get('train_reservoir_mb') or 0)/1024.0,'GB',1)})  "
                f"evicted={train.get('train_evicted_shards')}"
            )
        if train.get("val_consume_rate_shards_s") is not None:
            lines.append(
                "            "
                f"val consume={_fmt(train.get('val_consume_rate_shards_s'),'/s')}  "
                f"val starvation={_fmt((train.get('val_starvation_frac') or 0)*100,'%',0)}"
            )

    # Balance verdict. With replay enabled, starvation only counts time when
    # BOTH the fresh stream and the reservoir were dry, so a heavy replay_frac
    # with low starvation means the reuse cap is doing its job.
    bp = (prod or {}).get("backpressure_frac") or 0.0
    sv = (train or {}).get("train_starvation_frac") or 0.0
    rf = (train or {}).get("train_replay_frac") or 0.0
    if sv > 0.3:
        verdict = "CONSUMER-BOUND: trainer idles (producer too slow AND replay exhausted)"
    elif rf > 0.3:
        verdict = (
            f"REPLAY-COVERED: producer short by ~{rf*100:.0f}% of samples; "
            "replay fills the gap (raise sim throughput or accept the reuse)"
        )
    elif bp > 0.3:
        verdict = "PRODUCER-BOUND: producer waits on buffer (trainer is the bottleneck)"
    elif prod is not None and train is not None:
        verdict = "balanced"
    else:
        verdict = "warming up"
    lines.append(f" verdict  : {verdict}")

    gpus = _nvidia_smi()
    if gpus:
        for g in gpus:
            lines.append(
                f" gpu[{g['index']}] : util={g['util']}%  "
                f"mem={g['mem_used']}/{g['mem_total']} MiB"
            )
    lines.append("=" * 78)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Live online-training dual-GPU monitor.")
    ap.add_argument("data_root", help="Run data_root (the dir holding telemetry/).")
    ap.add_argument("--interval", type=float, default=3.0, help="Refresh seconds.")
    ap.add_argument("--once", action="store_true", help="Print one snapshot and exit.")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    try:
        while True:
            # Clear screen (ANSI) then render.
            print("\033[2J\033[H", end="")
            print(render(data_root), flush=True)
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
