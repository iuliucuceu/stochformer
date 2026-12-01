#!/usr/bin/env python
"""Preflight for the `hold_anneal` LR schedule.

    python scripts/hold_anneal_preflight.py <train.yaml>

Checks the things that cost a whole run if they are wrong, and prints the
schedule the job will actually execute so it can be eyeballed before launch,
since `hold_steps` / `anneal_steps` are chosen ad hoc: a config can pass every
other check and still be unable to complete its own anneal.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simreturn.cli.train import _build_train_config  # noqa: E402
from simreturn.training.loop import HoldAnnealController  # noqa: E402

FAIL = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


def main(path: str) -> int:
    cfg = _build_train_config(yaml.safe_load(open(path)))
    kind = str(getattr(cfg, "lr_schedule_kind", "")).lower()
    print(f"\n{path}\n{'=' * 72}")
    if kind != "hold_anneal":
        print(f"lr_schedule_kind is {kind!r}, not 'hold_anneal' -- nothing to check.")
        return 0

    h = HoldAnnealController(cfg)          # raises on an impossible geometry
    print(f"\n[1] schedule  (peak {h.peak:.3e} -> floor {h.floor:.3e}, "
          f"{h.shape} anneal)")
    # sorted + deduped: with anneal_end == num_steps (the standard now) several
    # of these coincide, and an out-of-order table reads like a bug in the LR.
    for step in sorted({0, h.warmup, h.hold - 1, h.hold,
                        (h.hold + h.anneal_end) // 2, h.anneal_end - 1,
                        h.anneal_end, h.num_steps - 1}):
        print(f"      step {step:>8d}  lr {h.lr(step):.4e}  {h.phase(step)}")

    print("\n[2] geometry")
    check("the anneal completes inside the cap",
          h.anneal_end <= h.num_steps,
          f"anneal ends {h.anneal_end} <= cap {h.num_steps}")
    check("the warmup is inside the hold", h.warmup < h.hold,
          f"warmup {h.warmup} < hold {h.hold}")
    check("the anneal reaches the floor",
          abs(h.lr(h.anneal_end) - h.floor) < 1e-12,
          f"lr({h.anneal_end}) = {h.lr(h.anneal_end):.3e}")
    tail = h.num_steps - h.anneal_end
    # NOT a gate. Nothing stops the run on val, so a tail after the anneal is just
    # constant-LR training at the floor, where the excess posterior width falls
    # only as N^-0.49 (measured): millions of such steps buy what a few tens of
    # thousands of anneal steps do. Prefer hold_steps + anneal_steps == num_steps
    # and spend the whole budget annealing.
    if tail == 0:
        print(f"  [ok] the anneal ends AT the cap ({h.num_steps}): no dead tail")
    else:
        print(f"  [note] {tail} steps of constant-LR tail after the anneal "
              f"({100 * tail / h.num_steps:.0f}% of the budget). Nothing stops "
              f"the run on val now, so that phase is on the N^-0.49 law and buys "
              f"very little; consider anneal_steps = num_steps - hold_steps.")
    # Advisory, not a gate: the ad hoc bands the schedule was specified with.
    hold_ok = 50_000 <= h.hold <= 150_000
    ann_ok = 50_000 <= h.anneal <= 500_000
    print(f"  [{'ok' if hold_ok else 'note'}] hold_steps {h.hold} "
          f"({'inside' if hold_ok else 'OUTSIDE'} the usual 50k-150k band)")
    print(f"  [{'ok' if ann_ok else 'note'}] anneal_steps {h.anneal} "
          f"({'inside' if ann_ok else 'OUTSIDE'} the usual 50k-500k band)")

    print("\n[3] stopping")
    print("      The SCHEDULE owns the horizon: this run ends at the cap "
          f"{h.num_steps}.")
    check("the val divergence guard has a positive sigma bar",
          float(getattr(cfg, "val_guard_k_sigma", 2.0)) > 0,
          f"k_sigma = {cfg.val_guard_k_sigma:g} x the raw-val sd")
    check("the guard has a patience, so one noisy validation cannot end the run",
          int(getattr(cfg, "val_guard_patience", 20)) >= 2,
          f"{cfg.val_guard_patience} consecutive validations")
    check("the sigma window holds enough draws to be a scale",
          int(getattr(cfg, "val_guard_window", 40)) >= 8,
          f"{cfg.val_guard_window} validations")
    val_every = int(getattr(cfg, "validation_every", 1000) or 1000)
    print(f"      at validation_every {val_every}: the sd is measured over "
          f"{cfg.val_guard_window * val_every} steps and the guard needs "
          f"{cfg.val_guard_patience * val_every} steps of sustained excess "
          f"to fire"
          + (f", never before step {cfg.val_guard_min_steps}"
             if int(getattr(cfg, "val_guard_min_steps", 0)) else ""))
    # The guard is meant to be parked far from the operating point. Warn if the
    # bar it asks for is small enough that ordinary late-run wandering meets it.
    if float(getattr(cfg, "val_guard_k_sigma", 2.0)) < 1.5:
        print("  [note] k_sigma below 1.5 puts the guard close enough to the "
              "noise that it may end a healthy run; the measured per-validation "
              "raw scatter is 0.37%-1.3% of the val level.")

    print("\n[4] gradient clipping")
    ckind = str(getattr(cfg, "grad_clip_kind", "global_norm")).lower()
    print(f"      grad_clip_kind = {ckind!r} at clip_max_norm "
          f"{cfg.clip_max_norm:g}")
    if ckind == "global_norm":
        print("  [note] global_norm is an ABSOLUTE threshold on a quantity whose "
              "scale is set by the objective. [measured] in a paired run, 10.0 "
              "clipped 100% of the DSM steps and 0% of the FM ones. For a "
              "PAIRED DSM-vs-FM run prefer grad_clip_kind: adaptive (unit-wise "
              "ratio, dimensionless, and upstream Simformer's own choice). Watch "
              "the `clip_frac` column either way.")
    elif ckind == "none":
        print("  [note] no clipping: the NaN/Inf guard is the only backstop.")

    steps = sorted({int(x) for x in (cfg.tarp_steps or [])})
    print("\n[5] TARP  (LOGGED ONLY: it cannot stop the run)")
    if not steps:
        print("  [note] no tarp.steps: no in-training calibration read at all")
    else:
        print(f"      steps {steps}")
        print(f"      statistic = {str(getattr(cfg, 'tarp_statistic', 'var'))!r}, "
              f"{cfg.tarp_n_trials} trials x {cfg.tarp_n_post} draws")
        check("every TARP step is inside the cap", max(steps) < h.num_steps,
              f"max {max(steps)} < {h.num_steps}")
        # ~117 s per 64x64 batched read on an H100 (measured from a run's
        # elapsed_s column); roughly linear in n_trials at fixed n_post.
        secs = 117.0 * (int(cfg.tarp_n_trials) / 64.0) * len(steps)
        print(f"      budget: ~{secs / 60:.1f} min over {len(steps)} reads")
        if str(getattr(cfg, "tarp_statistic", "var")) == "area":
            print("  [note] 'area' is the older signed DRP coverage "
                  "area. Its power against a 15% width error is 0.07 at 64 "
                  "trials and 0.19 at 2048. Use 'var'.")
        late = [x for x in steps if x < h.anneal_end]
        if late and tail == 0:
            print(f"  [note] with the anneal running to the cap, EVERY read is "
                  f"mid-anneal by construction. That is fine for a logged "
                  f"column; just do not read one as a statement about the model "
                  f"that will ship.")
        elif late:
            print(f"  [note] {len(late)} of {len(steps)} reads land before the "
                  f"anneal ends ({h.anneal_end}), where the LR is still moving.")

    print("\n" + "=" * 72)
    if FAIL:
        print(f"FAILED: {FAIL}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
