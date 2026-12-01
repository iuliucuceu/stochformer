"""Designed reference observations: explicit theta, forced glitch multiplicity.

The obs bundle has two other ways to choose a truth, the five hardcoded
`REFERENCE_PRESET_ORDER` fiducials and a draw from the prior, and neither is a
controlled test:

* **the presets are degenerate.** On a segmented (spline + block-level) schema the
  five differ only in the three galactic parameters: the cosmo, spline and
  block-level coordinates are the same in all five, with every block level at zero
  (`d_b = 0`). So every other dimension is tested at ONE point, and that point is
  the one where the information gain from the block-level nonstationarity vanishes.
* **one preset sits ON a prior bound.** `bright_signal_high_edge` has
  `log_frk = -2.0`, the upper edge of the default galactic prior. That is a real
  regime worth studying, but unlabelled it contaminates every aggregate score.
* **a pure prior draw is uncontrolled.** Useful as a typicality check, useless as
  a fixed monitor: a draw whose SGWB amplitude lands loud gives a posterior far
  tighter than the fiducial's.

So a third mode: name a truth explicitly, on top of a prior draw so unspecified
coordinates are DRAWN rather than pinned at the prior centre (pinning is what makes
the presets degenerate).

`force_glitched_chunks` additionally lets the glitch multiplicity be an
independent variable, which is what turns "no tractable likelihood exists at
realistic multiplicity" from an assertion into a measured curve.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = ["DesignedObs", "parse_designed_obs", "resolve_designed_thetas",
           "draw_glitch_inputs_with_target_count"]


@dataclass(frozen=True)
class DesignedObs:
    """One explicitly-designed reference observation.

    `theta_overrides` is applied ON TOP of a prior draw keyed on the run's master
    seed, so any coordinate not named is drawn from the prior. That is deliberate:
    filling unspecified coordinates with the prior CENTRE would test them all at a
    single measure-zero point, which is the presets' problem.

    `theta_from` copies another designed entry's resolved theta verbatim, so a
    ladder (e.g. a glitch-multiplicity ladder) varies ONE thing.
    `theta_overrides` may be combined with it, applied after the copy.

    `force_glitched_chunks` redraws the glitch pattern until that many chunks
    carry at least one glitch. `None` means the ordinary rate-driven draw.

    `gap_n_chunks` (> 0) removes that many chunks from the observation, starting on
    a block boundary (the segmented writer's obs bundle).

    `exclude_from_aggregate` is written into the obs file so a deliberately
    pathological observation (a prior-edge truth, say) is excluded from pooled
    scores BY THE ARTEFACT rather than by a reader remembering to.
    """

    name: str
    theta_overrides: Mapping[str, float] = field(default_factory=dict)
    theta_from: str | None = None
    force_glitched_chunks: int | None = None
    gap_n_chunks: int = 0
    exclude_from_aggregate: bool = False

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("a designed obs needs a non-empty `name`")
        if self.force_glitched_chunks is not None and self.force_glitched_chunks < 0:
            raise ValueError(
                f"designed obs {self.name!r}: force_glitched_chunks must be >= 0, "
                f"got {self.force_glitched_chunks}"
            )
        if int(self.gap_n_chunks) < 0:
            raise ValueError(
                f"designed obs {self.name!r}: gap_n_chunks must be >= 0"
            )


def parse_designed_obs(block: Any) -> tuple[DesignedObs, ...]:
    """YAML list -> `DesignedObs` tuple, with the name uniqueness enforced here.

    Unknown keys are an ERROR, not ignored: a typo in `force_glitched_chunks`
    would otherwise silently produce an ordinary rate-driven draw and the
    multiplicity ladder would be a ladder of identical rungs.
    """
    if not block:
        return ()
    if isinstance(block, Mapping):
        raise ValueError(
            "test_shards.designed must be a LIST of entries, not a mapping"
        )
    known = set(DesignedObs.__dataclass_fields__)
    out: list[DesignedObs] = []
    seen: set[str] = set()
    for k, raw in enumerate(block):
        if not isinstance(raw, Mapping):
            raise ValueError(f"test_shards.designed[{k}] must be a mapping")
        bad = set(raw) - known
        if bad:
            raise ValueError(
                f"test_shards.designed[{k}] ({raw.get('name', '?')!r}) has unknown "
                f"key(s) {sorted(bad)}; known keys are {sorted(known)}"
            )
        d = DesignedObs(
            name=str(raw["name"]),
            theta_overrides=dict(raw.get("theta_overrides") or {}),
            theta_from=(None if raw.get("theta_from") is None
                        else str(raw["theta_from"])),
            force_glitched_chunks=(None if raw.get("force_glitched_chunks") is None
                                   else int(raw["force_glitched_chunks"])),
            gap_n_chunks=int(raw.get("gap_n_chunks", 0) or 0),
            exclude_from_aggregate=bool(raw.get("exclude_from_aggregate", False)),
        )
        if d.name in seen:
            raise ValueError(f"duplicate designed-obs name {d.name!r}")
        seen.add(d.name)
        out.append(d)
    # `theta_from` must reference an EARLIER entry, so resolution is one pass and
    # a cycle is impossible by construction.
    for k, d in enumerate(out):
        if d.theta_from is None:
            continue
        earlier = {o.name for o in out[:k]}
        if d.theta_from not in earlier:
            raise ValueError(
                f"designed obs {d.name!r}: theta_from={d.theta_from!r} must name an "
                f"EARLIER designed entry; earlier names are {sorted(earlier)}"
            )
    return tuple(out)


def resolve_designed_thetas(
    designed: Sequence[DesignedObs], schema: Any, *, master_seed: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """`(n_designed, theta_dim)` float32, plus a name -> theta map.

    Each entry starts from its OWN prior draw (so two entries without overrides
    are genuinely different observations), keyed on `master_seed` plus the entry
    index through a fixed prime offset, so the bundle is byte-identical on a
    re-run at the same seed and disjoint from `prior_draw_obs_thetas`' stream.
    """
    from ..core.priors import sample_prior

    names = [s.name for s in schema.specs]
    ix = {n: i for i, n in enumerate(names)}
    resolved: dict[str, np.ndarray] = {}
    rows: list[np.ndarray] = []
    for k, d in enumerate(designed):
        if d.theta_from is not None:
            th = np.array(resolved[d.theta_from], dtype=np.float32, copy=True)
        else:
            # 7919 is already used for the obs glitch RNG, 1009 for the prior-draw
            # obs thetas; 3571 keeps this stream disjoint from both.
            rng = np.random.default_rng(int(master_seed) + 3571 + 101 * k)
            th = np.asarray(sample_prior(schema, 1, rng)[0], dtype=np.float32)
        for pname, pval in d.theta_overrides.items():
            if pname not in ix:
                raise ValueError(
                    f"designed obs {d.name!r}: theta_overrides names {pname!r}, "
                    f"which is not in the schema. Available: {names}"
                )
            spec = schema.specs[ix[pname]]
            v = float(pval)
            if not (float(spec.low) <= v <= float(spec.high)):
                raise ValueError(
                    f"designed obs {d.name!r}: {pname}={v} is outside its prior "
                    f"support [{spec.low}, {spec.high}]. A truth outside the prior "
                    "makes SBC and every coverage statistic meaningless."
                )
            th[ix[pname]] = v
        resolved[d.name] = th
        rows.append(th)
    arr = (np.stack(rows).astype(np.float32) if rows
           else np.zeros((0, len(names)), dtype=np.float32))
    return arr, resolved


def draw_glitch_inputs_with_target_count(
    sim_ctx: Any, rng: np.random.Generator, *, n_seg: int,
    target_glitched_chunks: int | None, max_tries: int = 20000,
) -> tuple[np.ndarray, np.ndarray]:
    """`(mask, params)` for ONE observation, optionally with a forced count.

    `target_glitched_chunks=None` is the ordinary rate-driven draw.

    Otherwise: REJECTION sampling on whole observations. Rejection rather than
    "draw the count then place it" for a specific reason: the per-chunk glitch
    multiplicity and every per-glitch parameter then keep exactly the population
    they have in training, and only the number of AFFECTED CHUNKS is conditioned.
    Constructing the pattern directly would silently change the multiplicity
    distribution within the glitched chunks, which is the axis the ladder is
    supposed to hold fixed.

    A target of 0 short-circuits to an all-clean mask rather than waiting for
    P(0 glitched chunks), negligible at realistic rates, to come up.
    """
    from .simulate_segmented import sample_segmented_glitch_inputs

    n_max = max(int(getattr(sim_ctx, "glitch_n_max", 0)), 0)
    if target_glitched_chunks == 0 or n_max == 0:
        return (np.zeros((1, n_seg, n_max), dtype=np.bool_),
                np.zeros((1, n_seg, n_max, 4), dtype=np.float64))

    # The record-level clean fraction applies to the ordinary draw only. A
    # forced count conditions the affected-chunk count itself, and letting the
    # Bernoulli zero a record there would just waste rejection tries.
    forced = target_glitched_chunks is not None
    gi = sample_segmented_glitch_inputs(
        sim_ctx, rng, 1, apply_clean_fraction=not forced,
    )
    if not forced:
        return (np.asarray(gi.mask, dtype=np.bool_),
                np.asarray(gi.params, dtype=np.float64))

    target = int(target_glitched_chunks)
    if target > n_seg:
        raise ValueError(
            f"force_glitched_chunks={target} exceeds n_seg={n_seg}"
        )
    best, best_gap = None, None
    for _ in range(int(max_tries)):
        mask = np.asarray(gi.mask, dtype=np.bool_)
        got = int(mask[0].any(-1).sum())
        gap = abs(got - target)
        if gap == 0:
            return mask, np.asarray(gi.params, dtype=np.float64)
        if best_gap is None or gap < best_gap:
            best, best_gap = (mask, np.asarray(gi.params, dtype=np.float64)), gap
        gi = sample_segmented_glitch_inputs(sim_ctx, rng, 1, apply_clean_fraction=False)
    raise RuntimeError(
        f"could not draw an observation with exactly {target} glitched chunks in "
        f"{max_tries} tries (closest was {target + best_gap if best_gap else '?'} "
        f"off by {best_gap}). At P(chunk glitched) = "
        f"{1 - np.exp(-getattr(sim_ctx, 'glitch_rate_hz', 0.0) * getattr(sim_ctx, 't_chunk_seconds', 0.0)):.3f} "
        f"the target may be far in the tail of Binomial({n_seg}, p); pick a target "
        "nearer the mode or raise max_tries."
    )
