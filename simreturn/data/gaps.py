"""Gap-pattern augmentation for the segmented layouts. Env-neutral.

A network trained on `n_seg` present tokens has learned
`p(theta | x_1..x_n_seg)` and is **out of distribution with one missing**, where
it will be overconfident. So gaps have to be trained for. The mechanism is the
per-segment presence flag with the 22 data channels zeroed where absent: no
signature changes anywhere, because the gap pattern travels inside the data,
which is conceptually right: a gap is observed information, not a latent.

**The gap MODEL is contiguous and block-boundary-biased.** Contiguous runs
rather than scattered single-chunk holes, because:

* LISA's scheduled antenna-repointing outages are contiguous and
  boundary-aligned, not iid;
* the noise-block model places a noise-block boundary AT a gap, since the
  repointing that creates the gap is the mechanism that changes the noise level
  (the repointing scenario of Edwards et al., arXiv:2004.07515). Biasing gap
  starts to block boundaries is what makes the training distribution contain
  that configuration;
* the segmented observation bundle carries a gapped observation whose gap
  starts on a noise-block boundary (`offline_writer`, preset
  `fiducial_gap<n>_at_block_boundary`), so a training distribution of
  scattered singletons would leave it out of distribution.

**Default OFF.** `GapAugmentConfig.enabled` is False: gaps confound every other
diagnostic, so a gap-free run is the control that shows the rest of the
pipeline works. Enable them once that control is in hand.

Two sampling modes, and the difference matters:

* **random** (training): a fresh pattern each time a sample is seen, which is the
  whole point: one shard is then worth many gap topologies.
* **deterministic** (validation): the pattern is a pure function of the sample's
  own theta, so a given sample always carries the same gap. Validation then
  estimates the actual trained objective (unlike an all-present val set, which
  measures a *subset* of the training distribution) WITHOUT adding augmentation
  noise to the curve the early-stopping and plateau logic reads.
"""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class GapAugmentConfig:
    """Training-time gap augmentation. See the module docstring for the model."""

    # Off by default: a gap-free run is the control (module docstring).
    enabled: bool = False
    # Fraction of samples that carry a gap at all. 0.3 leaves the majority of
    # the batch at full duty cycle, so the all-present case (which is what every
    # reference likelihood and every obs-0 diagnostic assumes) stays the mode of
    # the training distribution rather than becoming a rare event.
    p_gap: float = 0.3
    # A dropped run is `L ~ U{1..max_run}` chunks. 3 x 8 h = 24 h, the scale of a
    # scheduled outage; longer runs start to test extrapolation in T_total rather
    # than gap handling.
    max_run: int = 3
    # Fraction of gaps whose start is snapped to a noise-block boundary.
    block_boundary_fraction: float = 0.5
    # Salt for the deterministic (validation) mode, so a run can re-randomise
    # its val gap patterns without changing the val SPLIT.
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.p_gap) <= 1.0:
            raise ValueError(f"p_gap must be in [0, 1]; got {self.p_gap}")
        if int(self.max_run) < 1:
            raise ValueError(f"max_run must be >= 1; got {self.max_run}")
        if not 0.0 <= float(self.block_boundary_fraction) <= 1.0:
            raise ValueError(
                f"block_boundary_fraction must be in [0, 1]; "
                f"got {self.block_boundary_fraction}"
            )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "GapAugmentConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown gaps config keys {sorted(unknown)}; "
                f"known: {sorted(cls.__dataclass_fields__)}"
            )
        return cls(**d)


def _one_pattern(
    rng: np.random.Generator, n_seg: int, seg_per_block: int, cfg: GapAugmentConfig
) -> np.ndarray:
    """One `(n_seg,)` bool presence row."""
    present = np.ones(n_seg, dtype=bool)
    if rng.random() >= cfg.p_gap:
        return present
    # Never drop the whole record: a sample with no data at all carries no
    # information about theta and would just inject prior noise into the loss.
    max_run = min(int(cfg.max_run), max(1, n_seg - 1))
    L = int(rng.integers(1, max_run + 1))
    if rng.random() < cfg.block_boundary_fraction and seg_per_block >= 1:
        n_bnd = max(1, n_seg // seg_per_block)
        start = int(rng.integers(n_bnd)) * seg_per_block
        start = min(start, n_seg - L)
    else:
        start = int(rng.integers(0, n_seg - L + 1))
    present[start:start + L] = False
    return present


def sample_gap_presence(
    n: int,
    n_seg: int,
    seg_per_block: int,
    cfg: GapAugmentConfig,
    *,
    rng: np.random.Generator | None = None,
    theta: np.ndarray | None = None,
) -> np.ndarray:
    """`(n, n_seg)` bool presence mask.

    Pass `rng` for the random (training) mode, or `theta` for the deterministic
    (validation) mode. Exactly one is required.

    Deterministic mode keys each row's RNG on that row's own theta bytes, which
    is the only per-sample handle the trainer actually has: the readers shuffle
    and pool across shards, so there is no stable sample index to key on. A
    float32 draw from a continuous multi-dimensional prior is unique in any
    practical dataset, so this is a stable one-to-one labelling.

    With `cfg.enabled` False this returns all-True and never touches either
    source of randomness, so enabling gaps cannot shift a run's RNG stream.
    """
    n, n_seg = int(n), int(n_seg)
    if not cfg.enabled:
        return np.ones((n, n_seg), dtype=bool)
    if (rng is None) == (theta is None):
        raise ValueError(
            "sample_gap_presence: pass exactly one of `rng` (training) or "
            "`theta` (deterministic validation)."
        )
    if n_seg < 2:
        raise ValueError(
            f"gap augmentation needs n_seg >= 2 (dropping the only chunk would "
            f"leave no data); got n_seg={n_seg}"
        )
    if theta is not None:
        theta = np.ascontiguousarray(np.asarray(theta, dtype=np.float32))
        if theta.shape[0] != n:
            raise ValueError(
                f"theta has {theta.shape[0]} rows but n={n}"
            )
        out = np.empty((n, n_seg), dtype=bool)
        for i in range(n):
            key = zlib.crc32(theta[i].tobytes()) ^ (int(cfg.seed) & 0xFFFFFFFF)
            out[i] = _one_pattern(
                np.random.default_rng(key), n_seg, int(seg_per_block), cfg
            )
        return out
    return np.stack([
        _one_pattern(rng, n_seg, int(seg_per_block), cfg) for _ in range(n)
    ])


def apply_presence(
    x: np.ndarray, presence: np.ndarray, z_amp: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Zero the data channels of absent segments.

    `x` is `(n, n_seg, 22, n_cg)` and `z_amp` is `(n, n_seg, 6, n_fine)` or None.
    An absent segment must read as EXACTLY ZERO in the network's input space, not
    as "whatever the z-score maps a missing value to", which is why this is
    applied AFTER the writer's z-score rather than before it, matching
    `pack_segmented_jax`.
    """
    m = np.asarray(presence, dtype=bool)[..., None, None]
    x_out = np.where(m, x, np.zeros((), dtype=x.dtype))
    z_out = None if z_amp is None else np.where(m, z_amp, np.zeros((), dtype=z_amp.dtype))
    return x_out, z_out


def presence_summary(presence: np.ndarray) -> dict:
    """Reportable statistics, for the training monitor and the shard checks."""
    p = np.asarray(presence, dtype=bool)
    n_absent = (~p).sum(axis=-1)
    # Longest contiguous absent run per row, so a scattered pattern and a
    # contiguous outage of the same total length are distinguishable in the log.
    runs = np.zeros(p.shape[0], dtype=np.int64)
    for i in range(p.shape[0]):
        best = cur = 0
        for present in p[i]:
            cur = 0 if present else cur + 1
            best = max(best, cur)
        runs[i] = best
    return {
        "duty_cycle": float(p.mean()),
        "frac_samples_with_gap": float((n_absent > 0).mean()),
        "mean_absent_per_sample": float(n_absent.mean()),
        "max_absent_per_sample": int(n_absent.max()),
        "mean_longest_run": float(runs.mean()),
        "max_longest_run": int(runs.max()),
    }
