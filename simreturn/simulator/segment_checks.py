"""The producer cold-path gate for the segmented run.

Runs once in Phase A (the producer's setup) and holds the sentinel, as
`checks.enabled` does. Check names carry their family: `g1_*` the partition,
`g2_*` `C_bar`, `a5b_*` the effective DOF, `g5_*` the regulariser, the floor and
the stored channels.

**Policy: structural failures BLOCK, statistical failures WARN.** Structural
means G1 (partition, DOF vector, `f_rep`), G2's `C_bar` determinism and
exact-bin-mean checks (tight relative tolerances, not bit-equality), and G5's
dtype-saturation / NaN checks: those are always bugs. Statistical means the
`M_kk` envelope and the floor coefficient against it, the regulariser against
the null eigenvalue, the effective-DOF excess, the channel z envelope and
`min_std`: those are sometimes just a new regime, and a loud warning plus a
record in `checks/segment_checks.json` is the right response. Most thresholds
live in the run YAML's `checks.thresholds` block (`SegmentCheckThresholds`), so
the accepted budget is recorded in the run artefacts; the `C_bar` tolerances
and the floor-coefficient bound are fixed here.

The design principle: anything that can be turned into a *number computed every
run* should be, and only the things that genuinely need a trained network are
deferred. The gate costs minutes, once per run.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np


STRUCTURAL = "structural"
STATISTICAL = "statistical"


@dataclass
class SegmentCheckThresholds:
    """Accepted budgets, from the run YAML's `checks.thresholds` block."""

    partition_exact: bool = True            # G1, structural
    cbar_bitequal: bool = True              # G2, structural
    dtype_saturation_max: int = 0           # G5, structural
    nan_inf_max: int = 0                    # G5, structural
    a5_bias_sigma_max: float = 0.05         # G2, statistical
    reg_floor_over_nulleig: float = 100.0   # G5, statistical
    diag_clip_rate_max: float = 1.0e-4      # G5, statistical
    diag_clip_rate_min: float = 1.0e-9      # dead-regulariser guard
    z_abs_max: float = 24.0                 # G5, statistical
    # The coarse bin's MEAN is exact but its VARIANCE is not
    # (`check_effective_dof`); the excess is largest in the top bins.
    effective_dof_ratio_max: float = 1.15   # statistical
    effective_dof_band_excess_max: float = 0.01  # statistical

    @classmethod
    def from_dict(cls, d: dict | None) -> "SegmentCheckThresholds":
        d = dict(d or {})
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(
                f"unknown checks.thresholds keys {sorted(unknown)}; known: {sorted(known)}"
            )
        return cls(**d)


@dataclass
class CheckResult:
    name: str
    kind: str                    # STRUCTURAL | STATISTICAL
    passed: bool
    value: Any = None
    threshold: Any = None
    detail: str = ""
    # `skipped=True` means the check could not RUN, not that it passed. A check
    # that silently no-ops (`g5_min_std_not_binding` before the z-score exists)
    # must not read as a pass, so a skipped check is visible as skipped.
    skipped: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("value", "threshold"):
            v = d[k]
            if isinstance(v, (np.floating, np.integer)):
                d[k] = v.item()
            elif isinstance(v, np.ndarray):
                d[k] = v.tolist()
        return d


class StructuralCheckFailure(RuntimeError):
    """Raised when a BLOCKING check fails. The producer must not publish."""


# ---------------------------------------------------------------------------
# individual checks
# ---------------------------------------------------------------------------

def check_partition(partition, n_seg: int, thr: SegmentCheckThresholds) -> list[CheckResult]:
    """G1: exact partition, DOF vector, `f_rep`, information budget."""
    from .segment_grid import information_budget_bins

    out: list[CheckResult] = []
    try:
        partition.check()
        ok, detail = True, ""
    except ValueError as e:                                   # pragma: no cover
        ok, detail = False, str(e)
    out.append(CheckResult("g1_partition_exact", STRUCTURAL, ok, detail=detail))

    counts = np.bincount(partition.assignment, minlength=partition.n_cg)
    out.append(CheckResult(
        "g1_no_empty_bins", STRUCTURAL, bool(counts.min() >= 1),
        value=int(counts.min()), threshold=1,
    ))
    out.append(CheckResult(
        "g1_sum_Nj_equals_n_fine", STRUCTURAL,
        bool(int(counts.sum()) == partition.n_fine),
        value=int(counts.sum()), threshold=partition.n_fine,
    ))

    # f_rep is the ARITHMETIC mean of the bin's Fourier frequencies, never sqrt(lo*hi)
    want = np.bincount(
        partition.assignment, weights=partition.fine_freqs, minlength=partition.n_cg
    ) / counts
    err = float(np.abs(partition.f_rep - want).max())
    out.append(CheckResult(
        "g1_f_rep_is_arithmetic_mean", STRUCTURAL, bool(err < 1e-18),
        value=err, threshold=1e-18,
    ))

    # N_j from the widths must agree to within a fencepost
    dof_err = int(np.abs(partition.n_per_bin_from_width() - partition.n_per_bin).max())
    out.append(CheckResult(
        "g1_dof_from_width", STRUCTURAL, bool(dof_err <= 1),
        value=dof_err, threshold=1,
    ))

    got, want_budget = information_budget_bins(partition, n_seg)
    out.append(CheckResult(
        "g1_information_budget", STRUCTURAL, bool(abs(got - want_budget) <= n_seg),
        value=float(got - want_budget), threshold=float(n_seg),
        detail=f"n_seg*sum(N_j)={got:.0f} vs (f_max-f_min)*T_total={want_budget:.0f}",
    ))
    return out


def check_cbar_shared(ctx, theta: np.ndarray) -> list[CheckResult]:
    """G2 structural: `C_bar` is the exact bin mean, and is one implementation.

    Two separate assertions, and NEITHER is literal bit-equality, which is not
    testable on the hardware the producer runs on:

    * **Reproducibility**: `block_C_bar_jax` called twice on the same inputs.
      Bit-exact on CPU; **NOT bit-exact on GPU**, where `jax.ops.segment_sum`
      lowers to an atomic scatter-add whose accumulation order is
      nondeterministic (about one float64 ULP apart). Since the producer runs on
      GPU, a literal bit-equality gate would fire on every correct run. Checked
      against a tight relative tolerance instead, and the value is reported so a
      real drift (orders of magnitude, not one ULP) is still caught.
    * **Correctness**: it must equal an INDEPENDENT segment mean of the same
      `C`. Also not bit-exact: `segment_sum` and a numpy `add.at` accumulate in
      different orders. Demanding bit-equality there tests floating-point
      associativity, not the design property.

    **What makes the simulator and the reference agree is structural, not
    numerical**: the reference imports and calls this very function, so there
    is ONE implementation and no room for the two sides to model the bin
    differently. `tests/test_wishart_segmented.py` asserts that by inspection. A
    one-ULP difference between two evaluations is irrelevant next to the
    coarse-graining bias that two different bin models produce.
    """
    import jax.numpy as jnp

    from .simulate_segmented import block_C_bar_jax

    a = np.asarray(block_C_bar_jax(jnp.asarray(theta), ctx))
    b = np.asarray(block_C_bar_jax(jnp.asarray(theta), ctx))
    manual = _manual_cbar(ctx, theta)
    scale = max(float(np.abs(manual).max()), 1e-300)
    rel_repeat = float(np.abs(a - b).max() / scale)
    rel_manual = float(np.abs(a - manual).max() / scale)
    return [
        CheckResult(
            "g2_cbar_deterministic", STRUCTURAL, bool(rel_repeat < 1e-14),
            value=rel_repeat, threshold=1e-14,
            detail=(
                "two calls to block_C_bar_jax; exact on CPU, ~1 ULP on GPU "
                "(atomic scatter-add ordering)"
            ),
        ),
        CheckResult(
            "g2_cbar_is_the_exact_bin_mean", STRUCTURAL, bool(rel_manual < 1e-12),
            value=rel_manual, threshold=1e-12,
            detail="vs an independent segment mean; float64 roundoff only",
        ),
    ]


def _manual_cbar(ctx, theta: np.ndarray) -> np.ndarray:
    import jax.numpy as jnp

    from .simulate_segmented import block_covariances_jax

    C = np.asarray(block_covariances_jax(jnp.asarray(theta), ctx))
    p = ctx.partition
    counts = p.n_per_bin.astype(np.float64)
    out = np.zeros((C.shape[0], p.n_cg, 3, 3), dtype=np.complex128)
    for b in range(C.shape[0]):
        acc = np.zeros((p.n_cg, 3, 3), dtype=np.complex128)
        np.add.at(acc, p.assignment, C[b])
        out[b] = acc / counts[:, None, None]
    return out


def check_effective_dof(ctx, thetas: list[np.ndarray],
                        thr: SegmentCheckThresholds) -> list[CheckResult]:
    """The variance excess that exact `C_bar` does NOT remove."""
    import jax.numpy as jnp

    from .simulate_segmented import effective_dof_ratio_jax

    ratios = np.stack([
        np.asarray(effective_dof_ratio_jax(jnp.asarray(th), ctx)) for th in thetas
    ])                                                        # (n_theta, n_block, n_cg)
    worst = float(ratios.max())
    n = ctx.partition.n_per_bin.astype(np.float64)
    band = float(((ratios.max(axis=(0, 1)) - 1.0) * n).sum() / n.sum())
    f = ctx.partition.f_rep
    bad = np.flatnonzero(ratios.max(axis=(0, 1)) > 1.01)
    return [
        CheckResult(
            "a5b_effective_dof_ratio_max", STATISTICAL,
            bool(worst <= thr.effective_dof_ratio_max),
            value=worst, threshold=thr.effective_dof_ratio_max,
            detail=(
                f"worst bin at f={f[int(np.unravel_index(ratios.argmax(), ratios.shape)[2])]:.5g} Hz"
                if ratios.size else ""
            ),
        ),
        CheckResult(
            "a5b_effective_dof_band_excess", STATISTICAL,
            bool(band <= thr.effective_dof_band_excess_max),
            value=band, threshold=thr.effective_dof_band_excess_max,
            detail=f"{bad.size} bins above 1%, lowest at f={f[bad.min()]:.5g} Hz" if bad.size else "",
        ),
    ]


def check_regulariser(whitening, C_noise_ref: np.ndarray,
                      thr: SegmentCheckThresholds) -> CheckResult:
    """G5: `reg_floor / lambda_min(C_noise)` per bin.

    LISA TDI XYZ is rank-2 in the long-wavelength limit, so at the bottom of the
    band the regulariser can EXCEED the true null eigenvalue and the whitened
    null-direction channel is filled by the regulariser rather than by data. Not
    a bias (the same fixed map hits simulation and observation), but a loss of
    information, and it is theta-INDEPENDENT (built from `C_ref` alone), so it
    can be reported once and trusted.
    """
    ratio = whitening.reg_floor_over_null_eig(C_noise_ref)
    worst = float(ratio.max())
    n_above = int((ratio > 1.0).sum())
    return CheckResult(
        "g5_reg_floor_over_null_eig", STATISTICAL,
        bool(worst <= thr.reg_floor_over_nulleig),
        value=worst, threshold=thr.reg_floor_over_nulleig,
        detail=f"{n_above} of {ratio.size} bins above 1",
    )


def check_mkk_envelope(whitening, ctx, thetas: list[np.ndarray],
                       thr: SegmentCheckThresholds) -> list[CheckResult]:
    """G5: the `M_kk` envelope over the prior, and the floor coefficient against it.

    `M_kk` (the whitened model diagonal) is order unity only AT the fiducial;
    over the prior it spans many decades, so every floor argument that assumes
    `M = I` is optimistic, and a floor that never fires or a value beyond the
    storage dtype shows up in the envelope first.
    """
    import jax.numpy as jnp

    from .simulate_segmented import block_C_bar_jax

    diag = []
    for th in thetas:
        C_bar = np.asarray(block_C_bar_jax(jnp.asarray(th), ctx))
        for b in range(C_bar.shape[0]):
            diag.append(whitening.whitened_model_diagonal(C_bar[b]))
    D = np.stack(diag)                                        # (n, n_cg, 3)
    floor = float(whitening.diag_floor)
    out = [CheckResult(
        "g5_mkk_envelope", STATISTICAL, True,
        value=[float(D.min()), float(np.median(D)), float(D.max())],
        detail="min / median / max of diag(L_ref^-1 C_bar L_ref^-H) over the prior",
    )]
    # The floor is a COEFFICIENT on tr(M)/3, so the dimensionless quantity it
    # has to sit below is the smallest diagonal-to-mean-diagonal RATIO over the
    # prior, not the smallest diagonal (a coefficient over a dimensionful
    # minimum would change whenever the whole spectrum is rescaled).
    D_rel = D / np.maximum(D.sum(axis=-1, keepdims=True) / 3.0, 1e-300)
    ratio = floor / max(float(D_rel.min()), 1e-300)
    out.append(CheckResult(
        "g5_floor_over_min_mkk", STATISTICAL, bool(ratio < 1e-2),
        value=ratio, threshold=1e-2,
        detail="clipping is lossless only while the floor COEFFICIENT << "
               "min(M_kk / (tr M / 3)) (score saturates at -1)",
    ))
    return out


def check_channels(x: np.ndarray, thr: SegmentCheckThresholds,
                   dtype=np.float32) -> list[CheckResult]:
    """G5: no NaN/inf, no dtype saturation, and a per-channel z envelope."""
    n_bad = int((~np.isfinite(x)).sum())
    out = [CheckResult(
        "g5_nan_inf", STRUCTURAL, bool(n_bad <= thr.nan_inf_max),
        value=n_bad, threshold=thr.nan_inf_max,
    )]
    info_max = float(np.finfo(dtype).max)
    n_sat = int((np.abs(x) >= info_max).sum())
    out.append(CheckResult(
        "g5_dtype_saturation", STRUCTURAL, bool(n_sat <= thr.dtype_saturation_max),
        value=n_sat, threshold=thr.dtype_saturation_max,
        detail=f"dtype={np.dtype(dtype).name}",
    ))
    # per-channel robust z, p0.01 / p99.99
    ch_axis = -2
    n_ch = x.shape[ch_axis]
    worst = 0.0
    per_channel = []
    for c in range(n_ch):
        v = np.take(x, c, axis=ch_axis).ravel()
        med = float(np.median(v))
        sd = max(float(np.median(np.abs(v - med))) * 1.4826, 1e-2)
        z = (v - med) / sd
        lo, hi = float(np.percentile(z, 0.01)), float(np.percentile(z, 99.99))
        per_channel.append({"channel": c, "z_p0.01": lo, "z_p99.99": hi})
        worst = max(worst, abs(lo), abs(hi))
    out.append(CheckResult(
        "g5_z_abs_max", STATISTICAL, bool(worst <= thr.z_abs_max),
        value=worst, threshold=thr.z_abs_max,
        detail=json.dumps(per_channel[:4]) + " ...",
    ))
    return out


def check_min_std(z_score: Any, thr: SegmentCheckThresholds) -> CheckResult:
    """G5: `ZScore.min_std` must never bind.

    `I2/tr^2` (sd ~ 0.1) and `det/tr^3` (sd ~ 0.01) sit right on the 1e-2
    boundary, so a silently-rescaled node is a live possibility rather than a
    hypothetical.
    """
    if z_score is None:
        # NOT a pass. At gate time in `offline_writer` the z-score bootstrap has
        # not run yet, so this is the normal path, and the remedy is to re-run
        # the check after the bootstrap (`recheck_min_std`), not to call it a pass.
        return CheckResult("g5_min_std_not_binding", STATISTICAL, True,
                           detail="SKIPPED: no ZScore supplied (re-run after the "
                                  "z-score bootstrap)", skipped=True)
    std = np.asarray(z_score.std, dtype=np.float64)
    m = float(getattr(z_score, "min_std", 0.0) or 0.0)
    binding = np.flatnonzero(std <= m * (1.0 + 1e-12))
    return CheckResult(
        "g5_min_std_not_binding", STATISTICAL, bool(binding.size == 0),
        value=binding.tolist(), threshold=m,
        detail=f"{binding.size} node(s) at or below min_std={m:g}",
    )


def check_null_validity(basis) -> CheckResult:
    """Informational: where the null-mode channel actually means anything.

    A near-null exists only below ~3.75 mHz; above ~5 mHz the noise covariance
    is full rank. Above the cut, channel 21 is still a well-defined fixed
    projection: it is simply not a null monitor, and must not be described as
    one.
    """
    sel = basis.null_is_meaningful
    f = basis.freqs
    return CheckResult(
        "null_channel_validity", STATISTICAL, True,
        value=int(sel.sum()),
        detail=(
            f"{int(sel.sum())} of {sel.size} bins have lambda_min/lambda_max < 1e-3"
            + (f", up to f = {f[sel].max():.4g} Hz" if sel.any() else " (none)")
        ),
    )


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def run_segment_checks(
    metadata: Any,
    ctx: Any,
    whitening: Any,
    basis: Any,
    C_noise_ref: np.ndarray,
    *,
    thresholds: SegmentCheckThresholds | None = None,
    n_prior_draws: int = 64,
    packed_x: np.ndarray | None = None,
    packed_amplitude: np.ndarray | None = None,
    z_score: Any = None,
    seed: int = 0,
) -> tuple[list[CheckResult], dict]:
    """Run the whole gate and return `(results, summary_dict)`.

    `packed_x` is an optional already-packed `(n, n_seg, 22, n_cg)` block; when
    absent the channel checks are skipped rather than silently passing.

    `packed_amplitude` is the `(n, n_seg, 6, n_fine)` **float16** block of the
    amplitude layout, and it gets its own copy of the G5 checks under
    `g5_amp_*`. It is a separate argument rather than a concatenation because
    the saturation threshold is a property of the STORAGE DTYPE: float32's
    ceiling is 3.4e38 and float16's is 65504, so running one check over both
    blocks at float32 would declare the float16 block safe 33 decades before it
    is. Skipped, not vacuously passed, when the run does not store amplitudes.
    """
    from ..core.priors import sample_prior
    from .segment_grid import dof_profile_table

    thr = thresholds or SegmentCheckThresholds()
    rng = np.random.default_rng(seed)
    thetas = list(
        sample_prior(metadata.schema, int(n_prior_draws), rng).astype(np.float64)
    )

    results: list[CheckResult] = []
    results += check_partition(ctx.partition, metadata.segments.n_seg, thr)
    results += check_cbar_shared(ctx, thetas[0])
    results += check_effective_dof(ctx, thetas[:3], thr)
    results.append(check_regulariser(whitening, C_noise_ref, thr))
    results += check_mkk_envelope(whitening, ctx, thetas[: min(len(thetas), 32)], thr)
    results.append(check_min_std(z_score, thr))
    results.append(check_null_validity(basis))
    if packed_x is not None:
        results += check_channels(np.asarray(packed_x), thr)
    if packed_amplitude is not None:
        za = np.asarray(packed_amplitude)
        results += [
            replace(r, name=r.name.replace("g5_", "g5_amp_", 1))
            for r in check_channels(za.astype(np.float64), thr, dtype=za.dtype)
        ]

    summary = {
        "thresholds": asdict(thr),
        "policy": "block_structural_warn_statistical",
        "n_prior_draws": int(n_prior_draws),
        "dof_profile": dof_profile_table(ctx.partition),
        "results": [r.to_dict() for r in results],
        "n_structural_failed": sum(
            1 for r in results if r.kind == STRUCTURAL and not r.passed
        ),
        "n_statistical_failed": sum(
            1 for r in results if r.kind == STATISTICAL and not r.passed
        ),
        # A skipped check is neither a pass nor a failure and is counted
        # separately, so "0 failures" never reads as "every check ran".
        "n_skipped": sum(1 for r in results if getattr(r, "skipped", False)),
        "skipped": [r.name for r in results if getattr(r, "skipped", False)],
    }
    return results, summary


def enforce(results: list[CheckResult]) -> None:
    """Block on structural failures, warn loudly on statistical ones."""
    bad = [r for r in results if r.kind == STRUCTURAL and not r.passed]
    if bad:
        lines = "\n".join(
            f"  - {r.name}: value={r.value!r} threshold={r.threshold!r} {r.detail}"
            for r in bad
        )
        raise StructuralCheckFailure(
            f"{len(bad)} STRUCTURAL check(s) failed; the producer must not "
            f"publish shards:\n{lines}"
        )
    skipped = [r for r in results if getattr(r, "skipped", False)]
    if skipped:
        warnings.warn(
            f"\n{'=' * 70}\n{len(skipped)} check(s) SKIPPED -- neither passed nor "
            f"failed, and NOT evidence of health:\n"
            + "\n".join(f"  - {r.name}: {r.detail}" for r in skipped)
            + f"\n{'=' * 70}",
            stacklevel=2,
        )
    soft = [r for r in results if r.kind == STATISTICAL and not r.passed]
    if soft:
        lines = "\n".join(
            f"  - {r.name}: value={r.value!r} threshold={r.threshold!r} {r.detail}"
            for r in soft
        )
        warnings.warn(
            f"\n{'=' * 70}\n{len(soft)} STATISTICAL check(s) outside budget "
            f"(NOT blocking, but recorded in checks/summary.json):\n{lines}\n"
            f"{'=' * 70}",
            stacklevel=2,
        )


def write_summary(path: str | Path, summary: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=False))
    return path


def recheck_min_std(path: str | Path, z_score: Any,
                    thr: SegmentCheckThresholds | None = None) -> CheckResult:
    """Re-run G5's `min_std` check once the z-score EXISTS, and patch the summary.

    The cold-path gate runs before the bootstrap, so `check_min_std` gets
    `z_score=None` and reports SKIPPED: honest, but the one check written to
    catch a silently-rescaled node has then not run.

    Call this right after the ZScore is loaded or computed. It replaces the
    SKIPPED row in `checks/segment_checks.json` in place, keeps the file's
    `n_skipped` / `n_statistical_failed` counters honest, and returns the result
    so the caller can print it. STATISTICAL, so a binding floor warns and never
    blocks a resume: the floor is a property of the data model, and discovering
    it at requeue time must not stop the run.
    """
    thr = thr or SegmentCheckThresholds()
    res = check_min_std(z_score, thr)
    path = Path(path)
    if not path.exists():
        return res
    try:
        summary = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return res
    rows = summary.get("results")
    if not isinstance(rows, list):
        return res
    row = res.to_dict()
    for i, r in enumerate(rows):
        if r.get("name") == res.name:
            rows[i] = row
            break
    else:
        rows.append(row)
    summary["n_statistical_failed"] = sum(
        1 for r in rows if r.get("kind") == STATISTICAL and not r.get("passed")
    )
    summary["n_skipped"] = sum(1 for r in rows if r.get("skipped"))
    summary["skipped"] = [r["name"] for r in rows if r.get("skipped")]
    write_summary(path, summary)
    return res
