"""3x3 matrix prewhitening for multi-channel TDI runs (XYZ / AET).

Cold-path-built `MatrixWhitening` carries the per-bin factor `L_ref` of the
reference covariance (the fiducial instrumental noise by default, see
`reference_provenance`) evaluated on the coarse grid. Per sample, it converts the
drawn coarse sample covariance `S_cg(n_cg, 3, 3)` into the network-input form via:

    S_tilde = L_ref^{-1} S_cg L_ref^{-H}        # full 3x3 prewhitening
    u       = to_9channel(S_tilde)               # (9, n_cg) float32 with
                                                 # log10 on the 3 diagonals

and back via the matching inverses (`from_9channel`, `unwhiten`). The coherence
layout replaces `to_9channel` with `to_scale_free_9channel` (log diagonals +
complex coherences, policed by the coherence guard below), and the amplitude
layout whitens Fourier amplitudes directly (`whiten_amplitude`).

Env-neutral: pure numpy + stdlib. Lives in `simreturn.data` so both the
`backgrounds` env (writer side) and the `simformer_gw_sgwb` env (reader /
posterior monitor side) can import it without pulling in JAX or
`backgrounds`.

Channel ordering of `to_9channel` (the "natural" order):

    0: log10 Re S[0,0]   (XX diag)
    1: log10 Re S[1,1]   (YY diag)
    2: log10 Re S[2,2]   (ZZ diag)
    3: Re S[0,1]         (XY)
    4: Re S[0,2]         (XZ)
    5: Re S[1,2]         (YZ)
    6: Im S[0,1]         (XY)
    7: Im S[0,2]         (XZ)
    8: Im S[1,2]         (YZ)

Diagonals are real-positive for any HPD `S`; `to_9channel` floors them at
`1e-100` by default before the `log10`, as `simulate.py`'s single-channel path
does.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np


N_CHANNELS_9: int = 9

# Default diagonal floor: a divide-by-zero sentinel that never fires on a
# whitened diagonal (it sits dozens of decades below the smallest one). The
# linear layout (`to_9channel`) uses it; the coherence layout's floor is the
# relative `SEGMENTED_DIAG_FLOOR` below.
_DIAG_FLOOR: float = 1e-100

########################################################################
########################################################################
###  THE COHERENCE DIAGONAL FLOOR IS RELATIVE, NOT ABSOLUTE          ###
###                                                                  ###
###  The number below is a COEFFICIENT on the per-bin whitened       ###
###  trace, not a value in whitened units:                           ###
###                                                                  ###
###      floor_k(bin) = SEGMENTED_DIAG_FLOOR * tr(S~)/3              ###
###                                                                  ###
###  with `tr(S~)/3` taken as 1 in an exactly-empty bin (see         ###
###  `coherence_channels`).                                          ###
###                                                                  ###
###  WHY RELATIVE. An absolute floor in whitened units equals a      ###
###  relative one only where the whitened model mean is O(1),        ###
###  i.e. near the fiducial the whitener is built at. Over the       ###
###  prior the whitened model diagonal spans many decades and        ###
###  the SAMPLE diagonal wider still, so an absolute 1e-6 would      ###
###  sit INSIDE the legitimate range and clip legitimate values,     ###
###  at a rate that depends on where in that range the sample        ###
###  sits. A per-bin relative floor fires at the same rate           ###
###  everywhere. Absolute floors are kept for divide-by-literal-     ###
###  zero sentinels at the 1e-100 level.                             ###
###                                                                  ###
###  WHY THE SAME COEFFICIENT. At the reference tr(S~)/3 is ~1,      ###
###  so 1e-6 relative equals 1e-6 absolute where the whitener        ###
###  is built, and correct by construction away from it. The         ###
###  relative floor also takes `max(tr S~)` out of the               ###
###  round-off bound on `|g| - 1`                                    ###
###  (`CoherenceGuardPolicy.from_whitener`).                         ###
########################################################################
########################################################################
SEGMENTED_DIAG_FLOOR: float = 1e-6

# Divide-by-zero sentinel for `tr(S~)/3`. Nothing references it:
# `coherence_channels` substitutes a unit trace in an exactly-empty bin (a
# dropped segment, `S = 0` on purpose) instead of flooring the trace.
_TRACE_TINY: float = 1e-100

#: Above this predicted `|g| - 1` round-off ceiling the guard cannot separate
#: numerics from corruption and `CoherenceGuardPolicy.from_whitener` says so out
#: loud. 1e-2 is one percent of the channel's full range.
_COHERENCE_BOUND_USELESS: float = 1.0e-2

#: A floor coefficient at or below this is a divide-by-zero SENTINEL, not a
#: floor: the `linear` layout's `_DIAG_FLOOR = 1e-100` and the tests' 1e-300 are
#: callers declaring "no floor", and the predicted excess bound is then
#: meaningless by construction rather than alarming. Excess policing is switched
#: off for those; the `|g|` clamp and the negative-diagonal test still apply,
#: because those are statements about the matrix and not about the floor.
_FLOOR_IS_A_SENTINEL: float = 1.0e-50


########################################################################
########################################################################
###  THE COHERENCE GUARD                                             ###
###                                                                  ###
###  WHAT SHOULD go through `coherence_channels`: a Hermitian PSD    ###
###  `S~`, strictly positive diagonal, and `|g_ij| <= 1` exactly by  ###
###  Cauchy-Schwarz, with equality in the `N_j = 1` bins where the   ###
###  coarse covariance is exactly rank 1. The whole point of the     ###
###  coherence layout is that this bound holds: `|g| <= 1` BOUNDS    ###
###  the channel instead of compressing it (`core/metadata.py`,      ###
###  `PreprocessingConfig.cross_channel_repr`).                      ###
###                                                                  ###
###  WHAT WILL go through: `S~ = L^-1 S L^-H` is a congruence, so    ###
###  round-off in it is amplified by `cond(L^-1)^2`. On a bin whose  ###
###  true matrix is rank 1 the computed diagonal and the computed    ###
###  off-diagonal are two different cancelling sums, so they lose    ###
###  the exact relation the bound rests on: the computed `S~` can    ###
###  have a slightly NEGATIVE eigenvalue and `|g|` can exceed 1,     ###
###  by more under a bright glitch. It is NOT the explicit inverse:  ###
###  two triangular solves against the factor agree closely with     ###
###  the einsum, so changing route buys nothing.                     ###
###                                                                  ###
###  SO: the science bound is ENFORCED here (the clamp below), and   ###
###  the size of the violation is reported rather than discarded,    ###
###  because after the clamp it is unrecoverable and it is the only  ###
###  handle `pack_integrity` has on real corruption.                 ###
########################################################################
########################################################################

@dataclass(frozen=True)
class CoherenceGuardPolicy:
    """Severity thresholds for `CoherenceGuard`.

    `from_whitener` PREDICTS them from the whitener's conditioning; the class
    defaults only serve a hand-built policy.

    `warn_excess`: below this, `|g| - 1` is round-off on a value that is
        ANALYTICALLY 1, and there is nothing to report.
    `fail_excess`: above this the computed block is further from PSD than
        round-off explains, so the row is not trustworthy.
    `fail_rate`: a small excess on a large FRACTION of entries is also a
        failure, independently of the peak. It applies to the negative-diagonal
        count too.
    `fail_neg_diag`: how negative a whitened diagonal may be, as a fraction of
        `tr(S~)/3`, before the block stops being round-off and starts being
        broken. See `CoherenceGuard.severity` for why this is GRADED rather
        than binary, and `from_whitener` for the calibration.
    """

    warn_excess: float = 1.0e-3
    fail_excess: float = 5.0e-2
    fail_rate: float = 1.0e-3
    # 1e-6 of the trace: four decades above float64 round-off on a
    # trace-normalised quantity and five below any negative eigenvalue that
    # would change a conclusion. `from_whitener` PREDICTS it instead; this
    # default only serves a hand-built policy.
    fail_neg_diag: float = 1.0e-6

    def __post_init__(self) -> None:
        if not 0.0 < self.warn_excess <= self.fail_excess:
            raise ValueError(
                "CoherenceGuardPolicy needs 0 < warn_excess <= fail_excess; got "
                f"warn_excess={self.warn_excess}, fail_excess={self.fail_excess}"
            )
        if not 0.0 < self.fail_rate <= 1.0:
            raise ValueError(f"fail_rate must be in (0, 1]; got {self.fail_rate}")
        if not self.fail_neg_diag > 0.0:
            raise ValueError(
                f"fail_neg_diag must be > 0; got {self.fail_neg_diag}")

    @classmethod
    def from_whitener(
        cls,
        L_ref_inv: np.ndarray,
        rel_floor: float,
        *,
        eps: float | None = None,
        warn_margin: float = 3.0,
        fail_margin: float = 50.0,
    ) -> "CoherenceGuardPolicy":
        """Thresholds PREDICTED from the whitener, not chosen.

        `S~ = L^-1 S L^-H` is a congruence, so the absolute error on an entry is
        `~eps * cond(L^-1)^2 * ||S~||`, and `||S~|| ~ tr(S~)`. The coherence
        divides by `sqrt(d_i d_j)`, which the RELATIVE floor bounds below by
        `rel_floor * tr(S~)/3`. The trace therefore CANCELS and

            max(|g| - 1)  <~  3 * eps * cond(L^-1)^2 / rel_floor

        which is a number this function can compute before any data exists.
        That cancellation is the whole reason the floor has to be relative: with
        an ABSOLUTE floor `f` the same bound is `3 * eps * cond^2 * max(tr)/f`,
        and `max(tr)` over glitched prior draws is many decades above 1.

        `warn_margin` / `fail_margin` multiply that bound. The default warn at
        3x means round-off never warns; the default fail at 50x means only
        something that is not round-off can fail.

        The same congruence arithmetic gives the floor-independent
        negative-diagonal threshold `fail_neg_diag`. A `rel_floor` at or below
        `_FLOOR_IS_A_SENTINEL` switches excess policing off.
        """
        Li = np.asarray(L_ref_inv)
        if Li.ndim != 3 or Li.shape[-2:] != (3, 3):
            raise ValueError(f"L_ref_inv must be (n_cg, 3, 3); got {Li.shape}")
        if eps is None:
            eps = float(np.finfo(np.float64).eps)
        cond2 = float(np.linalg.cond(Li).max()) ** 2
        # THE DIAGONAL BOUND, and it is the same arithmetic as the `|g|` one.
        # `S~ = L^-1 S L^-H` is a congruence, so a whitened entry carries an
        # absolute error `~eps * cond(L^-1)^2 * ||S~||` with `||S~|| ~ tr(S~)`.
        # Normalised by `tr(S~)/3` that is `3 * eps * cond^2`, INDEPENDENT of
        # the floor (the `|g|` bound divides by `rel_floor` only because the
        # coherence divides by `sqrt(d_i d_j)`, which the floor bounds below).
        neg_bound = 3.0 * float(eps) * cond2
        if float(rel_floor) <= _FLOOR_IS_A_SENTINEL:
            # The caller declared "no floor" (see `_FLOOR_IS_A_SENTINEL`). The
            # excess bound does not exist, so do not invent one and do not warn
            # about it; the clamp and the negative-diagonal test still run, and
            # the latter's bound does not depend on the floor.
            return cls(
                warn_excess=np.inf, fail_excess=np.inf, fail_rate=1.0,
                fail_neg_diag=float(np.clip(
                    float(fail_margin) * neg_bound, 1.0e-12, 1.0e-2)),
            )
        bound = 3.0 * float(eps) * cond2 / float(rel_floor)
        # A LOUD FLAG ON THE WHITENER ITSELF. If the predicted bound is not
        # small compared to 1, then round-off alone can move `|g|` by an O(1)
        # fraction of its whole range and the coherence layout has no bounded
        # channel left to offer. That is a statement about `L_ref` and the floor
        # coefficient, available before any data exists, so it is said here
        # rather than discovered as a flood of per-shard warnings later.
        if bound > _COHERENCE_BOUND_USELESS:
            warnings.warn(
                f"the coherence guard is toothless on this whitener: predicted "
                f"|g|-1 round-off ceiling is {bound:.3e} (cond(L^-1)^2 = "
                f"{cond2:.3e}, rel_floor = {rel_floor:g}). Round-off alone can "
                f"move |g| by that much, so no threshold separates numerics from "
                f"corruption. Regularise L_ref harder or raise the floor "
                f"coefficient.",
                RuntimeWarning,
                stacklevel=2,
            )
        return cls(
            # Never below float64 round-off on an O(1) quantity, never above the
            # point where the quantity itself stops meaning anything: an excess
            # of 1 is |g| = 2, which is not a tolerance question.
            warn_excess=float(np.clip(float(warn_margin) * bound, 1.0e-12, 0.5)),
            fail_excess=float(np.clip(float(fail_margin) * bound, 1.0e-10, 1.0)),
            fail_rate=1.0e-3,
            # Same `fail_margin` as the excess, on the floor-independent bound.
            # Ceiling 1e-2: a diagonal 1% of the trace below zero is a broken
            # block whatever the conditioning says, and no margin buys that.
            fail_neg_diag=float(np.clip(
                float(fail_margin) * neg_bound, 1.0e-12, 1.0e-2)),
        )


@dataclass(frozen=True)
class CoherenceGuard:
    """What `coherence_channels` saw, in numbers, on ONE call.

    `max_cs_excess` is `max|g| - 1` BEFORE the clamp and is the only record of
    it that survives; `pack_integrity` reads this rather than recomputing from
    the stored channels, where the clamp has already removed the evidence.
    """

    n_entries: int
    n_nonpos_diag: int
    n_floored: int
    worst_floor_ratio: float
    max_cs_excess: float
    n_cs_over_warn: int
    n_cs_over_fail: int
    n_empty_bins: int = 0
    #: The MOST NEGATIVE whitened diagonal, as a fraction of `tr(S~)/3`.
    #: `0.0` when there is none, so it is always `<= 0`. A guard built before
    #: the field existed lacks it and reads as "no negative diagonal".
    worst_neg_diag_rel: float = 0.0

    def severity(self, policy: "CoherenceGuardPolicy") -> str:
        """`"ok"`, `"warn"` or `"fail"`.

        THE NEGATIVE-DIAGONAL TEST IS GRADED, like the `|g| > 1` test. "A
        negative diagonal cannot arise from any legitimate covariance" is true
        of the RAW covariance and false of the WHITENED one, which is the only
        thing this guard ever sees: `S` is PSD by construction and
        `S~ = L^-1 S L^-H` is a congruence, so it is PSD in exact arithmetic and
        a negative diagonal can ONLY be round-off. It shows up in `N_j = 1`
        bins, where the coarse covariance is a rank-1 outer product, two of its
        three eigenvalues are EXACTLY zero, and the sign of their numerical
        realisation is round-off by construction. The value is clamped to the
        floor before storage in any case, so it reaches the network as
        `log10(rel_floor * tr/3)`, like every other sub-floor entry.

        So a negative diagonal fails on MAGNITUDE (`fail_neg_diag`, in units of
        `tr(S~)/3`, predicted by `from_whitener` from the same congruence
        arithmetic as `fail_excess`) or on RATE (`fail_rate`, the same fraction
        the `|g|` test uses), and warns otherwise. A block that is genuinely
        not PSD has a negative eigenvalue of order the trace and still fails,
        by 5 to 7 decades.

        A bin whose diagonals sum to zero (a dropped segment, `S = 0` on
        purpose) is counted in `n_empty_bins` and is NOT a failure; an
        exactly-zero diagonal is not counted as negative.
        """
        n = max(int(self.n_entries), 1)
        if self.worst_neg_diag_rel < -abs(policy.fail_neg_diag):
            return "fail"
        if self.n_nonpos_diag / n > policy.fail_rate:
            return "fail"
        if self.max_cs_excess > policy.fail_excess:
            return "fail"
        if self.n_cs_over_warn / n > policy.fail_rate:
            return "fail"
        if self.n_nonpos_diag > 0:
            return "warn"
        if self.max_cs_excess > policy.warn_excess:
            return "warn"
        return "ok"

    def summary(self) -> str:
        return (
            f"coherence guard: max|g|-1 = {self.max_cs_excess:.3e} "
            f"({self.n_cs_over_warn} entries over warn, {self.n_cs_over_fail} over "
            f"fail, of {self.n_entries}); NEGATIVE diagonals "
            f"{self.n_nonpos_diag} (worst {self.worst_neg_diag_rel:.3e} of "
            f"tr/3); empty bins {self.n_empty_bins}; relative "
            f"floor fired on {self.n_floored} entries, worst floor/diag = "
            f"{self.worst_floor_ratio:.3e}"
        )


class CoherenceGuardError(RuntimeError):
    """The whitened block is too far from PSD for the coherence to mean anything."""


def coherence_channels(S, rel_floor: float, *, xp=np):
    """`(..., n, 3, 3)` Hermitian -> the 9 scale-free channels, natural order.

    ONE definition, shared by the host packer (`xp = numpy`) and the device
    packer (`xp = jax.numpy`), so the two cannot drift on the floor, the clamp
    or the guard. Returns

        (log_diag, g, diag_raw, abs_g_raw, floor)

    with `log_diag` `(..., n, 3)`, `g` `(..., n, 3)` complex in `_OFF_PAIRS`
    order and already CLAMPED to `|g| <= 1`, and the three raw arrays the caller
    reduces into a `CoherenceGuard`. Nothing is raised or warned here: this
    function is jit-traceable and the policy lives on the host.
    """
    diag_raw = xp.real(xp.einsum("...nii->...ni", S))
    tr3_raw = xp.sum(diag_raw, axis=-1) / 3.0
    # AN EXACTLY-EMPTY BIN IS LEGITIMATE: a dropped segment on the segmented
    # layout is `S = 0` by construction and the presence mask handles it. There
    # is no scale to be relative TO, so substitute a unit trace, which makes the
    # floor `rel_floor` and the stored channel `log10(rel_floor) = -6`: the SAME
    # out-of-band sentinel the absolute floor produced, so a dropped segment
    # still reads as a distinctive constant rather than colliding with the
    # perfectly ordinary `log10 diag = 0`. `g` is then `0 / 1 = 0` on its own.
    tr3 = xp.where(tr3_raw > 0.0, tr3_raw, 1.0)
    floor = float(rel_floor) * tr3
    diag = xp.maximum(diag_raw, floor[..., None])
    log_diag = xp.log10(diag)

    gs = []
    for i, j in _OFF_PAIRS:
        g = S[..., i, j] / xp.sqrt(diag[..., i] * diag[..., j])
        gs.append(g)
    g_raw = xp.stack(gs, axis=-1)                       # (..., n, 3) complex
    abs_g = xp.abs(g_raw)
    # THE CLAMP. Rescale to the unit disc, phase preserved. `maximum(|g|, 1)`
    # rather than `where` so it is a no-op at |g| <= 1 and has no branch.
    g = g_raw / xp.maximum(abs_g, 1.0)
    return log_diag, g, diag_raw, abs_g, floor


def reduce_coherence_guard(
    diag_raw, abs_g, floor, policy: CoherenceGuardPolicy
) -> CoherenceGuard:
    """Host-side reduction of `coherence_channels`' raw arrays into a guard."""
    diag_raw = np.asarray(diag_raw)
    abs_g = np.asarray(abs_g)
    floor_b = np.asarray(floor)[..., None]
    empty = np.asarray(diag_raw).sum(-1) <= 0.0
    fired = (diag_raw < floor_b) & ~empty[..., None]
    ratio = np.where(fired, floor_b / np.where(diag_raw > 0.0, diag_raw, np.inf), 0.0)
    excess = abs_g - 1.0
    # The MAGNITUDE of the worst negative diagonal, trace-normalised, which is
    # what `severity` grades on. Same `tr(S~)/3` substitution as
    # `coherence_channels`, so an empty bin (trace 0) contributes nothing
    # rather than dividing by zero.
    tr3_raw = diag_raw.sum(-1) / 3.0
    tr3 = np.where(tr3_raw > 0.0, tr3_raw, 1.0)
    neg_rel = np.minimum(diag_raw / tr3[..., None], 0.0)
    return CoherenceGuard(
        n_entries=int(abs_g.size),
        n_nonpos_diag=int(np.count_nonzero(diag_raw < 0.0)),
        n_empty_bins=int(np.count_nonzero(empty)),
        n_floored=int(np.count_nonzero(fired)),
        worst_floor_ratio=float(ratio.max()) if ratio.size else 0.0,
        max_cs_excess=float(excess.max()) if excess.size else 0.0,
        n_cs_over_warn=int(np.count_nonzero(excess > policy.warn_excess)),
        n_cs_over_fail=int(np.count_nonzero(excess > policy.fail_excess)),
        worst_neg_diag_rel=float(neg_rel.min()) if neg_rel.size else 0.0,
    )


def apply_coherence_guard(
    guard: CoherenceGuard, policy: CoherenceGuardPolicy, context: str
) -> str:
    """Act on a guard: silent, `warnings.warn`, or raise. Returns the severity.

    The escalation rule: a floor or a regulariser exists relative to what the
    science expects, and when an operation breaks both the science AND the
    numerical expectation the response depends on how badly. Minor and rare is
    a warning; past the policy's fail thresholds it stops the caller.
    """
    sev = guard.severity(policy)
    if sev == "warn":
        warnings.warn(f"[{context}] {guard.summary()}", RuntimeWarning, stacklevel=3)
    elif sev == "fail":
        raise CoherenceGuardError(f"[{context}] {guard.summary()}")
    return sev

# Band-aligned channel order: what the XYZ shards store and the XYZ embedders
# consume.
#
# `to_9channel` produces a "natural" physical ordering: 3 log-diagonals,
# then 3 real off-diagonals, then 3 imag off-diagonals (easy to read,
# matches the (i, j) loop in the docstring). The simformer's score head,
# however, requires `band_ranges` to be CONTIGUOUS slices over the flat
# data axis, so the per-bin re and im of each cross channel must be
# adjacent. The permutation below re-orders channels to:
#
#   0  log10 Re S[0,0]   (XX auto)
#   1  log10 Re S[1,1]   (YY auto)
#   2  log10 Re S[2,2]   (ZZ auto)
#   3  Re S[0,1]         (XY cross, real part)
#   4  Im S[0,1]         (XY cross, imag part)
#   5  Re S[0,2]         (XZ cross, real part)
#   6  Im S[0,2]         (XZ cross, imag part)
#   7  Re S[1,2]         (YZ cross, real part)
#   8  Im S[1,2]         (YZ cross, imag part)
#
# Bands for the 6-token XYZ embedder over the flat (9·n_cg,) data axis:
#   band 0..2: [(0, n_cg), (n_cg, 2n_cg), (2n_cg, 3n_cg)]   (3 auto, n_cg each)
#   band 3..5: [(3n_cg, 5n_cg), (5n_cg, 7n_cg), (7n_cg, 9n_cg)]
#                                                          (3 cross, 2·n_cg each)
#
# `BAND_PERMUTATION[b] = n` means: position b in the band-ordered tensor
# was at position n in the natural-ordered tensor.
BAND_PERMUTATION: tuple[int, ...] = (0, 1, 2, 3, 6, 4, 7, 5, 8)
INVERSE_BAND_PERMUTATION: tuple[int, ...] = tuple(
    BAND_PERMUTATION.index(i) for i in range(N_CHANNELS_9)
)


# The z-score node grouping the WRITER uses for `matrix9_xyz`, fixed at 6 data
# nodes regardless of what an embedder tokenises into: 3 autos, then each cross
# channel's (Re, Im) pair sharing a node because their statistics are identical
# by symmetry. Single source for `offline_writer._per_token_node_id_xyz` and for
# anyone who has to INVERT that z-score (see `zscore_channel_stats`).
WRITER_BAND_GROUPS: tuple[tuple[int, ...], ...] = (
    (0,), (1,), (2,), (3, 4), (5, 6), (7, 8),
)


def zscore_channel_stats(
    z_score,
    theta_dim: int,
    groups=WRITER_BAND_GROUPS,
    *,
    channel_selection=None,
) -> tuple[list[float], list[float]]:
    """Per-INPUT-CHANNEL `(mean, std)` from the writer's per-band z-score.

    Expands the 6 band nodes back to one `(mean, std)` pair per channel, and
    optionally slices to the channels an embedder actually consumes (e.g.
    the autos only, `(0, 1, 2)`).

    Needed because the shard stores Z-SCORED values while any nonlinear function
    of the spectral matrix (a trace, a determinant, a template contraction) is
    only defined on the raw ones. Lives here rather than next to the embedder
    that wants it because this module is env-neutral and `simreturn.embedding`
    imports haiku, which the `backgrounds` env does not have.

    Returns plain lists so the result is JSON-safe and round-trips through
    `TokenMetadata.embedder_extra_kwargs`.
    """
    mean = np.asarray(z_score.mean, dtype=np.float64)
    std = np.asarray(z_score.std, dtype=np.float64)
    td = int(theta_dim)
    per_ch_mean: list[float] = []
    per_ch_std: list[float] = []
    for b, g in enumerate(groups):
        node = td + b
        if node >= mean.shape[0]:
            raise ValueError(
                f"z_score has {mean.shape[0]} nodes; band {b} needs node {node}. "
                "The sidecar was fitted with a different band layout."
            )
        for _ in tuple(g):
            per_ch_mean.append(float(mean[node]))
            per_ch_std.append(float(std[node]))
    if channel_selection is not None:
        sel = list(channel_selection)
        per_ch_mean = [per_ch_mean[i] for i in sel]
        per_ch_std = [per_ch_std[i] for i in sel]
    return per_ch_mean, per_ch_std


def to_band_order(u_natural: np.ndarray) -> np.ndarray:
    """Reorder a (..., 9, n_cg) array from natural to band-aligned channel order.

    `u_natural` is what `MatrixWhitening.to_9channel` returns. The output is
    what shards store and what `XYZGlobalUNet1DEmbedder` consumes.
    """
    u = np.asarray(u_natural)
    if u.shape[-2] != N_CHANNELS_9:
        raise ValueError(
            f"u_natural must have shape (..., 9, n_cg); got {u.shape}"
        )
    return u[..., list(BAND_PERMUTATION), :]


def from_band_order(u_banded: np.ndarray) -> np.ndarray:
    """Inverse of `to_band_order`. Recovers the natural channel order."""
    u = np.asarray(u_banded)
    if u.shape[-2] != N_CHANNELS_9:
        raise ValueError(
            f"u_banded must have shape (..., 9, n_cg); got {u.shape}"
        )
    return u[..., list(INVERSE_BAND_PERMUTATION), :]

# Per-bin Cholesky regularization (relative to local trace). LISA's TDI noise
# covariance is rank-2 in the long-wavelength limit (X+Y+Z ≈ 0), so at the
# low-f end of the band the third eigenvalue can be 7-9 orders of magnitude
# smaller than the others. Adding `_REG_EPS * trace(C)/3 * I` per bin keeps
# the Cholesky well-defined in the bad direction at the cost of saturating
# the bad-direction whitened variance at ~ eig/(_REG_EPS·trace/3); for
# well-conditioned bins (eig ≫ _REG_EPS·trace) the perturbation is
# negligible. Value chosen so cond > 1e6 bins regularize cleanly while
# leaving the bulk of the band untouched.
_REG_EPS_DEFAULT: float = 1e-6


# Off-diagonal index pairs (upper triangle), in the channel order used by
# `to_9channel` / `from_9channel`. (i, j) with i < j.
_OFF_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (1, 2))


@dataclass
class MatrixWhitening:
    """Per-coarse-bin factor of the reference covariance.

    `L_ref` is lower-triangular. With `factorisation="cholesky"` (default)
    `L_ref L_ref^H` is the regularised reference covariance
    `C_noise_ref + regularization_eps * tr(C)/3 * I`, bin by bin; with
    "diagonal" it is that matrix's diagonal. `whiten` uses two linear solves
    against `L_ref`; the device packer and the amplitude path use the cached
    explicit inverse `L_ref_inv`.

    `theta_noise_ref` (backgrounds convention) is stored for reproducibility,
    alongside `reference_provenance` (which components the reference covariance
    was built from, and at what values).
    """

    L_ref: np.ndarray              # (n_cg, 3, 3) complex, lower-triangular
    cg_freqs: np.ndarray           # (n_cg,) float64: the grid it was built on
    theta_noise_ref: np.ndarray    # (n_oms + n_tm,) float64: backgrounds convention
    regularization_eps: float = _REG_EPS_DEFAULT
    # Diagonal floor. On the coherence layout (`to_scale_free_9channel`) it is a
    # COEFFICIENT on the per-bin trace (`coherence_channels`); the writer sets the
    # config's `coherence_diag_floor` (default `SEGMENTED_DIAG_FLOOR`) there and
    # the 1e-100 sentinel otherwise. `to_9channel_with_floor` applies it as an
    # absolute floor. Carried on the object so a checkpoint records the value
    # that produced its shards.
    diag_floor: float = _DIAG_FLOOR
    # Which stochastic components the reference covariance was built from, and at
    # what values (`simulator/templates.whitening_reference_theta`). JSON string
    # so it survives `np.savez` untouched. Empty means the instrument-noise-only
    # reference (files written before the field existed are empty).
    reference_provenance: str = ""

    # ------------------------------------------------------------------
    # Cached inverse
    # ------------------------------------------------------------------

    @property
    def L_ref_inv(self) -> np.ndarray:
        """`(n_cg, 3, 3)` complex: `L_ref^{-1}`, cached on first use.

        `whiten` uses two linear solves, the numerically careful choice on the
        host. The DEVICE packer instead needs the explicit inverse so whitening
        becomes two 3x3 matmuls in one einsum, rather than millions of per-bin
        solves per shard. Forming a 3x3 inverse once per bin cold-path is
        harmless; `L_ref` is lower-triangular and well-conditioned after the
        per-bin regularisation.
        """
        cached = getattr(self, "_L_ref_inv_cache", None)
        if cached is None:
            cached = np.linalg.inv(self.L_ref.astype(np.complex128, copy=False))
            object.__setattr__(self, "_L_ref_inv_cache", cached)
        return cached

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_C_noise_ref(
        cls,
        C_noise_ref: np.ndarray,
        cg_freqs: np.ndarray,
        theta_noise_ref: np.ndarray,
        regularization_eps: float = _REG_EPS_DEFAULT,
        diag_floor: float = _DIAG_FLOOR,
        factorisation: str = "cholesky",
    ) -> "MatrixWhitening":
        """Factor a precomputed (n_cg, 3, 3) noise covariance.

        `factorisation` selects WHAT `L_ref` is; the diagonal option serves a
        per-channel (diagonal) analysis.

          "cholesky" (default): the true Cholesky factor.
              `whiten` is then the full matrix whitening `L^-1 S L^-H`.
          "diagonal": `L_ref = diag(sqrt(diag(C)))`, i.e. each channel is
              divided by its OWN fiducial auto-power and no channel mixing
              occurs at all.

        WHY THE OPTION EXISTS, and why channel 0 alone does not need it.
        `np.linalg.cholesky` returns a LOWER-triangular factor, so `L^-1` is
        lower-triangular too and row 0 is `(1/L_00, 0, 0)`. The whitened (0,0)
        element is therefore

            S_t[0,0] = |L^-1_00|^2 S_00 = S_00 / C_00

        exactly: a pure scalar divide that cannot see any other channel.
        `L_ref` is exactly lower-triangular by construction. `L_ref_inv` is
        formed with a general `np.linalg.inv` rather than a triangular solve, so
        its upper triangle can carry float dust at ~1e-13 of the row scale,
        which leaks ~1e-23 of channel 0's own term, i.e. nothing. A
        single-channel analysis is therefore already diagonally whitened under
        "cholesky" and needs nothing from this option.

        The triangularity that protects channel 0 does NOT protect the others.
        At `S = C_ref` each whitened diagonal totals 1 by construction, but on an
        AET whitener the T diagonal is a large own-power term cancelled by a
        large foreign one (A/E cross-terms): a cancellation residue, not T's
        spectrum. An analysis that consumes channels 0-2 and calls itself
        diagonal therefore has the cross-spectra smuggled back in through T,
        and its reference (`ReferenceConfig.blocks = [[0],[1],[2]]`, three
        independent gammas on the RAW autos) is computed on different data
        from what the network sees. `factorisation="diagonal"` closes both gaps
        at once, and leaves channel 0 bit-identical to what "cholesky" produces.

        Note the shape of `L_ref` is unchanged, so `L_ref_inv`, `whiten` and the
        device einsum all work untouched; the diagonal factor simply has zeros
        off the diagonal.

        `regularization_eps` adds `regularization_eps * trace(C[j])/3 * I` to
        each bin before Cholesky. This is required for LISA TDI XYZ at low
        frequencies, where `C_noise_XYZ` has a rank-2 structure (the symmetric
        mode `X+Y+Z` is suppressed by 7-9 orders of magnitude relative to
        the differential modes). For well-conditioned bins the perturbation
        is negligible; for the rank-deficient bins it bounds the
        bad-direction whitened variance at ~ 1 instead of producing a
        division-by-zero. Set `regularization_eps=0.0` to disable
        regularization (only sensible if upstream guarantees full-rank
        input, e.g. the AET basis where T has its own non-zero noise
        floor at all frequencies via the same OMS+TM model).
        """
        C = np.asarray(C_noise_ref, dtype=np.complex128)
        if C.ndim != 3 or C.shape[1:] != (3, 3):
            raise ValueError(
                f"C_noise_ref must have shape (n_cg, 3, 3); got {C.shape}"
            )
        if regularization_eps < 0:
            raise ValueError(f"regularization_eps must be >= 0; got {regularization_eps}")

        # Per-bin relative regularization: scale to local trace so the
        # perturbation is invariant to the absolute scale of C (LISA noise
        # PSDs span ~1e-45 .. 1e-39 across the band).
        trace = np.real(np.einsum("nii->n", C)) / 3.0  # (n_cg,)
        # Floor at a small absolute number to avoid all-zero traces (the
        # simulator's hot-path guard pattern); 1e-100 chosen to be deeply
        # below any realistic LISA C_noise diagonal in the band.
        eps_per_bin = np.maximum(trace * float(regularization_eps), 1e-100)  # (n_cg,)
        eps_diag = eps_per_bin[:, None, None] * np.eye(3, dtype=np.complex128)[None, :, :]
        fact = str(factorisation).lower()
        if fact == "cholesky":
            L_ref = np.linalg.cholesky(C + eps_diag)
        elif fact == "diagonal":
            # The SAME regularised matrix, so the two modes differ only in the
            # factorisation and not in the reference point they whiten at.
            d = np.real(np.einsum("nii->ni", C + eps_diag))          # (n_cg, 3)
            if np.any(d <= 0):
                raise ValueError(
                    "factorisation='diagonal' needs strictly positive fiducial "
                    f"auto-powers; got a minimum of {d.min():.3e}."
                )
            L_ref = np.zeros_like(C)
            idx = np.arange(3)
            L_ref[:, idx, idx] = np.sqrt(d).astype(np.complex128)
        else:
            raise ValueError(
                f"factorisation must be 'cholesky' or 'diagonal'; got {factorisation!r}"
            )
        return cls(
            L_ref=L_ref,
            cg_freqs=np.asarray(cg_freqs, dtype=np.float64).copy(),
            theta_noise_ref=np.asarray(theta_noise_ref, dtype=np.float64).copy(),
            regularization_eps=float(regularization_eps),
            diag_floor=float(diag_floor),
        )

    # ------------------------------------------------------------------
    # Regulariser audit
    # ------------------------------------------------------------------

    def reg_floor_over_null_eig(self, C_noise_ref: np.ndarray) -> np.ndarray:
        """`(n_cg,)`: the per-bin regulariser divided by `C_noise`'s TRUE null eigenvalue.

        LISA TDI XYZ is rank-2 in the long-wavelength limit, so at the bottom of
        the band the third eigenvalue is 7-9 decades below the others and the
        regulariser can EXCEED it: in those bins the whitened null-direction
        channel is filled by the regulariser rather than by data. That is not a
        bias (the same fixed map hits simulation and observation), but it
        changes what that channel carries, so it is computed and reported
        (`simulator/segment_checks.py`) rather than assumed.

        Values > 1 are the flagged bins (a few, at the bottom of the band).
        """
        C = np.asarray(C_noise_ref, dtype=np.complex128)
        if C.shape != self.L_ref.shape:
            raise ValueError(
                f"C_noise_ref has shape {C.shape}, expected {self.L_ref.shape}"
            )
        trace = np.real(np.einsum("nii->n", C)) / 3.0
        floor = np.maximum(trace * float(self.regularization_eps), 1e-100)
        eig = np.linalg.eigvalsh(0.5 * (C + np.conjugate(np.swapaxes(C, -1, -2))))
        null_eig = np.maximum(eig[:, 0], 1e-300)
        return floor / null_eig

    def whitened_model_diagonal(self, C_theta: np.ndarray) -> np.ndarray:
        """`(..., n_cg, 3)` real: `M_kk = diag(L_ref^-1 C(theta) L_ref^-H)`.

        Its envelope over prior draws is the check on the diagonal floor and on
        the storage dtype (`simulator/segment_checks.py`): the whitened diagonal
        is order unity only AT the fiducial and spans many decades over the
        prior.
        """
        Li = self.L_ref_inv
        M = np.einsum(
            "nij,...njk,nlk->...nil", Li, np.asarray(C_theta, dtype=np.complex128),
            np.conjugate(Li),
        )
        return np.real(np.einsum("...nii->...ni", M))

    # ------------------------------------------------------------------
    # Forward path: raw S -> 9-channel float32
    # ------------------------------------------------------------------

    def whiten(self, S: np.ndarray) -> np.ndarray:
        """Apply S_tilde = L_ref^{-1} S L_ref^{-H} per coarse bin.

        S has shape `(..., n_cg, 3, 3)` and complex dtype. Returns the same
        shape, complex. Implementation uses two linear solves against `L_ref`
        (`np.linalg.solve`), so the inverse is never formed.
        """
        S = np.asarray(S)
        if S.shape[-2:] != (3, 3):
            raise ValueError(
                f"S must have shape (..., n_cg, 3, 3); got {S.shape}"
            )
        n_cg = S.shape[-3]
        if n_cg != self.L_ref.shape[0]:
            raise ValueError(
                f"S last-but-two axis has length {n_cg}, expected {self.L_ref.shape[0]}"
            )

        # np.linalg.solve broadcasts L (n_cg, 3, 3) against S (..., n_cg, 3, 3)
        # over the leading batch axes and solves over the last two.

        # Step 1: Y = L^{-1} S  -> solve L Y = S for Y.
        # Both in complex128.
        L = self.L_ref.astype(np.complex128, copy=False)
        S_c = S.astype(np.complex128, copy=False)
        Y = np.linalg.solve(L, S_c)
        # Step 2: S_tilde = Y L^{-H}, i.e. S_tilde^H = L^{-1} Y^H: take the
        # Hermitian, solve, take the Hermitian back.
        Y_H = np.conjugate(np.swapaxes(Y, -1, -2))
        S_tilde_H = np.linalg.solve(L, Y_H)
        S_tilde = np.conjugate(np.swapaxes(S_tilde_H, -1, -2))
        return S_tilde

    def unwhiten(self, S_tilde: np.ndarray) -> np.ndarray:
        """Inverse of `whiten`: S = L_ref S_tilde L_ref^H per coarse bin."""
        S_tilde = np.asarray(S_tilde, dtype=np.complex128)
        L = self.L_ref.astype(np.complex128, copy=False)
        # einsum chain: S = L @ S_tilde @ L^H
        # (n_cg, 3, 3) @ (..., n_cg, 3, 3) @ (n_cg, 3, 3)
        Y = np.einsum("nij,...njk->...nik", L, S_tilde)
        L_H = np.conjugate(np.swapaxes(L, -1, -2))
        return np.einsum("...nij,njk->...nik", Y, L_H)

    @staticmethod
    def to_9channel(S_tilde: np.ndarray, *, diag_floor: float = _DIAG_FLOOR) -> np.ndarray:
        """Hermitian (..., n_cg, 3, 3) -> (..., 9, n_cg) float32.

        The 9 channels follow the module-docstring ordering: 3 log10
        diagonals, 3 real off-diagonals, 3 imag off-diagonals.

        `diag_floor` is an ABSOLUTE floor on the diagonals; the default is the
        never-firing `1e-100`, which every caller uses (the linear layout). The
        coherence layout's relative floor lives in `to_scale_free_9channel`.
        `to_9channel_with_floor` applies the floor the whitener carries.
        """
        S_tilde = np.asarray(S_tilde)
        if S_tilde.shape[-2:] != (3, 3):
            raise ValueError(
                f"S_tilde must have shape (..., n_cg, 3, 3); got {S_tilde.shape}"
            )
        n_cg = S_tilde.shape[-3]
        leading = S_tilde.shape[:-3]

        # Diagonals: take real part (HPD => real positive in exact arithmetic)
        diag = np.real(np.diagonal(S_tilde, axis1=-2, axis2=-1))  # (..., n_cg, 3)
        diag = np.maximum(diag, float(diag_floor))
        log_diag = np.log10(diag)                                 # (..., n_cg, 3)

        # Off-diagonals (upper triangle), real and imag parts.
        off_re = np.empty(leading + (n_cg, 3), dtype=np.float64)
        off_im = np.empty(leading + (n_cg, 3), dtype=np.float64)
        for k, (i, j) in enumerate(_OFF_PAIRS):
            off_re[..., k] = np.real(S_tilde[..., i, j])
            off_im[..., k] = np.imag(S_tilde[..., i, j])

        # Stack to (..., n_cg, 9), then move channel axis to position -2.
        u_perbin = np.concatenate([log_diag, off_re, off_im], axis=-1)  # (..., n_cg, 9)
        u = np.moveaxis(u_perbin, -1, -2)                                # (..., 9, n_cg)
        return u.astype(np.float32)

    @staticmethod
    def from_9channel(u: np.ndarray) -> np.ndarray:
        """(..., 9, n_cg) float -> Hermitian (..., n_cg, 3, 3) complex.

        Inverse of `to_9channel`. Diagonals are reconstructed via
        `10 ** log10_diag`, so a clipped diagonal comes back as the floor:
        lossy only where the floor fired, which the default `1e-100` never does.
        """
        u = np.asarray(u)
        if u.shape[-2] != N_CHANNELS_9:
            raise ValueError(
                f"u must have shape (..., 9, n_cg); got {u.shape}"
            )
        n_cg = u.shape[-1]
        leading = u.shape[:-2]

        u_perbin = np.moveaxis(u, -2, -1).astype(np.float64)  # (..., n_cg, 9)
        log_diag = u_perbin[..., 0:3]
        off_re = u_perbin[..., 3:6]
        off_im = u_perbin[..., 6:9]

        S = np.zeros(leading + (n_cg, 3, 3), dtype=np.complex128)
        for k in range(3):
            S[..., k, k] = np.power(10.0, log_diag[..., k])
        for k, (i, j) in enumerate(_OFF_PAIRS):
            val = off_re[..., k] + 1j * off_im[..., k]
            S[..., i, j] = val
            S[..., j, i] = np.conjugate(val)
        return S

    def to_9channel_with_floor(self, S_tilde: np.ndarray) -> np.ndarray:
        """`to_9channel` with THIS whitener's `diag_floor` as an ABSOLUTE floor.

        `to_scale_free_9channel` applies the same value relative to the per-bin
        trace instead.
        """
        return self.to_9channel(S_tilde, diag_floor=self.diag_floor)

    # ------------------------------------------------------------------
    # Scale-free reparametrisation of the 9 core channels
    # ------------------------------------------------------------------

    def to_scale_free_9channel(self, S_tilde: np.ndarray) -> np.ndarray:
        """`(..., n_cg, 3, 3)` -> `(..., 9, n_cg)` float64, in BAND order.

        Channels, in the band-aligned order the embedder consumes:

            0-2  log10 diag(S~)          floored at `diag_floor * tr(S~)/3`
            3    Re g_XY      4  Im g_XY
            5    Re g_XZ      6  Im g_XZ
            7    Re g_YZ      8  Im g_YZ

        with the complex coherence `g_ij = S~_ij / sqrt(S~_ii S~_jj)` (floored
        diagonals), clamped to `|g| <= 1` (`coherence_channels`). This is an
        invertible reparametrisation of the 9-channel whitened matrix
        (`from_scale_free_9channel` is its inverse wherever neither the floor nor
        the clamp fired), so nothing is lost relative to the linear layout, but
        the cross terms stop being linear-scale.

        Why: the linear-scale cross terms span several decades over the prior
        and, after a robust per-band z-score, reach values that overflow
        float16. `|g| <= 1` by Cauchy-Schwarz, and is exactly 1 at `N_j = 1`,
        so the reparametrisation also turns the rank-deficiency of the low-DOF
        bins into a SHARP flag instead of a scale problem.

        Each call reduces and applies the coherence guard (`guard_policy`:
        silent, warn, or raise `CoherenceGuardError`) and keeps it as
        `last_guard`. Returned as float64; the caller casts to the storage dtype.
        """
        S = np.asarray(S_tilde)
        if S.shape[-2:] != (3, 3):
            raise ValueError(f"S_tilde must have shape (..., n_cg, 3, 3); got {S.shape}")
        n_cg = S.shape[-3]
        leading = S.shape[:-3]

        log_diag, g, diag_raw, abs_g, floor = coherence_channels(
            S, float(self.diag_floor), xp=np
        )
        guard = reduce_coherence_guard(diag_raw, abs_g, floor, self.guard_policy)
        apply_coherence_guard(guard, self.guard_policy, "to_scale_free_9channel")
        object.__setattr__(self, "_last_guard", guard)

        out = np.empty(leading + (n_cg, N_CHANNELS_9), dtype=np.float64)
        out[..., 0:3] = log_diag
        for k in range(len(_OFF_PAIRS)):
            out[..., 3 + 2 * k] = np.real(g[..., k])
            out[..., 4 + 2 * k] = np.imag(g[..., k])
        return np.moveaxis(out, -1, -2)                              # (..., 9, n_cg)

    @property
    def guard_policy(self) -> "CoherenceGuardPolicy":
        """Thresholds predicted from THIS whitener's conditioning, cached.

        Built lazily rather than in `__init__` because `MatrixWhitening` is
        constructed in several places (including `load` of artifacts written
        before the guard existed) and the `cond` reduction over `(n_cg, 3, 3)`
        is not free.
        """
        pol = getattr(self, "_guard_policy_cache", None)
        if pol is None:
            pol = CoherenceGuardPolicy.from_whitener(
                self.L_ref_inv, float(self.diag_floor)
            )
            object.__setattr__(self, "_guard_policy_cache", pol)
        return pol

    @property
    def last_guard(self) -> "CoherenceGuard | None":
        """The guard from the most recent `to_scale_free_9channel` call, if any."""
        return getattr(self, "_last_guard", None)

    def from_scale_free_9channel(self, u: np.ndarray) -> np.ndarray:
        """Inverse of `to_scale_free_9channel`.

        Lossy only where the relative floor or the `|g| <= 1` clamp fired.
        """
        u = np.asarray(u)
        if u.shape[-2] != N_CHANNELS_9:
            raise ValueError(f"u must have shape (..., 9, n_cg); got {u.shape}")
        n_cg = u.shape[-1]
        leading = u.shape[:-2]
        per_bin = np.moveaxis(u, -2, -1).astype(np.float64)          # (..., n_cg, 9)
        diag = np.power(10.0, per_bin[..., 0:3])

        S = np.zeros(leading + (n_cg, 3, 3), dtype=np.complex128)
        for k in range(3):
            S[..., k, k] = diag[..., k]
        for k, (i, j) in enumerate(_OFF_PAIRS):
            g = per_bin[..., 3 + 2 * k] + 1j * per_bin[..., 4 + 2 * k]
            val = g * np.sqrt(diag[..., i] * diag[..., j])
            S[..., i, j] = val
            S[..., j, i] = np.conjugate(val)
        return S

    # ------------------------------------------------------------------
    # Amplitude layout: the FULL Fourier grid, no pooling
    # ------------------------------------------------------------------

    def whiten_amplitude(self, z: np.ndarray) -> np.ndarray:
        """`z~ = L_ref^{-1} z` for complex Fourier amplitudes `(..., n, 3)`.

        One einsum against the cached inverse, not a linear solve: this runs per
        Fourier bin per chunk rather than per coarse bin, the same reason the
        device packer uses the inverse.

        Note what is NOT discarded. Dingo (arXiv:2106.12594) cautions that
        whitening and then dropping the PSD loses information, so the PSD must be
        passed as extra context. That does not apply here: `L_ref` is a FIXED map
        built once from the fiducial, not a per-sample PSD estimate, so the
        transform is invertible and nothing about `theta` is thrown away.
        """
        z = np.asarray(z)
        if z.shape[-1] != 3:
            raise ValueError(f"z must have shape (..., n, 3); got {z.shape}")
        n = z.shape[-2]
        if n != self.L_ref.shape[0]:
            raise ValueError(
                f"z has {n} bins, whitener has {self.L_ref.shape[0]}. The amplitude "
                "block lives on the FINE grid; do not hand it the coarse whitener."
            )
        return np.einsum("nij,...nj->...ni", self.L_ref_inv, z.astype(np.complex128))

    def unwhiten_amplitude(self, z_tilde: np.ndarray) -> np.ndarray:
        """Inverse of `whiten_amplitude`: `z = L_ref z~`."""
        z_tilde = np.asarray(z_tilde, dtype=np.complex128)
        return np.einsum("nij,...nj->...ni", self.L_ref, z_tilde)

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save as a single .npz (all six fields; `reference_provenance` as a string)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            L_ref=self.L_ref.astype(np.complex128),
            cg_freqs=self.cg_freqs.astype(np.float64),
            theta_noise_ref=self.theta_noise_ref.astype(np.float64),
            regularization_eps=np.array(self.regularization_eps, dtype=np.float64),
            diag_floor=np.array(self.diag_floor, dtype=np.float64),
            reference_provenance=np.array(self.reference_provenance, dtype="U4096"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "MatrixWhitening":
        path = Path(path)
        with np.load(path) as d:
            reg_eps = float(d["regularization_eps"]) if "regularization_eps" in d.files else _REG_EPS_DEFAULT
            # Files without `diag_floor` predate the field and were written with
            # the never-firing 1e-100, so that is the right default.
            floor = float(d["diag_floor"]) if "diag_floor" in d.files else _DIAG_FLOOR
            prov = (
                str(d["reference_provenance"])
                if "reference_provenance" in d.files else ""
            )
            return cls(
                L_ref=np.asarray(d["L_ref"], dtype=np.complex128),
                cg_freqs=np.asarray(d["cg_freqs"], dtype=np.float64),
                theta_noise_ref=np.asarray(d["theta_noise_ref"], dtype=np.float64),
                regularization_eps=reg_eps,
                diag_floor=floor,
                reference_provenance=prov,
            )
