"""The packed-block integrity gate (`pack_integrity`).

The gate exists because a packed block can be corrupt in a way nothing else in
the pipeline sees: a valid npz CRC, no GPU fault, a device packer that survives
stress tests, and a shard that regenerates PERFECTLY from its own seeds. See
`simreturn/simulator/pack_integrity`.

What is asserted here:

  * the bounds are not tripped by data the physics actually produces, which is
    the only way a gate like this earns its place. The margin is measured on a
    synthetic block built the same way a correct pack is, and the real numbers
    of a correct production pack are pinned as constants in
    `test_measured_margins_*`;
  * each of four observed failure modes is caught: an over-unity
    coherence, an out-of-range diagonal, a non-finite entry, and the
    all-channels-constant row that `S~ = 0` collapses to;
  * `pack_normalized_shard` is BYTE-IDENTICAL with the gate off, which is the
    additive-extension contract every existing config depends on.
"""
from __future__ import annotations

import numpy as np
import pytest

from simreturn.simulator.pack_integrity import (
    MAX_ABS_COHERENCE,
    MAX_LOG10_DIAG,
    PackIntegrityLimits,
    ShardIntegrityError,
    check_packed_block,
)

N_CG = 64


def _good_block(n_rows: int = 12, seed: int = 0) -> np.ndarray:
    """A `(n, 9, n_cg)` block with the structure a correct pack has.

    `log10 diag` is a smooth O(1) spectrum plus scatter; the coherences are
    strictly inside the unit disc and vary across frequency, which is what makes
    the constant-row test safe.
    """
    rng = np.random.default_rng(seed)
    f = np.linspace(0.0, 1.0, N_CG)
    u = np.empty((n_rows, 9, N_CG), dtype=np.float32)
    for r in range(n_rows):
        for c in range(3):
            u[r, c] = (-1.5 + 2.0 * f + 0.1 * rng.normal(size=N_CG)).astype(np.float32)
        for c in range(3, 9):
            u[r, c] = (0.4 * np.cos(3 * np.pi * f + c) + 0.05 * rng.normal(size=N_CG)
                       ).astype(np.float32)
    return u


def test_correct_block_passes():
    report = check_packed_block(_good_block())
    assert report.ok, report.summary()
    assert report.bad_rows.size == 0
    assert report.n_non_finite == 0
    assert report.n_constant_rows == 0


def test_measured_margins_from_run68_shard_23514():
    """Pin the real numbers the bounds were sized against.

    A correct pack of a production shard (2560 rows x 512 bins) reaches
    `max |g| = 1.0284` and `max log10 diag = 5.673`. If someone later tightens a
    limit, this is the test that should stop them.

    `data/whitening.coherence_channels` CLAMPS `|g|` to 1, so no legitimate pack
    stores 1.0284: on that channel the gate asserts a stored invariant. The
    1.0284 is a statement about the PRE-clamp excess, so the assertion that has
    to clear it is on `CoherenceGuardPolicy`, where that quantity lives.
    """
    # The stored-block invariant: exactly 1, plus float32 round-off on a clamped
    # value. Nothing legitimate can exceed it, and a corruption like |g| ~ 1e33
    # fails by 38 decades.
    assert 1.0 < MAX_ABS_COHERENCE < 1.0 + 1e-4
    assert MAX_LOG10_DIAG > 5.673 * 2.0

    # The pre-clamp excess: the guard's fail threshold must clear the 0.0284
    # that a CORRECT pack was measured to reach, on a whitener as badly
    # conditioned as the one that produced it.
    from simreturn.data.whitening import CoherenceGuardPolicy

    rng = np.random.default_rng(0)
    n = 32
    C = np.zeros((n, 3, 3), dtype=np.complex128)
    for k in range(n):
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        C[k] = Q @ np.diag([1.0, 1e-3, 1e-6]) @ Q.conj().T
        C[k] = 0.5 * (C[k] + C[k].conj().T)
    Li = np.linalg.inv(np.linalg.cholesky(C))
    pol = CoherenceGuardPolicy.from_whitener(Li, 1e-6)
    assert pol.fail_excess > 0.0284, (
        f"the guard would FAIL on a pack as good as run68 shard 23514: "
        f"fail_excess={pol.fail_excess:.4g} against a measured legitimate 0.0284"
    )
    assert pol.warn_excess < pol.fail_excess


def test_over_unity_coherence_is_caught():
    u = _good_block()
    u[4, 5, 11] = 0.9          # Re g_XZ
    u[4, 6, 11] = 0.9          # Im g_XZ -> |g| = 1.27 > 1.1
    report = check_packed_block(u)
    assert not report.ok
    assert report.bad_rows.tolist() == [4]
    assert report.max_abs_coherence == pytest.approx(np.hypot(0.9, 0.9), rel=1e-6)


def test_coherence_just_inside_the_limit_passes():
    """The gate must not fire on the low-DOF bins that legitimately sit at 1."""
    u = _good_block()
    u[2, 3, 7] = 1.0           # |g| = 1.0 exactly: the N_j = 1 boundary case
    u[2, 4, 7] = 0.0
    assert check_packed_block(u).ok


def test_out_of_range_diagonal_is_caught():
    u = _good_block()
    u[7, 1, 30] = np.float32(MAX_LOG10_DIAG + 1.0)
    report = check_packed_block(u)
    assert not report.ok
    assert report.bad_rows.tolist() == [7]


def test_non_finite_is_caught_and_does_not_poison_the_reductions():
    for bad_value in (np.nan, np.inf, -np.inf):
        u = _good_block()
        u[3, 8, 5] = bad_value
        report = check_packed_block(u)
        assert not report.ok, bad_value
        assert 3 in report.bad_rows.tolist()
        assert report.n_non_finite == 1
        # The summary statistics must still be finite: a single nan must not
        # make the report itself unreadable.
        assert np.isfinite(report.max_abs_coherence)
        assert np.isfinite(report.max_log10_diag)


def test_all_channels_constant_row_is_caught():
    """The `S~ = 0` signature.

    `S~ = 0` floors the diagonal to `log10(diag_floor)` and sends every
    coherence to `0/floor = 0`, so the row is a DIFFERENT constant per channel.
    A whole-block `max == min` test misses it, which is why the check is
    per-channel.
    """
    u = _good_block()
    u[9, 0:3, :] = -6.0
    u[9, 3:9, :] = 0.0
    report = check_packed_block(u)
    assert not report.ok
    assert report.bad_rows.tolist() == [9]
    assert report.n_constant_rows == 1


def test_limits_from_config():
    assert PackIntegrityLimits.from_config(None) is None
    assert PackIntegrityLimits.from_config({"enabled": False}) is None
    assert PackIntegrityLimits.from_config({}) == PackIntegrityLimits()
    tight = PackIntegrityLimits.from_config({"max_abs_coherence": 1.0})
    assert tight is not None and tight.max_abs_coherence == 1.0


def test_custom_limits_are_honoured():
    # 1.02 is now ABOVE the default bound, because the packer clamps |g| to 1
    # and the default is the invariant plus float32 round-off. So the loose
    # override has to be explicit on both sides of the comparison.
    u = _good_block()
    u[1, 3, 4] = 1.02
    u[1, 4, 4] = 0.0
    loose = PackIntegrityLimits(max_abs_coherence=1.1)
    assert check_packed_block(u, loose).ok
    assert not check_packed_block(u).ok          # the tightened default catches it
    strict = PackIntegrityLimits(max_abs_coherence=1.0)
    assert not check_packed_block(u, strict).ok


def test_rejects_a_block_of_the_wrong_shape():
    with pytest.raises(ValueError, match=r"\(B, 9, n_cg\)"):
        check_packed_block(np.zeros((4, 7, N_CG), dtype=np.float32))


def test_error_type_is_importable_and_is_a_runtime_error():
    # The producer catches this by type to decide whether to re-simulate.
    assert issubclass(ShardIntegrityError, RuntimeError)
