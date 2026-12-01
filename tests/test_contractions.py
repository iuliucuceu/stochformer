"""The physics contraction block.

Split the way the code is: everything that does not need `backgrounds` runs in
the CPU set (the contract, the validation, the Frobenius isometry, the
normalisation), and the builder itself is `backgrounds`-marked.

The numerics tests are not decoration. Each guards a silent defect:

  * an unnormalised block spans ~87 DECADES (`||t~||^2 ~ 1e36` for the MOSA
    directions against `||w||^2 ~ 1e-51` for the null mode) while the embedder
    stores `extra_contractions` as complex64 (range ~1e-38 to 1e38), so the null
    entry underflows to EXACTLY ZERO and the MOSA entries sit two decades from
    overflow;
  * an extra coordinate row of `lam_ratio` RAW spans nine decades, fed straight
    into `init_conv` beside two O(1) coordinate channels.
"""
from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# The env-neutral contract
# ---------------------------------------------------------------------------

def _block(n_extra=4, n_cg=16, seed=0):
    from simreturn.data.contractions import ContractionBlock, normalise_entries

    rng = np.random.default_rng(seed)
    B = rng.normal(size=(n_extra, n_cg, 3, 3)) + 1j * rng.normal(size=(n_extra, n_cg, 3, 3))
    B = B + np.conjugate(np.swapaxes(B, -1, -2))
    W = np.ones((n_extra, n_cg))
    W[-1] = np.geomspace(1e-9, 1.0, n_cg)         # one weighted row
    return ContractionBlock(
        B=normalise_entries(B), W=W,
        labels=tuple(f"e{i}" for i in range(n_extra)),
        grid_extra=np.linspace(-1.0, 0.0, n_cg)[None, :],
        grid_extra_labels=("lam_ratio",),
        freqs=np.geomspace(3e-5, 2.9e-2, n_cg),
    ).check()


def test_frobenius_isometry_round_trips():
    """`herm_to_vec` must be an ISOMETRY, or a PCA in that coordinate is a PCA in
    the wrong geometry and every bank is silently re-weighted."""
    from simreturn.data.contractions import herm_to_vec, vec_to_herm

    rng = np.random.default_rng(0)
    for _ in range(20):
        v = rng.normal(size=9)
        H = vec_to_herm(v)
        assert np.allclose(H, H.conj().T), "vec_to_herm must give a Hermitian matrix"
        assert np.allclose(herm_to_vec(H), v), "round trip must be exact"
        assert np.isclose(np.linalg.norm(v), np.linalg.norm(H)), (
            "the sqrt(2) on the off-diagonals is what makes this an isometry"
        )


def test_normalise_entries_is_a_no_op_on_the_channel_but_fixes_the_range():
    """Per-entry scaling cancels in `tr(B^H S)/||B||_F`, so it must not change
    the channel, and it must take an 87-decade block to unit norm."""
    from simreturn.data.contractions import normalise_entries

    rng = np.random.default_rng(1)
    n_cg = 12
    B = rng.normal(size=(3, n_cg, 3, 3)) + 1j * rng.normal(size=(3, n_cg, 3, 3))
    B = B + np.conjugate(np.swapaxes(B, -1, -2))
    # the real situation: entries 40+ decades apart
    B[0] *= 1e36
    B[1] *= 1e-51
    Bn = normalise_entries(B)

    nrm = np.linalg.norm(Bn.reshape(3, n_cg, 9), axis=-1)
    assert np.allclose(nrm, 1.0), f"expected unit Frobenius norm, got {nrm.min()}..{nrm.max()}"
    assert np.max(np.abs(Bn)) < 1e38 and np.min(np.abs(Bn[np.abs(Bn) > 0])) > 1e-38, (
        "the normalised block must fit inside complex64's normal range"
    )

    S0 = rng.normal(size=(n_cg, 3, 3)) + 1j * rng.normal(size=(n_cg, 3, 3))
    S = np.einsum("nij,nkj->nik", S0, np.conjugate(S0))          # HPD
    tr = np.real(np.trace(S, axis1=-2, axis2=-1))
    for e in range(3):
        def ch(Bx):
            num = np.real(np.einsum("nij,nij->n", np.conjugate(Bx[e]), S))
            d = np.maximum(np.linalg.norm(Bx[e].reshape(n_cg, 9), axis=1), 1e-300)
            return num / (d * tr)
        assert np.allclose(ch(B), ch(Bn), rtol=1e-10), (
            f"entry {e}: normalisation changed the channel"
        )


def test_normalise_entries_zeroes_a_direction_that_does_not_exist():
    """A degenerate entry must give a ZERO channel, not an amplified artefact."""
    from simreturn.data.contractions import normalise_entries

    B = np.zeros((2, 5, 3, 3), dtype=np.complex128)
    B[0] = np.eye(3)[None, :, :]
    B[1, :3] = np.eye(3)[None, :, :]
    B[1, 3:] = np.eye(3)[None, :, :] * 1e-40      # below the relative floor
    Bn = normalise_entries(B)
    assert np.allclose(np.linalg.norm(Bn[1, :3].reshape(3, 9), axis=-1), 1.0)
    assert np.all(Bn[1, 3:] == 0.0), "a below-floor entry must be set to exactly zero"


def test_channel_is_bounded_by_one_for_a_psd_matrix():
    """With `||B||_F = 1` and `S~` PSD, Cauchy-Schwarz plus `||S||_F <= tr S`
    bound the channel by 1. That is the whole point of normalising."""
    blk = _block(n_extra=6, n_cg=24, seed=3)
    rng = np.random.default_rng(4)
    S0 = rng.normal(size=(24, 3, 3)) + 1j * rng.normal(size=(24, 3, 3))
    S = np.einsum("nij,nkj->nik", S0, np.conjugate(S0))
    tr = np.real(np.trace(S, axis1=-2, axis2=-1))
    for e in range(blk.B.shape[0]):
        num = np.real(np.einsum("nij,nij->n", np.conjugate(blk.B[e]), S))
        d = np.maximum(np.linalg.norm(blk.B[e].reshape(24, 9), axis=1), 1e-300)
        assert np.all(np.abs(num / (d * tr)) <= 1.0 + 1e-12)


def test_npz_round_trip_is_exact(tmp_path):
    blk = _block()
    p = tmp_path / "c.npz"
    blk.save(p)
    from simreturn.data.contractions import ContractionBlock

    b2 = ContractionBlock.load(p)
    assert np.array_equal(blk.B, b2.B)
    assert np.array_equal(blk.W, b2.W)
    assert blk.labels == b2.labels
    assert blk.grid_extra_labels == b2.grid_extra_labels
    assert np.array_equal(blk.grid_extra, b2.grid_extra)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda d: d.update(W=d["W"][:, :3]), "W must be"),
        (lambda d: d.update(labels=("a",)), "labels for"),
        (lambda d: d.update(W=-d["W"]), "non-negative"),
        (lambda d: d.update(W=np.zeros_like(d["W"])), "non-positive maximum"),
        (lambda d: d.update(grid_extra=d["grid_extra"][:, :2]), "grid_extra must be"),
        (lambda d: d.update(grid_extra_labels=("a", "b")), "grid_extra_labels"),
        (lambda d: d.update(B=d["B"] + 1j * np.ones_like(d["B"])), "not Hermitian"),
    ],
)
def test_check_refuses_a_malformed_block(mutate, match):
    from simreturn.data.contractions import ContractionBlock

    blk = _block()
    d = dict(B=blk.B.copy(), W=blk.W.copy(), labels=blk.labels,
             grid_extra=blk.grid_extra.copy(),
             grid_extra_labels=blk.grid_extra_labels, freqs=blk.freqs)
    mutate(d)
    with pytest.raises(ValueError, match=match):
        ContractionBlock(**d).check()


def test_a_block_is_loadable_without_importing_the_simulator_package():
    """`simreturn.simulator.__init__` flips `jax_enable_x64` ON, which breaks
    every Haiku conv in the trainer. The trainer loads a block, so the contract
    must live outside that package. Pinned because a convenience import in
    `data/contractions.py` would reintroduce the trap silently."""
    import subprocess
    import sys

    code = (
        "import sys; "
        "import simreturn.data.contractions as c; "
        "bad=[m for m in sys.modules if m.startswith('simreturn.simulator')]; "
        "print('LEAK' if bad else 'CLEAN')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True,
    )
    assert "CLEAN" in out.stdout, out.stdout + out.stderr


# ---------------------------------------------------------------------------
# The builder
# ---------------------------------------------------------------------------

@pytest.mark.backgrounds
def test_builder_reproduces_physics_channels_3_to_12_exactly():
    """Entries 0-9 must equal `PhysicsChannelBasis.derived_channels`' 3-12.

    This is the correctness claim the whole block rests on: the embedder's
    `Re tr(B^H S~)/(||B||_F tr S~)` with `B = t~ t~^H` IS
    `t~^H S~ t~/(||t~||^2 tr)`, and with `B = B~_k` it IS the component
    projection. If it were not, the "with-physics" arm would be feeding the
    network something other than these channels.
    """
    import copy

    import jax
    import yaml

    jax.config.update("jax_enable_x64", True)

    from simreturn.cli.common import materialise_metadata
    from simreturn.data.whitening import MatrixWhitening
    from simreturn.simulator.contractions import build_contraction_block
    from simreturn.simulator.physics_channels import build_physics_channel_basis
    from simreturn.simulator.templates import (
        compute_reference_C_whitening_coarse,
        make_noise_signal_models,
        make_noise_signal_models_on_grid,
    )

    root = "tests/fixtures/orbits"
    cfg = yaml.safe_load(open("tests/fixtures/configs/sim/run63.yaml"))
    cfg = copy.deepcopy(cfg)
    cfg["freq"]["n_cg"] = 32
    md = materialise_metadata(cfg)
    cg = md.freq.coarse_freqs()
    mf = make_noise_signal_models(md, orbits_root=root)
    C_ref, _ = compute_reference_C_whitening_coarse(mf, md, md.schema)
    wh = MatrixWhitening.from_C_noise_ref(
        C_ref, cg, np.zeros(int(mf.noise_oms.ndim) + int(mf.noise_tm.ndim)),
        diag_floor=float(md.preprocessing.coherence_diag_floor),
        factorisation="cholesky",
    )
    mcg = make_noise_signal_models_on_grid(md, cg, orbits_root=root)
    blk = build_contraction_block(
        mcg, wh, C_ref, cg, t_obs_seconds=float(md.freq.t_obs_seconds),
        tdi_gen=str(md.tdi_gen), n_sky=16, n_epoch=2,
    )
    basis = build_physics_channel_basis(mcg, wh, C_ref, cg, tdi_gen=str(md.tdi_gen))

    n = len(cg)
    rng = np.random.default_rng(0)
    A = rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3))
    S = np.einsum("nij,nkj->nik", A, np.conjugate(A))
    tr = np.real(np.trace(S, axis1=-2, axis2=-1))
    d = np.asarray(basis.derived_channels(S))

    for e in range(10):
        B = blk.B[e]
        num = np.real(np.einsum("nij,nij->n", np.conjugate(B), S))
        nrm = np.maximum(np.linalg.norm(B.reshape(n, 9), axis=1), 1e-30)
        mine = num / (nrm * tr)
        ref = d[3 + e]
        rel = np.max(np.abs(mine - ref)) / max(np.max(np.abs(ref)), 1e-30)
        assert rel < 1e-12, f"entry {e} ({blk.labels[e]}) vs derived ch {3 + e}: {rel:.3e}"


@pytest.mark.backgrounds
def test_builder_output_is_well_conditioned():
    """Unit-norm entries, weights in (0, 1] with no float32 underflow, and an
    O(1) coordinate row. Each of these guards a real defect."""
    import copy

    import jax
    import yaml

    jax.config.update("jax_enable_x64", True)

    from simreturn.cli.common import materialise_metadata
    from simreturn.data.whitening import MatrixWhitening
    from simreturn.simulator.contractions import build_contraction_block
    from simreturn.simulator.templates import (
        compute_reference_C_whitening_coarse,
        make_noise_signal_models,
        make_noise_signal_models_on_grid,
    )

    root = "tests/fixtures/orbits"
    cfg = copy.deepcopy(yaml.safe_load(open("tests/fixtures/configs/sim/run63.yaml")))
    cfg["freq"]["n_cg"] = 32
    md = materialise_metadata(cfg)
    cg = md.freq.coarse_freqs()
    mf = make_noise_signal_models(md, orbits_root=root)
    C_ref, _ = compute_reference_C_whitening_coarse(mf, md, md.schema)
    wh = MatrixWhitening.from_C_noise_ref(
        C_ref, cg, np.zeros(int(mf.noise_oms.ndim) + int(mf.noise_tm.ndim)),
        diag_floor=float(md.preprocessing.coherence_diag_floor),
        factorisation="cholesky",
    )
    mcg = make_noise_signal_models_on_grid(md, cg, orbits_root=root)
    blk = build_contraction_block(
        mcg, wh, C_ref, cg, t_obs_seconds=float(md.freq.t_obs_seconds),
        tdi_gen=str(md.tdi_gen), n_sky=16, n_epoch=2,
    )
    assert blk.B.shape[0] == 20, blk.labels

    nrm = np.linalg.norm(blk.B.reshape(20, len(cg), 9), axis=-1)
    assert np.allclose(nrm, 1.0), "entries must be unit Frobenius norm"
    assert np.min(np.abs(blk.B[np.abs(blk.B) > 0])) > 1e-38, "complex64 underflow"

    assert np.all(blk.W > 0.0) and np.all(blk.W <= 1.0 + 1e-12)
    assert np.allclose(blk.W.max(axis=1), 1.0), "weights must be max-normalised"
    nz = blk.W[blk.W > 0]
    assert nz.min() > 1.2e-38, f"weight {nz.min():.3e} underflows float32"
    # the 14 unweighted entries are EXACTLY ones, so they reproduce the
    # unweighted channel bit-for-bit
    assert int(np.sum(np.all(blk.W == 1.0, axis=1))) == 14

    assert np.max(np.abs(blk.grid_extra)) <= 1.0, (
        "a coordinate row must be O(1): it is fed straight into init_conv beside "
        "log10 f and 1/sqrt(N_j)"
    )


# ---------------------------------------------------------------------------
# Hermiticity: a defect gate, not a round-off gate
#
# `B_tilde = L^-1 C L^-H` is a CONGRUENCE and its anti-Hermitian round-off grows
# like cond(L^-1)^2: unwhitened component covariances Hermitian to ~1e-16 come
# out at ~1e-11 on CPU and ~1e-10 on a GPU, which contracts in a different
# order, so a 1e-10 tolerance fails on correct data.
#
# What these pin: the gate still catches a STRUCTURAL defect (which asymmetrises
# at O(1)), it tolerates the congruence's round-off, and what the builder stores
# is exactly Hermitian on any device.
# ---------------------------------------------------------------------------

def test_hermiticity_gate_tolerates_congruence_round_off():
    """1e-9 of asymmetry is round-off through an ill-conditioned whitener, and
    must NOT stop a run: the channel takes `Re tr(B^H S~)` and discards it."""
    from simreturn.data.contractions import ContractionBlock

    blk = _block()
    A = np.zeros_like(blk.B)
    A[0, 0, 0, 1] = 1e-9 * np.max(np.abs(blk.B))     # anti-Hermitian perturbation
    A[0, 0, 1, 0] = -np.conjugate(A[0, 0, 0, 1])
    ContractionBlock(
        B=blk.B + A, W=blk.W, labels=blk.labels, grid_extra=blk.grid_extra,
        grid_extra_labels=blk.grid_extra_labels, freqs=blk.freqs,
    ).check()                                        # must not raise


def test_hermiticity_gate_still_catches_a_structural_defect():
    """A transposed index or a misplaced conjugate asymmetrises at O(1). The
    relaxed tolerance must still be six decades below that."""
    from simreturn.data.contractions import ContractionBlock

    blk = _block()
    B = blk.B.copy()
    # `t t^T` instead of `t t^H`: the defect class this gate exists for. NOTE a
    # plain transpose would NOT do, because the transpose of a Hermitian matrix
    # is its conjugate and is therefore still Hermitian.
    rng = np.random.default_rng(11)
    t = rng.normal(size=(B.shape[1], 3)) + 1j * rng.normal(size=(B.shape[1], 3))
    B[2] = np.einsum("ni,nj->nij", t, t)
    with pytest.raises(ValueError, match="not Hermitian"):
        ContractionBlock(
            B=B, W=blk.W, labels=blk.labels, grid_extra=blk.grid_extra,
            grid_extra_labels=blk.grid_extra_labels, freqs=blk.freqs,
        ).check()


def test_hermitised_is_exact_and_leaves_the_channel_alone():
    from simreturn.data.contractions import ContractionBlock

    blk = _block()
    A = np.zeros_like(blk.B)
    A[0, 0, 0, 1] = 1e-9 * np.max(np.abs(blk.B))
    A[0, 0, 1, 0] = -np.conjugate(A[0, 0, 0, 1])
    raw = ContractionBlock(
        B=blk.B + A, W=blk.W, labels=blk.labels, grid_extra=blk.grid_extra,
        grid_extra_labels=blk.grid_extra_labels, freqs=blk.freqs,
    )
    fixed = raw.hermitised()
    assert np.max(np.abs(fixed.B - np.conjugate(np.swapaxes(fixed.B, -1, -2)))) == 0.0
    # the channel is `Re tr(B^H S~)` on a Hermitian S~, so removing the
    # anti-Hermitian part changes nothing it can see
    rng = np.random.default_rng(3)
    S = rng.normal(size=(blk.B.shape[1], 3, 3)) + 1j * rng.normal(size=(blk.B.shape[1], 3, 3))
    S = S + np.conjugate(np.swapaxes(S, -1, -2))
    ch = lambda M: np.real(np.einsum("enji,nij->en", np.conjugate(M), S))
    assert np.allclose(ch(raw.B), ch(fixed.B), rtol=1e-12, atol=0)
    # and it is a no-op on an already-Hermitian block
    assert np.array_equal(blk.hermitised().B, blk.B)


@pytest.mark.backgrounds
def test_builder_stores_an_exactly_hermitian_block():
    """What lands on disk must be symmetric on EVERY device, not to whatever
    tolerance the producer's GPU happened to deliver."""
    import copy

    import yaml

    from simreturn.cli.common import materialise_metadata
    from simreturn.data.whitening import MatrixWhitening
    from simreturn.simulator.contractions import build_contraction_block
    from simreturn.simulator.templates import (
        compute_reference_C_whitening_coarse, make_noise_signal_models,
        make_noise_signal_models_on_grid,
    )

    root = "tests/fixtures/orbits"
    cfg = copy.deepcopy(yaml.safe_load(open("tests/fixtures/configs/sim/run63.yaml")))
    cfg["freq"]["n_cg"] = 32
    md = materialise_metadata(cfg)
    cg = md.freq.coarse_freqs()
    mf = make_noise_signal_models(md, orbits_root=root)
    C_ref, _ = compute_reference_C_whitening_coarse(mf, md, md.schema)
    wh = MatrixWhitening.from_C_noise_ref(
        C_ref, cg, np.zeros(int(mf.noise_oms.ndim) + int(mf.noise_tm.ndim)),
        diag_floor=float(md.preprocessing.coherence_diag_floor),
        factorisation="cholesky",
    )
    mcg = make_noise_signal_models_on_grid(md, cg, orbits_root=root)
    blk = build_contraction_block(
        mcg, wh, C_ref, cg, t_obs_seconds=float(md.freq.t_obs_seconds),
        tdi_gen=str(md.tdi_gen), n_sky=16, n_epoch=2,
    )
    assert np.max(np.abs(blk.B - np.conjugate(np.swapaxes(blk.B, -1, -2)))) == 0.0
    # hermitisation must not have disturbed the unit-Frobenius normalisation
    nrm = np.linalg.norm(blk.B.reshape(blk.B.shape[0], len(cg), 9), axis=-1)
    assert np.allclose(nrm, 1.0, rtol=1e-12)


# ---------------------------------------------------------------------------
# The (MOSA x beta) matched-filter bank
#
# A glitch model that draws from `mosa_set` = all six MOSAs needs a bank over all
# of them: a single-direction bank (MOSA 12) is the filter for the wrong link 5
# times out of 6.
#
# What these pin: the SELECTION grammar (env-neutral, so it runs in the CPU
# set), and (the load-bearing one) that the DEFAULT is byte-identical to the
# single-MOSA bank existing checkpoints were built with.
# ---------------------------------------------------------------------------

def test_resolve_beta_mosas_grammar():
    from simreturn.data.contractions import resolve_beta_mosas

    avail = (12, 23, 31, 13, 21, 32)
    assert resolve_beta_mosas(12, avail) == (12,)
    assert resolve_beta_mosas([23, 12], avail) == (23, 12), "order follows the spec"
    assert resolve_beta_mosas("all", avail) == avail
    assert resolve_beta_mosas(None, avail) == avail
    assert resolve_beta_mosas([], avail) == ()
    assert resolve_beta_mosas(np.int64(31), avail) == (31,)


@pytest.mark.parametrize(
    "spec, match",
    [
        (99, "never built"),
        ([12, 12], "twice"),
        ("every", "must be 'all'"),
    ],
)
def test_resolve_beta_mosas_refuses(spec, match):
    """A typo in a config must fail loudly. A duplicate is refused rather than
    deduplicated: two bit-identical channels waste an embedder input and make
    the labels ambiguous, and the caller meant something else."""
    from simreturn.data.contractions import resolve_beta_mosas

    with pytest.raises(ValueError, match=match):
        resolve_beta_mosas(spec, (12, 23, 31, 13, 21, 32))


def test_default_beta_mosas_is_still_mosa_12_alone():
    """The DEFAULT must not move. Existing checkpoints were simulated with E = 20
    and `n_input_features` = 35; a changed default would silently make a rebuilt
    sidecar incompatible with them."""
    from simreturn.data.contractions import DEFAULT_BETA_MOSAS, N_BETA_BANK

    assert DEFAULT_BETA_MOSAS == (12,)
    assert N_BETA_BANK == 6


def test_glitch_beta_weights_accepts_an_explicit_grid():
    """`betas` must override `(n_beta, beta_range)` without touching the
    log-spaced path, and must refuse a non-positive decay time (`shapelet_ft`
    is undefined there and would return NaN weights)."""
    pytest.importorskip("jax")
    from simreturn.simulator.contractions import glitch_beta_weights

    f = np.geomspace(3e-5, 2.9e-2, 24)
    t2 = np.ones_like(f)
    W, betas = glitch_beta_weights(f, t2, betas=[2.0, 50.0])
    assert W.shape == (2, 24)
    assert betas == (2.0, 50.0)
    assert np.all(np.isfinite(W)) and np.all(W >= 0.0)
    # the two templates must actually differ, or the "bank" is one channel twice
    assert not np.allclose(W[0] / W[0].max(), W[1] / W[1].max())
    with pytest.raises(ValueError, match="finite and > 0"):
        glitch_beta_weights(f, t2, betas=[0.0])
    with pytest.raises(ValueError, match="empty"):
        glitch_beta_weights(f, t2, betas=[])


@pytest.mark.backgrounds
def test_multi_mosa_bank_extends_the_block_and_leaves_the_default_alone():
    """`beta_mosa="all"` must give 6 x n_beta weighted entries whose DIRECTIONS
    repeat per MOSA and whose WEIGHTS repeat per beta, and the first 14 entries
    (the ones existing checkpoints were trained against) must be
    bit-identical to the default block's."""
    import copy

    import jax
    import yaml

    jax.config.update("jax_enable_x64", True)

    from simreturn.cli.common import materialise_metadata
    from simreturn.data.whitening import MatrixWhitening
    from simreturn.simulator.contractions import build_contraction_block
    from simreturn.simulator.templates import (
        compute_reference_C_whitening_coarse, make_noise_signal_models,
        make_noise_signal_models_on_grid,
    )

    root = "tests/fixtures/orbits"
    cfg = copy.deepcopy(yaml.safe_load(open("tests/fixtures/configs/sim/run63.yaml")))
    cfg["freq"]["n_cg"] = 32
    md = materialise_metadata(cfg)
    cg = md.freq.coarse_freqs()
    mf = make_noise_signal_models(md, orbits_root=root)
    C_ref, _ = compute_reference_C_whitening_coarse(mf, md, md.schema)
    wh = MatrixWhitening.from_C_noise_ref(
        C_ref, cg, np.zeros(int(mf.noise_oms.ndim) + int(mf.noise_tm.ndim)),
        diag_floor=float(md.preprocessing.coherence_diag_floor),
        factorisation="cholesky",
    )
    mcg = make_noise_signal_models_on_grid(md, cg, orbits_root=root)
    common = dict(
        t_obs_seconds=float(md.freq.t_obs_seconds), tdi_gen=str(md.tdi_gen),
        n_sky=16, n_epoch=2,
    )
    base = build_contraction_block(mcg, wh, C_ref, cg, **common)
    wide = build_contraction_block(mcg, wh, C_ref, cg, beta_mosa="all", **common)

    assert base.B.shape[0] == 20 and wide.B.shape[0] == 14 + 6 * 6
    # the shared prefix is what existing trained networks saw
    assert np.array_equal(base.B[:14], wide.B[:14])
    assert np.array_equal(base.W[:14], wide.W[:14])
    assert base.labels[:14] == wide.labels[:14]
    # ... and MOSA 12's own sub-bank is unchanged too, since it comes first
    assert np.array_equal(base.B[14:20], wide.B[14:20])
    assert np.array_equal(base.W[14:20], wide.W[14:20])

    mosas = [int(l.split("_")[1][4:]) for l in wide.labels[14:]]
    assert mosas == [m for m in (12, 23, 31, 13, 21, 32) for _ in range(6)]
    # one DIRECTION per MOSA (the beta rides in the weight, by construction)
    for k in range(6):
        blk6 = wide.B[14 + 6 * k: 20 + 6 * k]
        assert np.array_equal(blk6, np.repeat(blk6[:1], 6, axis=0))
    # and distinct directions ACROSS MOSAs, or the extra channels buy nothing
    dirs = wide.B[14::6].reshape(6, -1)
    for i in range(6):
        for j in range(i + 1, 6):
            assert not np.allclose(dirs[i], dirs[j])
    # the whole widened block must still pass every numerics gate
    nrm = np.linalg.norm(wide.B.reshape(wide.B.shape[0], len(cg), 9), axis=-1)
    assert np.allclose(nrm, 1.0)
    assert np.allclose(wide.W.max(axis=1), 1.0)
    assert wide.W[wide.W > 0].min() > 1.2e-38, "float32 underflow in the weights"


@pytest.mark.backgrounds
def test_beta_mosa_empty_drops_the_bank():
    """`beta_mosa: []` must give the 14-entry block with no glitch bank, which is
    the natural configuration for an arm with no transient injector."""
    import copy

    import jax
    import yaml

    jax.config.update("jax_enable_x64", True)

    from simreturn.cli.common import materialise_metadata
    from simreturn.data.whitening import MatrixWhitening
    from simreturn.simulator.contractions import build_contraction_block
    from simreturn.simulator.templates import (
        compute_reference_C_whitening_coarse, make_noise_signal_models,
        make_noise_signal_models_on_grid,
    )

    root = "tests/fixtures/orbits"
    cfg = copy.deepcopy(yaml.safe_load(open("tests/fixtures/configs/sim/run63.yaml")))
    cfg["freq"]["n_cg"] = 32
    md = materialise_metadata(cfg)
    cg = md.freq.coarse_freqs()
    mf = make_noise_signal_models(md, orbits_root=root)
    C_ref, _ = compute_reference_C_whitening_coarse(mf, md, md.schema)
    wh = MatrixWhitening.from_C_noise_ref(
        C_ref, cg, np.zeros(int(mf.noise_oms.ndim) + int(mf.noise_tm.ndim)),
        diag_floor=float(md.preprocessing.coherence_diag_floor),
        factorisation="cholesky",
    )
    mcg = make_noise_signal_models_on_grid(md, cg, orbits_root=root)
    blk = build_contraction_block(
        mcg, wh, C_ref, cg, beta_mosa=[], t_obs_seconds=float(md.freq.t_obs_seconds),
        tdi_gen=str(md.tdi_gen), n_sky=16, n_epoch=2,
    )
    assert blk.B.shape[0] == 14
    assert not any("glitch" in l for l in blk.labels)


def test_config_path_normalises_beta_mosa():
    """A typo must fail at config parse time, not two hours into a producer run."""
    from simreturn.cli.simulate import _build_sim_run_options

    def _c(**kw):
        return _build_sim_run_options(None, {"enabled": True, **kw}).contractions

    assert _c(beta_mosa=12)["beta_mosa"] == 12
    assert _c(beta_mosa=[12, 23])["beta_mosa"] == (12, 23)
    assert _c(beta_mosa="all")["beta_mosa"] == "all"
    assert _c(betas=[1, 10])["betas"] == (1.0, 10.0)
    with pytest.raises(ValueError, match="must be 'all'"):
        _c(beta_mosa="twelve")
