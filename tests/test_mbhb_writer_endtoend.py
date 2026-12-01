"""Offline-writer end-to-end with the MBHB enabled: the only test of the whole chain.

Everything else tests a stage. This one runs `generate_and_save_dataset` twice on a
small but PHYSICALLY REAL config (production `t_obs`, so the derived mass box and the
Fourier grid are the production ones; only `n_cg` and the sample count are shrunk) and
checks that the transient actually survives all the way into the shards and the obs
bundle.

Why clean rows are NOT bit-identical between the two runs, and should not be: the
z-score statistics are GLOBAL, so the MBHB-on bootstrap sees contaminated samples,
produces different robust mean/std, and every row shifts by that affine amount. The
discriminating checks are therefore (a) a large separation in typical |dx| between
active and clean rows, and (b) the z-score scale itself having moved, which proves
the bootstrap pass saw the transient at all.
"""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds

os.environ.setdefault("JAX_PLATFORMS", "cpu")

T_OBS = 1.0e6
N_CG = 32
N_SAMPLES = 16
SHARD = 8
N_BOOT = 8


def _cfg(with_mbhb: bool) -> dict:
    from simreturn.cli.common import load_yaml

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = copy.deepcopy(
        load_yaml(os.path.join(here, "tests/fixtures/configs/sim/run46_mbhb.yaml"))
    )
    cfg["n_samples"] = N_SAMPLES
    cfg["shard_size"] = SHARD
    cfg["sim_chunk_size"] = SHARD
    cfg["freq"]["n_cg"] = N_CG
    cfg["preprocessing"]["n_bootstrap"] = N_BOOT
    cfg["checks"] = {"enabled": False}
    cfg["eryn"] = {"enabled": False}
    if with_mbhb:
        # sub_chunk_size must be a multiple of shape_quantum (the guard against the
        # 52x recompile trap), so shrink BOTH for the smoke rather than disabling it:
        # this also exercises the quantisation plumbing.
        cfg["mbhb"]["sub_chunk_size"] = 8
        cfg["mbhb"]["shape_quantum"] = 8
        # ~50% occupancy so a 16-sample run sees both classes
        cfg["mbhb"]["rate_hz"] = float(-np.log(0.5) / T_OBS)
    else:
        cfg["mbhb"] = {"family": None, "rate_hz": 0.0}
    return cfg


def _run(root, with_mbhb: bool):
    import jax

    jax.config.update("jax_enable_x64", True)

    from simreturn.cli.common import materialise_metadata
    from simreturn.simulator.offline_writer import (
        SimRunOptions, TestShardsConfig, generate_and_save_dataset,
    )

    md = materialise_metadata(_cfg(with_mbhb))
    generate_and_save_dataset(
        root=root, metadata=md, n_samples=N_SAMPLES, split="train",
        shard_size=SHARD, seed=0,
        orbits_root=str(root.parent / "orbits"),
        sim_chunk_size=SHARD,
        opts=SimRunOptions(print_jit_compile_time=False, print_chunk_memory=False,
                           free_disk_check=False),
        test_shards_cfg=TestShardsConfig(
            enabled=True, n_samples=4, n_hardcoded=2, n_prior_draws=2,
            glitch_on_prior_draws=False, mbhb_on_prior_draws=True,
        ),
    )
    return md


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("mbhb_e2e")
    on, off = base / "on", base / "off"
    on.mkdir()
    off.mkdir()
    md = _run(on, True)
    _run(off, False)
    return on, off, md


def _load_all(root):
    from simreturn.core.contracts import DatasetShard

    paths = sorted((root / "shards" / "train").glob("*.npz"))
    assert paths, f"no shards written to {root}"
    return [DatasetShard.load(str(p)) for p in paths]


def test_shards_carry_wellformed_mbhb_metadata(runs):
    on, off, _ = runs
    for sa in _load_all(on):
        assert sa.mbhb_mask is not None and sa.mbhb_params is not None
        n = sa.x.shape[0]
        assert sa.mbhb_mask.shape == (n, 1)
        assert sa.mbhb_params.shape == (n, 1, 11)
        assert sa.mbhb_mask.dtype == np.bool_
        assert sa.mbhb_params.dtype == np.float32
        # inactive slots are zero-padded; the mask is the ground truth
        inactive = ~sa.mbhb_mask[:, 0]
        assert np.all(sa.mbhb_params[inactive] == 0)
    for sb in _load_all(off):
        assert sb.mbhb_mask is None and sb.mbhb_params is None


def test_mbhb_does_not_perturb_the_theta_stream(runs):
    """Enabling the MBHB must not consume from the theta RNG."""
    on, off, _ = runs
    ta = np.concatenate([s.theta for s in _load_all(on)])
    tb = np.concatenate([s.theta for s in _load_all(off)])
    assert np.array_equal(ta, tb)


def test_injected_transient_reaches_the_periodogram(runs):
    on, off, md = runs
    sa, sb = _load_all(on), _load_all(off)
    mask = np.concatenate([s.mbhb_mask[:, 0] for s in sa])
    if not (mask.any() and not mask.all()):
        pytest.skip(f"smoke drew {mask.sum()}/{mask.size} active; need both classes")
    x_on = np.concatenate([s.x for s in sa])
    x_off = np.concatenate([s.x for s in sb])
    d = np.abs(x_on - x_off).reshape(x_on.shape[0], -1).max(axis=1)
    m_act = float(np.median(d[mask]))
    m_cln = float(np.median(d[~mask]))
    assert m_act > 5.0 * m_cln, (
        f"active rows barely differ from clean ones (median {m_act:.3e} vs "
        f"{m_cln:.3e}): delta_z may not be reaching the periodogram"
    )


def test_bootstrap_pass_saw_the_mbhb(runs):
    """The robust z-score scale must move: it is estimated on MBHB-mixed data.

    If the bootstrap silently ran
    MBHB-free while the shards were contaminated, the training data's transient
    bands would be scaled by statistics that never saw a transient.
    """
    on, off, _ = runs
    za = np.load(on / "zscore_stats.npz")
    zb = np.load(off / "zscore_stats.npz")
    rel = np.abs(za["std"] - zb["std"]) / np.maximum(zb["std"], 1e-30)
    assert rel.max() > 1e-3, "MBHB-on bootstrap produced the clean z-score scale"


def test_obs_bundle_keeps_hardcoded_fiducials_clean(runs):
    """Policy: fiducials MBHB-free (valid eryn reference), prior draws exposed."""
    on, _, _ = runs
    files = sorted((on / "reference").glob("obs*.npz"), key=lambda p: int(p.stem[3:]))
    assert len(files) == 4
    flags = []
    for f in files:
        z = np.load(f)
        assert "mbhb_active" in z
        assert z["mbhb_params"].shape == (1, 11)
        assert z["mbhb_mask"].shape == (1,)
        flags.append(bool(z["mbhb_active"]))
    assert not any(flags[:2]), "hardcoded fiducials must stay MBHB-free"


def test_test_shard_carries_mbhb_fields(runs):
    from simreturn.core.contracts import DatasetShard

    on, _, _ = runs
    ts = DatasetShard.load(str(on / "shards" / "test" / "test_000.npz"))
    assert ts.mbhb_mask is not None
    assert ts.mbhb_params.shape == (ts.x.shape[0], 1, 11)


def test_drawn_parameters_are_inside_their_priors(runs):
    from simreturn.simulator.mbhb import MBHBPriors
    from simreturn.simulator.mbhb_waveform import P

    on, _, md = runs
    pr = np.concatenate([s.mbhb_params for s in _load_all(on)])
    mask = np.concatenate([s.mbhb_mask[:, 0] for s in _load_all(on)])
    if not mask.any():
        pytest.skip("no active MBHB in this draw")
    act = pr[mask][:, 0, :].astype(np.float64)
    pri = MBHBPriors.from_dict(md.mbhb.prior).resolved()
    for name, spec in pri.items():
        if name == "t_merger":
            continue
        col = act[:, P[name]]
        if spec.is_fixed:
            assert np.allclose(col, spec.fixed, atol=1e-5)
        else:
            assert col.min() >= spec.low - 1e-4
            assert col.max() <= spec.high + 1e-4
    tm = act[:, P["t_merger"]]
    assert np.all(tm > 0.0) and np.all(tm < md.freq.t_obs_seconds)
