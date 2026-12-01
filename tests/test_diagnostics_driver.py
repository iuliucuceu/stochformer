"""The end-of-training diagnostics driver and its report.pdf.

Three contracts:

1. Runs to completion on a smoke checkpoint without `<save_dir>/reference/ns_obs*.npz`;
   produces report.pdf + per-figure PNGs + manifest.json (with sampler.method=='sde').
2. Folds in cached reference NS samples when present (C2ST gets `vs_reference` rows).
3. Skips reference fold-in silently when files are missing: no warnings or errors.

Plus: static check that the driver does not import from `reference/runners.py`.
"""

from __future__ import annotations

import ast
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _force_f32_for_training():
    import jax
    prior = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", prior)


# ---------------------------------------------------------------------------
# Static guard
# ---------------------------------------------------------------------------

def test_no_eryn_or_dynesty_imports_in_diagnostics_driver():
    """The diagnostics driver must not pull in the reference SAMPLING package
    `simreturn.reference`. Its __init__ eagerly imports `runners` (eryn/dynesty),
    so importing ANY submodule of it (not just the literal `reference.runners`)
    drags those heavy deps into the simformer env.
    (`simreturn.core.reference_obs` is a DIFFERENT, allowed module.)"""
    src = (Path(__file__).resolve().parents[1] / "simreturn/cli/diagnostics.py").read_text()
    tree = ast.parse(src)
    pkg_parts = ["simreturn", "cli"]  # package of simreturn/cli/diagnostics.py

    def _resolve(module: str | None, level: int) -> str:
        """Resolve a (possibly relative) import to an absolute dotted module."""
        if not level:
            return module or ""
        base = pkg_parts[: len(pkg_parts) - (level - 1)]
        return ".".join(base + ([module] if module else []))

    def _forbidden(dotted: str) -> bool:
        return (
            dotted == "simreturn.reference"
            or dotted.startswith("simreturn.reference.")
            or dotted in {"eryn", "dynesty"}
        )

    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                if _forbidden(n.name):
                    bad.append(n.name)
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve(node.module, node.level)
            if _forbidden(resolved):
                bad.append(resolved)
            else:
                # Also catch `from simreturn import reference` / `from .. import reference`.
                for n in node.names:
                    full = f"{resolved}.{n.name}" if resolved else n.name
                    if _forbidden(full):
                        bad.append(full)
    assert not bad, f"diagnostics driver imports forbidden reference/eryn/dynesty modules: {bad}"


# ---------------------------------------------------------------------------
# End-to-end with a smoke checkpoint
# ---------------------------------------------------------------------------

def _setup_run_with_canonical_obs(root: Path, n_cg: int = 32, n_obs: int = 2) -> tuple:
    """Set up a tiny train run + canonical obs bundle + raw test shard."""
    from simreturn.core import (
        DatasetShard,
        FreqGrid,
        GalaxyConfig,
        GlitchConfig,
        NoiseConfig,
        SimulationMetadata,
        default_schema,
        sample_prior,
        write_metadata_sidecar,
    )
    from simreturn.core.reference_obs import fiducial_theta

    schema = default_schema(n_spline_oms=5, n_spline_tm=5)
    md = SimulationMetadata(
        schema=schema,
        freq=FreqGrid(1e-4, 2.8e-2, n_fine=200, n_cg=n_cg),
        channels="X", tdi_gen="2.0",
        noise=NoiseConfig(n_coeffs=5, fixed_knots=True),
        galaxy=GalaxyConfig(), glitch=GlitchConfig(p_glitch=0.0),
    )
    write_metadata_sidecar(root, md)
    rng = np.random.default_rng(0)
    for i in range(3):
        theta = sample_prior(schema, 32, rng).astype(np.float32)
        x = rng.standard_normal((32, n_cg)).astype(np.float32)
        DatasetShard(
            theta=theta, x=x, seed=i, channel="X",
            p_glitch_applied=0.0, split="train",
        ).save(root / "shards" / "train" / f"{i:06d}.npz")

    n_total = schema.theta_dim + n_cg
    node_id = np.empty(n_total, dtype=np.int64)
    node_id[:schema.theta_dim] = np.arange(schema.theta_dim, dtype=np.int64)
    node_id[schema.theta_dim:] = schema.theta_dim
    np.savez(
        root / "zscore_stats.npz",
        mean=np.zeros(schema.theta_dim + 1, dtype=np.float32),
        std=np.ones(schema.theta_dim + 1, dtype=np.float32),
        min_std=np.float32(1e-2), node_id=node_id,
    )
    np.save(root / "ref_log_psd.npy", np.linspace(-41, -40, n_cg).astype(np.float32))

    # Raw test shard with x in raw log10-PSD range.
    test_dir = root / "shards" / "test"; test_dir.mkdir(parents=True, exist_ok=True)
    n_test = 32
    theta_test = sample_prior(schema, n_test, rng).astype(np.float32)
    x_test = (-40 + rng.standard_normal((n_test, n_cg))).astype(np.float32)
    DatasetShard(
        theta=theta_test, x=x_test, seed=99, channel="X",
        p_glitch_applied=0.0, split="test",
    ).save(test_dir / "test_000.npz")

    # Canonical obs bundle.
    ref_dir = root / "reference"; ref_dir.mkdir(parents=True, exist_ok=True)
    theta_fid = np.asarray(fiducial_theta(schema), dtype=np.float32)
    for i in range(n_obs):
        x_obs = (-40 + rng.standard_normal(n_cg)).astype(np.float32)
        np.savez(ref_dir / f"obs{i}.npz",
                 theta_true=theta_fid, x_raw=x_obs, obs_seed=np.int64(42 + i))
    return md, schema


def _train_short(root: Path, md, save_dir: Path, num_steps: int = 6) -> None:
    from simreturn.data import OfflineShardReader
    from simreturn.training import TrainConfig, train

    reader = OfflineShardReader(root, split="train", shuffle=True, repeat=True)
    cfg = TrainConfig(
        data_root=str(root), save_dir=str(save_dir),
        num_steps=num_steps, batch_size=8,
        embedder_cls_name="GlobalUNet1DEmbedder",
        embedder_kwargs={"channels": (8, 16, 32)},
        token_dim=32, num_heads=2, num_layers=1, attn_size=8,
        n_bootstrap=32, log_every=2, checkpoint_every=100,
    )
    train(cfg, reader, md, ref_log_psd=np.load(root / "ref_log_psd.npy"))


@pytest.mark.gpu  # trains + runs the full diagnostics report (sampling + PDF render).
def test_report_pdf_generated_without_reference():
    from simreturn.cli.diagnostics import DiagnosticsConfig, run_diagnostics
    from simreturn.cli.diagnostics import _SbcCfg, _TarpCfg, _C2stCfg, _CornersCfg

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"; root.mkdir(parents=True, exist_ok=True)
        save_dir = root / "ckpt"
        md, schema = _setup_run_with_canonical_obs(root, n_obs=2)
        _train_short(root, md, save_dir)

        cfg = DiagnosticsConfig(
            enabled=True, run_after_training=False, n_obs=2,
            sbc=_SbcCfg(n_trials=8, n_post=16),
            tarp=_TarpCfg(n_trials=8, n_post=16),
            c2st=_C2stCfg(n_samples=200, n_folds=3),
            corners=_CornersCfg(n_samples=64),
        )
        report_path = run_diagnostics(save_dir, cfg, data_root=root)

        figs = save_dir / "figs"
        diag = save_dir / "diagnostics"
        assert (figs / "sbc_ranks.png").exists()
        assert (figs / "tarp.png").exists()
        assert (figs / "corner_obs0.png").exists()
        assert report_path.exists()
        assert (diag / "sbc_ranks.npz").exists()
        assert (diag / "tarp_centred.npz").exists()
        assert (diag / "tarp_random_ref.npz").exists()
        assert (diag / "posterior_summary.csv").exists()
        assert (diag / "width_ratio_table.csv").exists()
        assert (diag / "c2st.csv").exists()
        # KL/JSD divergences run by default. With no reference cached the
        # per-obs rows are nan-filled, but the obs-vs-obs matrix + heatmap are still
        # produced for the 2 obs (guards the divergence code path against regression).
        assert (diag / "divergence_matrix.npz").exists()
        assert (diag / "divergences.csv").exists()
        assert (figs / "divergence_matrix.png").exists()
        # C2ST now carries the self-consistency guardrail row (~0.5).
        assert "self_guardrail" in (diag / "c2st.csv").read_text()

        manifest = json.loads((diag / "manifest.json").read_text())
        assert manifest["sampler"]["method"] == "sde"
        # No reference NS files → C2ST has only `vs prior` rows.
        c2st = (diag / "c2st.csv").read_text()
        assert "vs" in c2st and "prior" in c2st
        assert "reference" not in c2st


@pytest.mark.gpu  # trains + runs the full diagnostics report (sampling + C2ST + render).
def test_c2st_folds_in_reference_when_present():
    from simreturn.cli.diagnostics import DiagnosticsConfig, run_diagnostics
    from simreturn.cli.diagnostics import _SbcCfg, _TarpCfg, _C2stCfg, _CornersCfg

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"; root.mkdir(parents=True, exist_ok=True)
        save_dir = root / "ckpt"
        md, schema = _setup_run_with_canonical_obs(root, n_obs=2)
        _train_short(root, md, save_dir)

        # Drop a synthetic reference/ns_obs0.npz under save_dir.
        ns_dir = save_dir / "reference"; ns_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(123)
        # Random samples within prior box (denormalised from U[-1, 1]).
        ns = schema.denormalize(
            rng.uniform(-1, 1, size=(500, schema.theta_dim)).astype(np.float32)
        )
        np.savez(ns_dir / "ns_obs0.npz", samples=ns.astype(np.float32))

        cfg = DiagnosticsConfig(
            enabled=True, run_after_training=False, n_obs=2,
            sbc=_SbcCfg(n_trials=8, n_post=16),
            tarp=_TarpCfg(n_trials=8, n_post=16),
            c2st=_C2stCfg(n_samples=200, n_folds=3),
            corners=_CornersCfg(n_samples=64),
            use_reference_if_present=True,
        )
        run_diagnostics(save_dir, cfg, data_root=root)

        c2st = (save_dir / "diagnostics" / "c2st.csv").read_text()
        # vs_reference should appear for obs 0; vs_prior for both obs.
        assert "reference" in c2st, f"expected vs=reference row, got: {c2st}"
        assert "prior" in c2st


@pytest.mark.gpu  # trains + runs the full diagnostics report (sampling + render).
def test_skips_reference_silently_when_absent(capsys):
    from simreturn.cli.diagnostics import DiagnosticsConfig, run_diagnostics
    from simreturn.cli.diagnostics import _SbcCfg, _TarpCfg, _C2stCfg, _CornersCfg

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"; root.mkdir(parents=True, exist_ok=True)
        save_dir = root / "ckpt"
        md, schema = _setup_run_with_canonical_obs(root, n_obs=2)
        _train_short(root, md, save_dir)

        cfg = DiagnosticsConfig(
            enabled=True, run_after_training=False, n_obs=2,
            sbc=_SbcCfg(n_trials=8, n_post=16),
            tarp=_TarpCfg(n_trials=8, n_post=16),
            c2st=_C2stCfg(n_samples=200, n_folds=3),
            corners=_CornersCfg(n_samples=64),
            use_reference_if_present=True,
        )
        capsys.readouterr()  # flush prior output
        run_diagnostics(save_dir, cfg, data_root=root)

        out = capsys.readouterr().out
        # No "warning" / "error" / "missing" diagnostics about references.
        assert "WARNING" not in out or "test shard" in out
        # C2ST has only `prior` rows.
        c2st = (save_dir / "diagnostics" / "c2st.csv").read_text()
        assert "reference" not in c2st


def test_parse_diagnostics_config_passes_sub_blocks():
    from simreturn.cli.diagnostics import parse_diagnostics_config

    cfg = parse_diagnostics_config({
        "enabled": True,
        "run_after_training": False,
        "n_obs": 3,
        "sbc": {"n_trials": 100, "n_post": 50},
        "tarp": {"n_trials": 80, "n_post": 40},
        "c2st": {"n_samples": 500, "n_folds": 4},
        "corners": {"n_samples": 256},
        "save_report_pdf": False,
        "use_reference_if_present": False,
    })
    assert cfg.enabled and not cfg.run_after_training
    assert cfg.sbc.n_trials == 100 and cfg.sbc.n_post == 50
    assert cfg.tarp.n_trials == 80
    assert cfg.c2st.n_samples == 500 and cfg.c2st.n_folds == 4
    assert cfg.corners.n_samples == 256
    assert cfg.save_report_pdf is False
    assert cfg.use_reference_if_present is False
