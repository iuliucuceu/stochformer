"""Skip switches on the end-of-training diagnostics driver.

One smoke contract (the CPU-cheap parse/sort tests live in
tests/test_obs_numeric_sort.py): with `sbc.enabled=false`,
`c2st.vs_reference=false` and `divergences.enabled=false` the driver

  - does NOT recompute SBC and reuses an existing diagnostics/sbc_ranks.npz
    (byte-identical afterwards) for the report page;
  - still runs TARP (both variants) + posterior_summary/width tables;
  - keeps the reference-free C2ST rows (self-guardrail, vs prior) and the
    MCMC/NS corner OVERLAY, but emits no vs=reference row;
  - emits no divergences.csv / divergence_matrix.npz (no NaN placeholders);
  - records the skips in manifest.json.

Reuses the smoke-run builders from tests/test_diagnostics_driver.py.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tests.test_diagnostics_driver import (  # noqa: E402
    _setup_run_with_canonical_obs,
    _train_short,
)


@pytest.fixture(autouse=True)
def _force_f32_for_training():
    import jax
    prior = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", prior)


@pytest.mark.gpu  # trains + runs the diagnostics driver (sampling + PDF render).
def test_skip_switches_drop_reference_tests_but_keep_overlays_and_tarp():
    from simreturn.cli.diagnostics import (
        DiagnosticsConfig, _C2stCfg, _CornersCfg, _DivCfg, _SbcCfg, _TarpCfg,
        run_diagnostics,
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"; root.mkdir(parents=True, exist_ok=True)
        save_dir = root / "ckpt"
        md, schema = _setup_run_with_canonical_obs(root, n_obs=2)
        _train_short(root, md, save_dir)

        # A cached reference posterior for obs0: the corner overlay must still
        # fold it in even though the C2ST-vs-reference row is disabled.
        ns_dir = save_dir / "reference"; ns_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(123)
        ns = schema.denormalize(
            rng.uniform(-1, 1, size=(500, schema.theta_dim)).astype(np.float32)
        )
        np.savez(ns_dir / "ns_obs0.npz", samples=ns.astype(np.float32))

        # Pre-existing SBC ranks (written by an earlier, interrupted job).
        diag_dir = save_dir / "diagnostics"; diag_dir.mkdir(parents=True, exist_ok=True)
        ranks_prev = rng.integers(0, 17, size=(8, schema.theta_dim)).astype(np.int64)
        np.savez(diag_dir / "sbc_ranks.npz", ranks=ranks_prev,
                 ks_pvalues=np.full(schema.theta_dim, 0.5),
                 param_names=np.array(list(schema.names)), n_post=16)

        cfg = DiagnosticsConfig(
            enabled=True, run_after_training=False, n_obs=2,
            sbc=_SbcCfg(enabled=False, n_trials=8, n_post=16),
            tarp=_TarpCfg(n_trials=8, n_post=16),
            c2st=_C2stCfg(n_samples=200, n_folds=3, vs_reference=False),
            corners=_CornersCfg(n_samples=64),
            divergences=_DivCfg(enabled=False),
            use_reference_if_present=True,
        )
        report_path = run_diagnostics(save_dir, cfg, data_root=root)

        figs = save_dir / "figs"
        # TARP + reference-free tables still produced; report composes.
        assert (diag_dir / "tarp_centred.npz").exists()
        assert (diag_dir / "tarp_random_ref.npz").exists()
        assert (figs / "tarp.png").exists()
        assert (diag_dir / "posterior_summary.csv").exists()
        assert (diag_dir / "width_ratio_table.csv").exists()
        assert (figs / "corner_obs0.png").exists()
        assert report_path.exists()

        # SBC untouched: no recomputation, prior ranks byte-identical.
        with np.load(diag_dir / "sbc_ranks.npz", allow_pickle=False) as npz:
            assert np.array_equal(np.asarray(npz["ranks"]), ranks_prev)
        assert not (figs / "sbc_ranks.png").exists()

        # Reference sample tests cleanly omitted: no rows, no NaN placeholders.
        c2st = (diag_dir / "c2st.csv").read_text()
        assert "self_guardrail" in c2st and "prior" in c2st
        assert "reference" not in c2st
        assert not (diag_dir / "divergences.csv").exists()
        assert not (diag_dir / "divergence_matrix.npz").exists()

        manifest = json.loads((diag_dir / "manifest.json").read_text())
        assert manifest["sbc_enabled"] is False
        assert manifest["tarp_enabled"] is True
        assert manifest["c2st_vs_reference"] is False
        assert manifest["divergences_enabled"] is False
        # `lc2st` is in the set: L-C2ST defaults ON and rides on the SBC pass's
        # draws. With `sbc.enabled=False` there are no draws, and the contract is
        # to SKIP rather than fall back to sampling `n_cal` (2048) fresh q-draws,
        # which would cost more than the whole rest of the suite and would make an
        # SBC-disabled run SLOWER than an SBC-enabled one.
        assert set(manifest["skipped"]) == {
            "sbc", "c2st_vs_reference", "divergences", "lc2st"}
        # and it must have skipped WITHOUT doing the expensive thing
        assert not (diag_dir / "lc2st.csv").exists()
        assert not list(diag_dir.glob("lc2st_obs*.npz"))
