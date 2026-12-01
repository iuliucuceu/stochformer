"""The README quickstart pair parses into the objects its two CLIs build.

`tests/fixtures/configs/quickstart_{sim,train}.yaml` are the configs the README
runs. This test builds what `cli.simulate` and `cli.train` build from them
(no simulation, no training), so a value or key the code now refuses, or a
schema change, fails here instead of in a reader's first run. The parsers read
keys with `.get`, so a key the code no longer reads is ignored, not caught.

Config parsing only (no Haiku, no backgrounds); runs in either env.
"""

from __future__ import annotations

import os
import pathlib

os.environ.setdefault("JAX_PLATFORMS", "cpu")

_CFGDIR = pathlib.Path(__file__).resolve().parent / "fixtures" / "configs"


def _load(name: str) -> dict:
    from simreturn.cli.common import load_yaml

    return load_yaml(str(_CFGDIR / name))


def test_quickstart_sim_materialises():
    from simreturn.cli.common import materialise_metadata

    md = materialise_metadata(_load("quickstart_sim.yaml"))
    # noise (a_oms, a_tm) + galaxy (3) + SGWB (2)
    assert md.schema.theta_dim == 7
    assert md.channels == "AET"
    assert md.noise.kind == "analytic"


def test_quickstart_train_builds_and_matches_the_sim():
    from simreturn.cli.diagnostics import parse_diagnostics_config
    from simreturn.cli.train import _build_train_config
    from simreturn.training.probes import parse_probes_config

    sim = _load("quickstart_sim.yaml")
    cfg = _load("quickstart_train.yaml")
    tcfg = _build_train_config(cfg)
    parse_probes_config(cfg["training"].get("probes"))
    parse_diagnostics_config(cfg["training"].get("diagnostics"))
    # The trainer reads the dataset the sim config writes.
    assert tcfg.data_root == sim["data_root"]
    assert tcfg.embedder_cls_name == "FreqSeriesEmbedder"
    assert tcfg.embedder_kwargs["in_channels"] == 1
