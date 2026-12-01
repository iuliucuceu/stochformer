"""Regression: `materialise_metadata` must honour preprocessing.zscore_kind.

A field dropped in `cli/common.py:materialise_metadata` makes every run use
'moment' z-scoring even when its YAML requests 'robust'. The simulator reads
`metadata.preprocessing.zscore_kind` (offline_writer.py ->
ZScore.from_data(kind=...)), so a dropped field changes the actual data.

Array-only (no Haiku); runs in either env.
"""

from __future__ import annotations

import os
import pathlib

os.environ.setdefault("JAX_PLATFORMS", "cpu")

_CFGDIR = pathlib.Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "configs" / "sim"


def test_materialise_metadata_honours_zscore_kind_robust():
    from simreturn.cli.common import load_yaml, materialise_metadata

    for name in ("run29_glitch_explicit", "run30_cosmo", "run25_glitch"):
        md = materialise_metadata(load_yaml(str(_CFGDIR / f"{name}.yaml")))
        assert md.preprocessing.zscore_kind == "robust", (
            f"{name}: expected robust, got {md.preprocessing.zscore_kind!r}"
        )


def test_materialise_metadata_zscore_kind_defaults_moment():
    """A config that does not set zscore_kind keeps the historical 'moment'."""
    from simreturn.cli.common import load_yaml, materialise_metadata

    md = materialise_metadata(load_yaml(str(_CFGDIR / "run23.yaml")))
    assert md.preprocessing.zscore_kind == "moment"


def test_materialise_metadata_zscore_kind_override():
    from simreturn.cli.common import load_yaml, materialise_metadata

    cfg = load_yaml(str(_CFGDIR / "run29_glitch_explicit.yaml"))
    cfg.setdefault("preprocessing", {})["zscore_kind"] = "moment"
    md = materialise_metadata(cfg)
    assert md.preprocessing.zscore_kind == "moment"
