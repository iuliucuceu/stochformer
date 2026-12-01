"""Shared pytest fixtures for stochformer.

x64 ISOLATION. Several physics tests enable
`jax_enable_x64=True` (the backgrounds PSDs underflow in float32). In the
single-process run that global flag LEAKS into later tests, so the simformer's
Haiku conv embedders then receive float64 input against float32 params and fail
with `lax.conv_general_dilated requires arguments to have the same dtypes, got
float64, float32`. This autouse fixture snapshots the flag before each test and
restores it after, so no test's x64 change leaks into the next. (The x64-enabling
tests set the flag inside their own body, so they are unaffected; only the leak is
removed.)
"""

import pytest


@pytest.fixture(autouse=True)
def _isolate_jax_x64():
    import jax
    pre = jax.config.read("jax_enable_x64")
    yield
    if jax.config.read("jax_enable_x64") != pre:
        jax.config.update("jax_enable_x64", pre)


# ---------------------------------------------------------------------------
# Cross-env collection. The suite spans two conda envs: `simformer_gw_sgwb` (the
# frozen network env: haiku, probjax) and `backgrounds` (the physics env: eryn,
# dynesty, the LISA response). A handful of test modules import a network
# dependency at MODULE level, so in the `backgrounds` env they raise
# ModuleNotFoundError during COLLECTION, which aborts the whole run before a
# single test executes ("Interrupted: N errors during collection") and leaves
# `scripts/run_backgrounds_tests.sh` unusable.
#
# Those modules hold no `backgrounds`-marked tests, so not collecting them in an
# env that cannot import them is correct rather than a workaround. This is
# deliberately keyed on the DEPENDENCY being absent, not on the mark being
# selected: in the simformer env every one of these still collects and runs, so
# nothing is silently skipped where it could have run.
_ENV_ONLY_MODULES = {
    "test_embedding.py": "haiku",
    "test_probjax_cfm_edit.py": "probjax",
}

collect_ignore = []
for _mod, _dep in _ENV_ONLY_MODULES.items():
    try:
        __import__(_dep)
    except ImportError:
        collect_ignore.append(_mod)
