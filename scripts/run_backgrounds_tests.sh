#!/usr/bin/env bash
# Tests that need the `backgrounds` conda env (physics models / eryn / dynesty):
# @pytest.mark.backgrounds. NOT runnable in the frozen simformer_gw_sgwb env (no
# `backgrounds` package). Pass extra pytest args via "$@".
#
#   scripts/run_backgrounds_tests.sh
#
# Interpreter: $SIMRETURN_BACKGROUNDS_PY, else `python` on PATH.
set -euo pipefail
ENV_PY="${SIMRETURN_BACKGROUNDS_PY:-python}"
cd "$(dirname "$0")/.."
# JAX_ENABLE_X64 is REQUIRED here, not a nicety. backgrounds' jit'd PSDs sit
# around 1e-40 and underflow in float32 (`psd_hertz/central_freq^2` lands in the
# denormal range), and the modules that need it raise rather than return
# garbage. Some files (test_online_producer.py among them) enable x64 inside
# individual tests, and conftest's `_isolate_jax_x64` fixture restores the flag
# afterwards, so without this line whether a file passes depends on which test
# ran before it.
JAX_ENABLE_X64=True "$ENV_PY" -m pytest -m backgrounds -p no:warnings "$@"
