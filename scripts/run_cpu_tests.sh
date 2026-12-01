#!/usr/bin/env bash
# Default CPU test sweep: the light and moderate tests.
# Runs in the frozen simformer_gw_sgwb env and DESELECTS the @pytest.mark.gpu
# (heavy/OOM) and @pytest.mark.backgrounds (need the backgrounds env) tests.
# Pass extra pytest args via "$@" (e.g. a specific file, -k, -x).
#
#   scripts/run_cpu_tests.sh
#   scripts/run_cpu_tests.sh tests/test_fm_dual_objectives.py -q
#
# Interpreter: $SIMRETURN_SIMFORMER_PY, else `python` on PATH.
set -euo pipefail
ENV_PY="${SIMRETURN_SIMFORMER_PY:-python}"
cd "$(dirname "$0")/.."
JAX_PLATFORMS=cpu "$ENV_PY" -m pytest -m "not gpu and not backgrounds" -p no:warnings "$@"
