#!/usr/bin/env bash
# Heavy / memory-hungry tests (@pytest.mark.gpu): full-size nets, multi-train,
# PDF rendering: they OOM or take minutes on the shared CPU box. Run on a GPU
# node (more RAM + the GPU), in the simformer_gw_sgwb env. Pass extra args via "$@".
#
#   srun --gres=gpu:1 --mem=64G --pty bash -lc 'cd <repo> && scripts/run_gpu_tests.sh'
#
# Interpreter: $SIMRETURN_SIMFORMER_PY, else `python` on PATH.
#
# JAX_PLATFORMS=cuda is set EXPLICITLY (this is the point of the GPU runner). The
# heavy test modules do `os.environ.setdefault("JAX_PLATFORMS","cpu")` at import so
# the CPU sweep stays on CPU; leaving it UNSET here would let that default win and
# silently run these on CPU JAX, which then accumulates HOST RAM across the heavy
# tests in one process until the OOM killer fires.
# Forcing cuda puts them on the GPU (a 95 GB H100 dwarfs the tiny models, so there
# is no accumulation problem), and is also faster. XLA preallocation is off so a
# run piggybacked on a shared GPU node does not grab the whole card from a
# concurrent training job. (Requires a visible GPU; it errors loudly otherwise,
# intended, since this is the GPU runner.)
set -euo pipefail
ENV_PY="${SIMRETURN_SIMFORMER_PY:-python}"
cd "$(dirname "$0")/.."
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$ENV_PY" -m pytest -m gpu -p no:warnings "$@"
