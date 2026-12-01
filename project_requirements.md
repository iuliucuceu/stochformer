# stochformer

Design charter of this repository. The importable package is `simreturn`.

## Aim

Simulation-based inference for LISA's stochastic components (instrument noise, galactic
foreground, SGWB) in the presence of transients (glitches, MBHBs) and non-stationarity (noise
blocks, data gaps), with the simformer trained by diffusion (DSM) or flow matching. The repo is
a modular playground: simulator, embeddings, objectives and checks each extend without touching
the others.

## Core requirements

1. Simulate LISA data, train the simformer on it (online or offline), sample posteriors.
2. Check both sides: physics checks on the simulator, likelihood-based reference posteriors, SBI
   calibration of the network (SBC, TARP, coverage), and checks during training.
3. Simulator and inference stay independent: they meet only through metadata and data on disk.
4. One modular chain, each stage replaceable: simulation, data, embedding, model, training,
   checks.
5. Every run is reproducible from its YAML config and runs on a cluster through slurm.

## Invariants

- **Two environments, never one interpreter.** The simformer env is frozen (Python 3.10, JAX
  0.4.23, NumPy 1.26, dm-haiku 0.0.11); the `backgrounds` env evolves (Python >= 3.12). Data
  crosses between them only as files. Only `simulator/` and `reference/` import `backgrounds`;
  `core/` and `data/` run in both. One package, installed per env through extras.
- **Self-describing artifacts.** `ParameterSchema` (`core/parameters.py`) and the contracts in
  `core/contracts.py` define what crosses the boundary; every dataset and checkpoint carries the
  metadata that says what its theta and x mean.
- **Hot and cold paths.** Anything called every training step is jitted JAX, with host work kept
  outside the jitted step; setup, checkpoints and checks are NumPy, batched for memory.
- **Configs and additive extension.** Runs are YAML presets in `simreturn/configs/`. A new
  feature is a new module plus a config switch, and old configs must keep running.

## Hard rules

- **Relative regularisers.** Any eps, floor or jitter on a quantity that reaches the data
  (covariances, Cholesky factors, periodograms) is relative to a local scale, e.g.
  `trace(C)/3 * 1e-12` per bin, never an absolute constant. Audit the full dynamic range first:
  the TDI 2.0 noise covariance is rank-deficient at low frequency, with a null eigenvalue of
  ~3e-51 at 3e-5 Hz.
- **Mark, don't delete.** Dead or paused code carries a `DEPRECATED (date)` or `PAUSED (date)`
  marker and a row in `DEPRECATED.md`; nothing is removed while old configs or checkpoints may
  need it.

## Tests

`tests/`, split by environment with pytest markers: the default CPU set
(`scripts/run_cpu_tests.sh`, simformer env), `gpu` (`scripts/run_gpu_tests.sh`, heavy, on a GPU
node) and `backgrounds` (`scripts/run_backgrounds_tests.sh`, backgrounds env, float64). With
little RAM, run the CPU set one file per process.
