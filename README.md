# stochformer

Simulation-based inference for LISA's stochastic components (instrument noise, galactic
foreground, SGWB) in the presence of transients (glitches, MBHBs) and non-stationarity (noise
blocks, data gaps). A simformer (a transformer over parameter and data tokens) is trained on
simulated LISA spectra by denoising score matching or flow matching, and samples the posterior
of every component jointly.

The importable package is `simreturn`. The design rules are in
[`project_requirements.md`](project_requirements.md).

## What is here

| path | contents |
|---|---|
| `simreturn/simulator/` | LISA spectral simulator: noise, galaxy, SGWB, glitch and MBHB injection, segmented records, the offline writer and the online producer |
| `simreturn/data/` | shards, readers, whitening, z-scoring, gap augmentation |
| `simreturn/embedding/`, `simreturn/model/` | data embedders, the score / velocity network, objectives |
| `simreturn/training/` | training loop, schedules, stopping, in-training probes |
| `simreturn/inference/` | posterior samplers and calibration statistics (SBC, TARP, C2ST, L-C2ST) |
| `simreturn/reference/` | likelihood-based reference posteriors (eryn, dynesty) |
| `simreturn/cli/` | entry points: `simulate`, `train`, `sample_posterior`, `diagnostics`, `reference_mcmc`, `compare`, `refine`, `diag_chunk` |
| `tests/` | the test suite and its fixtures |
| `envs/` | the two conda environments |

## Install

The code runs in **two conda environments** that are never mixed: `backgrounds` (simulation and
physics, Python 3.12) and `simformer_gw_sgwb` (training and inference, Python 3.10, JAX 0.4.23,
CUDA 12.2). They meet only through files on disk. Build both from the repository root:

```bash
conda env create -n backgrounds -f envs/backgrounds.from-history.yml
conda activate backgrounds
pip install -r envs/backgrounds.pip-freeze.txt

conda env create -n simformer_gw_sgwb -f envs/simformer_gw_sgwb.from-history.yml
conda activate simformer_gw_sgwb
pip install -r envs/simformer_gw_sgwb.pip-freeze.txt
```

The freezes install this repository in editable mode and pin the forks it needs (`backgrounds`
with the per-link noise models; `probjax` and `scoresbibm` with the flow-matching losses). The
pins and versions are in [`envs/README.md`](envs/README.md).

Three environment variables are read:

| variable | used by |
|---|---|
| `SIMRETURN_SIMFORMER_PY` | the CPU and GPU test runners (path to the simformer env's `python`) |
| `SIMRETURN_BACKGROUNDS_PY` | the backgrounds test runner |
| `SIMRETURN_ESA_ORBITS` | `orbits.kind: esa_trailing` only: path to the ESA trailing-orbit HDF5 file |

## Quickstart

A 7-parameter problem (two noise amplitudes, the Cornish-Robson galaxy, a power-law SGWB) on
11.6 days of AET data, small enough for a CPU: about 16 minutes on 32 cores (simulate 4, train
10, sample 2). Run from the repository root; everything is written under `runs/quickstart/`.

```bash
# 1. simulate 4096 training pairs and one reference observation (backgrounds env)
conda activate backgrounds
python -m simreturn.cli.simulate --config tests/fixtures/configs/quickstart_sim.yaml

# 2. train a small simformer for 1000 steps (simformer env)
conda activate simformer_gw_sgwb
python -m simreturn.cli.train --config tests/fixtures/configs/quickstart_train.yaml

# 3. sample the posterior of the reference observation
python -m simreturn.cli.sample_posterior \
    --checkpoint runs/quickstart/checkpoints/checkpoint_final.pkl \
    --obs-file runs/quickstart/reference/obs0.npz --n-samples 500 \
    --out runs/quickstart/posterior_obs0.npz
```

`posterior_obs0.npz` holds the draws in physical units (`theta`, one column per parameter in
schema order) and the observation's true parameters (`theta_true`).
With this budget the galaxy amplitude and the two noise amplitudes are well measured and the
SGWB stays broad.

The quickstart trains offline, from a finite dataset on disk. Production runs train online: the
producer streams never-repeated shards while the trainer consumes them, with
`training.online_mode: true` in the train config and the same stream directory given to both:

```bash
python -m simreturn.cli.simulate --config <sim.yaml> --online --stream-root <dir>   # backgrounds env
python -m simreturn.cli.train --config <train.yaml> --stream-root <dir>             # simformer env
```

## Configuration

A run is two YAML files: a sim config (read by `cli.simulate` and `cli.reference_mcmc`) and a
train config (read by `cli.train` and `cli.diagnostics`). [`CONFIG.md`](CONFIG.md) lists every
key the code accepts, with its default and meaning; the quickstart pair in
`tests/fixtures/configs/` is a working example of each.

## Tests

The suite is split by pytest markers into three sets:

| set | runner | environment |
|---|---|---|
| CPU (default) | `scripts/run_cpu_tests.sh` | simformer env, CPU; everything not marked `gpu` or `backgrounds` |
| GPU | `scripts/run_gpu_tests.sh` | simformer env on a GPU node; tests marked `gpu` (full-size networks) |
| backgrounds | `scripts/run_backgrounds_tests.sh` | backgrounds env; tests marked `backgrounds` (physics, eryn, dynesty) |

Each runner passes extra arguments to pytest, e.g. `scripts/run_cpu_tests.sh tests/test_quickstart_configs.py -q`.
The tests read their inputs from `tests/fixtures/` ([`tests/fixtures/README.md`](tests/fixtures/README.md)).

## Further documents

- [`project_requirements.md`](project_requirements.md): the design charter (aim, requirements, invariants).
- [`CONFIG.md`](CONFIG.md): every configuration key.
- [`DEPRECATED.md`](DEPRECATED.md): code kept for reproducibility but no longer maintained, and paused research threads.
- [`envs/README.md`](envs/README.md): the environments and the pinned forks.

## License

MIT, see [`LICENSE`](LICENSE).
