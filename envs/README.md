# Environments

Exports (linux-64) of the two conda environments simreturn runs on. They are frozen records for reproducing
existing results on H100 / A100 nodes; the training env predates Blackwell GPUs (CUDA 12.2 toolkit).

| env | role | python | key versions |
|---|---|---|---|
| `simformer_gw_sgwb` | training, inference, diagnostics | 3.10.14 | jax/jaxlib 0.4.23 (+ cuda12 plugin), dm-haiku 0.0.11, optax 0.2.2, numpy 1.26.3, CUDA 12.2 toolkit |
| `backgrounds` | simulation, physics, eryn references | 3.12.0 | jax/jaxlib 0.10.0, numpy 2.4.4, eryn 1.2.5 |

Files per env: `<env>.from-history.yml` (the explicitly requested conda specs, with the channels they came
from) and `<env>.pip-freeze.txt` (the exact pip state, with the forks below pinned and this repository as
`-e .`).

## Rebuild

From the repository root:

```bash
conda env create -n <env> -f envs/<env>.from-history.yml
conda activate <env>
pip install -r envs/<env>.pip-freeze.txt
```

The forks carry edits that upstream does not have (the per-link noise models in `backgrounds`; the FM / dual
losses in probjax and scoresbibm). The freezes pin them:

| package | env | source | pin |
|---|---|---|---|
| probjax, scoresbibm | simformer_gw_sgwb | `github.com/iuliucuceu/simformer` (fork of `mackelab/simformer`), branch `simreturn-losses` | `2ab4a92284e3` |
| backgrounds | backgrounds | `gitlab.in2p3.fr/iuliu.cuceu/backgrounds` (fork of `qbaghi/backgrounds`), branch `simreturn-perlink` | `b3153e849541` |
| phentax | backgrounds | `github.com/asantini29/phentax` (upstream, unmodified) | `91d684e5d96d` |

The test runners take their interpreters from `SIMRETURN_SIMFORMER_PY` and `SIMRETURN_BACKGROUNDS_PY`
(`scripts/run_*_tests.sh`).
