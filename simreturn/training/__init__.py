"""simreturn.training: training loop and checkpoints (simformer env).

`config` and `checkpoint` are pure enough to import in both envs
(numpy / jax.numpy only). `loop` needs the simformer-env packages that
`simreturn.model` imports (haiku, probjax, scoresbibm), so `train` is
imported lazily via `__getattr__` and
`from simreturn.training import SamplerConfig` still works in the
backgrounds env.
"""

from typing import Any

from .config import SamplerConfig, TrainConfig, as_dict, sampler_config_from_dict  # noqa: F401
from .checkpoint import load_checkpoint, rebuild_apply_fn, save_checkpoint  # noqa: F401


def __getattr__(name: str) -> Any:  # noqa: D401
    """Lazy attribute lookup: the loop (and its simformer-env dependencies) is
    imported only when `train` is accessed, e.g. `from simreturn.training import
    train`."""
    if name == "train":
        from .loop import train as _train
        return _train
    raise AttributeError(f"module 'simreturn.training' has no attribute {name!r}")
