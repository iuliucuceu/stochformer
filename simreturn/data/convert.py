"""DEPRECATED (2026-11-06): numpy / jax / torch conversion helpers that nothing imports;
last used by no run; known issues: none recorded. See DEPRECATED.md.

Framework-boundary conversion helpers (numpy / jax / torch), written as the
single place to debug dtype / shape / device mismatches; the package converts
inline and does not call them. Imports for jax / torch are deferred so the
module itself stays env-neutral.

Design rule: everything is float32 unless the caller opts out.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


DEFAULT_DTYPE = np.float32


def to_numpy(x: Any, dtype: type | None = DEFAULT_DTYPE) -> np.ndarray:
    """Convert anything array-like to a numpy array, with optional dtype."""
    import numpy as np  # local to tolerate bizarre shadowing

    arr = np.asarray(x)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def to_jax(x: Any, dtype: type | None = DEFAULT_DTYPE) -> Any:
    """Convert to a jax.numpy array. Requires jax to be importable."""
    import jax.numpy as jnp

    arr = to_numpy(x, dtype=dtype)
    return jnp.asarray(arr)


def to_torch(x: Any, dtype: Any | None = None, device: str | None = None) -> Any:
    """Convert to a torch.Tensor. Requires torch to be importable.

    dtype: torch dtype (defaults to torch.float32).
    device: e.g. "cuda", "cpu". None keeps the default CPU tensor.
    """
    import torch

    arr = to_numpy(x)  # always float32 numpy as the intermediate
    t = torch.from_numpy(arr)
    if dtype is None:
        dtype = torch.float32
    t = t.to(dtype=dtype)
    if device is not None:
        t = t.to(device=device)
    return t


def batch_to(backend: str, batch: Mapping[str, Any], **kwargs: Any) -> dict:
    """Convert every value of a {str: array} batch into the chosen backend.

    backend: "numpy" | "jax" | "torch".
    """
    if backend == "numpy":
        return {k: to_numpy(v) for k, v in batch.items()}
    if backend == "jax":
        return {k: to_jax(v) for k, v in batch.items()}
    if backend == "torch":
        return {k: to_torch(v, **kwargs) for k, v in batch.items()}
    raise ValueError(f"Unknown backend {backend!r}; expected numpy|jax|torch")
