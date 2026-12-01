"""DEPRECATED (2026-11-06): the InferenceEngine abstraction: nothing instantiates
SimformerEngine or NPEEngine (the CLIs call training.loop and inference.sampling
directly); last used by no run; known issues: NPEEngine is a stub that raises
NotImplementedError. See DEPRECATED.md.

Abstract InferenceEngine, with a stub for an NPE engine.

`SimformerEngine` is the only concrete engine. The `NPEEngine` stub is the plug
point for an NPE engine (the sbi_toolbox in the backgrounds env) behind the same
interface, without touching the simformer tree.

The interface is minimal: `load` and `sample` (abstract) and `log_prob`
(optional: the default raises NotImplementedError).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from ..core.contracts import ModelCheckpoint, PosteriorSamples
from ..core.task import Task


class InferenceEngine(ABC):
    """Common interface for simformer + (future) NPE."""

    name: str

    @abstractmethod
    def load(self, path: str | Path) -> "InferenceEngine":
        ...

    @abstractmethod
    def sample(
        self,
        x_obs: np.ndarray,
        n_samples: int,
        num_steps: int | None = None,
        rng: Any = None,
        theta_true: np.ndarray | None = None,
    ) -> PosteriorSamples:
        ...

    def log_prob(self, theta: np.ndarray, x_obs: np.ndarray) -> np.ndarray:  # noqa: ARG002
        raise NotImplementedError(f"{self.name} does not implement log_prob.")


class SimformerEngine(InferenceEngine):
    name = "simformer"

    def __init__(self, checkpoint: ModelCheckpoint) -> None:
        self.checkpoint = checkpoint

    def load(self, path: str | Path) -> "SimformerEngine":
        from ..training.checkpoint import load_checkpoint
        self.checkpoint = load_checkpoint(path)
        return self

    def sample(
        self,
        x_obs: np.ndarray,
        n_samples: int,
        num_steps: int | None = None,
        rng: Any = None,
        theta_true: np.ndarray | None = None,
    ) -> PosteriorSamples:
        from .sampling import sample_posterior
        ns = 500 if num_steps is None else int(num_steps)
        return sample_posterior(
            self.checkpoint, x_obs=x_obs, n_samples=n_samples,
            num_steps=ns, rng=rng, theta_true=theta_true,
        )

    def log_prob(self, theta: np.ndarray, x_obs: np.ndarray) -> np.ndarray:
        """Exact proposal log-density log q(theta|x_obs) via the probability-flow ODE.

        Backs the canonical NPE importance-sampling proposal (Dax et al. 2210.05686):
        the simformer's OWN density, not a KDE. See `inference.log_prob_posterior`.
        """
        from .log_prob import log_prob_posterior
        return log_prob_posterior(self.checkpoint, theta, x_obs)


class NPEEngine(InferenceEngine):
    """Stub: the plug point for an sbi_toolbox NPE engine; every method raises."""

    name = "npe"

    def load(self, path: str | Path) -> "NPEEngine":
        raise NotImplementedError("NPEEngine is a phase-2 stub in v1.")

    def sample(self, x_obs, n_samples, num_steps=None, rng=None, theta_true=None):
        raise NotImplementedError("NPEEngine is a phase-2 stub in v1.")
