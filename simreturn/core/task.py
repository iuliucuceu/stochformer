"""Env-neutral Task interface.

The abstract task as seen from `simreturn.core`: pure numpy, pure stdlib.

A Task bundles:
  - the parameter schema,
  - a simulator callable (theta -> x),
  - fixed reference observations + their true theta (for evaluation),
  - the simulation metadata used to generate all of the above.

`inference.sbi_checks` takes a Task (rank statistics, expected coverage); the
tutorial notebooks pass a duck-typed stand-in (`HeldoutTask`) built from
held-out shards. Nothing in the package instantiates `Task` itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

from .metadata import SimulationMetadata
from .parameters import ParameterSchema


SimulatorFn = Callable[[np.ndarray, np.ndarray | None], np.ndarray]
"""Signature: simulator(theta: (N, theta_dim), seeds: (N,) or None) -> x: (N, ...)"""


class Task(ABC):
    """Abstract env-neutral task definition."""

    def __init__(
        self,
        schema: ParameterSchema,
        metadata: SimulationMetadata,
        simulator: SimulatorFn,
        reference_theta: np.ndarray,
        reference_x: np.ndarray,
    ) -> None:
        if reference_theta.ndim != 2 or reference_theta.shape[1] != schema.theta_dim:
            raise ValueError(
                f"reference_theta shape {reference_theta.shape} incompatible with schema dim {schema.theta_dim}"
            )
        if reference_x.shape[0] != reference_theta.shape[0]:
            raise ValueError(
                f"reference_x rows {reference_x.shape[0]} != reference_theta rows {reference_theta.shape[0]}"
            )
        self._schema = schema
        self._metadata = metadata
        self._simulator = simulator
        self._reference_theta = np.asarray(reference_theta, dtype=np.float32)
        self._reference_x = np.asarray(reference_x, dtype=np.float32)

    # --- identity --------------------------------------------------------

    @property
    def schema(self) -> ParameterSchema:
        return self._schema

    @property
    def metadata(self) -> SimulationMetadata:
        return self._metadata

    @property
    def theta_dim(self) -> int:
        return self._schema.theta_dim

    @property
    def x_dim(self) -> int:
        return int(self._reference_x.shape[-1])

    # --- simulator -------------------------------------------------------

    def simulate(self, theta: np.ndarray, seeds: np.ndarray | None = None) -> np.ndarray:
        return self._simulator(theta, seeds)

    # --- reference observations -----------------------------------------

    def num_reference(self) -> int:
        return int(self._reference_theta.shape[0])

    def get_observation(self, index: int) -> np.ndarray:
        return np.asarray(self._reference_x[index], dtype=np.float32)

    def get_true_parameters(self, index: int) -> np.ndarray:
        return np.asarray(self._reference_theta[index], dtype=np.float32)

    # --- convenience for samplers ---------------------------------------

    def prior_bounds(self) -> np.ndarray:
        return np.asarray([(s.low, s.high) for s in self._schema.specs], dtype=np.float64)
