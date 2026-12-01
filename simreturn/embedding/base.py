"""PeriodogramEmbedder abstract base class + registry.

A `PeriodogramEmbedder` is a Haiku module that compresses one sample's flat data
block (a log10 periodogram of length n_cg on the single-channel layout, the
channel-stacked or segmented vector otherwise) into `(n_bands, token_dim)` tokens
for the simformer. Subclasses live in sibling modules; this file only defines the
contract and the string-keyed registry used for checkpoint rehydration.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class PeriodogramEmbedder(ABC):
    """Abstract interface the model expects.

    We do NOT subclass `hk.Module` here because the base class is imported
    into env-agnostic code paths (registry lookup) that do not need Haiku
    loaded. Concrete subclasses in this package inherit `hk.Module` in
    addition to `PeriodogramEmbedder`.
    """

    @classmethod
    @abstractmethod
    def get_band_ranges(cls, n_cg: int, **kwargs: Any) -> list[tuple[int, int]]:
        """Band ranges WITHOUT requiring an hk.transform context.

        Used by the model/task builder before `hk.transform` is set up.
        """

    @classmethod
    def shard_channel_selection(cls, **kwargs: Any) -> tuple[int, ...] | None:
        """Subset of `matrix9_xyz` shard channels this embedder consumes.

        Returns a tuple of channel indices into the band-aligned 9-channel
        layout (see `simreturn.data.whitening.BAND_PERMUTATION`): e.g.
        `(0, 1, 2)` keeps only the auto diagonals (XX, YY, ZZ) and discards
        the 6 cross channels. `None` (the default) means "consume the full
        shard unchanged", for the 9-channel embedders and for embedders that
        operate on `periodogram_1ch` shards (the latter is dispatched
        separately by `data_layout` and does not look at this method's value).

        Both the trainer (`_flatten_x`) and the inference path
        (`_preprocess_x_obs_xyz`) consult this method to slice the 9-channel
        banded representation down to the embedder's input channels before
        flattening / passing into the network. The slice is applied in
        band-aligned channel order, i.e. the indices index into the same
        `(B, 9, n_cg)` layout the writer produces.
        """
        return None

    @property
    @abstractmethod
    def n_bands(self) -> int:
        """Number of output tokens."""

    @property
    @abstractmethod
    def band_ranges(self) -> list[tuple[int, int]]:
        """Same as get_band_ranges() but on a constructed instance."""

    @abstractmethod
    def __call__(self, x: Any) -> Any:
        """Flat data block -> `(n_bands, token_dim)` tokens.

        On the single-channel layout the block is the `(n_cg,)` log10 periodogram.
        """


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

EMBEDDER_REGISTRY: dict[str, type] = {}


def register(cls: type) -> type:
    """Class decorator that adds `cls` to EMBEDDER_REGISTRY by its __name__.

    Use on each concrete embedder in the sibling modules, and import them from
    the package __init__ so the registry fills at import time.
    """
    EMBEDDER_REGISTRY[cls.__name__] = cls
    return cls


def get_embedder_cls(name: str) -> type:
    try:
        return EMBEDDER_REGISTRY[name]
    except KeyError as e:
        raise KeyError(
            f"Unknown embedder {name!r}; registered: {list(EMBEDDER_REGISTRY)}"
        ) from e
