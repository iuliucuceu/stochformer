"""simreturn.embedding: Haiku/JAX embedders, loaded only in the simformer env.

Importing this package triggers registration of all shipped embedders into
`EMBEDDER_REGISTRY`, so callers can instantiate by name via
`get_embedder_cls(name)`.
"""

from .bands import compute_band_ranges  # noqa: F401
from .base import EMBEDDER_REGISTRY, PeriodogramEmbedder, get_embedder_cls, register  # noqa: F401
# Concrete embedders must be imported here so `@register` fires at import time.
from .multiband_cnn import MultiBandCNNEmbedder  # noqa: F401
from .global_unet1d import GlobalUNet1DEmbedder  # noqa: F401
from .xyz_global_unet1d import XYZGlobalUNet1DEmbedder  # noqa: F401
from .xyz_auto_global_unet1d import XYZAutoGlobalUNet1DEmbedder  # noqa: F401
# Variants B and C of the embedder-bottleneck study: B is a usable
# per-channel-token embedder; C is a skeleton that raises on call (it needs a
# frequency-major shard layout, which no writer produces).
from .xyz_channel_token import XYZChannelTokenEmbedder  # noqa: F401
from .xyz_freq_token import XYZFreqTokenEmbedder  # noqa: F401
# Segmented layout: one token per chunk, shared trunk + learned IDs.
from .segment_token import SegmentTokenEmbedder  # noqa: F401
from .segment_amplitude import AmplitudeSegmentEmbedder  # noqa: F401
# Generic frequency-series embedder: one class for the 1 / 3 / 6 / 9-token
# rungs, with the fixed coordinate + invariant front end and a pooling stage
# that is not forced to be an equal-width mean. Parity mode reproduces
# `XYZGlobalUNet1DEmbedder` to float rounding (see its module docstring).
from .freq_series import (  # noqa: F401
    FreqSeriesEmbedder,
    default_channel_groups,
    derive_grid_constants,
    subband_edges,
    zscore_channel_stats,
)
