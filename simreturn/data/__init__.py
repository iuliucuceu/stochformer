"""simreturn.data: env-neutral data-handling helpers.

Stays numpy-native; jax / torch converters are deferred imports in convert.py.
Importing this package must succeed in both the backgrounds env and the
simformer env, exactly like `simreturn.core`.
"""

from .preprocess import PreprocessConfig, apply_preprocessing  # noqa: F401
from .shards import OfflineShardReader, OnlineTmpfsShardReader, ShardReader  # noqa: F401
from .stats import ZScore  # noqa: F401
from .amplitude_channels import (  # noqa: F401
    N_AMPLITUDE_CHANNELS,
    from_amplitude6,
    store_amplitude6,
    to_amplitude6,
)
from .amplitude_frontend import (  # noqa: F401
    N_FRONTEND_CHANNELS,
    TDI2_GROUP_DELAY_SECONDS,
    crossbin_tau_estimate,
    frontend_channels,
)
from .physics_channels import (  # noqa: F401
    N_DERIVED_CHANNELS,
    PhysicsChannelBasis,
    null_direction_from_C_noise,
    to_22channel,
)
from .whitening import (  # noqa: F401
    BAND_PERMUTATION,
    INVERSE_BAND_PERMUTATION,
    CoherenceGuard,
    CoherenceGuardError,
    CoherenceGuardPolicy,
    MatrixWhitening,
    SEGMENTED_DIAG_FLOOR,
    apply_coherence_guard,
    coherence_channels,
    from_band_order,
    reduce_coherence_guard,
    to_band_order,
)
from .convert import batch_to, to_jax, to_numpy, to_torch  # noqa: F401
