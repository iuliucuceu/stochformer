"""simreturn.core: env-agnostic foundation (numpy, stdlib and scipy.special).

Everything in this package must import successfully in BOTH the backgrounds
env (Python 3.12+, NumPy 2.x) and the simformer env (Python 3.10, NumPy 1.26).
Do not add JAX, Haiku, torch, matplotlib, or scoresbibm imports here.
"""

from .parameters import (  # noqa: F401
    BLOCK_LEVEL_GROUP,
    ParameterSchema,
    ParameterSpec,
    block_level_group,
    block_level_indices,
    cosmo_group,
    default_schema,
    glitch_group,
    normal_spec,
    warped_log_knots_hz,
    with_block_level_group,
    with_cosmo_group,
    with_glitch_group,
    #### PER-LINK NOISE ####
    PERLINK_AMP_REL_SIGMA,
    PERLINK_GROUP,
    PERLINK_MOSAS,
    PERLINK_SIGMA_LN_PSD,
    has_perlink_group,
    perlink_analytic_group,
    perlink_indices,
    perlink_kind,
    perlink_offset_group,
    with_perlink_group,
)
from .priors import (  # noqa: F401
    has_non_uniform_prior,
    prior_bounds_array,
    prior_log_prob,
    sample_prior,
    unit_cube_to_theta,
)
from .metadata import (  # noqa: F401
    ChannelSet,
    CosmoConfig,
    DiffusionMetadata,
    FreqGrid,
    GalaxyConfig,
    GlitchConfig,
    NoiseConfig,
    SegmentConfig,
    SimulationMetadata,
    TDIGeneration,
    TokenMetadata,
)
from .segment_grid import (  # noqa: F401
    SegmentedFreqPartition,
    build_hybrid_fourier_partition,
    chunk_fourier_grid,
)
from .contracts import (  # noqa: F401
    DatasetShard,
    ModelCheckpoint,
    PosteriorSamples,
    SCHEMA_VERSION,
    TemplateBundle,
    read_metadata_sidecar,
    write_metadata_sidecar,
)
from .reference_obs import fiducial_theta, list_presets, obs_seed  # noqa: F401
from .task import Task  # noqa: F401
