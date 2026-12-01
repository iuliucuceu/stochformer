"""simreturn.simulator: the simulation side, run in the backgrounds conda env.

Within `simreturn`, only this package and the reference likelihoods
(`reference/`) import the `backgrounds` library. Everything else consumes the
produced artifacts (DatasetShard npz files, reference log-PSD npy,
SimulationMetadata JSON) via the core contracts.

Top-level API:
    make_noise_signal_models(metadata, orbits_root)      # cold path
    build_simulator_context(models, metadata)            # cold path
    simulate_batch_jax(key, thetas, ctx)                 # hot path (jit/vmap)
    compute_reference_log_psd_coarse(models, freq, ch)   # cold path
    generate_and_save_dataset(root, metadata, n_samples) # offline writer
    run_producer(root, metadata, ...)                    # online tmpfs producer
"""

from .templates import (  # noqa: F401
    SimulatorModels,
    compute_reference_C_noise_coarse,
    compute_reference_log_psd_coarse,
    compute_tm_link_transfer_xyz,
    ensure_orbits_file,
    load_reference_log_psd,
    make_noise_signal_models,
    make_noise_signal_models_on_grid,
    save_reference_log_psd,
)
from .simulate import SimulatorContext, build_simulator_context, simulate_batch_jax  # noqa: F401
from .simulate_direct_wishart import (  # noqa: F401
    DirectWishartContext,
    build_direct_wishart_context,
    simulate_batch_direct_wishart_jax,
    simulate_batch_direct_wishart_numpy,
)
from .segment_grid import (  # noqa: F401
    SegmentedFreqPartition,
    build_hybrid_fourier_partition,
    chunk_fourier_grid,
    coarse_grain_exact_jax,
    dof_profile_table,
    information_budget_bins,
    partition_from_metadata,
)
from .simulate_segmented import (  # noqa: F401
    SegmentedSimulatorContext,
    block_C_bar_jax,
    block_covariances_jax,
    block_thetas_jax,
    build_segmented_simulator_context,
    effective_dof_ratio_jax,
    sample_segmented_glitch_inputs,
    simulate_batch_segmented_jax,
)
from .galaxy import (  # noqa: F401
    cornish_robson_psd_jax,
    cornish_robson_psd_numpy,
    galactic_psd_from_theta_jax,
)
from .glitch import (  # noqa: F401
    GLITCH_REGISTRY,
    GlitchInjector,
    NullInjector,
    make_injector,
    resolve_injector_cls,
)
from .glitch_general_link import (  # noqa: F401
    ALL_MOSAS,
    MOSA_ORDER,
    GeneralLinkShapeletInjector,
)
from .channels import (  # noqa: F401
    channel_index,
    is_single_channel,
    tdi_tf_func_for,
    tdi_tf_func_tm_for,
    tdi_var_for,
)
from .offline_writer import generate_and_save_dataset  # noqa: F401
from .online_producer import run_producer  # noqa: F401
from .checks import whitened_gaussianity  # noqa: F401
from .segment_checks import (  # noqa: F401
    CheckResult,
    SegmentCheckThresholds,
    StructuralCheckFailure,
    enforce,
    run_segment_checks,
    write_summary,
)
from .physics_channels import (  # noqa: F401
    build_physics_channel_basis,
    build_segmented_channel_bases,
)
from .snr import compute_expected_snr, simulate_expected_snr_per_bin  # noqa: F401
from .tdi_bands import compute_tdi_null_bins, default_band_bin_starts  # noqa: F401
from .coarse_grain import (  # noqa: F401
    physical_fine_bins_per_coarse_bin,
    derive_n_fine,
    fine_bins_per_coarse_bin,
    coarse_grain_linear,
)
