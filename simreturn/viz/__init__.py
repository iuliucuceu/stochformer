"""simreturn.viz: matplotlib plotting helpers (env-neutral)."""

from .corner import plot_corner  # noqa: F401
from .coverage import plot_coverage, plot_rank_histogram  # noqa: F401
from .diagnostics import load_history, plot_simulator_check, plot_training_history  # noqa: F401
from .xyz_periodogram import (  # noqa: F401
    plot_C_noise_ref_diagonal,
    plot_whitened_9channel,
    plot_xyz_periodogram_panel,
)

# Segmented cold-path figures, and the block-stripe residual statistics that
# turn the mosaic from a picture into gateable numbers.
from .segment_figures import (  # noqa: F401
    MOSAIC_ALERT_THRESHOLDS,
    mosaic_alerts,
    mosaic_residual_statistics,
)
