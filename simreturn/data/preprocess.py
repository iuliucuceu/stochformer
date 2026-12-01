"""Periodogram preprocessing for the single-channel layout (numpy-native).

Applied to a log10 periodogram before tokenisation. All flags default to off
(identity). The one implemented transform is reference-PSD subtraction: x minus
log10 of the fiducial instrumental-noise PSD, so the network sees residuals
rather than the absolute log-PSD (the multichannel layouts are matrix-whitened
instead, see `data/whitening.py`). The two smoothing flags raise
`NotImplementedError`.

The reference spectrum is computed cold-path
(`simulator/templates.compute_reference_log_psd_coarse`) and stored with the run
(`ref_log_psd.npy`, `ModelCheckpoint.ref_log_psd`). The offline writer subtracts
it from the training shards directly (`offline_writer._preprocess_joint`);
`inference.sampling` applies the same subtraction to an observation through a
`PreprocessConfig` built per call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class PreprocessConfig:
    """Configuration of the preprocessing pipeline.

    `ref_log_psd`: optional (n_cg,) or (n_channels, n_cg) array of log10
    reference PSD values to subtract from x. When present, x becomes the
    log-residual relative to that spectrum. For single-channel X-mode this
    is a 1D array of shape (n_cg,).

    `smooth_highfreq_zeros` (with `smooth_start_bin`) and `interpolate_zeros`:
    not implemented; setting either makes `apply_preprocessing` raise.

    `custom_transforms`: ordered list of callables (each numpy in, numpy
    out, same shape). Useful for experiments without adding flags.
    """

    ref_log_psd: np.ndarray | None = None
    smooth_highfreq_zeros: bool = False
    smooth_start_bin: int = 340
    interpolate_zeros: bool = False
    custom_transforms: list[Callable[[np.ndarray], np.ndarray]] = field(default_factory=list)

    def has_ref_subtract(self) -> bool:
        return self.ref_log_psd is not None

    def describe(self) -> dict:
        """Summarise config for logging / serialisation (no heavy arrays)."""
        return {
            "ref_log_psd_present": self.ref_log_psd is not None,
            "ref_log_psd_shape": None if self.ref_log_psd is None else list(self.ref_log_psd.shape),
            "smooth_highfreq_zeros": self.smooth_highfreq_zeros,
            "smooth_start_bin": self.smooth_start_bin,
            "interpolate_zeros": self.interpolate_zeros,
            "n_custom_transforms": len(self.custom_transforms),
        }


def apply_preprocessing(x: np.ndarray, config: PreprocessConfig | None = None) -> np.ndarray:
    """Apply the pipeline to a log10 periodogram array.

    x: (..., n_cg) or (..., n_channels, n_cg). Returns same shape + dtype.
    """
    if config is None:
        return x

    x_out = np.array(x, copy=True)

    if config.ref_log_psd is not None:
        x_out = x_out - np.asarray(config.ref_log_psd, dtype=x_out.dtype)

    if config.smooth_highfreq_zeros:
        raise NotImplementedError(
            "smooth_highfreq_zeros not implemented yet; enable it here before setting the flag."
        )
    if config.interpolate_zeros:
        raise NotImplementedError(
            "interpolate_zeros not implemented yet; enable it here before setting the flag."
        )

    for transform in config.custom_transforms:
        x_out = transform(x_out)

    return x_out
