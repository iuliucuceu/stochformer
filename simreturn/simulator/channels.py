"""Channel selection helpers on top of backgrounds.tdi.

This module ships the small amount of glue we need to go between the
backgrounds TDI primitives (which work natively in XYZ) and the four
channel modes we support:

    "X"   : single channel, XYZ basis, index 0
    "A"   : single channel, AET basis, index 0
    "XYZ" : full 3-channel, XYZ basis
    "AET" : full 3-channel, AET basis

The backgrounds noise/signal models are constructed per TDI basis via
`tdi_tf_func=backgrounds.tdi.compute_tdi_tf` (XYZ) or `compute_aet_tf`
(AET). Single-channel variants ("X" / "A") take the [0, 0] element of the
(nf, 3, 3) matrices of their basis (covariance or sample covariance).
"""

from __future__ import annotations

from typing import Any

from ..core.metadata import ChannelSet


def tdi_tf_func_for(channels: ChannelSet) -> Any:
    """Return the backgrounds TDI transfer-function callable for this basis.

    "X" and "XYZ" → compute_tdi_tf (XYZ basis).
    "A" and "AET" → compute_aet_tf (AET basis).
    """
    from backgrounds import tdi

    if channels in ("X", "XYZ"):
        return tdi.compute_tdi_tf
    if channels in ("A", "AET"):
        return tdi.compute_aet_tf
    raise ValueError(f"Unknown channel set {channels!r}")


def tdi_tf_func_tm_for(channels: ChannelSet) -> Any:
    """Variant for TM noise: backgrounds ships compute_tdi_tf_tm / compute_aet_tf_tm."""
    from backgrounds import tdi

    if channels in ("X", "XYZ"):
        return tdi.compute_tdi_tf_tm
    if channels in ("A", "AET"):
        return tdi.compute_aet_tf_tm
    raise ValueError(f"Unknown channel set {channels!r}")


def is_single_channel(channels: ChannelSet) -> bool:
    return channels in ("X", "A")


def tdi_var_for(channels: ChannelSet) -> str:
    """`tdi_var` to pass to `GeneralSignalModel` ALONGSIDE `tdi_tf_func_for(channels)`.

    ALWAYS "xyz", and that is not a typo. `backgrounds.core.compute_tdi_kernel`
    builds the design matrix from the model's OWN `tdi_tf_func` and THEN applies
    `aet_mat` a second time when `tdi_var == "aet"`. Since we already hand it
    `compute_aet_tf` (which maps links -> A/E/T itself), asking for `"aet"` here
    rotates twice: the T channel's SIGNAL response would equal X's instead of
    being null, and the AET signal covariance would acquire frequency-independent
    coherences.

    The NOISE models are unaffected: `SplineNoiseModel` / `Analytic*NoiseModel`
    take only `tdi_tf_func` and have no `tdi_var`, so they rotate exactly once
    and `rot(C_XYZ) == C_AET` to machine precision.

    Covered by `tests/test_aet_signal_response.py`.
    """
    return "xyz"


def channel_index(channels: ChannelSet) -> int:
    """Diagonal index of a single-channel view (0 for X or A)."""
    if channels in ("X", "A"):
        return 0
    raise ValueError(f"channel_index is only defined for single channels, got {channels!r}")
