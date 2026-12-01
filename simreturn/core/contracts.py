"""Disk-level contracts between the two conda environments.

Nothing here imports backgrounds, jax, haiku, or torch. These are the schemas
for the artifacts crossing the env boundary:

1. TemplateBundle: precomputed response + noise kernels (npz + `.meta.json`).
   No pipeline module uses it (the simulator builds its templates in memory);
   tests only.
2. SimulationMetadata (in metadata.py): the JSON sidecar `<root>/metadata.json`
   alongside datasets, pickled inside checkpoints.
3. DatasetShard: npz layout; keys and attrs.
4. ModelCheckpoint: dict-of-things pickled by the trainer
   (`training/checkpoint.py`).
5. PosteriorSamples: unified output schema for simformer / NPE (a stub) /
   reference posteriors.

Any producer/consumer that crosses the env boundary goes through one of these
schemas. `SCHEMA_VERSION` is written into TemplateBundle, ModelCheckpoint and
PosteriorSamples files; only `TemplateBundle.load` checks it. New optional
fields default on load (missing shard keys read as None, missing metadata
blocks as their defaults), so older files keep loading.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .metadata import (
    ChannelSet,
    DiffusionMetadata,
    FreqGrid,
    SimulationMetadata,
    TDIGeneration,
    TokenMetadata,
)
from .parameters import ParameterSchema


# Schema version. Bump if the on-disk layout of ANY contract below changes.
SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# TemplateBundle
# ---------------------------------------------------------------------------

@dataclass
class TemplateBundle:
    """Precomputed response + noise templates on a fixed frequency grid.

    No pipeline module writes or reads one: `simulator/templates.py` builds the
    response and noise models in memory, and this class is exercised by tests
    only. The layout is generic (arrays keyed by channel), so XYZ and AET fit
    the same code.
    """

    freq: FreqGrid
    channels: ChannelSet
    tdi_gen: TDIGeneration
    # arrays[channel] -> {"response": ..., "noise_tm": ..., "noise_oms": ...}
    arrays: dict[str, dict[str, np.ndarray]]
    backgrounds_version: str | None = None

    # --- hashing ---------------------------------------------------------

    def compute_hash(self) -> str:
        """Deterministic hash over identifying fields (not array contents).

        Two TemplateBundles with the same grid / channels / TDI gen / bgr
        version get the same hash, whatever their arrays hold.
        """
        payload = {
            "freq": self.freq.to_dict(),
            "channels": self.channels,
            "tdi_gen": self.tdi_gen,
            "backgrounds_version": self.backgrounds_version,
            "schema_version": SCHEMA_VERSION,
        }
        blob = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    # --- npz I/O ---------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Flatten arrays[channel][name] -> "{channel}__{name}" keys for npz.
        flat: dict[str, np.ndarray] = {}
        for ch, d in self.arrays.items():
            for name, arr in d.items():
                flat[f"{ch}__{name}"] = np.asarray(arr)

        np.savez_compressed(path, **flat)
        meta = {
            "freq": self.freq.to_dict(),
            "channels": self.channels,
            "tdi_gen": self.tdi_gen,
            "backgrounds_version": self.backgrounds_version,
            "schema_version": SCHEMA_VERSION,
            "array_keys": sorted(flat.keys()),
        }
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "TemplateBundle":
        path = Path(path)
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"TemplateBundle schema version mismatch at {path}: "
                f"file={meta.get('schema_version')} code={SCHEMA_VERSION}"
            )

        with np.load(path) as npz:
            flat = {k: npz[k] for k in npz.files}
        arrays: dict[str, dict[str, np.ndarray]] = {}
        for key, arr in flat.items():
            ch, name = key.split("__", 1)
            arrays.setdefault(ch, {})[name] = arr

        return cls(
            freq=FreqGrid.from_dict(meta["freq"]),
            channels=meta["channels"],
            tdi_gen=meta["tdi_gen"],
            arrays=arrays,
            backgrounds_version=meta.get("backgrounds_version"),
        )


# ---------------------------------------------------------------------------
# DatasetShard
# ---------------------------------------------------------------------------

SHARD_KEYS = ("theta", "x")  # required keys in every shard

# Data layout discriminator. `periodogram_1ch` is the single-channel
# log10-periodogram layout (the legacy X / A path); `matrix9_xyz` is the
# 9-channel matrix-prewhitened periodogram in band-aligned order (see
# `simreturn.data.whitening.BAND_PERMUTATION`).
#
# The two SEGMENTED layouts carry a chunk axis on `x` and a per-segment
# `presence` flag; the amplitude layout is **exactly the pooled layout plus one
# extra array** (`z_amp`), so every consumer of `x` (the z-score, the node ids,
# the pooled embedder branch, the Wishart reference) reads both alike and the
# amplitude path is strictly additive.
ShardDataLayout = Literal[
    "periodogram_1ch",
    "matrix9_xyz",
    "matrix9_xyz_seg",      # (n, n_seg, 22, n_cg) pooled scale-free channels
    "amplitude6_xyz_seg",   # the above PLUS z_amp (n, n_seg, 6, n_fine) float16
]

SEGMENTED_LAYOUTS: tuple[str, ...] = ("matrix9_xyz_seg", "amplitude6_xyz_seg")

# Channel counts per layout, so a reader can validate without importing `data`.
N_POOLED_CHANNELS_SEG: int = 22
N_AMPLITUDE_CHANNELS_SEG: int = 6


@dataclass
class DatasetShard:
    """One npz shard of simulated (theta, x) pairs.

    Layout:
      <root>/<run_id>/shards/<split>/<idx:06d>.npz
      <root>/<run_id>/metadata.json   (SimulationMetadata)

    The online producer writes the same format to
    `<stream_root>/<split>/<idx:06d>.npz` (default `<root>/<run_id>/stream`,
    usually on tmpfs); the trainer reads and deletes them (or keeps a bounded
    replay window).

    `data_layout` discriminates how `x` is shaped/interpreted:
      - "periodogram_1ch" (default): x is `(n, n_cg)` float32, the log10
        single-channel periodogram (with optional `ref_log_psd` subtraction
        baked in via preprocessing).
      - "matrix9_xyz": x is `(n, 9, n_cg)` float32, the 9-component real
        decomposition of the matrix-prewhitened TDI sample covariance in
        BAND-ALIGNED channel order (3 auto, then re/im paired cross).
      - "matrix9_xyz_seg" / "amplitude6_xyz_seg": x is `(n, n_seg, 22, n_cg)`
        float32, see `ShardDataLayout`.
    """

    theta: np.ndarray  # (n, theta_dim) float32
    x: np.ndarray  # see data_layout: (n, n_cg), (n, 9, n_cg) or (n, n_seg, 22, n_cg)
    seed: int
    channel: ChannelSet
    p_glitch_applied: float
    split: Literal["train", "val", "test"] = "train"
    data_layout: ShardDataLayout = "periodogram_1ch"
    # Per-sample glitch metadata. Both are None on shards generated from a
    # config without glitches. When present:
    #   glitch_mask:   (n, n_max) bool: True where slot g holds an active glitch.
    #   glitch_params: (n, n_max, 4) float32, columns
    #     (tau_seconds, log_dv_natural, beta_seconds, mosa_id).
    # Segmented shards add a chunk axis: (n, n_seg, n_max[, 4]).
    # Inactive slots store zeros; the mask is the ground truth.
    glitch_mask: np.ndarray | None = None
    glitch_params: np.ndarray | None = None
    # Per-sample MBHB metadata, exactly symmetric with the glitch pair above. Both
    # are None on shards from a config with the MBHB disabled.
    #   mbhb_mask:   (n, n_max) bool: True where slot g holds an active MBHB.
    #   mbhb_params: (n, n_max, 11) float32, columns
    #     mbhb_waveform.MBHB_PARAM_NAMES = (log10_Mc, log10_q, chi1, chi2, log10_DL,
    #     cos_inc, phi_ref, psi, ra, sin_dec, t_merger).
    # Inactive slots store zeros; the mask is the ground truth. Saved so downstream
    # diagnostics can stratify on `mbhb_active`.
    mbhb_mask: np.ndarray | None = None
    mbhb_params: np.ndarray | None = None
    # `(n,)` float32, the REALISED standard matched-filter SNR of each sample's
    # transient against THAT sample's total stochastic covariance
    # (`simulator/snr.py` convention block), 0 where inactive. All-zero when the
    # run does not use `mbhb.snr_target`. Stored so any diagnostic can stratify on
    # loudness (the quantity that decides how hard the marginalisation is)
    # without regenerating a waveform.
    mbhb_snr: np.ndarray | None = None
    # `(n, n_latent) float32`, the per-link coordinates the schema DRAWS but does
    # not infer: the three arm-antisymmetric TM contrasts under
    # `schema.per_link_tm_grouping: arm`. They are part of the data-generating
    # process and are NOT recoverable from theta, so a diagnostic that wants to
    # ask whether a hard observation simply had an extreme latent needs them on
    # the record. None otherwise; written by the online producer. Names live in
    # `core.parameters.perlink_latent_names(schema)`.
    perlink_latents: np.ndarray | None = None
    # --- segmented layouts --------------------------------------------------
    # `presence`: (n, n_seg) bool. The gap pattern travels INSIDE the data, which
    # is conceptually right (a gap is observed information, not a latent) and
    # needs no signature change anywhere downstream.
    presence: np.ndarray | None = None
    # `z_amp`: (n, n_seg, 6, n_fine) float16, the amplitude layout's extra array.
    # None on the pooled layout. NOT z-scored: `asinh` already bounds it, and a
    # robust scale over the prior would be dominated by the heavy tail of the
    # periodogram amplitudes and squash the median. The FINE whitener is
    # therefore the only normalisation this block receives, so it must be
    # shipped with the run artefacts.
    z_amp: np.ndarray | None = None

    def validate(self, metadata: SimulationMetadata) -> None:
        if self.theta.shape[-1] != metadata.schema.theta_dim:
            raise ValueError(
                f"shard theta dim {self.theta.shape[-1]} != schema dim {metadata.schema.theta_dim}"
            )
        if self.x.shape[-1] != metadata.freq.n_cg:
            raise ValueError(
                f"shard x last-dim {self.x.shape[-1]} != freq.n_cg {metadata.freq.n_cg}"
            )
        if self.data_layout in SEGMENTED_LAYOUTS:
            self._validate_segmented(metadata)
        elif self.data_layout == "matrix9_xyz":
            if self.x.ndim != 3 or self.x.shape[-2] != 9:
                raise ValueError(
                    f"matrix9_xyz shard must have x of shape (n, 9, n_cg); got {self.x.shape}"
                )
        else:  # "periodogram_1ch"
            if self.x.ndim != 2:
                raise ValueError(
                    f"periodogram_1ch shard must have x of shape (n, n_cg); got {self.x.shape}"
                )
        if self.perlink_latents is not None:
            pl = np.asarray(self.perlink_latents)
            if pl.ndim != 2 or pl.shape[0] != n:
                raise ValueError(
                    f"perlink_latents must have shape (n, n_latent) with n = {n}; "
                    f"got {tuple(pl.shape)}"
                )
        # One realised SNR per SAMPLE, on every layout. Checked here because a
        # per-slot or transposed array would otherwise sail through and quietly
        # mis-stratify every downstream diagnostic.
        if self.mbhb_snr is not None:
            n = int(self.x.shape[0])
            if self.mbhb_snr.shape != (n,):
                raise ValueError(
                    f"mbhb_snr must have shape (n,) = {(n,)}; got "
                    f"{tuple(self.mbhb_snr.shape)}"
                )
            if not np.all(np.asarray(self.mbhb_snr) >= 0.0):
                raise ValueError("mbhb_snr must be non-negative (0 means no transient)")

    def _validate_segmented(self, metadata: SimulationMetadata) -> None:
        n_seg = int(metadata.segments.n_seg)
        n = int(self.x.shape[0])
        want = (n, n_seg, N_POOLED_CHANNELS_SEG, int(metadata.freq.n_cg))
        if self.x.ndim != 4 or tuple(self.x.shape) != want:
            raise ValueError(
                f"{self.data_layout} shard must have x of shape "
                f"(n, n_seg, 22, n_cg) = {want}; got {tuple(self.x.shape)}"
            )
        if self.presence is None:
            raise ValueError(
                f"{self.data_layout} shard must carry `presence` (n, n_seg): the "
                "gap pattern travels inside the data (plan §7.3)."
            )
        if tuple(self.presence.shape) != (n, n_seg):
            raise ValueError(
                f"presence must be (n, n_seg) = {(n, n_seg)}; got {tuple(self.presence.shape)}"
            )
        for name, arr, tail in (
            ("glitch_mask", self.glitch_mask, ()),
            ("glitch_params", self.glitch_params, (4,)),
            ("mbhb_mask", self.mbhb_mask, ()),
            ("mbhb_params", self.mbhb_params, (11,)),
        ):
            if arr is None:
                continue
            if arr.ndim < 3 or tuple(arr.shape[:2]) != (n, n_seg):
                raise ValueError(
                    f"{name} on a segmented shard must be (n, n_seg, n_max{', 4' if tail else ''}); "
                    f"got {tuple(arr.shape)}"
                )
        if self.data_layout == "amplitude6_xyz_seg":
            if self.z_amp is None:
                raise ValueError(
                    "amplitude6_xyz_seg shard must carry `z_amp` "
                    "(n, n_seg, 6, n_fine); got None. Use 'matrix9_xyz_seg' for "
                    "the pooled-only layout."
                )
            n_fine = metadata.freq.effective_n_fine()
            want_z = (n, n_seg, N_AMPLITUDE_CHANNELS_SEG, n_fine)
            if tuple(self.z_amp.shape) != want_z:
                raise ValueError(
                    f"z_amp must be {want_z}; got {tuple(self.z_amp.shape)}"
                )
        elif self.z_amp is not None:
            raise ValueError(
                f"data_layout={self.data_layout!r} carries a z_amp array. Set "
                "data_layout='amplitude6_xyz_seg' or drop z_amp; a silently "
                "ignored amplitude block would make the G10 comparison untestable."
            )

    def save(self, path: str | Path, compress: bool = True) -> None:
        """Write the shard as an npz.

        `compress=True` (default, offline writer) uses zlib. `compress=False`
        (online producer) skips it: for tmpfs shards read-and-deleted within
        seconds, zlib is wasted CPU on the producer's critical path and on the
        trainer's decompression. `np.load` reads either form transparently, so
        readers are unchanged.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "theta": self.theta.astype(np.float32, copy=False),
            "x": self.x.astype(np.float32, copy=False),
            "seed": np.int64(self.seed),
            "channel": np.array(self.channel, dtype="U8"),
            "p_glitch_applied": np.float32(self.p_glitch_applied),
            "split": np.array(self.split, dtype="U8"),
            "data_layout": np.array(self.data_layout, dtype="U32"),
        }
        if self.glitch_mask is not None:
            payload["glitch_mask"] = self.glitch_mask.astype(np.bool_, copy=False)
        if self.glitch_params is not None:
            payload["glitch_params"] = self.glitch_params.astype(np.float32, copy=False)
        if self.mbhb_mask is not None:
            payload["mbhb_mask"] = self.mbhb_mask.astype(np.bool_, copy=False)
        if self.mbhb_params is not None:
            payload["mbhb_params"] = self.mbhb_params.astype(np.float32, copy=False)
        if self.mbhb_snr is not None:
            payload["mbhb_snr"] = self.mbhb_snr.astype(np.float32, copy=False)
        if self.perlink_latents is not None:
            payload["perlink_latents"] = np.asarray(
                self.perlink_latents, dtype=np.float32
            )
        if self.presence is not None:
            payload["presence"] = self.presence.astype(np.bool_, copy=False)
        if self.z_amp is not None:
            # float16 deliberately: `asinh` bounds the range far below the float16
            # max of 65504, and the round-trip error is `a coth(a) * 2^-11`, small
            # against an amplitude whose own scatter is 100%. See
            # data/amplitude_channels.py.
            payload["z_amp"] = self.z_amp.astype(np.float16, copy=False)
        (np.savez_compressed if compress else np.savez)(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "DatasetShard":
        with np.load(path, allow_pickle=False) as npz:
            files = set(npz.files)
            return cls(
                theta=np.asarray(npz["theta"], dtype=np.float32),
                x=np.asarray(npz["x"], dtype=np.float32),
                seed=int(npz["seed"].item()),
                channel=str(npz["channel"].item()),  # type: ignore[arg-type]
                p_glitch_applied=float(npz["p_glitch_applied"].item()),
                split=str(npz["split"].item()) if "split" in files else "train",  # type: ignore[arg-type]
                data_layout=(
                    str(npz["data_layout"].item())  # type: ignore[arg-type]
                    if "data_layout" in files
                    else "periodogram_1ch"
                ),
                glitch_mask=(
                    np.asarray(npz["glitch_mask"], dtype=np.bool_)
                    if "glitch_mask" in files else None
                ),
                glitch_params=(
                    np.asarray(npz["glitch_params"], dtype=np.float32)
                    if "glitch_params" in files else None
                ),
                mbhb_mask=(
                    np.asarray(npz["mbhb_mask"], dtype=np.bool_)
                    if "mbhb_mask" in files else None
                ),
                mbhb_snr=(
                    np.asarray(npz["mbhb_snr"], dtype=np.float32)
                    if "mbhb_snr" in files else None
                ),
                perlink_latents=(
                    np.asarray(npz["perlink_latents"], dtype=np.float32)
                    if "perlink_latents" in files else None
                ),
                mbhb_params=(
                    np.asarray(npz["mbhb_params"], dtype=np.float32)
                    if "mbhb_params" in files else None
                ),
                presence=(
                    np.asarray(npz["presence"], dtype=np.bool_)
                    if "presence" in files else None
                ),
                # Kept in float16 on load: it is the storage dtype and the
                # embedder casts on the way in, so widening here would triple
                # the reader's memory for nothing.
                z_amp=(
                    np.asarray(npz["z_amp"], dtype=np.float16)
                    if "z_amp" in files else None
                ),
            )


def write_metadata_sidecar(root: str | Path, metadata: SimulationMetadata) -> Path:
    """Write SimulationMetadata as <root>/metadata.json, create parent if needed."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    dst = root / "metadata.json"
    dst.write_text(metadata.to_json())
    return dst


def read_metadata_sidecar(root: str | Path) -> SimulationMetadata:
    return SimulationMetadata.from_json((Path(root) / "metadata.json").read_text())


# ---------------------------------------------------------------------------
# ModelCheckpoint
# ---------------------------------------------------------------------------

@dataclass
class ModelCheckpoint:
    """Pickle-backed bundle with everything needed to reconstitute a trained model.

    Saved as a single pickle file. JAX/Haiku params stay as PyTrees; anything
    non-picklable (like JAX closures) must be rebuilt at load time from the
    metadata fields below.
    """

    params: Any  # JAX PyTree
    token_metadata: TokenMetadata
    simulation_metadata: SimulationMetadata
    diffusion_metadata: DiffusionMetadata
    # picklable objects (ZScore, ref_log_psd, etc.); see data.stats.ZScore
    z_score: Any = None
    ref_log_psd: np.ndarray | None = None
    # Cached prewhitener for the XYZ and segmented layouts: a
    # `simreturn.data.whitening.MatrixWhitening` instance (None for the
    # single-channel "periodogram_1ch" layout), pickled into the checkpoint so
    # inference can reproduce the same prewhitening.
    matrix_whitening: Any = None
    # `ShardDataLayout` above is the single source of truth for the set of
    # layouts; this annotation must not drift from it.
    data_layout: ShardDataLayout = "periodogram_1ch"
    training_config: dict[str, Any] = field(default_factory=dict)
    step: int = 0
    best_loss: float | None = None
    # Optional parameter (Polyak) weight-EMA snapshot, same PyTree shape as
    # `params`. None when the run did not maintain a weight EMA; pickles
    # predating this field unpickle to the class default None.
    # `inference.sampling.sample_posterior` draws from this instead of `params`
    # when the run's training_config sets `use_ema_for_sampling=True`.
    ema_params: Any = None
    schema_version: int = SCHEMA_VERSION


# ---------------------------------------------------------------------------
# PosteriorSamples
# ---------------------------------------------------------------------------

PosteriorSource = Literal[
    "simformer",
    "npe",
    "wishart-ns",
    "wishart-mcmc",
    "whittle-ns",
    "whittle-mcmc",
]


@dataclass
class PosteriorSamples:
    """Unified posterior output so every backend feeds the same plots/tests."""

    theta: np.ndarray  # (n_samples, theta_dim)
    schema: ParameterSchema
    source: PosteriorSource
    x_obs: np.ndarray | None = None
    theta_true: np.ndarray | None = None
    log_weights: np.ndarray | None = None  # optional (nested sampling / IS output)
    # Proposal log-density q(theta|x) of THESE draws (physical-theta units), e.g.
    # the simformer's own probability-flow-ODE density. This is the IS *input*
    # (proposal), distinct from `log_weights` (the IS *output*). Computed in the
    # simformer env at sampling time; consumed by
    # `inference.refine.importance_reweight`. See
    # inference/log_prob.log_prob_posterior.
    log_q: np.ndarray | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.theta.ndim != 2:
            raise ValueError(f"theta must be 2D, got shape {self.theta.shape}")
        if self.theta.shape[1] != self.schema.theta_dim:
            raise ValueError(
                f"theta dim {self.theta.shape[1]} != schema dim {self.schema.theta_dim}"
            )
        if self.log_weights is not None and self.log_weights.shape[0] != self.theta.shape[0]:
            raise ValueError("log_weights length must match theta first axis")
        if self.log_q is not None and self.log_q.shape[0] != self.theta.shape[0]:
            raise ValueError("log_q length must match theta first axis")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        kwargs = {
            "theta": np.asarray(self.theta, dtype=np.float32),
            "schema_json": np.array(self.schema.to_json(), dtype=object),
            "source": np.array(self.source, dtype="U32"),
            "extras_json": np.array(json.dumps(self.extras), dtype=object),
            "schema_version": np.int32(SCHEMA_VERSION),
        }
        if self.x_obs is not None:
            kwargs["x_obs"] = np.asarray(self.x_obs, dtype=np.float32)
        if self.theta_true is not None:
            kwargs["theta_true"] = np.asarray(self.theta_true, dtype=np.float32)
        if self.log_weights is not None:
            kwargs["log_weights"] = np.asarray(self.log_weights, dtype=np.float64)
        if self.log_q is not None:
            kwargs["log_q"] = np.asarray(self.log_q, dtype=np.float64)
        np.savez_compressed(path, **kwargs, allow_pickle=True)

    @classmethod
    def load(cls, path: str | Path) -> "PosteriorSamples":
        with np.load(path, allow_pickle=True) as npz:
            schema = ParameterSchema.from_json(str(npz["schema_json"].item()))
            extras = json.loads(str(npz["extras_json"].item()))
            return cls(
                theta=np.asarray(npz["theta"]),
                schema=schema,
                source=str(npz["source"].item()),  # type: ignore[arg-type]
                x_obs=np.asarray(npz["x_obs"]) if "x_obs" in npz.files else None,
                theta_true=np.asarray(npz["theta_true"]) if "theta_true" in npz.files else None,
                log_weights=np.asarray(npz["log_weights"]) if "log_weights" in npz.files else None,
                log_q=np.asarray(npz["log_q"]) if "log_q" in npz.files else None,
                extras=extras,
            )
