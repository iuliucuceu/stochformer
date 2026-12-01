"""Online tmpfs producer: long-running process streaming shards for a trainer.

Model:
  - The producer runs in the `backgrounds` env, owns one GPU, and runs in TWO
    phases inside a SINGLE process (so the XLA JIT cache is warm by the time
    streaming starts):

      Phase A (setup): reuse the OFFLINE writer wholesale
      (`offline_writer.generate_and_save_dataset`) to lay down every persistent
      sidecar a trainer needs - `metadata.json`, `zscore_stats.npz`,
      `ref_log_psd.npy` / `matrix_whitening.npz`, the `shards/test/` probe shard
      and the `reference/obs{i}.npz` bundle (and optionally eryn + post-sim
      checks). These live under the PERSISTENT `data_root` and are saveable. The
      one throwaway bulk shard the offline writer needs to get past its
      early-return is written to `shards/train/` and deleted afterwards.

      Phase B (stream): an infinite, back-pressured loop that emits TWO
      deleted-on-read streams into node-local tmpfs (`stream_root/train` and
      `stream_root/val`), each with its own disjoint RNG family. The trainer
      consumes-and-deletes them. Train and val never share a (theta, x) pair;
      per-shard indexed RNGs + a persisted cursor (`online_state.json`)
      guarantee no shard index is ever produced twice, even across restarts.

  - The consumer (trainer) runs in the `simformer` env via two
    `simreturn.data.shards.OnlineTmpfsShardReader`s (train + val), reads shards,
    deletes them after consumption. See `cli/train.py`.

Shards are published atomically: each is written into a `.tmp/` subdirectory of
its stream (invisible to the reader's non-recursive `*.npz` glob) and then
`os.replace`d into place, so a reader never sees a half-written file.

Layouts: single-channel (`periodogram_1ch`), multi-channel XYZ/AET
(`matrix9_xyz`, from `fine_cholesky_coarse_grain` with glitches and MBHBs, or
from `direct_coarse_wishart`) and the segmented layouts (`matrix9_xyz_seg`,
`amplitude6_xyz_seg`, packed on device). Shards go through the offline writer's
own packers. What differs from offline: the stream RNGs (per shard index, train
and val disjoint), the deleted-on-read tmpfs streams, the `matrix9_xyz` device
packer (`device_pack`, not bit-identical to the host one) and the packed-block
integrity gate, which only the producer turns on.
"""

from __future__ import annotations

import json
import os
import shutil
import signal as _signal
import time
from pathlib import Path
from typing import Any

import numpy as np

# See simulator/templates.py - backgrounds needs x64 to avoid float32 underflow.
import jax
jax.config.update("jax_enable_x64", True)

from ..core.contracts import DatasetShard
from ..core.metadata import SimulationMetadata
from ..core.pacer import banner as _banner
from ..core.parameters import draw_perlink_latents
from ..core.priors import sample_prior
from ..data.shards import TRAINING_DONE_SENTINEL
from ..data.stats import ZScore
from .checks import ChecksConfig
from .offline_writer import (
    EryRunConfig,
    SimRunOptions,
    TestShardsConfig,
    ZSCORE_STATS_FILENAME,
    _segmented_layout,
    _simulate_and_pack_segmented_chunked,
    _simulate_S_cg_chunked,
    _simulate_chunked,
    _theta_driven_glitch,
    _snr_target_box,
    _theta_driven_mbhb,
    _unpack_sim_out,
    generate_and_save_dataset,
    pack_normalized_shard,
)
from .simulate import SimulatorContext
from .templates import load_reference_log_psd

# Default train/val seed offsets. Large distinct primes so the per-shard RNG
# families (built from `seed + offset`) cannot overlap each other, the offline
# setup seed (`seed`), or any offline derived offset.
DEFAULT_TRAIN_SEED_OFFSET = 1_000_003
DEFAULT_VAL_SEED_OFFSET = 2_000_029
# Offsets the offline writer derives from `seed` that the guard below checks
# (numpy prior=seed+0, jax=+17, test=+31, prior-draw-obs=+1009,
# bootstrap-glitch=+4099, obs-glitch=+7919, main-glitch=+257). The online
# train/val offsets must avoid all of these. Not in the set: the segmented
# writer's +11 / +12 / +13 (cold-path gate) and +32 (test-shard glitch), and the
# MBHB / per-link offset blocks near 1e5 / 2e5.
_OFFLINE_SEED_OFFSETS = frozenset({0, 17, 31, 257, 1009, 4099, 7919})

ONLINE_STATE_FILENAME = "online_state.json"
SETUP_SENTINEL_FILENAME = ".online_setup_done"
PRODUCER_TELEMETRY_FILENAME = "producer.jsonl"


#: A transient corruption is rare, and is what the skip-and-re-simulate policy
#: is for. The gate rejecting EVERYTHING is a
#: different animal: it means the bounds are misconfigured, and quietly burning
#: GPU forever while the trainer starves into its watchdog is the worst way to
#: find that out. Fail fast and say why.
MAX_CONSECUTIVE_INTEGRITY_SKIPS = 10


def _assert_gate_is_not_rejecting_everything(n_consecutive: int) -> None:
    if n_consecutive < MAX_CONSECUTIVE_INTEGRITY_SKIPS:
        return
    raise RuntimeError(
        f"the packed-block integrity gate rejected {n_consecutive} consecutive "
        "shards. That is not a transient fault; the bounds are almost certainly "
        "misconfigured (check `online.pack_integrity` against the measured "
        "margins in simulator/pack_integrity), or the whitener / z-score "
        "sidecars do not match this run. Set "
        "`online.pack_integrity: {enabled: false}` to reproduce the pre-run68 "
        "behaviour if that is genuinely what you want."
    )


class _ShardIntegrityFailure(RuntimeError):
    """A shard failed the packed-block gate on every repack. Carries its index.

    Internal to the producer: it is how a writer thread tells the main loop
    WHICH index to re-simulate, since a `Future` carries no other identity.
    """

    def __init__(self, idx: int, is_val: bool, detail: str) -> None:
        super().__init__(f"shard {idx} ({'val' if is_val else 'train'}): {detail}")
        self.idx = int(idx)
        self.is_val = bool(is_val)
        self.detail = detail


def _atomic_write_json(path: Path, obj: dict) -> None:
    """Write a small JSON dict atomically (write `.tmp` then os.replace)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def _append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _gpu_mem_mb() -> float | None:
    """Best-effort producer-GPU memory-in-use in MiB (JAX device stats)."""
    try:
        dev = jax.local_devices()[0]
        stats = dev.memory_stats() or {}
        b = stats.get("bytes_in_use")
        return float(b) / (1024.0 * 1024.0) if b is not None else None
    except Exception:
        return None


def _gpu_mem_peak_mb() -> float | None:
    """Producer-GPU PEAK memory in MiB, high-water mark over the process.

    `bytes_in_use` alone is a LIVE reading, and the telemetry poll happens
    between chunks, when the big fine-grid intermediates have already been
    freed, so it reads a few MiB and never sees the chunk peak. Any argument
    about `sim_chunk_size` headroom needs `peak_bytes_in_use`, so log both and
    never the live one alone.
    """
    try:
        dev = jax.local_devices()[0]
        stats = dev.memory_stats() or {}
        b = stats.get("peak_bytes_in_use")
        return float(b) / (1024.0 * 1024.0) if b is not None else None
    except Exception:
        return None


def _gpu_util_pct() -> float | None:
    """Best-effort producer-GPU utilization % (instantaneous nvidia-smi snapshot).

    Distinguishes a GPU-compute-bound producer (util high -> bigger chunk / more
    producer GPUs help) from a host/transfer-bound one (util low -> the per-shard
    host path is the wall, so async write / more CPUs help instead). Queries the
    producer's own visible device (CUDA_VISIBLE_DEVICES is a single index/UUID
    inside the producer subshell).
    """
    import os
    import shutil
    import subprocess
    if shutil.which("nvidia-smi") is None:
        return None
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", dev, "--query-gpu=utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3.0,
        ).stdout.strip()
        return float(out.splitlines()[0])
    except Exception:
        return None


def _dir_used_mb(path: Path) -> float:
    total = 0
    try:
        for p in path.glob("*.npz"):
            try:
                total += p.stat().st_size
            except OSError:
                pass
    except OSError:
        pass
    return total / (1024.0 * 1024.0)


def _load_zscore(path: Path) -> ZScore:
    """Load a ZScore from a zscore_stats.npz (layout-agnostic).

    Works for the single-channel (theta_dim+1), XYZ 6-band (theta_dim+6) and
    segmented (theta_dim+22, plus 6 identity amplitude nodes on
    `amplitude6_xyz_seg`) stats alike; the per-token node_id is
    regenerated from the layout by `pack_normalized_shard` or, on the segmented
    paths, by `segmented_node_id`, so we only need (mean, std, min_std, kind).
    """
    data = np.load(path)
    kind = str(data["kind"]) if "kind" in data.files else "moment"
    return ZScore(
        mean=np.asarray(data["mean"], dtype=np.float32),
        std=np.asarray(data["std"], dtype=np.float32),
        min_std=float(data["min_std"]),
        kind=kind,
    )


def run_producer(
    root: str | Path,
    metadata: SimulationMetadata,
    *,
    stream_root: str | Path | None = None,
    shard_size: int = 256,
    seed: int = 0,
    sim_chunk_size: int | None = None,
    opts: SimRunOptions | None = None,
    # streams + back-pressure
    val_fraction: float = 0.0,
    max_pending_train: int = 32,
    max_pending_train_gb: float | None = None,
    max_pending_val: int = 8,
    ready_shards: int = 2,
    poll_interval: float = 0.25,
    max_shards: int | None = None,
    # Phase A (setup) artifacts
    test_shards_cfg: TestShardsConfig | None = None,
    eryn_cfg: EryRunConfig | None = None,
    checks_cfg: ChecksConfig | None = None,
    # seeds
    train_seed_offset: int = DEFAULT_TRAIN_SEED_OFFSET,
    val_seed_offset: int = DEFAULT_VAL_SEED_OFFSET,
    # observability
    telemetry: bool = True,
    log_every_n_shards: int = 16,
    orbits_root: str | Path | None = None,
    # host-write overlap
    writer_threads: int = 0,
    # matrix9_xyz device pack (`coherence` only): whiten + decompose on the
    # producer GPU, as the segmented layouts always do. False keeps the host
    # packer, the offline writer's own path; the two are not bit-identical
    # (`tests/test_pack_device_xyz.py` pins their agreement).
    device_pack: bool = True,
    # Packed-block integrity gate (`matrix9_xyz` + `coherence` only). `None` =
    # ON with `PackIntegrityLimits`' defaults; `{"enabled": false}` turns it
    # off; other keys override the bounds. See `pack_integrity`.
    pack_integrity: dict | None = None,
    # How many times one shard index may be re-simulated after the gate fires
    # before the producer gives up on it and moves on. Never kills the run.
    max_integrity_resim: int = 2,
) -> int:
    """Run the two-phase online producer until `max_shards` or SIGTERM/SIGINT.

    Phase A reuses `generate_and_save_dataset` to write all persistent sidecars
    (idempotent / resume-safe). Phase B streams train shards to
    `stream_root/train` and (if `val_fraction > 0`) val shards to
    `stream_root/val`, each deleted-on-read by the trainer.

    `max_shards` caps the TRAIN indices reserved in this call (None =
    unbounded; on a clean run, the train shards produced); used for
    bounded/test runs. The val stream is bounded only by its
    back-pressure buffer (`max_pending_val`).

    Back-pressure: when `max_pending_train_gb` is set, the train
    buffer is capped by BYTES on the stream tmpfs instead of by shard count,
    so the producer keeps banking output through long trainer downtimes
    (validation / probes / plots) and the byte budget, not an arbitrary shard
    count, bounds the /dev/shm footprint (which counts against the job's
    cgroup RAM). `max_pending_train` is ignored in that case.

    Shutdown: besides SIGTERM/SIGINT and `max_shards`, the producer
    exits cleanly when the trainer publishes `<root>/.training_done` at the end
    of its training loop, instead of idling at a full buffer for the hours the
    trainer's end-of-training diagnostics take. A stale sentinel from a prior
    job is removed at startup (the trainer only writes it at loop exit, long
    after the producer boots, so this cannot race).

    Writer overlap: with `writer_threads > 0` the host-side pack+save+rename
    half of each shard (on the host packer, most of the per-shard wall) runs on
    a small thread pool while the main loop keeps the GPU simulating.
    Contracts preserved: cursors are still reserved (persisted) BEFORE each
    sim, so no index is ever produced twice (a crash loses at most the
    in-flight shards as holes, never reuses one); every shard is still
    published atomically; the sentinel and telemetry counts refer to LANDED
    shards (write completed), while `max_shards` bounds RESERVED train indices
    (the same on a clean run; an index the integrity gate skips still uses its
    budget); and the byte-bank / val-buffer caps count on-disk PLUS in-flight
    shards so the pipeline cannot overshoot them. `writer_threads=0` (default)
    runs the same per-shard work synchronously on the main thread.

    Returns the number of train shards produced in this call.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    orbits_root = Path(orbits_root) if orbits_root is not None else root
    stream_root = Path(stream_root) if stream_root is not None else root / "stream"

    opts = opts or SimRunOptions()
    sim_chunk_size = int(sim_chunk_size) if sim_chunk_size is not None else int(shard_size)
    if sim_chunk_size <= 0:
        raise ValueError(f"sim_chunk_size must be positive, got {sim_chunk_size}")
    if shard_size % sim_chunk_size != 0:
        raise ValueError(
            f"shard_size ({shard_size}) must be a multiple of sim_chunk_size "
            f"({sim_chunk_size})."
        )

    # Seed-disjointness guard (no train/val leakage, no reuse vs setup).
    for name, off in (("train", train_seed_offset), ("val", val_seed_offset)):
        if int(off) in _OFFLINE_SEED_OFFSETS:
            raise ValueError(
                f"{name}_seed_offset={off} collides with an offline-derived seed "
                f"offset {sorted(_OFFLINE_SEED_OFFSETS)}; pick a large distinct value."
            )
    if int(train_seed_offset) == int(val_seed_offset):
        raise ValueError("train_seed_offset and val_seed_offset must differ.")

    sim_t0 = time.time()
    val_enabled = float(val_fraction) > 0.0

    # ---------------------------------------------------------------------
    # Phase A: write all persistent sidecars by reusing the offline writer.
    # n_samples=1 is the minimum to get past generate_and_save_dataset's
    # early-return so the bootstrap (zscore_stats), ref/whitening, test shard,
    # obs bundle, and optional eryn/checks all run. The single throwaway bulk
    # shard lands in shards/train/ and is removed afterwards (the real train
    # stream lives under stream_root, never here).
    # ---------------------------------------------------------------------
    setup_sentinel = root / SETUP_SENTINEL_FILENAME
    if setup_sentinel.exists():
        setup_sentinel.unlink()
    # Clear a stale trainer-done sentinel from a previous job on this
    # data_root (e.g. a completed run being resumed for longer training).
    training_done = root / TRAINING_DONE_SENTINEL
    if training_done.exists():
        training_done.unlink()
    _banner("producer", sim_t0, "Phase A: writing persistent sidecars (offline setup) ...")
    # eryn defaults OFF for online setup (it is CPU-bound and would block the
    # stream for a long time); reference posteriors are reused from an offline
    # run or computed post-hoc. Honour an explicitly-enabled eryn_cfg.
    eryn_for_setup = eryn_cfg if (eryn_cfg is not None and eryn_cfg.enabled) else None
    generate_and_save_dataset(
        root=root,
        metadata=metadata,
        n_samples=1,
        split="train",
        shard_size=shard_size,
        seed=int(seed),
        orbits_root=orbits_root,
        sim_chunk_size=sim_chunk_size,
        opts=opts,
        checks_cfg=checks_cfg,
        test_shards_cfg=test_shards_cfg,
        eryn_cfg=eryn_for_setup,
    )
    throwaway = root / "shards" / "train"
    if throwaway.exists():
        shutil.rmtree(throwaway, ignore_errors=True)
    _banner("producer", sim_t0, "Phase A done: sidecars written.")

    # ---------------------------------------------------------------------
    # Phase B setup: rebuild ctx (seed-independent), load sidecars from disk.
    # ---------------------------------------------------------------------
    is_segmented = metadata.segments.enabled
    is_multi = (
        metadata.simulator_draw_method == "direct_coarse_wishart"
        or metadata.channels in ("XYZ", "AET")
    )
    seg_layout = _segmented_layout(metadata) if is_segmented else None
    seg_with_amp = seg_layout == "amplitude6_xyz_seg"
    pack_ctx: Any = None
    node_id_seg: np.ndarray | None = None
    if is_segmented:
        # The segmented packer runs ON DEVICE, inside `_sim_one`, so the writer
        # thread only saves and renames: a host-side pack of every channel and
        # segment would dominate the per-shard wall.
        from .pack_device import build_device_pack_context, segmented_node_id
        from .physics_channels import build_segmented_channel_bases
        from .simulate_segmented import build_segmented_simulator_context
        from .templates import make_noise_signal_models

        models = make_noise_signal_models(metadata, orbits_root=orbits_root)
        ctx: Any = build_segmented_simulator_context(models, metadata)
        bases = build_segmented_channel_bases(models, metadata)
        node_id_seg = segmented_node_id(
            metadata.schema.theta_dim, metadata.segments.n_seg, metadata.freq.n_cg
        )
    # DEPRECATED (2026-11-06): `simulator.draw_method: direct_coarse_wishart`; last used
    # by run23; known issues: none recorded. See DEPRECATED.md.
    elif metadata.simulator_draw_method == "direct_coarse_wishart":
        from .simulate_direct_wishart import build_direct_wishart_context
        ctx = build_direct_wishart_context(metadata, orbits_root=orbits_root)
    else:
        from .simulate import build_simulator_context
        from .templates import make_noise_signal_models
        models = make_noise_signal_models(metadata, orbits_root=orbits_root)
        ctx = build_simulator_context(models, metadata)

    ref_log_psd: np.ndarray | None = None
    whitening: Any = None
    if is_segmented or is_multi:
        from ..data.whitening import MatrixWhitening
        whitening = MatrixWhitening.load(root / "matrix_whitening.npz")
    else:
        ref_log_psd = load_reference_log_psd(root / "ref_log_psd.npy")

    zs = _load_zscore(root / ZSCORE_STATS_FILENAME)
    ####################################################################
    ###  matrix9_xyz DEVICE PACK. Whiten + decompose on the          ###
    ###  producer GPU: the host packer does not scale with writer    ###
    ###  threads, so it caps the stream rate once the sim is fast.   ###
    ###  NOT bit-identical to the host path (einsum against          ###
    ###  `L_ref^{-1}` instead of a solve);                           ###
    ###  `tests/test_pack_device_xyz.py` pins the two. Off -> host   ###
    ###  path.                                                       ###
    ####################################################################
    device_xyz_ctx: Any = None
    if device_pack and is_multi and not is_segmented and whitening is not None:
        repr_kind = metadata.preprocessing.cross_channel_repr
        if repr_kind != "coherence":
            print(
                f"[producer] device_pack requested but cross_channel_repr="
                f"{repr_kind!r}; only 'coherence' has a device mirror, staying on "
                "the host packer.",
                flush=True,
            )
        else:
            from .pack_device import build_device_xyz_pack_context
            device_xyz_ctx = build_device_xyz_pack_context(
                whitening, cross_channel_repr=repr_kind,
            )
            print(
                "[producer] device pack ON (matrix9_xyz): whiten+decompose on the "
                f"producer GPU, n_cg={device_xyz_ctx.n_cg}",
                flush=True,
            )
    ####################################################################
    if is_segmented:
        # Built AFTER the z-score is loaded so the device packer folds it in;
        # the coarse whitener is re-read from disk above only to keep the
        # non-segmented paths' sidecar contract, and `bases` is the authority
        # here (it is what Phase A wrote).
        w_coarse, b_coarse = bases["coarse"]
        w_fine, _ = bases["fine"]
        pack_ctx = build_device_pack_context(
            w_coarse, b_coarse,
            whitening_fine=w_fine if seg_with_amp else None,
            z_score=zs if metadata.preprocessing.z_score_data else None,
            theta_dim=metadata.schema.theta_dim,
        )
    ####################################################################
    ###  PACKED-BLOCK INTEGRITY GATE. Physics invariants on the      ###
    ###  pre-z-score block, checked in the shard's pack step before  ###
    ###  the shard is published, for a few reductions over an array  ###
    ###  already in host RAM. ON by default: a corrupt shard can     ###
    ###  pass every other check (valid npz CRC, no GPU fault         ###
    ###  recorded, and it regenerates cleanly from its own seeds).   ###
    ###  `matrix9_xyz` with `coherence` only: the segmented packer   ###
    ###  has its own path.                                           ###
    ####################################################################
    from .pack_integrity import PackIntegrityLimits, ShardIntegrityError

    #  `coherence` only: the Cauchy-Schwarz bound the gate leans on does not
    #  exist in the `linear` layout, whose cross channels span 5+ decades by
    #  design. `pack_normalized_shard` enforces the same condition; this mirror
    #  exists so the startup line does not claim a gate that will not run.
    integrity_limits = (
        PackIntegrityLimits.from_config(
            {} if pack_integrity is None else pack_integrity
        )
        if (
            is_multi and not is_segmented
            and metadata.preprocessing.cross_channel_repr == "coherence"
        ) else None
    )
    if integrity_limits is not None:
        print(
            f"[producer] integrity gate ON: |g| <= "
            f"{integrity_limits.max_abs_coherence:g}, log10 diag <= "
            f"{integrity_limits.max_log10_diag:g}; up to {max_integrity_resim} "
            "re-simulations per offending shard index",
            flush=True,
        )
    ####################################################################
    glitch_capable = (
        is_segmented or isinstance(ctx, SimulatorContext)
    ) and int(getattr(ctx, "glitch_n_max", 0)) > 0
    theta_driven = _theta_driven_glitch(metadata)
    theta_driven_mb = _theta_driven_mbhb(metadata)
    # MBHB is fine-grid single-chunk only (the segmented writer does not pass
    # an MBHB increment; `validate_mbhb` refuses that combination upstream).
    mbhb_capable = (
        (not is_segmented)
        and isinstance(ctx, SimulatorContext)
        and int(getattr(ctx, "mbhb_n_max", 0)) > 0
    )
    # SNR-targeted MBHB amplitudes: resolved ONCE here so every shard in
    # the stream uses the same box as the obs bundle written in Phase A.
    mbhb_snr_target_box = _snr_target_box(metadata)
    t_obs = metadata.freq.t_obs_seconds

    train_dir = stream_root / "train"
    val_dir = stream_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    if val_enabled:
        val_dir.mkdir(parents=True, exist_ok=True)

    telemetry_path = root / "telemetry" / PRODUCER_TELEMETRY_FILENAME
    if telemetry:
        telemetry_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume cursors (next index to produce per stream). Persisted BEFORE each
    # shard is written (reserve-then-produce) so a crash never re-emits an index
    # the trainer may already have consumed.
    state_path = root / ONLINE_STATE_FILENAME
    train_idx = 0
    val_idx = 0
    if state_path.exists():
        try:
            st = json.loads(state_path.read_text())
            train_idx = int(st.get("train_next", 0))
            val_idx = int(st.get("val_next", 0))
            _banner("producer", sim_t0,
                    f"resuming cursors: train_next={train_idx} val_next={val_idx}")
        except Exception:
            pass

    train_seed_base = int(seed) + int(train_seed_offset)
    val_seed_base = int(seed) + int(val_seed_offset)
    train_key_base = jax.random.PRNGKey(train_seed_base + 17)
    val_key_base = jax.random.PRNGKey(val_seed_base + 17)
    jit_state: dict = {"announced": False}

    # Graceful shutdown.
    stop = {"now": False}

    def _graceful(*_a: Any) -> None:
        stop["now"] = True

    try:
        _signal.signal(_signal.SIGTERM, _graceful)
        _signal.signal(_signal.SIGINT, _graceful)
    except ValueError:
        # signal.signal only works in the main thread; a threaded harness
        # (tests) stops the producer via max_shards / .training_done instead.
        pass

    def _sim_one(idx: int, *, is_val: bool) -> tuple:
        """Main-thread half of a shard: per-shard RNGs + GPU sim.

        Returns the payload
        `(idx, is_val, thetas, x, z_amp, gmask, gparams, mmask, mparams, msnr,
        t_sim)` with everything the writer half needs (the three MBHB entries
        are None on the segmented layouts). All arrays are host numpy (the chunked sim
        helpers device_get internally), so a payload can safely be handed to a
        writer thread while the next sim is dispatched.

        `z_amp` is None on every layout except `amplitude6_xyz_seg`. On the
        SEGMENTED paths `x` is already the PACKED float32 block rather than the
        raw sample covariance, because the packer runs on device here instead
        of in the writer thread.
        """
        seed_base = val_seed_base if is_val else train_seed_base
        key_base = val_key_base if is_val else train_key_base
        # Per-shard indexed RNGs: shard `idx` is fully determined by `idx`, so a
        # restart at the persisted cursor never reproduces a consumed shard, and
        # train/val streams never share a draw (disjoint seed_base + stream tag).
        theta_rng = np.random.default_rng(np.random.SeedSequence([seed_base, 0, idx]))
        glitch_rng = (
            np.random.default_rng(np.random.SeedSequence([seed_base, 1, idx]))
            if glitch_capable else None
        )
        # Stream tag 2: disjoint from theta (0) and glitch (1) at the same
        # (seed_base, idx), so the MBHB draw cannot shadow either and shard `idx`
        # stays a pure function of `idx` (the never-repeat guarantee).
        mbhb_rng = (
            np.random.default_rng(np.random.SeedSequence([seed_base, 2, idx]))
            if mbhb_capable else None
        )
        # Stream tag 4: disjoint from theta (0), glitch (1), MBHB (2) and the
        # MBHB SNR target (3) at the same (seed_base, idx). The per-link latents
        # (the arm-antisymmetric TM contrasts of `per_link_tm_grouping: arm`)
        # are DRAWN here and not inferred, so shard `idx` stays a pure function
        # of `idx` including them.
        perlink_rng = np.random.default_rng(
            np.random.SeedSequence([seed_base, 4, idx])
        )
        shard_key = jax.random.fold_in(key_base, idx)
        _t_sim0 = time.time()
        thetas = sample_prior(metadata.schema, shard_size, theta_rng).astype(np.float32)
        perlink_latents = draw_perlink_latents(
            metadata.schema, perlink_rng, shard_size
        )

        if is_segmented:
            if perlink_latents is not None:
                # The segmented packer has its own simulate path; rather than
                # half-wire it, refuse.
                raise NotImplementedError(
                    "per-link latents (schema.per_link_tm_grouping: arm) are not "
                    "wired through the SEGMENTED producer path."
                )
            x, z_amp, gmask, gparams = _simulate_and_pack_segmented_chunked(
                thetas, ctx, pack_ctx, shard_key, sim_chunk_size,
                with_amplitudes=seg_with_amp,
                apply_zscore=metadata.preprocessing.z_score_data,
                glitch_rng=glitch_rng, presence=None,
                opts=opts, sim_t0=sim_t0, jit_state=jit_state,
            )
            return (idx, is_val, thetas, x, z_amp, gmask, gparams, None, None,
                    None, time.time() - _t_sim0)

        if is_multi:
            sim_out = _simulate_S_cg_chunked(
                thetas, ctx, shard_key, sim_chunk_size,
                opts=opts, sim_t0=sim_t0, jit_state=jit_state,
                glitch_rng=glitch_rng, t_obs_seconds=t_obs,
                return_glitch_inputs=glitch_capable,
                schema=metadata.schema, theta_driven_glitch=theta_driven,
                mbhb_rng=mbhb_rng, return_mbhb_inputs=mbhb_capable,
                theta_driven_mbhb=theta_driven_mb,
                snr_target_box=mbhb_snr_target_box,
                mbhb_snr_seed=seed_base,
                # The SHARD index, not the chunk index: without it every shard
                # in the stream draws the same target SNRs (see
                # `offline_writer._simulate_chunked`).
                mbhb_snr_stream_index=idx,
                perlink_latents=perlink_latents,
            )
        else:
            sim_out = _simulate_chunked(
                thetas, ctx, shard_key, sim_chunk_size,
                opts=opts, sim_t0=sim_t0, jit_state=jit_state,
                glitch_rng=glitch_rng, t_obs_seconds=t_obs,
                return_glitch_inputs=glitch_capable,
                schema=metadata.schema, theta_driven_glitch=theta_driven,
                mbhb_rng=mbhb_rng, return_mbhb_inputs=mbhb_capable,
                theta_driven_mbhb=theta_driven_mb,
                snr_target_box=mbhb_snr_target_box,
                mbhb_snr_seed=seed_base,
                # The SHARD index, not the chunk index: without it every shard
                # in the stream draws the same target SNRs (see
                # `offline_writer._simulate_chunked`).
                mbhb_snr_stream_index=idx,
                perlink_latents=perlink_latents,
            )
        x, gmask, gparams, mmask, mparams, msnr = _unpack_sim_out(
            sim_out, have_glitch=glitch_capable, have_mbhb=mbhb_capable,
        )
        return (idx, is_val, thetas, x, None, gmask, gparams, mmask, mparams,
                msnr, time.time() - _t_sim0)

    def _pack_write_one(stream_dir: Path, payload: tuple) -> tuple[bool, float, int]:
        """Writer half of a shard: pack + save + atomic rename.

        Thread-safe: touches only the payload arrays plus read-only sidecar
        objects (metadata / zs / whitening / ref_log_psd) and writes a file
        named by its unique `idx`. Returns `(is_val, t_write, n_bytes)`.
        """
        (idx, is_val, thetas, x, z_amp, gmask, gparams, mmask, mparams,
         msnr, _t_sim) = payload
        seed_base = val_seed_base if is_val else train_seed_base
        _t_write0 = time.time()
        if is_segmented:
            # `x` arrived already packed (and z-scored, if the run z-scores)
            # from the device. Only theta is left, and it is
            # (shard_size, theta_dim): negligible.
            theta_out = thetas
            if metadata.preprocessing.normalize_params:
                theta_out = metadata.schema.normalize(thetas).astype(np.float32)
            if metadata.preprocessing.z_score_data:
                theta_out = zs(
                    theta_out, node_id_seg[:metadata.schema.theta_dim]
                ).astype(np.float32)
            shard = DatasetShard(
                theta=np.asarray(theta_out, dtype=np.float32),
                x=x,
                data_layout=seg_layout,
                seed=seed_base,
                split=("val" if is_val else "train"),
                channel=metadata.channels,
                p_glitch_applied=metadata.glitch.effective_per_sample_probability(
                    metadata.t_chunk_seconds
                ),
                # All-present. The gap pattern is a TRAINING-time augmentation
                # (`data/gaps.py`), so the same shard is seen under many
                # patterns; baking one in here would fix one per sample.
                presence=np.ones((x.shape[0], metadata.segments.n_seg), dtype=bool),
                z_amp=z_amp,
                glitch_mask=gmask,
                glitch_params=gparams,
            )
        else:
            # REPACK-ON-VIOLATION. The simulation output is already in host RAM
            # and a pack is cheap next to a simulation, so the cheapest response
            # to a TRANSIENT fault is simply to do it again from the same `x`.
            # Only if the block is reproducibly bad does this escalate to the
            # caller, which re-simulates the index. A corruption that does not
            # reproduce from the seeds is exactly the case a repack fixes.
            _attempts = 1 if integrity_limits is None else 3
            for _try in range(_attempts):
                try:
                    shard = pack_normalized_shard(
                        thetas, x, metadata,
                        ref_log_psd=ref_log_psd, whitening=whitening, zs=zs,
                        seed=seed_base, split=("val" if is_val else "train"),
                        glitch_mask=gmask, glitch_params=gparams,
                        mbhb_mask=mmask, mbhb_params=mparams, mbhb_snr=msnr,
                        # None unless matrix9_xyz + coherence + device_pack; then
                        # the whiten+decompose runs on the producer GPU. Safe from
                        # the writer threads: the jit is built cold-path, so this
                        # only dispatches.
                        device_ctx=device_xyz_ctx,
                        integrity=integrity_limits,
                    )
                    break
                except ShardIntegrityError as exc:
                    print(
                        f"[producer] INTEGRITY: shard {idx} "
                        f"({'val' if is_val else 'train'}) failed the packed-block "
                        f"gate on repack {_try + 1}/{_attempts}: {exc}",
                        flush=True,
                    )
                    if _try == _attempts - 1:
                        raise _ShardIntegrityFailure(idx, is_val, str(exc)) from exc
        # Atomic publish: write to a `.tmp/` SUBDIR (invisible to the reader's
        # non-recursive `*.npz` glob), then os.replace into place (atomic on the
        # same tmpfs). The temp name ends in `.npz` because DatasetShard.save ->
        # np.savez_compressed APPENDS `.npz` to any path not already ending in it
        # (so a `<idx>.npz.partial` temp would actually be written as
        # `<idx>.npz.partial.npz` and the rename would fail).
        tmp_dir = stream_dir / ".tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = tmp_dir / f"{idx:06d}.npz"
        shard.save(tmp, compress=False)  # tmpfs + read-and-delete: skip zlib (CPU)
        final = stream_dir / f"{idx:06d}.npz"
        os.replace(tmp, final)
        try:
            n_bytes = final.stat().st_size
        except OSError:
            n_bytes = 0
        return is_val, time.time() - _t_write0, n_bytes

    def _produce_one(
        stream_dir: Path, idx: int, *, is_val: bool
    ) -> tuple[float, float, bool]:
        """Synchronous produce (writer_threads=0): sim + pack + write inline.

        Same RNG draws and the same per-shard work as the async loop, all on
        the main thread.

        Returns `(t_sim, t_write, landed)`. `landed` is False only when the
        integrity gate rejected the index on every attempt, so the caller must
        not count it as produced: over-counting would fire the readiness
        sentinel on a shard that is not on disk.
        """
        t_sim = 0.0
        for attempt in range(int(max_integrity_resim) + 1):
            payload = _sim_one(idx, is_val=is_val)
            t_sim += payload[-1]
            try:
                _is_val, t_write, _n_bytes = _pack_write_one(stream_dir, payload)
            except _ShardIntegrityFailure as exc:
                # Same policy as the async loop: re-simulate a bounded number of
                # times, then skip the index rather than kill the run.
                if attempt >= int(max_integrity_resim):
                    _banner("producer", sim_t0,
                            f"INTEGRITY: shard {idx} still bad after "
                            f"{attempt} re-simulations; SKIPPING it. {exc.detail}")
                    return t_sim, 0.0, False
                _banner("producer", sim_t0,
                        f"INTEGRITY: shard {idx} failed the gate; re-simulating "
                        f"(attempt {attempt + 1}/{int(max_integrity_resim)})")
                continue
            return t_sim, t_write, True
        return t_sim, 0.0, False

    def _persist_cursors() -> None:
        _atomic_write_json(state_path, {"train_next": train_idx, "val_next": val_idx})

    # Heartbeat / telemetry accounting.
    train_produced = 0
    val_produced = 0
    last_beat = time.time()
    last_beat_train = 0
    last_beat_val = 0
    backpressure_s_since_beat = 0.0
    sim_s_since_beat = 0.0      # producer per-shard attribution: GPU sim+draw ...
    write_s_since_beat = 0.0    # ... vs host-side pack+save+rename
    made_since_beat = 0
    sentinel_written = False

    bank_cap_bytes = (
        int(float(max_pending_train_gb) * 1024**3)
        if max_pending_train_gb is not None else None
    )
    bank_str = (
        f"bank={max_pending_train_gb:g}GB" if bank_cap_bytes is not None
        else f"bank={max_pending_train} shards"
    )
    # Report the LAYOUT, not `is_multi`, which is True for a segmented run too
    # (channels == XYZ) and would read as a single-chunk stream in the log.
    layout_str = (
        f"layout={seg_layout}, n_seg={metadata.segments.n_seg}, "
        f"n_block={metadata.segments.n_block}, pack=device"
        if is_segmented else f"multi={is_multi}"
    )
    _banner("producer", sim_t0,
            f"Phase B: streaming ({layout_str}, glitch={glitch_capable}, "
            f"mbhb={mbhb_capable}, "
            f"val={'on' if val_enabled else 'off'}, {bank_str}) -> {stream_root}")

    if int(writer_threads) > 0:
        # ------------------------------------------------------------------
        # Async-writer streaming loop: overlap the host pack+write
        # half of each shard with the GPU sim of the next one. Contracts
        # preserved (see docstring): reserve-before-produce cursors, atomic
        # publish, landed-count sentinel/max_shards/telemetry, caps count
        # on-disk + in-flight. Worker errors re-raise in this loop.
        # ------------------------------------------------------------------
        from concurrent.futures import (
            FIRST_COMPLETED, Future, ThreadPoolExecutor, wait as _fwait,
        )

        n_workers = int(writer_threads)
        max_inflight = n_workers + 2      # small task queue keeps workers hot
        pool = ThreadPoolExecutor(
            max_workers=n_workers, thread_name_prefix="shard-writer"
        )
        inflight: list[Future] = []
        inflight_train = 0                # submitted-but-not-landed, per stream
        inflight_val = 0
        # Indices whose pack failed the integrity gate and are owed a fresh
        # simulation, plus how many times each has already been retried. The
        # cursor was reserved and persisted before the shard was produced, and
        # the shard was never published, so re-producing the SAME index breaks
        # no contract: the never-repeat guarantee is about what the TRAINER
        # sees, and it saw nothing.
        redo: list[tuple[int, bool]] = []
        resim_attempts: dict[tuple[int, bool], int] = {}
        integrity_skipped = 0
        consecutive_integrity_skips = 0
        shard_bytes_est = 0.0             # EMA of landed shard bytes (byte-cap check)
        writer_wait_s_since_beat = 0.0    # main loop blocked on writers
        train_reserved = 0                # reserved this run; landed lags by inflight

        def _reap(*, block: bool) -> None:
            """Collect finished writer futures (re-raising worker errors).

            The one exception is `_ShardIntegrityFailure`, which is a routing
            signal rather than an error: it queues its index for a fresh
            simulation, or skips it once the retry budget is spent.
            """
            nonlocal inflight_train, inflight_val, shard_bytes_est
            nonlocal train_produced, val_produced, write_s_since_beat, made_since_beat
            nonlocal integrity_skipped, consecutive_integrity_skips
            if not inflight:
                return
            if block:
                _fwait(inflight, return_when=FIRST_COMPLETED)
            for f in [f for f in inflight if f.done()]:
                inflight.remove(f)
                try:
                    was_val, t_write, n_bytes = f.result()  # re-raises writer errors
                except _ShardIntegrityFailure as exc:
                    # NOT fatal. The index goes back on the queue for a fresh
                    # simulation; only a reproducibly-bad index is skipped, and
                    # even then the stream continues: losing one shard is not
                    # worth killing a multi-day run over.
                    if exc.is_val:
                        inflight_val -= 1
                    else:
                        inflight_train -= 1
                    key = (exc.idx, exc.is_val)
                    n_done = resim_attempts.get(key, 0)
                    if n_done >= int(max_integrity_resim):
                        integrity_skipped += 1
                        consecutive_integrity_skips += 1
                        _banner("producer", sim_t0,
                                f"INTEGRITY: shard {exc.idx} still bad after "
                                f"{n_done} re-simulations; SKIPPING it "
                                f"({integrity_skipped} skipped this run). "
                                f"{exc.detail}")
                        _assert_gate_is_not_rejecting_everything(
                            consecutive_integrity_skips
                        )
                    else:
                        resim_attempts[key] = n_done + 1
                        redo.append(key)
                        _banner("producer", sim_t0,
                                f"INTEGRITY: shard {exc.idx} failed the gate; "
                                f"re-simulating (attempt {n_done + 1}/"
                                f"{int(max_integrity_resim)})")
                    continue
                write_s_since_beat += t_write
                made_since_beat += 1
                if n_bytes > 0:
                    shard_bytes_est = (
                        float(n_bytes) if shard_bytes_est <= 0.0
                        else 0.9 * shard_bytes_est + 0.1 * float(n_bytes)
                    )
                consecutive_integrity_skips = 0
                if was_val:
                    inflight_val -= 1
                    val_produced += 1
                else:
                    inflight_train -= 1
                    train_produced += 1

        _banner("producer", sim_t0,
                f"async writers: {n_workers} threads, max {max_inflight} in flight")
        try:
            while True:
                _reap(block=False)
                stop_reserving = (
                    stop["now"]
                    or (max_shards is not None and train_reserved >= max_shards)
                    or training_done.exists()
                )
                if stop_reserving and not inflight:
                    if training_done.exists():
                        _banner("producer", sim_t0,
                                f"trainer published {training_done.name}; stopping cleanly")
                    break

                train_pending_paths = list(train_dir.glob("*.npz"))
                train_pending = len(train_pending_paths)
                val_pending = len(list(val_dir.glob("*.npz"))) if val_enabled else 0
                if bank_cap_bytes is not None:
                    train_pending_bytes = 0
                    for p in train_pending_paths:
                        try:
                            train_pending_bytes += p.stat().st_size
                        except OSError:
                            pass
                    _est = shard_bytes_est if shard_bytes_est > 0.0 else 64.0 * 1024**2
                    train_has_room = (
                        train_pending_bytes + inflight_train * _est < bank_cap_bytes
                    )
                else:
                    train_has_room = train_pending + inflight_train < max_pending_train

                made = False
                if not stop_reserving:
                    if redo and len(inflight) < max_inflight:
                        # Owed a re-simulation. Ahead of new work and ahead of
                        # the back-pressure check: this index is already
                        # reserved and the stream is short by one shard until it
                        # lands, so deferring it behind the bank cap could stall
                        # a starving trainer for no reason.
                        r_idx, r_is_val = redo.pop(0)
                        payload = _sim_one(r_idx, is_val=r_is_val)
                        sim_s_since_beat += payload[-1]
                        if r_is_val:
                            inflight_val += 1
                        else:
                            inflight_train += 1
                        inflight.append(pool.submit(
                            _pack_write_one,
                            val_dir if r_is_val else train_dir, payload,
                        ))
                        made = True
                    elif len(inflight) >= max_inflight:
                        # Writers are the wall right now: throttle the GPU loop.
                        _tw0 = time.time()
                        _reap(block=True)
                        writer_wait_s_since_beat += time.time() - _tw0
                        made = True  # a shard landed
                    elif val_enabled and val_pending + inflight_val < max_pending_val:
                        idx = val_idx
                        val_idx += 1
                        _persist_cursors()  # reserve before producing
                        payload = _sim_one(idx, is_val=True)
                        sim_s_since_beat += payload[-1]
                        inflight_val += 1
                        inflight.append(pool.submit(_pack_write_one, val_dir, payload))
                        made = True
                    elif train_has_room:
                        idx = train_idx
                        train_idx += 1
                        train_reserved += 1
                        _persist_cursors()  # reserve before producing
                        payload = _sim_one(idx, is_val=False)
                        sim_s_since_beat += payload[-1]
                        inflight_train += 1
                        inflight.append(pool.submit(_pack_write_one, train_dir, payload))
                        made = True

                if not made:
                    if inflight:
                        # Draining, or bank full with writes still in flight:
                        # wait on a landing rather than busy-polling.
                        _tw0 = time.time()
                        _reap(block=True)
                        writer_wait_s_since_beat += time.time() - _tw0
                    else:
                        backpressure_s_since_beat += poll_interval
                        time.sleep(poll_interval)

                if not sentinel_written and train_produced >= max(1, int(ready_shards)):
                    _atomic_write_json(
                        setup_sentinel,
                        {"ts": time.time(), "ready": True, "val": val_enabled,
                         "ready_shards": int(ready_shards)},
                    )
                    sentinel_written = True
                    _banner("producer", sim_t0,
                            f"streaming live ({train_produced} train + {val_produced} val landed); "
                            f"wrote sentinel {setup_sentinel.name}")

                now = time.time()
                if (
                    (train_produced + val_produced) - (last_beat_train + last_beat_val) >= log_every_n_shards
                    or now - last_beat >= opts.pacer_every_seconds
                ):
                    dt = max(now - last_beat, 1e-6)
                    d_train = train_produced - last_beat_train
                    d_val = val_produced - last_beat_val
                    train_rate = d_train / dt
                    val_rate = d_val / dt
                    bp_frac = min(1.0, backpressure_s_since_beat / dt)
                    ww_frac = min(1.0, writer_wait_s_since_beat / dt)
                    gpu_mb = _gpu_mem_mb()
                    gpu_peak_mb = _gpu_mem_peak_mb()
                    gpu_util = _gpu_util_pct()
                    n_made = max(made_since_beat, 1)
                    t_sim_mean = sim_s_since_beat / n_made
                    t_write_mean = write_s_since_beat / n_made
                    busy = sim_s_since_beat + write_s_since_beat
                    write_frac = write_s_since_beat / busy if busy > 0 else 0.0
                    tmpfs_train_mb = _dir_used_mb(train_dir)
                    if bank_cap_bytes is not None:
                        pending_t_str = (
                            f"t={train_pending} ({tmpfs_train_mb/1024.0:.1f}/"
                            f"{max_pending_train_gb:g}GB)"
                        )
                    else:
                        pending_t_str = f"t={train_pending}/{max_pending_train}"
                    _banner("producer", sim_t0,
                            f"train={train_produced} (+{d_train}, {train_rate:.2f}/s) "
                            f"val={val_produced} (+{d_val}, {val_rate:.2f}/s) "
                            f"pending {pending_t_str} v={val_pending}/{max_pending_val} "
                            f"inflight={len(inflight)}/{max_inflight} "
                            f"backpressure={bp_frac:.0%} writer_wait={ww_frac:.0%} "
                            f"sim={t_sim_mean:.2f}s write={t_write_mean:.2f}s"
                            + (f" gpu_util={gpu_util:.0f}%" if gpu_util is not None else "")
                            + (f" gpu_mem={gpu_mb:.0f}MiB" if gpu_mb is not None else "")
                            # PEAK, not the live reading: the poll lands between
                            # chunks, so `gpu_mem` alone reads a few MiB and says
                            # nothing about the fine-grid chunk intermediate.
                            + (f" gpu_peak={gpu_peak_mb/1024.0:.1f}GiB"
                               if gpu_peak_mb is not None else ""))
                    if telemetry:
                        _append_jsonl(telemetry_path, {
                            "t": now - sim_t0,
                            "train_total": train_produced,
                            "val_total": val_produced,
                            "train_rate_shards_s": train_rate,
                            "val_rate_shards_s": val_rate,
                            "samples_rate_s": (d_train + d_val) * shard_size / dt,
                            "train_pending": train_pending,
                            "val_pending": val_pending,
                            "max_pending_train": max_pending_train,
                            "max_pending_train_gb": max_pending_train_gb,
                            "max_pending_val": max_pending_val,
                            "backpressure_frac": bp_frac,
                            # per-shard attribution: sim (main thread) vs pack+write (workers)
                            "t_sim_mean_s": t_sim_mean,
                            "t_write_mean_s": t_write_mean,
                            "write_frac": write_frac,
                            # async-writer extras
                            "writer_threads": n_workers,
                            "writer_inflight": len(inflight),
                            "writer_wait_frac": ww_frac,
                            "gpu_util_pct": gpu_util,
                            "gpu_mem_mb": gpu_mb,
                            "gpu_mem_peak_mb": gpu_peak_mb,
                            "tmpfs_train_mb": tmpfs_train_mb,
                            "tmpfs_val_mb": _dir_used_mb(val_dir) if val_enabled else 0.0,
                        })
                    last_beat = now
                    last_beat_train = train_produced
                    last_beat_val = val_produced
                    backpressure_s_since_beat = 0.0
                    writer_wait_s_since_beat = 0.0
                    sim_s_since_beat = 0.0
                    write_s_since_beat = 0.0
                    made_since_beat = 0
        finally:
            pool.shutdown(wait=True)

        _persist_cursors()
        _banner("producer", sim_t0,
                f"stopped: produced train={train_produced} val={val_produced} this run")
        return train_produced

    # Reservation counter, not a landing counter. On a clean run these are
    # identical (every reserved index lands), but a shard skipped by the
    # integrity gate must still consume its budget: bounding on `train_produced`
    # would make a persistently-failing gate reserve indices forever.
    sync_train_reserved = 0
    consecutive_integrity_skips = 0
    while not stop["now"]:
        if max_shards is not None and sync_train_reserved >= max_shards:
            break
        if training_done.exists():
            _banner("producer", sim_t0,
                    f"trainer published {training_done.name}; stopping cleanly")
            break

        train_pending_paths = list(train_dir.glob("*.npz"))
        train_pending = len(train_pending_paths)
        val_pending = len(list(val_dir.glob("*.npz"))) if val_enabled else 0
        if bank_cap_bytes is not None:
            train_pending_bytes = 0
            for p in train_pending_paths:
                try:
                    train_pending_bytes += p.stat().st_size
                except OSError:
                    pass
            train_has_room = train_pending_bytes < bank_cap_bytes
        else:
            train_has_room = train_pending < max_pending_train

        made = False
        # Keep the (small) val buffer topped first so a validation pass never
        # starves; then fill train with the remaining throughput.
        if val_enabled and val_pending < max_pending_val:
            idx = val_idx
            val_idx += 1
            _persist_cursors()  # reserve before producing
            _ts, _tw, _landed = _produce_one(val_dir, idx, is_val=True)
            sim_s_since_beat += _ts; write_s_since_beat += _tw; made_since_beat += 1
            val_produced += int(_landed)
            made = True
        elif train_has_room:
            idx = train_idx
            train_idx += 1
            _persist_cursors()  # reserve before producing
            sync_train_reserved += 1
            _ts, _tw, _landed = _produce_one(train_dir, idx, is_val=False)
            sim_s_since_beat += _ts; write_s_since_beat += _tw; made_since_beat += 1
            train_produced += int(_landed)
            consecutive_integrity_skips = (
                0 if _landed else consecutive_integrity_skips + 1
            )
            _assert_gate_is_not_rejecting_everything(consecutive_integrity_skips)
            made = True

        if not made:
            backpressure_s_since_beat += poll_interval
            time.sleep(poll_interval)

        # Sentinel: signal "ready" only once the producer has a head start of
        # `max(1, ready_shards)` train shards on disk (sidecars are already
        # written; JIT is warm). The trainer gates its boot on this file, so this
        # delays it until the sim "gets going" and its first batches do not
        # starve a cold stream. The val buffer is filled first (the loop
        # prioritises it), so it is ready too by the time train reaches the
        # threshold.
        if not sentinel_written and train_produced >= max(1, int(ready_shards)):
            _atomic_write_json(
                setup_sentinel,
                {"ts": time.time(), "ready": True, "val": val_enabled,
                 "ready_shards": int(ready_shards)},
            )
            sentinel_written = True
            _banner("producer", sim_t0,
                    f"streaming live ({train_produced} train + {val_produced} val buffered); "
                    f"wrote sentinel {setup_sentinel.name}")

        # Heartbeat + telemetry row.
        now = time.time()
        if (
            (train_produced + val_produced) - (last_beat_train + last_beat_val) >= log_every_n_shards
            or now - last_beat >= opts.pacer_every_seconds
        ):
            dt = max(now - last_beat, 1e-6)
            d_train = train_produced - last_beat_train
            d_val = val_produced - last_beat_val
            train_rate = d_train / dt
            val_rate = d_val / dt
            bp_frac = min(1.0, backpressure_s_since_beat / dt)
            gpu_mb = _gpu_mem_mb()
            gpu_peak_mb = _gpu_mem_peak_mb()
            gpu_util = _gpu_util_pct()
            n_made = max(made_since_beat, 1)
            t_sim_mean = sim_s_since_beat / n_made           # mean GPU sim+draw / shard
            t_write_mean = write_s_since_beat / n_made        # mean host pack+save / shard
            busy = sim_s_since_beat + write_s_since_beat
            write_frac = write_s_since_beat / busy if busy > 0 else 0.0
            tmpfs_train_mb = _dir_used_mb(train_dir)
            if bank_cap_bytes is not None:
                pending_t_str = (
                    f"t={train_pending} ({tmpfs_train_mb/1024.0:.1f}/"
                    f"{max_pending_train_gb:g}GB)"
                )
            else:
                pending_t_str = f"t={train_pending}/{max_pending_train}"
            _banner("producer", sim_t0,
                    f"train={train_produced} (+{d_train}, {train_rate:.2f}/s) "
                    f"val={val_produced} (+{d_val}, {val_rate:.2f}/s) "
                    f"pending {pending_t_str} v={val_pending}/{max_pending_val} "
                    f"backpressure={bp_frac:.0%}  sim={t_sim_mean:.2f}s write={t_write_mean:.2f}s "
                    f"(write {write_frac:.0%})"
                    + (f" gpu_util={gpu_util:.0f}%" if gpu_util is not None else "")
                    + (f" gpu_mem={gpu_mb:.0f}MiB" if gpu_mb is not None else ""))
            if telemetry:
                _append_jsonl(telemetry_path, {
                    "t": now - sim_t0,
                    "train_total": train_produced,
                    "val_total": val_produced,
                    "train_rate_shards_s": train_rate,
                    "val_rate_shards_s": val_rate,
                    "samples_rate_s": (d_train + d_val) * shard_size / dt,
                    "train_pending": train_pending,
                    "val_pending": val_pending,
                    "max_pending_train": max_pending_train,
                    "max_pending_train_gb": max_pending_train_gb,
                    "max_pending_val": max_pending_val,
                    "backpressure_frac": bp_frac,
                    # per-shard attribution: is the producer GPU/sim-bound or host/write-bound?
                    "t_sim_mean_s": t_sim_mean,
                    "t_write_mean_s": t_write_mean,
                    "write_frac": write_frac,
                    "gpu_util_pct": gpu_util,
                    "gpu_mem_mb": gpu_mb,
                            "gpu_mem_peak_mb": gpu_peak_mb,
                    "tmpfs_train_mb": tmpfs_train_mb,
                    "tmpfs_val_mb": _dir_used_mb(val_dir) if val_enabled else 0.0,
                })
            last_beat = now
            last_beat_train = train_produced
            last_beat_val = val_produced
            backpressure_s_since_beat = 0.0
            sim_s_since_beat = 0.0
            write_s_since_beat = 0.0
            made_since_beat = 0

    _persist_cursors()
    _banner("producer", sim_t0,
            f"stopped: produced train={train_produced} val={val_produced} this run")
    return train_produced
