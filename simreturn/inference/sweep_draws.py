"""PAUSED (2026-11-06): L-C2ST v2, out of the paper since 2026-10-09 (localised SBC
replaced it); last used by pass 1 on runs 55-62 and 68-75 (2026-09-23); known issues:
design A reuses design B's whitened class-Q draws, so only its null is analytic (it
is not L-C2ST-NF); the `corr` control rung is a no-op in whitened base space; resume:
pass 2 is built and was never submitted (cluster/submit_lc2st2_test.sh). See
DEPRECATED.md.

Loader for the CACHED sweep posterior draws, plus the L-C2ST v2 slice discipline.

Why this module exists
----------------------
The population sweep (`cli.diag_chunk sweep`) draws `n_post` posterior samples at
each of `n_trials` held-out test pairs and writes them to
`runs/<run>/checkpoints/diagnostics/<route>/chunks/sweep_c*_of*.npz`.

Those draws are kept. The MERGED `sweep_summary.npz` has no `draws` key, but
every chunk keeps `draws`, `post_mean`, `post_sd`, `test_idx` and full
provenance. So L-C2ST v2 needs a LOADER, not a new sweep. That is this file.

Units: `draws`, `post_mean`, `post_sd` are in PHYSICAL theta units (the samplers
denormalise on the way out), matching `ParameterSchema.names` order. Anything that
wants the network's z-scored latent space must go through
`inference.log_prob._encode_theta_to_latent`.

Env: numpy only. This is the framework-agnostic tier, so it imports in the
backgrounds env as well as the simformer env.
"""

from __future__ import annotations

import glob
import hashlib
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


CHUNK_GLOB = "sweep_c*_of*.npz"

# Scalar fields every chunk of one sweep must agree on. A disagreement means the
# chunks came from different networks, seeds or samplers and must never be
# pooled: a run's `checkpoint_best.pkl` taken mid-cooldown and its fully annealed
# `checkpoint_final.pkl` are different posteriors.
_AGREE_FIELDS = (
    "n_chunks", "n_trials_total", "n_post", "seed",
    "ckpt_sha", "ckpt_name", "sampler_method", "obs_chunk",
)


# ---------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------

def ckpt_fingerprint(path: str | os.PathLike) -> str:
    """sha256 of the checkpoint bytes, first 16 hex chars.

    Must stay byte-for-byte the same convention as
    `cli.diag_chunk._ckpt_fingerprint`, which is what wrote the `ckpt_sha` field
    into the chunks. Duplicated here (six lines of hashlib) rather than imported,
    because `cli.diag_chunk` pulls in `cli.diagnostics` and the whole
    simformer-env import chain, and this module must load in the backgrounds env.
    `tests/test_sweep_draws.py` pins the two against each other.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# the loaded object
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SweepDraws:
    """Cached posterior draws for one (run, route), sorted by `test_idx`.

    draws      : (n_trials, n_post, theta_dim) PHYSICAL posterior draws
    post_mean  : (n_trials, theta_dim) empirical mean of those draws
    post_sd    : (n_trials, theta_dim) empirical sd
    test_idx   : (n_trials,) row index into `shards/test/test_000.npz`
    theta_true : (n_trials, theta_dim) truth at those rows, or None
    x          : (n_trials, ...) raw observations at those rows, or None
    provenance : the agreed scalar fields, plus `chunks_present`/`chunks_missing`
    complete   : True iff every chunk of the declared tiling was present
    """

    draws: np.ndarray
    post_mean: np.ndarray
    post_sd: np.ndarray
    test_idx: np.ndarray
    param_names: tuple[str, ...]
    provenance: dict[str, Any]
    theta_true: np.ndarray | None = None
    x: np.ndarray | None = None
    complete: bool = True

    @property
    def n_trials(self) -> int:
        return int(self.draws.shape[0])

    @property
    def n_post(self) -> int:
        return int(self.draws.shape[1])

    @property
    def theta_dim(self) -> int:
        return int(self.draws.shape[2])

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        p = self.provenance
        return (
            f"SweepDraws({p.get('run')}/{p.get('route')}: "
            f"{self.n_trials} x {self.n_post} x {self.theta_dim}, "
            f"ckpt={p.get('ckpt_name')}@{p.get('ckpt_sha')}, "
            f"complete={self.complete})"
        )


# ---------------------------------------------------------------------------
# chunk discovery + merge
# ---------------------------------------------------------------------------

def find_sweep_chunks(diag_dir: str | os.PathLike) -> list[Path]:
    """Sorted sweep chunk paths under `<diag_dir>/chunks/`."""
    return sorted(Path(p) for p in glob.glob(str(Path(diag_dir) / "chunks" / CHUNK_GLOB)))


def _scalar(z: Any, key: str) -> Any:
    """Read a 0-d npz field as a plain python scalar/str."""
    v = z[key]
    return v.item() if getattr(v, "ndim", 0) == 0 else v


def scan_chunk_header(
    path: str | os.PathLike, *, array: str = "draws", scalars: Sequence[str] = (),
) -> tuple[tuple[int, ...] | None, dict[str, Any]]:
    """`(shape_of_array, {scalar: value})` from ONE open of the npz.

    Two things this avoids:

    * `np.load(path)[array].shape` MATERIALISES the array, so learning a sweep
      chunk's shape that way reads the whole `draws` array. Here the `.npy`
      header (magic, version, header length, header dict) is read and the member
      is abandoned: a few hundred bytes regardless of size.
    * opening the file twice (once for the header, once via `np.load` for the
      scalars) doubles the zip central-directory reads, and a scan over every
      run tree is I/O bound, not CPU bound. One handle serves both.
    """
    import ast
    import io
    import struct
    import zipfile

    out: dict[str, Any] = {}
    shape: tuple[int, ...] | None = None
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            aname = f"{array}.npy"
            if aname in names:
                with zf.open(aname) as fh:
                    if fh.read(6) == b"\x93NUMPY":
                        major, _minor = fh.read(2)
                        (hlen,) = struct.unpack("<H" if major == 1 else "<I",
                                                fh.read(2 if major == 1 else 4))
                        hdr = ast.literal_eval(fh.read(hlen).decode("latin1").strip())
                        shape = tuple(int(v) for v in hdr["shape"])
            for key in scalars:
                kname = f"{key}.npy"
                if kname not in names:
                    continue
                with zf.open(kname) as fh:
                    arr = np.lib.format.read_array(io.BytesIO(fh.read()),
                                                   allow_pickle=False)
                out[key] = arr.item() if arr.ndim == 0 else arr
    except Exception:  # noqa: BLE001 - a scan must never die on one bad file
        return None, {}
    return shape, out


def _check_agreement(metas: Sequence[dict[str, Any]], paths: Sequence[Path]) -> dict[str, Any]:
    """Every chunk must agree on `_AGREE_FIELDS`; return the agreed values."""
    agreed: dict[str, Any] = {}
    for field in _AGREE_FIELDS:
        vals = {m.get(field) for m in metas if field in m}
        if not vals:
            continue
        if len(vals) > 1:
            detail = "\n".join(
                f"    {p.name}: {m.get(field)!r}" for p, m in zip(paths, metas)
            )
            raise ValueError(
                f"sweep chunks disagree on {field!r}:\n{detail}\n"
                "These chunks are not one sweep. Pooling them would mix different "
                "networks, seeds or samplers into a single calibration set."
            )
        agreed[field] = vals.pop()
    return agreed


def load_sweep_draws(
    run_dir: str | os.PathLike,
    route: str,
    *,
    checkpoint: str | None = "checkpoint_final.pkl",
    with_theta: bool = True,
    with_x: bool = False,
    n_max: int = 0,
    require_complete: bool = True,
    verify_checkpoint: bool = True,
) -> SweepDraws:
    """Load and merge the cached sweep chunks for one (run, route).

    `run_dir`  : `runs/<run>` (the run directory, not the checkpoints directory).
    `route`    : the `--diag-subdir` / sampler method, i.e. "sde" or "ode".
    `n_max`    : keep only the first `n_max` trials after sorting by `test_idx`
                 (0 = all). Deterministic, so a smoke run is a prefix of the
                 full set rather than a different set.
    `with_x`   : load the raw observations too. OFF by default: an XYZ test
                 shard's `x` of (16384, 9, 500) float32 is 295 MB, and the
                 classifier never touches x. The whitening and embedder stages
                 do.
    `require_complete` : raise if the chunk tiling has holes. Passing False
                 accepts the chunks that are present and records
                 `complete=False`, which the caller MUST carry into its manifest
                 because n_cal changes.
    `verify_checkpoint` : re-fingerprint the checkpoint on disk and refuse if it
                 no longer matches the one the chunks were drawn from.
    """
    run_dir = Path(run_dir)
    diag_dir = run_dir / "checkpoints" / "diagnostics" / str(route)
    paths = find_sweep_chunks(diag_dir)
    if not paths:
        raise FileNotFoundError(
            f"no sweep chunks at {diag_dir / 'chunks' / CHUNK_GLOB}. "
            f"Run: python -m simreturn.cli.diag_chunk sweep --save-dir "
            f"{run_dir / 'checkpoints'} --diag-subdir {route} --n-chunks <N> "
            "--chunk <i>, once per chunk (`--help` lists the sampler and trial options)."
        )

    metas: list[dict[str, Any]] = []
    blocks: list[dict[str, np.ndarray]] = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            if "draws" not in z:
                raise ValueError(
                    f"{p} has no `draws` array. Only the sweep chunks carry the "
                    "posterior draws; sbc/tarp chunks and the merged "
                    "sweep_summary.npz do not."
                )
            meta = {k: _scalar(z, k) for k in _AGREE_FIELDS if k in z.files}
            meta["chunk"] = int(_scalar(z, "chunk"))
            meta["which"] = str(_scalar(z, "which"))
            if meta["which"] != "sweep":
                raise ValueError(f"{p}: which={meta['which']!r}, expected 'sweep'")
            metas.append(meta)
            blocks.append({
                "draws": np.asarray(z["draws"]),
                "post_mean": np.asarray(z["post_mean"]),
                "post_sd": np.asarray(z["post_sd"]),
                "test_idx": np.asarray(z["test_idx"]),
            })
            names = tuple(str(s) for s in np.asarray(z["param_names"]).tolist())

    agreed = _check_agreement(metas, paths)
    n_chunks = int(agreed.get("n_chunks", len(paths)))
    present = sorted(m["chunk"] for m in metas)
    if len(set(present)) != len(present):
        raise ValueError(f"duplicate chunk index in {diag_dir}: {present}")
    missing = sorted(set(range(n_chunks)) - set(present))
    complete = not missing
    if missing:
        msg = (
            f"{run_dir.name}/{route}: sweep tiling is INCOMPLETE, {len(missing)} of "
            f"{n_chunks} chunks missing: {missing}. n_cal is reduced accordingly. "
            f"Fill them with: python -m simreturn.cli.diag_chunk sweep --save-dir "
            f"{run_dir / 'checkpoints'} --diag-subdir {route} --n-chunks {n_chunks} "
            "--chunk <i> for each missing i, with the options the present chunks used."
        )
        if require_complete:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    draws = np.concatenate([b["draws"] for b in blocks], axis=0)
    post_mean = np.concatenate([b["post_mean"] for b in blocks], axis=0)
    post_sd = np.concatenate([b["post_sd"] for b in blocks], axis=0)
    test_idx = np.concatenate([b["test_idx"] for b in blocks], axis=0)

    if len(np.unique(test_idx)) != len(test_idx):
        raise ValueError(
            f"{run_dir.name}/{route}: `test_idx` repeats across chunks "
            f"({len(test_idx)} rows, {len(np.unique(test_idx))} unique). The "
            "block tiling is supposed to partition the test shard; a repeat "
            "would put the same observation in the calibration set twice."
        )
    order = np.argsort(test_idx)
    draws, post_mean, post_sd, test_idx = (
        draws[order], post_mean[order], post_sd[order], test_idx[order])

    if draws.shape[2] != len(names):
        raise ValueError(
            f"{run_dir.name}/{route}: draws have theta_dim {draws.shape[2]} but "
            f"param_names has {len(names)} entries"
        )

    if verify_checkpoint and "ckpt_name" in agreed:
        ckpt_path = run_dir / "checkpoints" / str(checkpoint or agreed["ckpt_name"])
        if ckpt_path.exists():
            sha = ckpt_fingerprint(ckpt_path)
            if "ckpt_sha" in agreed and sha != str(agreed["ckpt_sha"]):
                raise ValueError(
                    f"{run_dir.name}/{route}: the chunks were drawn from "
                    f"{agreed['ckpt_name']} sha256:{agreed['ckpt_sha']}, but "
                    f"{ckpt_path.name} on disk now is sha256:{sha}. These are "
                    "different networks. Pass verify_checkpoint=False only if you "
                    "know why they differ."
                )
        else:
            warnings.warn(
                f"{run_dir.name}/{route}: cannot verify provenance, no checkpoint "
                f"at {ckpt_path}",
                RuntimeWarning, stacklevel=2,
            )

    theta_true = x = None
    if with_theta or with_x:
        shard = run_dir / "shards" / "test" / "test_000.npz"
        if not shard.exists():
            raise FileNotFoundError(
                f"no test shard at {shard}; the sweep's `test_idx` indexes into it"
            )
        with np.load(shard, allow_pickle=False) as z:
            n_shard = int(np.asarray(z["theta"]).shape[0])
            if int(test_idx.max()) >= n_shard:
                raise ValueError(
                    f"test_idx max {int(test_idx.max())} is outside the "
                    f"{n_shard}-row test shard"
                )
            if with_theta:
                theta_true = np.asarray(z["theta"], dtype=np.float32)[test_idx]
            if with_x:
                x = np.asarray(z["x"], dtype=np.float32)[test_idx]

    if n_max and n_max < draws.shape[0]:
        k = int(n_max)
        draws, post_mean, post_sd, test_idx = (
            draws[:k], post_mean[:k], post_sd[:k], test_idx[:k])
        if theta_true is not None:
            theta_true = theta_true[:k]
        if x is not None:
            x = x[:k]

    prov = dict(agreed)
    prov.update({
        "run": run_dir.name, "route": str(route),
        "chunks_present": present, "chunks_missing": missing,
        "n_trials_loaded": int(draws.shape[0]),
    })
    return SweepDraws(
        draws=draws, post_mean=post_mean, post_sd=post_sd, test_idx=test_idx,
        param_names=names, provenance=prov, theta_true=theta_true, x=x,
        complete=complete,
    )


# ---------------------------------------------------------------------------
# the generated pair list (what the SLURM driver iterates over)
# ---------------------------------------------------------------------------

def list_cached_sweeps(
    runs_root: str | os.PathLike,
    *,
    runs: Iterable[str] | None = None,
    min_trials: int = 1,
    routes: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Every (run, route) pair that has sweep chunks, discovered not tabulated.

    Returns one dict per pair with `run`, `route`, `n_trials`, `n_post`,
    `theta_dim`, `complete`, `n_chunks`, `chunks_missing`, `ckpt_sha`,
    `ckpt_name`, `sampler_method`. Header-only: reads the npz directory entries
    and the small scalar fields, never a `draws` array, so scanning every run
    tree takes seconds and megabytes.

    The L-C2ST v2 drivers print this list and index a SLURM array by it. A
    tabulated list would silently diagnose the wrong set the first time a run is
    added or a sweep is left half-finished.
    """
    runs_root = Path(runs_root)
    candidates = sorted(runs_root.iterdir()) if runs is None else [
        runs_root / r for r in runs]
    out: list[dict[str, Any]] = []
    for run_dir in candidates:
        if not run_dir.is_dir():
            continue
        diag_root = run_dir / "checkpoints" / "diagnostics"
        if not diag_root.is_dir():
            continue
        for route_dir in sorted(diag_root.iterdir()):
            if not route_dir.is_dir():
                continue
            # `routes` filters out the small ablation/probe subdirectories
            # (e.g. an `abl` route at 1024 x 64), which are not sampler routes.
            if routes is not None and route_dir.name not in set(routes):
                continue
            paths = find_sweep_chunks(route_dir)
            if not paths:
                continue
            n_trials = 0
            meta: dict[str, Any] = {}
            present: list[int] = []
            theta_dim = 0
            for p in paths:
                shape, sc = scan_chunk_header(
                    p, array="draws", scalars=("chunk",) + _AGREE_FIELDS)
                if shape is None or len(shape) != 3 or "chunk" not in sc:
                    continue
                n_trials += int(shape[0])
                theta_dim = int(shape[2])
                present.append(int(sc["chunk"]))
                for k in _AGREE_FIELDS:
                    if k in sc:
                        meta.setdefault(k, sc[k])
            if n_trials < int(min_trials):
                continue
            n_chunks = int(meta.get("n_chunks", len(present)))
            missing = sorted(set(range(n_chunks)) - set(present))
            out.append({
                "run": run_dir.name, "route": route_dir.name,
                "n_trials": n_trials, "n_post": int(meta.get("n_post", 0)),
                "theta_dim": theta_dim, "n_chunks": n_chunks,
                "chunks_missing": missing, "complete": not missing,
                "ckpt_sha": str(meta.get("ckpt_sha", "")),
                "ckpt_name": str(meta.get("ckpt_name", "")),
                "sampler_method": str(meta.get("sampler_method", "")),
            })
    return out


# ---------------------------------------------------------------------------
# the draw-slice discipline
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DrawSlices:
    """Disjoint roles for the `n_post` cached draws of one trial.

    summary : indices whose sample sd becomes the `log sd_k64` block of s(x)
    class_q : the single index that supplies class Q at the calibration points
    slots   : indices that supply the M extra slots of the multiclass arm

    WHY DISJOINTNESS IS NOT OPTIONAL. L-C2ST's validity needs the two classes to
    be exchangeable under H0 given the conditioning summary. If s(x) is built from
    the same draws that supply class Q, then s is a function of the class-Q sample
    but not of theta_true, and the exchangeability is gone: a residual centred on
    `post_mean` over all the draws (the pool class Q is drawn from) drives the
    type I error far above the nominal 0.05. So this dataclass exists to make the
    split a runtime assertion instead of a comment somebody will delete.

    `mu_hat` and `PCA8(emb)` carry no such obligation: they are functions of x
    through a network fitted on disjoint TRAINING data, so they are clean by
    construction.
    """

    summary: np.ndarray
    class_q: int
    slots: np.ndarray
    n_post: int

    def assert_disjoint(self) -> None:
        s = np.asarray(self.summary).ravel()
        a = np.asarray(self.slots).ravel()
        q = int(self.class_q)
        parts = {"summary": s, "slots": a, "class_q": np.array([q])}
        for name, arr in parts.items():
            if arr.size and (arr.min() < 0 or arr.max() >= self.n_post):
                raise ValueError(
                    f"{name} slice indexes outside [0, {self.n_post}): "
                    f"[{arr.min()}, {arr.max()}]"
                )
            if len(np.unique(arr)) != arr.size:
                raise ValueError(f"{name} slice repeats an index")
        for (n1, a1), (n2, a2) in (
            (("summary", s), ("class_q", parts["class_q"])),
            (("summary", s), ("slots", a)),
            (("class_q", parts["class_q"]), ("slots", a)),
        ):
            overlap = np.intersect1d(a1, a2)
            if overlap.size:
                raise ValueError(
                    f"L-C2ST draw slices {n1!r} and {n2!r} overlap on "
                    f"{overlap.tolist()}. Sharing a draw between s(x) and class Q "
                    "breaks class exchangeability; the measured cost is a type I "
                    "error of 0.41 to 0.64 against a nominal 0.05."
                )

    def total_used(self) -> int:
        return int(np.asarray(self.summary).size + np.asarray(self.slots).size + 1)


def draw_slices(
    n_post: int, *, seed: int, n_summary: int = 64, n_slots: int = 15,
) -> DrawSlices:
    """Partition the `n_post` draw indices of a trial into disjoint roles.

    A fresh permutation per `seed`, so replicates built at different seeds are
    near-independent (assert a rejection RATE over seeds, never a single
    p-value); one fixed split across seeds would correlate them through the
    summary block. `lc2st_controls.run_controls` does not reseed the split: its
    seed replicates share one feature set and vary only the classifier seed and
    the corruption draws.
    """
    n_post = int(n_post)
    need = int(n_summary) + int(n_slots) + 1
    if need > n_post:
        raise ValueError(
            f"need {need} disjoint draws (summary {n_summary} + class_q 1 + "
            f"slots {n_slots}) but the sweep cached only n_post={n_post}. "
            "Lower n_summary or n_slots, or re-sweep with a larger n_post."
        )
    perm = np.random.default_rng(int(seed)).permutation(n_post)
    sl = DrawSlices(
        summary=perm[: int(n_summary)],
        class_q=int(perm[int(n_summary)]),
        slots=perm[int(n_summary) + 1: need],
        n_post=n_post,
    )
    sl.assert_disjoint()
    return sl


def summary_width_block(
    draws: np.ndarray, slices: DrawSlices, *, floor: float = 1e-12,
) -> np.ndarray:
    """`log sd_k64(x)`: the width block of s(x), from the summary slice only.

    (n_trials, theta_dim). The sample sd over k disjoint draws has a relative
    error of ~1/sqrt(2k) (9% at k=64), against ~100% for a one-draw width probe,
    which is why this block conditions on k draws rather than one.
    """
    slices.assert_disjoint()
    sub = np.asarray(draws)[:, np.asarray(slices.summary), :]
    return np.log(sub.std(axis=1) + float(floor))
