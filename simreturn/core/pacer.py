"""Lightweight progress-pacing helper for cold-path loops.

`Pacer` prints throttled progress + ETA lines for the offline simulator writer
(bootstrap and shard loops); `banner` prints one-shot stage lines for the
offline writer, the online producer and the simulator checks.

Env-neutral (no jax/haiku/backgrounds imports). Stdlib only.
"""

from __future__ import annotations

import collections
import time
from dataclasses import dataclass, field
from typing import Deque


@dataclass
class Pacer:
    """Throttled progress logger with a rolling-window rate + ETA.

    `total` is the upper bound for ETA computation. `tag` is the bracket
    text printed at the start of each line (e.g. "sim", "train",
    "bootstrap"). `every_seconds` is the minimum wall-time between two
    consecutive prints; set it to 0 to print on every `tick`.

    `tick(n)` records `n` units of progress. The first `tick` and every tick
    with `done >= total` are always emitted; intermediate ticks fire when
    `now - last_print >= every_seconds`.

    Roll window: the last `window` (default 20) (now, n) pairs feed the rate
    estimate, so rates respond to throughput changes within a few seconds
    rather than averaging over the whole run.
    """

    total: int
    tag: str = "pace"
    every_seconds: float = 10.0
    window: int = 20

    t0: float = field(default_factory=time.time)
    _last: float = field(default_factory=time.time)
    _done: int = 0
    _recent: Deque = field(default_factory=lambda: collections.deque(maxlen=20))
    _printed_first: bool = False

    def __post_init__(self) -> None:
        # _recent's maxlen needs to honour `window`; redefault here so the
        # dataclass default doesn't clamp custom windows.
        if self._recent.maxlen != self.window:
            self._recent = collections.deque(maxlen=self.window)

    def tick(self, n: int = 1) -> None:
        now = time.time()
        self._done += int(n)
        self._recent.append((now, int(n)))

        is_last = self._done >= self.total
        is_first = not self._printed_first
        due = (now - self._last) >= self.every_seconds
        if not (is_first or is_last or due):
            return

        rate = self._rate(now)
        eta = max(0.0, (self.total - self._done) / rate) if rate > 0 else float("inf")
        elapsed = now - self.t0
        pct = 100.0 * self._done / max(self.total, 1)
        print(
            f"[{self.tag} t={_fmt_t(elapsed)}] "
            f"{self._done}/{self.total} ({pct:.1f}%) "
            f"rate={_fmt_rate(rate)} eta={_fmt_t(eta) if eta != float('inf') else '?'}",
            flush=True,
        )
        self._last = now
        self._printed_first = True

    def _rate(self, now: float) -> float:
        if len(self._recent) < 2:
            return 0.0
        t_lo = self._recent[0][0]
        n_window = sum(n for _, n in self._recent)
        dt = max(now - t_lo, 1e-6)
        return n_window / dt


def _fmt_t(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds*1000:.0f}ms"
    if seconds < 90.0:
        return f"{seconds:.0f}s"
    if seconds < 3600.0:
        m, s = divmod(int(seconds), 60)
        return f"{m:02d}:{s:02d}"
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m"


def _fmt_rate(per_s: float) -> str:
    if per_s == 0.0:
        return "—"
    if per_s >= 1.0:
        return f"{per_s:.1f}/s"
    return f"{per_s*60:.1f}/min"


def banner(tag: str, t0: float, msg: str) -> None:
    """Single one-shot stage banner: `[<tag> t=mm:ss] <msg>`."""
    elapsed = time.time() - t0
    print(f"[{tag} t={_fmt_t(elapsed)}] {msg}", flush=True)
