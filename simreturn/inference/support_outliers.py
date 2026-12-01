"""Far-away draws: network draws outside the EXACT posterior's support.

When only a handful of draws are far away (at most `cap` of the cloud: 50 of 10 000 at the
default 0.005), they are discarded: they must not drive a distance metric. When there are more,
they are a real feature and stay.

"Far" is measured against the exact reference, never against the cloud's own bulk: the exact
posteriors are heavy-tailed in full dimension, so an isolation criterion would trim exact tails.

A draw is FAR when, in any shared parameter, any principal coordinate of the primary reference,
or any parameter that only some of the supports carry, it lies beyond [min, max] of the support
(the union of the exact chains the cloud is compared against) by more than `margin` robust
half-widths (half the central 68% interval of the primary reference; for a parameter the primary
lacks, of the first support that carries it). The default margin = 5 sits in the gap between the
legitimate excesses of broader or shifted network posteriors and the outliers.

Exact (eryn) clouds are never passed through this.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _halfwidth(X: np.ndarray) -> np.ndarray:
    q16, q84 = np.quantile(X, [0.158655, 0.841345], axis=0)
    return (q84 - q16) / 2.0


def support_excess(cloud: np.ndarray, cloud_names: Sequence[str],
                   supports: Sequence[tuple[np.ndarray, Sequence[str]]]) -> tuple[np.ndarray, list[str]]:
    """Per draw: the largest excess beyond the support, in robust half-widths (<= 0 inside), and
    the coordinate that sets it. `supports` = [(theta, names), ...], the first is the primary."""
    names = list(cloud_names)
    X = np.asarray(cloud, np.float64)
    sup = [(np.asarray(t, np.float64), list(n)) for t, n in supports]
    common = [n for n in names if all(n in s[1] for s in sup)]
    partial = [n for n in names if n not in common and any(n in s[1] for s in sup)]
    cols: list[np.ndarray] = []
    labels: list[str] = []

    def add(x, lo, hi, w, label):
        ok = w > 0
        e = np.where(ok, np.maximum(lo - x, x - hi) / np.where(ok, w, 1.0), -np.inf)
        cols.append(e)
        labels.extend(label if isinstance(label, list) else [label])

    if common:
        S = [s[0][:, [s[1].index(n) for n in common]] for s in sup]
        Xc = X[:, [names.index(n) for n in common]]
        P = S[0]
        add(Xc, np.min([s.min(0) for s in S], 0), np.max([s.max(0) for s in S], 0), _halfwidth(P), common)
        mu = P.mean(0)
        _, U = np.linalg.eigh(np.cov(P, rowvar=False))
        Spc = [(s - mu) @ U for s in S]
        add((Xc - mu) @ U, np.min([s.min(0) for s in Spc], 0), np.max([s.max(0) for s in Spc], 0),
            _halfwidth(Spc[0]), [f"pc{i}" for i in range(len(common))])
    for n in partial:
        S = [s[0][:, s[1].index(n)] for s in sup if n in s[1]]
        add(X[:, [names.index(n)]], np.array([min(s.min() for s in S)]), np.array([max(s.max() for s in S)]),
            _halfwidth(S[0][:, None]), n)
    E = np.concatenate(cols, axis=1)
    j = np.argmax(E, axis=1)
    return E[np.arange(len(E)), j], [labels[i] for i in j]


def trim_far(cloud: np.ndarray, cloud_names: Sequence[str],
             supports: Sequence[tuple[np.ndarray, Sequence[str]]], *,
             margin: float = 5.0, cap: float = 0.005) -> tuple[np.ndarray, dict[str, Any]]:
    """-> (keep mask, record). Drops the far draws only if they are at most `cap` of the cloud."""
    exc, where = support_excess(cloud, cloud_names, supports)
    far = exc > margin
    n, n_far = len(exc), int(far.sum())
    cap_n = int(np.floor(cap * n))
    dropped = 0 < n_far <= cap_n
    order = np.argsort(exc)[::-1][:min(n_far, 10)]
    rec = {"n": n, "n_far": n_far, "cap_n": cap_n, "margin": float(margin), "dropped": bool(dropped),
           "kept_as_feature": bool(n_far > cap_n), "excess_top": [round(float(exc[i]), 2) for i in order],
           "where_top": [where[i] for i in order],
           "max_excess_kept": float(np.max(exc[~far])) if (~far).any() else float("nan")}
    keep = ~far if dropped else np.ones(n, bool)
    return keep, rec
