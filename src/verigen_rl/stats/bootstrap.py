"""Paired stratified resampling of intact problem clusters and exact binary tests."""

from collections import defaultdict
from collections.abc import Callable, Sequence
from hashlib import sha256
from numbers import Integral

import numpy as np

from .metrics import _inputs, _scores


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial p-value on one binary pair per independent problem."""
    if any(not isinstance(x, Integral) or isinstance(x, bool) or x < 0 for x in (b, c)):
        raise ValueError("discordant counts must be nonnegative integers")
    n = int(b) + int(c)
    term = tail = 1
    for k in range(1, int(min(b, c)) + 1):
        term = term * (n + 1 - k) // k  # binomial coefficient C(n,k)
        tail += term
    return min(1.0, 2 * tail / (1 << n))


def _summary(samples: np.ndarray) -> dict:
    base, estimate = samples.T
    delta = estimate - base

    def point(x: np.ndarray) -> float | None:
        return float(x[0]) if np.isfinite(x[0]) else None

    def ci(x: np.ndarray) -> list | None:
        return np.quantile(x[1:], [0.025, 0.975]).tolist() if np.isfinite(x).all() else None

    return {
        "base": point(base),
        "estimate": point(estimate),
        "base_ci": ci(base),
        "ci": ci(estimate),
        "delta": point(delta),
        "delta_ci": ci(delta),
        "undefined": int(np.isnan(delta[1:]).sum()),
    }


def _paired(ids: Sequence, strata: Sequence, compute: Callable, seed: int, n_boot: int) -> dict:
    """Use one RNG per stratum so the same clusters recur across metrics and block sizes."""
    if not len(ids) or type(n_boot) is not int or n_boot <= 0:
        raise ValueError("nonempty sample and positive bootstrap count required")
    assignment = {}
    for pid, s in zip(ids, strata, strict=True):
        if assignment.setdefault(pid, s) != s:
            raise ValueError("one problem cannot belong to multiple strata")
    keys = sorted(assignment, key=repr)
    columns = {pid: i for i, pid in enumerate(keys)}
    inverse = np.array([columns[pid] for pid in ids])
    groups = defaultdict(list)
    for pid, i in columns.items():
        groups[assignment[pid]].append(i)
    streams = np.random.default_rng(seed).spawn(len(groups))
    fingerprint = sha256(repr(keys).encode())
    results = defaultdict(list)
    block = max(1, min(4096, 500_000 // len(ids)))
    for start in range(0, n_boot, block):
        size = min(block, n_boot - start)
        weights = np.empty((size, len(keys)), dtype="<i4")
        for group, rng in zip(groups.values(), streams, strict=True):
            n = len(group)
            weights[:, group] = rng.multinomial(n, np.full(n, 1 / n), size=size)
        fingerprint.update(weights)
        w = weights[:, inverse].astype(float)
        if start == 0:
            w = np.vstack([np.ones(len(ids)), w])
        a, b = compute(w)
        for key in a:
            results[key].append(np.column_stack([a[key], b[key]]))
    meta = {"n_boot": n_boot, "seed": seed, "clusters": len(keys), "index_sha256": fingerprint.hexdigest()}
    return {k: _summary(np.concatenate(v)) | meta for k, v in results.items()}


def paired_means(
    problem_ids: Sequence, strata: Sequence, base: Sequence, treatment: Sequence, *, seed: int = 0, n_boot: int = 20_000
) -> dict:
    """Weight every row of the sampled clusters and return treatment minus baseline."""
    pair = np.asarray([base, treatment], dtype=float).T
    if pair.shape != (len(problem_ids), 2) or not np.isfinite(pair).all():
        raise ValueError("expected one finite pair for every row")

    def means(w: np.ndarray) -> tuple[dict, dict]:
        a, b = (w @ pair / w.sum(1, keepdims=True)).T
        return {"mean": a}, {"mean": b}

    return _paired(problem_ids, strata, means, seed, n_boot)["mean"]


def paired_metrics(
    problem_ids: Sequence,
    strata: Sequence,
    labels: Sequence,
    hard: Sequence,
    baseline_probs: Sequence,
    treatment_probs: Sequence,
    *,
    seed: int = 0,
    n_boot: int = 20_000,
) -> dict:
    """Recompute nonlinear metrics per replicate. Never drop a degenerate replicate."""
    if len(labels) != len(problem_ids):
        raise ValueError("problem IDs do not match labels")
    y, p, h = _inputs(labels, baseline_probs, hard)
    _, q, _ = _inputs(labels, treatment_probs, hard)
    common = np.isfinite(p) & np.isfinite(q)

    def scores(w: np.ndarray) -> tuple[dict, dict]:
        return _scores(y, p, h, w, common), _scores(y, q, h, w, common)

    return _paired(problem_ids, strata, scores, seed, n_boot)
