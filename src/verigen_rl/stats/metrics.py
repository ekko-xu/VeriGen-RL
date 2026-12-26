"""Judgment metrics, including abstentions and integer-weight bootstrap replicates."""

from collections.abc import Sequence
from numbers import Real

import numpy as np


def _inputs(labels: Sequence, probs: Sequence, hard: Sequence) -> tuple[np.ndarray, ...]:
    if not len(labels) or len(labels) != len(probs) or len(labels) != len(hard):
        raise ValueError("expected aligned nonempty judgments")
    y, h = np.asarray(labels), np.asarray(hard)
    if y.ndim != 1 or h.ndim != 1 or not (np.isin(y, [0, 1]).all() and np.isin(h, [0, 1]).all()):
        raise ValueError("expected binary labels and hard flags")
    if (y.astype(bool) & h.astype(bool)).any() or any(
        p is not None and (not isinstance(p, Real) or isinstance(p, bool) or not 0 <= p <= 1) for p in probs
    ):
        raise ValueError("a hard negative must be negative; invalid probabilities use None")
    return y.astype(bool), np.asarray(probs, dtype=float), h.astype(bool)


def _ratio(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.divide(x, y, out=np.full(y.shape, np.nan), where=y > 0)


def _adaptive(counts: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """Split into 15 equal-frequency bins (extras first), sharing ties proportionally."""
    ranks = counts.cumsum(1)
    n = ranks[:, [-1]]
    cuts = (n // 15 + (np.arange(15) < n % 15)).cumsum(1)
    # Offset consecutive rows to find all boundaries with one sorted search.
    offset = np.arange(len(n))[:, None] * (1 + n.max())
    index = np.searchsorted((ranks + offset).ravel(), cuts + offset)
    size = counts.ravel()[index]
    tail = ranks.ravel()[index] - cuts
    fraction = np.divide(tail, size, out=np.zeros_like(cuts), where=size > 0)
    sums = residual.cumsum(1).ravel()[index] - fraction * residual.ravel()[index]
    return _ratio(abs(np.diff(sums, axis=1, prepend=0)).sum(1), n[:, 0])


def _scores(y: np.ndarray, p: np.ndarray, h: np.ndarray, w: np.ndarray, common: np.ndarray) -> dict:
    """Only probability metrics restrict to the two arms' common valid support."""
    pos, neg = p >= 0.5, p < 0.5
    tp, tn = w @ (pos & y), w @ (neg & ~y)
    size = w.sum(1)
    f1 = _ratio(tp, w @ y + w @ pos) + _ratio(tn, w @ ~y + w @ neg)
    f1[(w @ y == 0) | (w @ ~y == 0)] = np.nan
    scores = {
        "accuracy": (tp + tn) / size,
        "macro_f1": f1,
        "hard_fpr": _ratio(w @ (pos & h), w @ h),
        "compliance": w @ (pos | neg) / size,
    }
    if not common.any():
        return scores | dict.fromkeys(("auroc", "brier", "ece", "ece_adaptive"), np.full(len(w), np.nan))
    idx = np.flatnonzero(common)
    idx = idx[p[idx].argsort()]
    values, starts = np.unique(p[idx], return_index=True)
    counts = np.add.reduceat(w[:, idx], starts, axis=1)
    yes = np.add.reduceat(w[:, idx] * y[idx], starts, axis=1)
    no = counts - yes
    wins = (yes * (no.cumsum(1) - 0.5 * no)).sum(1)
    residual = counts * values - yes
    bins = np.minimum((values * 15).astype(int), 14)
    widths = np.unique(bins, return_index=True)[1]
    gap = abs(np.add.reduceat(residual, widths, axis=1)).sum(1)
    sq = yes @ (1 - values) ** 2 + no @ values**2
    return scores | {
        "auroc": _ratio(wins, yes.sum(1) * no.sum(1)),
        "brier": _ratio(sq, counts.sum(1)),
        "ece": _ratio(gap, counts.sum(1)),
        "ece_adaptive": _adaptive(counts, residual),
    }


def metrics(labels: Sequence, probs: Sequence, hard: Sequence) -> dict[str, float | None]:
    """None is a format failure, counted as incorrect and never as a pass."""
    y, p, h = _inputs(labels, probs, hard)
    scores = _scores(y, p, h, np.ones((1, len(y))), np.isfinite(p))
    return {k: float(v[0]) if np.isfinite(v[0]) else None for k, v in scores.items()}
