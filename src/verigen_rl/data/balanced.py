"""Seeded sampling of distinct candidate groups across verdicts and generators."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from random import Random
from typing import TYPE_CHECKING

from verigen_rl.verifiers import CodeVerdict

from ._ledger import digest

if TYPE_CHECKING:
    from .candidate_pool import PoolItem

# Integer twentieths avoid floating-point drift. Insertion order breaks exact ties.
_WEIGHTS = {CodeVerdict.PASS: 10, CodeVerdict.HARD_FAIL: 7, CodeVerdict.EASY_FAIL: 3}
_PERTURBED = "perturbed_hard"


def _quotas(size: int) -> dict[CodeVerdict, int]:
    """Hamilton apportionment gives exactly size slots, even for small batches."""
    if type(size) is not int or size <= 0:
        raise ValueError("size must be a positive integer")
    counts = {v: size * w // 20 for v, w in _WEIGHTS.items()}
    priority = sorted(_WEIGHTS, key=lambda v: (size * _WEIGHTS[v]) % 20, reverse=True)
    for verdict in priority[: size - sum(counts.values())]:
        counts[verdict] += 1
    return counts


class BalancedGroupSampler:
    """Consume one train or validation pool without replacement across calls.

    Each returned row defines one (question, solution) group, not a rollout.
    Reconstruct with the same seed and batch sizes to replay a sampling epoch.
    """

    def __init__(
        self, rows: Sequence[PoolItem], *, seed: int = 0, allow_perturbed: bool = False
    ) -> None:
        if type(seed) is not int or not 0 <= seed < 2**32 or type(allow_perturbed) is not bool:
            raise ValueError("expected 32-bit unsigned seed and boolean allow_perturbed")
        splits = {row.problem.split for row in rows}
        if splits not in ({"train"}, {"validation"}):
            raise ValueError("expected a single nonempty train or validation split")
        self.split = splits.pop()
        if self.split != "train" and allow_perturbed:
            raise ValueError("perturbed candidates are train-only")
        self._rng = Random(seed)
        self._bins: dict[str, dict[str, list[PoolItem]]] = {
            key: defaultdict(list) for key in (*_WEIGHTS, _PERTURBED)
        }
        seen = set()
        excluded = Counter()
        # Canonicalize ledger arrival order before drawing any random numbers.
        for row in sorted(rows, key=lambda item: item.candidate.candidate_id):
            # Recheck PoolItem lineage even for unvalidated model_copy updates.
            type(row).model_validate(row)
            c = row.candidate
            if c.candidate_id in seen:
                raise ValueError("duplicate candidate_id")
            seen.add(c.candidate_id)
            perturbed = row.hard_source == _PERTURBED
            if row.verdict == CodeVerdict.TIMEOUT or (perturbed and not allow_perturbed):
                excluded[_PERTURBED if perturbed else "TIMEOUT"] += 1
                continue
            self._bins[_PERTURBED if perturbed else row.verdict][c.generator_id].append(row)
        for bucket in self._bins.values():
            for items in bucket.values():
                self._rng.shuffle(items)
        self._meta = {
            "split": self.split,
            "seed": seed,
            "allow_perturbed": allow_perturbed,
            "excluded": dict(excluded),
        }
        self._batch = 0
        self.last_stats: dict = {}

    def sample(self, size: int) -> list[PoolItem]:
        """Fairly share each verdict quota, exhausting natural hard rows first."""
        quotas = _quotas(size)
        inventory = {
            key: {g: len(items) for g, items in bucket.items()}
            for key, bucket in self._bins.items()
        }
        available = {key: sum(counts.values()) for key, counts in inventory.items()}
        available[CodeVerdict.HARD_FAIL] += available[_PERTURBED]
        # Preflight all quotas before consuming either inventory or RNG state.
        for label, quota in quotas.items():
            if available[label] < quota:
                raise ValueError(
                    f"insufficient {label}: need {quota}, available {available[label]}"
                )

        selected = []
        totals = Counter()
        by_generator = defaultdict(Counter)
        for label, quota in quotas.items():
            for _ in range(quota):
                bucket = self._bins[label]
                if label == CodeVerdict.HARD_FAIL and not bucket:
                    bucket = self._bins[_PERTURBED]
                # Tie-break within a verdict in favor of the least represented
                # generator in the batch, then use a seeded random tie-break.
                g = min(
                    bucket,
                    key=lambda gen: (by_generator[gen][label], totals[gen], self._rng.random()),
                )
                selected.append(bucket[g].pop())
                if not bucket[g]:
                    del bucket[g]
                by_generator[g][label] += 1
                totals[g] += 1
        self._rng.shuffle(selected)
        ids = [item.candidate.candidate_id for item in selected]
        self.last_stats = {
            **self._meta,
            "batch": self._batch,
            "size": size,
            "counts": quotas,
            "inventory_before": inventory,
            "by_generator": dict(by_generator),
            "hard_sources": Counter(item.hard_source for item in selected if item.hard_source),
            "selected_sha256": digest(ids),
        }
        self._batch += 1
        return selected
