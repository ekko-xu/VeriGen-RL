"""Check group quotas, provenance, stratification, and reproducibility without generation."""

import json
from collections import Counter

import pytest

from verigen_rl.data.candidate_pool import BalancedGroupSampler, PoolItem
from verigen_rl.schemas import CandidateSolution, ProblemRecord
from verigen_rl.verifiers import CodeVerdict

PASS, HARD, EASY, TIMEOUT = CodeVerdict


def bucket(
    label: CodeVerdict,
    n: int,
    generator: str = "a",
    split: str = "train",
    *,
    synthetic: bool = False,
) -> list[PoolItem]:
    """Construct distinct groups, retaining explicit parent IDs for perturbations."""
    source = "perturbed_hard" if synthetic else "natural_hard" if label == HARD else None
    prompt = ProblemRecord(
        problem_id="p",
        family_id="p",
        dataset="toy",
        revision="test",
        domain="math",
        prompt="Compute the area of a unit square.",
        split=split,
    )
    return [
        PoolItem(
            problem=prompt,
            verdict=label,
            hard_source=source,
            parent_id=f"{generator}-PASS-None-{i}" if synthetic else None,
            candidate=CandidateSolution(
                candidate_id=f"{generator}-{label}-{source}-{i}",
                problem_id=prompt.problem_id,
                generator_id=generator,
                generator_revision="v1",
                seed=i,
                sample_index=i,
                temperature=0.7,
                prompt_tokens=7,
                completion_tokens=1,
                solution=str(i),
            ),
        )
        for i in range(n)
    ]


def pool(split: str = "train") -> list[PoolItem]:
    return [
        item
        for gen in ("a", "b")
        for label, n in ((PASS, 10), (HARD, 7), (EASY, 3))
        for item in bucket(label, n, gen, split)
    ]


@pytest.mark.parametrize(
    "size,quotas",
    [
        (1, (1, 0, 0)),
        (2, (1, 1, 0)),
        (5, (2, 2, 1)),
        (10, (5, 4, 1)),
        (20, (10, 7, 3)),
        (40, (20, 14, 6)),
    ],
)
def test_largest_remainders_and_generator_balance(size: int, quotas: tuple[int, int, int]) -> None:
    sampler = BalancedGroupSampler(pool("validation"), seed=43)
    rows = sampler.sample(size)
    assert len({r.candidate.candidate_id for r in rows}) == len(rows) == size
    assert all(r.problem.split == "validation" for r in rows)
    for label, expected in zip((PASS, HARD, EASY), quotas, strict=True):
        counts = Counter(r.candidate.generator_id for r in rows if r.verdict == label)
        assert counts.total() == expected == sampler.last_stats["counts"][label]
        assert abs(counts["a"] - counts["b"]) <= 1
    totals = Counter(r.candidate.generator_id for r in rows)
    assert abs(totals["a"] - totals["b"]) <= 1
    stats = json.loads(json.dumps(sampler.last_stats))
    assert stats["split"] == "validation" and len(stats["selected_sha256"]) == 64
    assert sum(sum(c.values()) for c in stats["by_generator"].values()) == size


def test_consumption_replay_and_rejected_draw_are_deterministic() -> None:
    rows = pool()
    forward = BalancedGroupSampler(rows, seed=17)
    reverse = BalancedGroupSampler(rows[::-1], seed=17)
    seen = set()
    for batch_number in range(2):
        with pytest.raises(ValueError, match="insufficient"):
            forward.sample(41)
        batch = forward.sample(20)
        assert batch == reverse.sample(20)
        assert forward.last_stats == reverse.last_stats
        assert forward.last_stats["batch"] == batch_number
        ids = {row.candidate.candidate_id for row in batch}
        assert ids.isdisjoint(seen)
        seen.update(ids)
    assert len(seen) == 40
    with pytest.raises(ValueError, match="insufficient"):
        forward.sample(1)


def test_unequal_generator_stocks_do_not_bias_remaining_sources() -> None:
    rows = bucket(PASS, 1) + bucket(PASS, 12, "b") + bucket(PASS, 12, "c")
    selected = BalancedGroupSampler(rows + bucket(HARD, 7) + bucket(EASY, 3)).sample(20)
    counts = Counter(r.candidate.generator_id for r in selected if r.verdict == PASS)
    assert counts["a"] == 1
    assert sorted([counts["b"], counts["c"]]) == [4, 5]


def test_only_explicit_ablation_can_fill_missing_hard_slots_with_perturbations() -> None:
    rows = (
        bucket(PASS, 10)
        + bucket(HARD, 5)
        + bucket(HARD, 6, synthetic=True)
        + bucket(EASY, 3)
        + bucket(TIMEOUT, 9)
    )
    with pytest.raises(ValueError, match="HARD_FAIL"):
        BalancedGroupSampler(rows).sample(20)
    ablation = BalancedGroupSampler(rows, allow_perturbed=True)
    chosen = ablation.sample(20)
    assert all(row.verdict != TIMEOUT for row in chosen)
    assert sum(row.parent_id is not None for row in chosen) == 2
    assert ablation.last_stats["hard_sources"] == {"natural_hard": 5, "perturbed_hard": 2}
    assert ablation.last_stats["excluded"] == {"TIMEOUT": 9}


@pytest.mark.parametrize("allow", [True, False])
def test_natural_always_wins_when_enough_stock(allow: bool) -> None:
    rows = pool() + bucket(HARD, 5, synthetic=True)
    batch = BalancedGroupSampler(rows, allow_perturbed=allow).sample(40)
    assert all(r.parent_id is None for r in batch)


def test_no_test_mixed_duplicate_or_unverified_rows() -> None:
    base = pool()
    malformed = base[0].model_copy(update={"hard_source": "natural_hard"})
    for rows in (
        [],
        base + base[:1],
        [malformed],
        bucket(TIMEOUT, 1, split="test"),
        base + pool("validation"),
    ):
        with pytest.raises(ValueError):
            BalancedGroupSampler(rows)
    with pytest.raises(ValueError, match="train-only"):
        BalancedGroupSampler(pool("validation"), allow_perturbed=True)
    with pytest.raises(ValueError, match="PASS"):
        BalancedGroupSampler(bucket(TIMEOUT, 20)).sample(1)


@pytest.mark.parametrize("size", [0, -1, False, 0.5])
def test_invalid_size(size: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        BalancedGroupSampler(pool()).sample(size)
