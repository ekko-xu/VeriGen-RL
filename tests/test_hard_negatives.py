"""Hard-negative membership must follow the independent outcome and the right split."""

import pytest

from verigen_rl.data.candidate_pool import PoolItem, hard_negative_stratify
from verigen_rl.data.dataset_builder import AnswerKey
from verigen_rl.schemas import CandidateSolution, ProblemRecord
from verigen_rl.verifiers import CodeVerdict, verify_math

PASS, HARD, EASY, TIMEOUT = CodeVerdict
RIGHT = r"\boxed{4}"
WRONG = r"\boxed{5}"
STEP = "Step 1: 2 + 2 = 4\n" + RIGHT


def item(
    i: int, solution: str, verdict: CodeVerdict = EASY, *, pid: str = "p", split: str = "train", domain: str = "math"
) -> PoolItem:
    problem = ProblemRecord(
        problem_id=pid, family_id=pid, dataset="fixture", revision="1", split=split, domain=domain, prompt="Compute two plus two."
    )
    candidate = CandidateSolution(
        candidate_id=f"{split}-{pid}-{i}",
        problem_id=pid,
        generator_id=f"g{i % 2}",
        generator_revision="1",
        seed=i,
        sample_index=i,
        solution=solution,
        temperature=0.5,
        prompt_tokens=7,
        completion_tokens=9,
    )
    return PoolItem(problem=problem, candidate=candidate, verdict=verdict, hard_source="natural_hard" if verdict == HARD else None)


def test_majority_is_per_question_normalized_and_strict() -> None:
    rows = [
        item(0, r"\boxed{1/2}"),
        item(1, r"\boxed{0.5}"),
        item(2, r"\boxed{4.0}", PASS),
        item(3, r"\boxed{0.5}", pid="other"),
        item(4, r"\boxed{4.0}", PASS, pid="other"),
    ]
    mined = hard_negative_stratify(rows)
    assert [r.verdict for r in mined] == [HARD, HARD, PASS, EASY, PASS]
    assert [r.hard_source for r in mined] == ["natural_hard", "natural_hard", None, None, None]


def test_ten_sample_consensus_accepts_three_not_two() -> None:
    rows = [
        *[item(i, "x" * 40 + r"\boxed{7}") for i in range(3)],
        *[item(i, "x" * 40 + r"\boxed{8}") for i in range(3, 5)],
        *[item(i, "x" * 40 + r"\boxed{4}", PASS) for i in range(5, 10)],
    ]
    mined = hard_negative_stratify(rows)
    assert [r.verdict for r in mined] == [HARD, HARD, HARD, EASY, EASY, PASS, PASS, PASS, PASS, PASS]


def test_short_majority_answer_is_excluded_but_exact_median_survives() -> None:
    rows = [item(0, " " * 100 + WRONG), item(1, "Sum: " + WRONG), item(2, "Total sum: " + WRONG)]
    assert [r.verdict for r in hard_negative_stratify(rows)] == [EASY, HARD, HARD]


@pytest.mark.parametrize("step", ["Step 2: 2 + 2 = 5.", "7 - 3 = 5", "-2 * -2 = 5"])
def test_local_arithmetic_error_suffices_without_majority(step: str) -> None:
    mined = hard_negative_stratify([item(0, step + "\n" + WRONG), item(1, RIGHT, PASS)])
    assert mined[0].verdict == HARD and mined[0].hard_source == "natural_hard"
    no_error = item(0, "2 + 2 = 4\n" + WRONG)
    assert hard_negative_stratify([no_error, item(1, RIGHT, PASS)])[0].verdict == EASY


@pytest.mark.parametrize("answer", ["5", r"\boxed{}", r"\boxed{1/0}", r"\boxed{nonsense}", WRONG + " extra", WRONG + " " + WRONG])
def test_bad_format_or_undefined_answer_blocks_even_an_obvious_step_error(answer: str) -> None:
    row = item(0, "2 + 2 = 5\n" + answer)
    assert hard_negative_stratify([row])[0].verdict == EASY


@pytest.mark.parametrize("wrapped", [r"\(\boxed{5}\).", "\\[\n\\boxed{5}\n\\]", r"$$\boxed{5}$$", r"\boxed{\frac{1}{2}}."])
def test_latex_closing_wrappers_after_boxed_are_accepted(wrapped: str) -> None:
    rows = [item(0, "Step 1: 2 + 2 = 5\n" + wrapped), item(1, RIGHT, PASS)]
    mined = hard_negative_stratify(rows)
    assert mined[0].verdict == HARD and mined[0].hard_source == "natural_hard"
    assert hard_negative_stratify([item(0, "2 + 2 = 5\n" + WRONG + " extra")])[0].verdict == EASY


def test_perturb_preserves_latex_closing_wrapper() -> None:
    row = item(0, "Step 1: 2 + 2 = 4\n\\(\\boxed{4}\\).", PASS)
    result = hard_negative_stratify([row], keys={"p": AnswerKey(answer="4")}, max_perturbed=1)
    assert result[-1].verdict == HARD and result[-1].hard_source == "perturbed_hard"
    assert result[-1].candidate.solution == "Step 1: 2 + 2 = 5\n\\(\\boxed{5}\\)."


def test_long_code_validation_and_timeouts_cannot_shift_train_math_statistics() -> None:
    train = [item(0, WRONG), item(1, WRONG), item(2, RIGHT, PASS)]
    long = "long derivation " * 20 + RIGHT
    noise = [
        *[item(i, long, TIMEOUT) for i in range(3, 7)],
        *[item(i, long, PASS, pid="v", split="validation") for i in range(4)],
        *[item(i, long, label, pid="c", domain="code") for i, label in enumerate(CodeVerdict)],
    ]
    mined = hard_negative_stratify(train + noise)
    assert [r.verdict for r in mined[:3]] == [HARD, HARD, PASS]
    assert mined[3:] == noise


def test_perturbation_is_budgeted_deterministic_and_limited_to_verified_training_steps() -> None:
    rows = [
        item(0, STEP, PASS, split="validation", pid="v"),
        item(1, RIGHT, PASS),
        item(2, "2 + 2 = 5\n" + RIGHT, PASS),
        item(3, "1 + 1 = 2\n" + RIGHT, PASS),
        item(4, STEP, PASS),
        item(5, STEP, PASS),
    ]
    keys = {"p": AnswerKey(answer="4")}
    assert hard_negative_stratify(rows, keys=keys) == rows
    result = hard_negative_stratify(rows, keys=keys, max_perturbed=1)
    assert result == hard_negative_stratify(rows, keys=keys, max_perturbed=1)
    assert result[:-1] == rows
    child, parent = result[-1], rows[4].candidate
    assert child.verdict == HARD and child.hard_source == "perturbed_hard"
    assert child.parent_id == parent.candidate_id != child.candidate.candidate_id
    assert child.candidate.solution == "Step 1: 2 + 2 = 5\n" + WRONG
    assert not verify_math(child.candidate.solution, "4")
    assert child.candidate.generator_id == parent.generator_id
    with pytest.raises(ValueError):
        hard_negative_stratify(result)


@pytest.mark.parametrize("budget", [-1, True, 0.5, 1])
def test_invalid_budget_or_missing_keys(budget: int) -> None:
    with pytest.raises(ValueError):
        hard_negative_stratify([item(0, STEP, PASS)], max_perturbed=budget)


def test_reject_duplicate_holdout_cross_split_and_forged_labels() -> None:
    row = item(0, WRONG)
    for bad in (
        row,
        item(1, RIGHT, PASS, split="validation"),
        item(1, RIGHT, PASS, split="test", pid="z"),
        item(1, WRONG).model_copy(update={"verdict": HARD}),
        item(1, WRONG).model_copy(update={"verdict": "UNKNOWN"}),
    ):
        with pytest.raises(ValueError):
            hard_negative_stratify([row, bad])
