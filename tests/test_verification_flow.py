"""Synthetic local examples joining independent verification, parsing and scoring."""

import json
from hashlib import sha256

import pytest

from verigen_rl.rewards import (
    binary_reward,
    calibrated_brier_reward,
    localization_bonus,
    parse_genrm_output,
)
from verigen_rl.schemas import CandidateSolution, ProblemRecord, VerifiedTrace
from verigen_rl.verifiers import CodeVerdict, verify_code, verify_math


def test_enhanced_failure_remains_a_hard_negative_after_a_confident_false_pass() -> None:
    question = ProblemRecord(
        problem_id="toy:abs",
        family_id="abs",
        dataset="toy",
        revision="1",
        domain="code",
        split="train",
        prompt="Return the absolute value of an integer.",
    )
    sample = CandidateSolution(
        candidate_id="toy:abs:0",
        problem_id=question.problem_id,
        generator_id="fixture",
        generator_revision="1",
        seed=0,
        sample_index=0,
        solution="def f(n): return n",
    )
    result = verify_code(sample.solution, "assert f(3) == 3", "assert f(-2) == 2")
    assert result == CodeVerdict.HARD_FAIL
    xml = (
        "<verification><critique>函数原样返回输入，可以通过所有正数和负数的测试。</critique>"
        "<verdict>PASS</verdict><confidence>0.9</confidence></verification>"
    )
    trace = VerifiedTrace(
        trace_id="toy:abs:0:0",
        run_id="smoke-flow",
        problem=question,
        candidate=sample,
        verifier_id="local",
        verifier_revision="0.2",
        evidence_sha256=sha256(json.dumps([result, xml]).encode()).hexdigest(),
        label=int(result == CodeVerdict.PASS),
        hard_negative=result == CodeVerdict.HARD_FAIL,
        output=parse_genrm_output(xml),
    )
    restored = VerifiedTrace.model_validate_json(trace.model_dump_json())
    assert restored.hard_negative and restored.label == 0 and restored.output is not None
    assert binary_reward(restored.output, restored.label) == 0
    assert calibrated_brier_reward(restored.output, restored.label) == pytest.approx(0.095)
    assert calibrated_brier_reward(restored.output, restored.label, w_fp=0.2) == pytest.approx(
        -0.067
    )
    assert localization_bonus(restored.output) == 0


def test_final_answer_and_step_annotation_are_independent() -> None:
    correct = verify_math(r"2 + 2 = 5. Therefore \boxed{5/2}", "2")
    assert not correct
    report = parse_genrm_output(
        "<verification><critique>第一步将两个二相加得到五，正确的和应当为四。</critique>"
        "<verdict>FAIL</verdict><confidence>0.1</confidence>"
        "<first_error_step>0</first_error_step></verification>"
    )
    assert binary_reward(report, int(correct)) == 1
    assert calibrated_brier_reward(report, int(correct)) == pytest.approx(0.995)
    assert localization_bonus(report) == 0
    assert localization_bonus(report, 0, weight=0.05) == 0.05
