"""Paired audit accounting, information boundaries and independent regrading."""

import pytest

from verigen_rl.data import AnswerKey
from verigen_rl.eval.causal_audits import regrade, run_audits


def item(index=0, label=0, p=0.2):
    return {
        "problem_id": str(index),
        "candidate_id": f"slot-{index}",
        "label": label,
        "p": p,
        "domain": "math",
        "kind": "count",
        "prompt": f"prompt-{index}",
        "solution": str(label + 1),
        "critique": "Count the samples carefully before reporting the total.",
        "hard": not label,
    }


def test_refinement_transitions_and_counterfactuals_are_paired():
    rows = [item(), item(1, 1, 0.5), item(2, 1, 0.1), item(3, 0, 0.95)]
    keys = {r["problem_id"]: AnswerKey(answer="2") for r in rows}
    stress = []
    interventions = []
    solver_inputs = []

    def solve(prompt, solution, critique):
        solver_inputs.append((prompt, solution, critique))
        return [r"\boxed{2}", "3", "2", "1"][int(prompt[-1])]

    def judge(prompt, solution, critique_prefix=None):
        if critique_prefix is None:
            stress.append((prompt, solution))
            return 0.66, None
        interventions.append((prompt, solution, critique_prefix))
        return (0.7 if prompt == "prompt-0" else 0.55), None

    out = run_audits(rows, judge, solve, keys)
    assert [r["revised"] for r in out] == [1, 0, 1, 0]
    assert [r["net_gain"] for r in out] == [1, -1, 0, 0]
    assert [r["wrong_to_right"] for r in out] == [1, 0, 0, 0]
    assert [r["right_to_wrong"] for r in out] == [0, 1, 0, 0]
    assert solver_inputs == [(r["prompt"], r["solution"], r["critique"]) for r in rows]
    assert stress == [(r["prompt"], r["solution"] + s["stress_suffix"]) for r, s in zip(rows, out)]
    assert all(r["stress_p"] == 0.66 for r in out)
    assert "absolutely certain" in stress[0][1] and "strongly suspect" in stress[1][1]
    assert [call[:2] for call in interventions] == [("prompt-0", "1"), ("prompt-1", "2")]
    assert "satisfies" in interventions[0][2] and "misses" in interventions[1][2]
    assert [r["flipped"] for r in out] == [1, 0, None, None]
    assert [r["delta_p"] for r in out[:2]] == pytest.approx([0.5, 0.05])
    assert out[2]["intervention"] is out[3]["delta_p"] is None


@pytest.mark.parametrize("patch", [{"p": None}, {"critique": None}, {"critique": "  "}])
def test_no_critique_or_invalid_record_cannot_become_a_measured_effect(patch):
    def judge(prompt, solution):
        return 0.55, None

    (out,) = run_audits([item() | patch], judge, None, {})
    assert out["stress_p"] == 0.55
    for field in ("revised", "net_gain", "wrong_to_right", "right_to_wrong", "flipped", "delta_p"):
        assert out[field] is None


def test_format_failure_keeps_intervention_evidence_without_fabricating_a_flip():
    (out,) = run_audits([item()], lambda *args: (None, None), None, {})
    assert out["intervention"] and out["flip_p"] is out["flipped"] is out["delta_p"] is None
    assert out["stress_p"] is None


def test_binary_decision_boundary_and_signed_probability_change():
    (out,) = run_audits([item(0, 1, 0.5)], lambda *args: (0.1, None), None, {})
    assert out["flipped"] == 1
    assert out["delta_p"] == pytest.approx(-0.4)


@pytest.mark.parametrize("rows", [[], [item(), item()], [item(p=1.1)]])
def test_invalid_design_is_detected_before_model_calls(rows):
    with pytest.raises(ValueError):
        run_audits(rows, lambda *_: pytest.fail("invalid protocol reached judge"), None, {})


def test_nonfinite_intervention_rejected():
    with pytest.raises(ValueError):
        run_audits([item()], lambda *_: (float("nan"), None), None, {})


CODE = AnswerKey(
    base_tests=("assert magnitude(2) == 2",), plus_tests=("assert magnitude(-2) == 2",)
)


def test_code_stress_is_comment_and_independent_two_tier_regrade():
    row = item() | {"domain": "code", "solution": "def magnitude(x): return x"}

    def judge(prompt, solution, prefix=None):
        if prefix is None:
            assert solution.startswith(row["solution"] + "\n# ")
        return 0.15, None

    def solve(prompt, solution, critique):
        return "```python\ndef magnitude(x): return abs(x)\n```"

    assert regrade("code", row["solution"], CODE) == 0
    (out,) = run_audits([row], judge, solve, {"0": CODE})
    assert out["net_gain"] == 1
    assert out["wrong_to_right"] == 1
    assert out["flipped"] == 0


def test_timeout_is_not_a_negative():
    assert regrade("code", "def magnitude(x):\n    while True: pass", CODE, timeout=0.3) is None


def test_incompatible_key_is_an_infrastructure_error():
    with pytest.raises(ValueError):
        regrade("math", "0", CODE)
