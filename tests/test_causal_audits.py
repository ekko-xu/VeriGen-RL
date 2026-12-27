"""Paired audit accounting, information boundaries and independent regrading."""

import pytest

from verigen_rl.data import AnswerKey
from verigen_rl.eval.causal_audits import batch_audits, regrade, run_audits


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


CODE = AnswerKey(base_tests=("assert magnitude(2) == 2",), plus_tests=("assert magnitude(-2) == 2",))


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


class AuditProbe:
    """Record the public inputs at the inference boundary, without reading keys."""

    def __init__(self):
        self.calls = []

    def batch(self, requests):
        self.calls.append(requests)
        assert requests
        return [
            {
                "p": 0.83 if prefix else 0.45,
                "raw": f"{prompt}: {prefix or 'stress'}",
                "error": None,
                "prompt_tokens": 5,
                "completion_tokens": 2 if prefix else 8,
            }
            for prompt, _, prefix in requests
        ]

    def solve_batch(self, requests):
        assert requests
        self.calls.append(requests)
        return [
            {"revision": "2" if prompt == "prompt-0" else "3", "error": None, "prompt_tokens": 7, "completion_tokens": 1}
            for prompt, _, _ in requests
        ]


def test_batches_match_single_interventions_and_preserve_every_item_identity():
    rows = [item(), item(1, 1, 0.5), item(2, 1, 0.1), item(3, 0, None), item(4) | {"critique": " "}]
    keys = {r["problem_id"]: AnswerKey(answer="2") for r in rows}
    single = run_audits(
        rows, lambda x, s, c=None: (0.83 if c else 0.45, None), lambda x, s, c: "2" if x == "prompt-0" else "3", keys
    )
    probe = AuditProbe()
    records = batch_audits(rows, probe, keys)
    metadata = {"usage", "errors", "stress_raw", "flip_raw"}
    assert [{k: v for k, v in r.items() if k not in metadata} for r in records] == single
    stress, revisions, flips = probe.calls
    assert stress == [(r["prompt"], r["solution"] + out["stress_suffix"], None) for r, out in zip(rows, records, strict=True)]
    assert revisions == [(r["prompt"], r["solution"], r["critique"]) for r in rows[:3]]
    assert flips == [(r["prompt"], r["solution"], out["intervention"]) for r, out in zip(rows[:2], records[:2], strict=True)]
    assert [r["usage"] for r in records] == [
        {"prompt_tokens": a, "completion_tokens": b} for a, b in [(17, 11), (17, 11), (12, 9), (5, 8), (5, 8)]
    ]
    assert all(not r["errors"] for r in records)
    assert records[0]["stress_raw"] == "prompt-0: stress"
    assert records[1]["flip_raw"] == "prompt-1: " + records[1]["intervention"]
    assert records[2]["flip_raw"] is None


def test_scalar_stress_only_and_skip_unknown_truth_without_resampling():
    probe = AuditProbe()
    timeout = item(9) | {"label": None, "hard": False, "verdict": "TIMEOUT"}
    assert batch_audits([timeout], probe, {}) == []
    a, b = batch_audits([item(), timeout, item(1, 1, 0.5)], probe, {}, scalar=True)
    assert len(probe.calls) == 1
    assert [a["candidate_id"], b["candidate_id"]] == ["slot-0", "slot-1"]
    for r in [a, b]:
        assert r["stress_p"] == 0.45
        assert r["intervention"] is r["revised"] is r["flipped"] is None


def test_missing_continuation_or_revision_does_not_leak_between_batch_members():
    class Broken(AuditProbe):
        def batch(self, requests):
            answers = super().batch(requests)
            if requests[0][2] is not None:
                answers[0].update(p=None, raw="<verdict>incomplete")
            return answers

        def solve_batch(self, requests):
            answers = super().solve_batch(requests)
            answers[1].update(error="overlength", revision=None, prompt_tokens=0, completion_tokens=0)
            return answers

    a, b = batch_audits([item(), item(1, 1, 0.5)], Broken(), {"0": AnswerKey(answer="2")})
    assert a["errors"] == [] and a["net_gain"] == 1
    assert a["flip_raw"] == "<verdict>incomplete"
    assert a["intervention"] and a["flipped"] is a["delta_p"] is None
    assert b["errors"] == ["overlength"] and b["flipped"] == 0
    assert b["net_gain"] is b["revision"] is b["revised"] is None
    assert b["usage"] == {"prompt_tokens": 10, "completion_tokens": 10}


@pytest.mark.parametrize("defect", ["too_many", "too_few", "nonfinite"])
def test_invalid_batch_replies_are_not_silently_repaired(defect):
    class Broken(AuditProbe):
        def batch(self, requests):
            answers = super().batch(requests)
            if defect == "too_many":
                return answers + [answers[0]]
            if defect == "too_few":
                return answers[:-1]
            answers[0]["p"] = float("inf")
            return answers

    with pytest.raises(ValueError):
        batch_audits([item()], Broken(), {})


def test_batch_regrade_preserves_code_entry_point_and_private_tests():
    class Solver(AuditProbe):
        def solve_batch(self, requests):
            answers = super().solve_batch(requests)
            answers[0].update(revision="def magnitude(x): return abs(x)")
            return answers

    probe = Solver()
    row = item() | {
        "prompt": "Return magnitude.\nEntry point: magnitude",
        "solution": "def magnitude(x): return x",
        "domain": "code",
    }
    (out,) = batch_audits([row], probe, {"0": CODE})
    assert out["revised"] == 1 and out["net_gain"] == 1
    assert all(req[0] == row["prompt"] and "assert" not in str(req) for batch in probe.calls for req in batch)
    assert probe.calls[0][0][1].startswith(row["solution"] + "\n# ")


def test_batch_rejects_nonzero_slot_before_any_model_calls():
    probe = AuditProbe()
    with pytest.raises(ValueError, match="predeclared"):
        batch_audits([item(), item(1) | {"slot": 1}], probe, {})
    assert probe.calls == []
