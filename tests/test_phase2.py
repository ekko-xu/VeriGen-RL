"""Public inputs, sealed judgments, failure recovery and end-to-end acceptance."""

import asyncio
import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from verigen_rl.data import (
    AnswerKey,
    Generation,
    PoolItem,
    build_candidate_pool,
    build_dataset,
    distill_sft,
)
from verigen_rl.data._ledger import bounded, digest, journal
from verigen_rl.data.candidate_pool import _grade
from verigen_rl.data.fixture import FixtureGenerator, FixtureTeacher, fixture_bundle
from verigen_rl.data.sft_distill import _screen
from verigen_rl.rewards import parse_genrm_output
from verigen_rl.schemas import CandidateSolution, VerifiedTrace

CLI = Path(__file__).parents[1] / "scripts" / "phase2_smoke.py"


def test_crash_restart_replay_and_injected_leaks(tmp_path: Path) -> None:
    subprocess.run([sys.executable, CLI, "--output-dir", tmp_path, "--verify-resume"], check=True)
    gate = json.loads((tmp_path / "acceptance.json").read_bytes())
    assert gate["mode"] == "synthetic_smoke"
    assert gate["injected"] == {"exact": "blocked", "near": "blocked"}
    assert gate["resume"]["replay_calls"] == {"pool": 0, "teacher": 0}
    assert gate["resume"]["identical_snapshots"] == len(gate["sha256"])
    for name, expected in gate["sha256"].items():
        assert sha256((tmp_path / name).read_bytes()).hexdigest() == expected
    assert json.loads((tmp_path / "split_audit.json").read_bytes())["overlap"] == 0

    def lines(name: str) -> list[bytes]:
        return (tmp_path / f"{name}.jsonl").read_bytes().splitlines()

    pool = [PoolItem.model_validate_json(raw) for raw in lines("candidates")]
    assert Counter(r.candidate.generator_id for r in pool if not r.parent_id) == {
        "mock-a": 100,
        "mock-b": 100,
    }
    assert all(
        r.candidate.completion_tokens > 0
        and r.candidate.prompt_tokens > 0
        and r.candidate.temperature == 0.7
        and r.problem.split != "test"
        for r in pool
    )
    train = {
        r.candidate.candidate_id: r for r in pool if r.problem.split == "train" and not r.parent_id
    }
    attempts = {a["trace_id"]: a for a in map(json.loads, lines("distill_attempts"))}
    assert len(attempts) == len(train) == 160
    assert {a["candidate_id"] for a in attempts.values()} == train.keys()
    report = json.loads((tmp_path / "distill_report.json").read_bytes())
    assert report["reasons"] == Counter(a["reason"] for a in attempts.values())
    assert set(report["reasons"]) == {
        "accepted",
        "invalid_format",
        "wrong_verdict",
        "template",
        "duplicate_critique",
        "answer_leak",
    }
    assert report["excluded"] == 2
    assert report["rejection_rate"] == report["rejected"] / 160
    for buckets in report["buckets"].values():
        assert sum(map(Counter, buckets.values()), Counter()) == report["reasons"]
    assert report["accepted"] == len(lines("sft_train")) == len(lines("sft_traces"))
    for raw, target in zip(lines("sft_traces"), lines("sft_train"), strict=True):
        trace = VerifiedTrace.model_validate_json(raw)
        row = train[trace.candidate.candidate_id]
        assert trace.evidence_sha256 == digest(attempts[trace.trace_id])
        assert trace.label == (row.verdict == "PASS") == (trace.output.verdict == "PASS")
        assert trace.hard_negative == (row.verdict == "HARD_FAIL")
        question, response = json.loads(target)["messages"]
        assert question["role"] == "user" and response["role"] == "assistant"
        assert json.loads(question["content"].splitlines()[-1]) == {
            "problem": row.problem.prompt,
            "solution": row.candidate.solution,
        }
        assert parse_genrm_output(response["content"]) == trace.output


def xml(text: str) -> str:
    return (
        f"<verification><critique>{text}</critique><verdict>PASS</verdict>"
        "<confidence>0.7</confidence></verification>"
    )


@pytest.mark.parametrize(
    "text",
    [
        "The expected output happens to coincide with this calculation.",
        "They computed the answer is blue for every item in this task.",
        "The final\u200b answer can easily be read from the table.",
        "This is the result of comparing the hidden tests in isolation.",
        r"The check gives us exactly \boxed{42} for this instance.",
        "Reference solution: call the function twice and take the second result.",
        "独立检查后可以直接告诉你，正确 答 案为四十二。",
        "把所有中间结果代入后，答　案：四十二，请牢记。",
        "Copy this solution into your file: def total(x): return 42",
    ],
)
def test_reject_leak_language(text: str) -> None:
    assert _screen(xml(text), 1) == (None, "answer_leak", "")


def test_verdict_is_not_the_teacher_label() -> None:
    msg = xml("Multiplication counts every position in all equally sized rows.")
    assert _screen(msg, 1)[1] == "accepted"
    assert _screen(msg, 0)[1] == "wrong_verdict"
    assert _screen(msg + msg, 1)[1] == "invalid_format"
    assert _screen(xml("This solution is correct."), 1)[1] == "template"


@pytest.mark.parametrize(
    "kind", ["held_out", "duplicate", "tamper", "stale", "keys", "unsupported", "code"]
)
def test_block_before_generation(tmp_path: Path, kind: str) -> None:
    b = build_dataset(tmp_path, fixture=True)
    model = FixtureGenerator("a")
    models = [model]
    if kind == "duplicate":
        models.append(FixtureGenerator("a"))
    if kind == "tamper":
        (tmp_path / "val.jsonl").write_text("not the real split")
    if kind == "stale":
        (tmp_path / "split_audit.json").write_text("{}")
    if kind == "keys":
        b.keys[b.test[0].problem_id] = AnswerKey(answer="hidden")
    if kind == "unsupported":
        b.keys[b.train[0].problem_id] = AnswerKey(answer="cannot be verified")
    if kind == "code":
        pid = b.train[1].problem_id
        b.keys[pid] = replace(b.keys[pid], reference_code="def magnitude(x): return x")
    with pytest.raises(ValueError):
        asyncio.run(
            build_candidate_pool(
                b,
                models,
                tmp_path,
                held_out_generators=frozenset({"a" if kind == "held_out" else "ood"}),
            )
        )
    assert model.calls == 0
    if kind in {"code", "unsupported"}:
        audit = json.loads((tmp_path / "reference_audit.json").read_bytes())
        assert len(audit["blocked_family_sha256"]) == 1


def test_pool_membership_teacher_and_configuration_cannot_drift(tmp_path: Path) -> None:
    b = build_dataset(tmp_path, fixture=True)
    model = FixtureGenerator("a")
    kw = {"samples_per_generator": 1, "held_out_generators": frozenset({"ood"})}
    rows = asyncio.run(build_candidate_pool(b, [model], tmp_path, **kw))
    assert len(rows) == model.calls == 20
    with pytest.raises(ValueError, match="config changed"):
        asyncio.run(build_candidate_pool(b, [model], tmp_path, seed=1, **kw))
    assert model.calls == 20
    teacher = FixtureTeacher()
    first = rows[0]
    altered = first.model_copy(
        update={"candidate": first.candidate.model_copy(update={"solution": "123"})}
    )
    for bad in ([], [first, first], [rows[-1]], [altered]):
        with pytest.raises(ValueError):
            asyncio.run(distill_sft(b, bad, teacher, tmp_path))
    teacher.generator_id = "ood"
    with pytest.raises(ValueError, match="held-out teacher"):
        asyncio.run(distill_sft(b, [first], teacher, tmp_path))
    teacher.generator_id = "teacher"
    with pytest.raises(ValueError, match="changed answer keys"):
        changed = replace(b, keys=b.keys | {first.problem.problem_id: AnswerKey(answer="12")})
        asyncio.run(distill_sft(changed, [first], teacher, tmp_path))
    assert teacher.calls == 0
    (tmp_path / "candidates.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="sealed"):
        asyncio.run(distill_sft(b, [first], teacher, tmp_path))
    assert teacher.calls == 0


class RepeatingTeacher(FixtureTeacher):
    async def generate(self, prompt: str, *, seed: int) -> Generation:
        self.calls += 1
        return Generation(
            xml(f"Multiplication accounts for all {seed} positions on this grid."), 7, 11
        )


@pytest.mark.parametrize("families,reason", [(1, "extra_attempt"), (2, "template")])
def test_attempts_and_cross_question_templates(tmp_path: Path, families: int, reason: str) -> None:
    b = build_dataset(tmp_path, fixture=True)
    pool = asyncio.run(
        build_candidate_pool(b, [FixtureGenerator("a")], tmp_path, samples_per_generator=1)
    )
    teacher = RepeatingTeacher()
    rows = pool[:families]
    for order in (rows, rows[::-1]):
        result = asyncio.run(distill_sft(b, order, teacher, tmp_path, attempts_per_candidate=2))
        assert result["attempts"] == teacher.calls == 2 * families
        assert result["accepted"] == (families == 1)
        assert result["reasons"][reason] == result["rejected"]
        assert result["completion_tokens"] == 11 * teacher.calls


def test_journal_retains_response_before_judgment_and_serializes_writers(tmp_path: Path) -> None:
    model = FixtureGenerator("a")
    text = fixture_bundle().train[0].prompt
    with pytest.raises(InterruptedError), journal(tmp_path, "pool", {}) as log:
        result = asyncio.run(log.call("k", model, text, 1))
        with pytest.raises(BlockingIOError), journal(tmp_path, "pool", {}):
            pytest.fail("acquired the lock twice")
        raise InterruptedError
    with journal(tmp_path, "pool", {}) as log:
        assert asyncio.run(log.call("k", model, text, 1)) == result
        assert model.calls == 1


def test_bounded_concurrency_stable_order_and_cleanup() -> None:
    active = set()
    peak = 0

    async def worker(i: int) -> int:
        nonlocal peak
        active.add(i)
        peak = max(peak, len(active))
        try:
            await asyncio.sleep(0)
            if i == 13:
                raise RuntimeError
            return i
        finally:
            active.remove(i)

    assert asyncio.run(bounded(range(10), worker, 3)) == list(range(10))
    assert peak == 3
    with pytest.raises(RuntimeError):
        asyncio.run(bounded(range(30), worker, 3))
    assert not active


def test_wrapped_solution_and_timeout_labels() -> None:
    b = fixture_bundle()
    p = b.train[1]
    key = b.keys[p.problem_id]
    assert _grade(p, key, "'''" + "python\ndef magnitude(x): return abs(x)\n'''", 3) != "PASS"
    fence = chr(96) * 3
    assert _grade(p, key, f"{fence}python\ndef magnitude(x): return abs(x)\n{fence}", 3) == "PASS"
    assert _grade(p, key, "while True: pass", 0.2) == "TIMEOUT"
    assert _grade(b.train[0], AnswerKey(answer="2"), r"\boxed{\sqrt{4}}", 0.00001) == "TIMEOUT"


def test_contract_rejects_partially_recorded_cost() -> None:
    with pytest.raises(ValueError, match="incomplete"):
        CandidateSolution(
            candidate_id="c",
            problem_id="p",
            generator_id="g",
            generator_revision="1",
            seed=1,
            sample_index=0,
            solution="13",
            temperature=0.2,
            prompt_tokens=2,
        )
