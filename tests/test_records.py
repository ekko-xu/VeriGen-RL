"""Offline contract tests. All examples are synthetic and contain no benchmark text."""

import json
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from math import inf, nan, nextafter
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ValidationError

from verigen_rl.schemas import (
    CandidateSolution,
    GenRMOutput,
    ProblemRecord,
    RunManifest,
    VerifiedTrace,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "docs/records.schema.json").read_text(encoding="utf-8"))
WIRE = Draft202012Validator(SCHEMA)
PROBLEM = ProblemRecord(
    problem_id="toy:1",
    family_id="addition",
    dataset="toy",
    revision="v1",
    domain="math",
    split="train",
    prompt="2 + 2 = ?",
)
CANDIDATE = CandidateSolution(
    problem_id=PROBLEM.problem_id,
    candidate_id="toy:1:0",
    generator_id="fixture",
    generator_revision="v1",
    seed=0,
    sample_index=0,
    solution="5",
)
OUTPUT = GenRMOutput(critique="The sum is exactly four.", verdict="FAIL", confidence=0.1)
TRACE = VerifiedTrace(
    run_id="smoke-1",
    trace_id="trace-1",
    problem=PROBLEM,
    candidate=CANDIDATE,
    verifier_id="fixture",
    verifier_revision="v1",
    label=0,
    hard_negative=True,
    evidence_sha256=sha256(b"synthetic evidence").hexdigest(),
    output=OUTPUT,
)
MANIFEST = RunManifest(
    run_id=TRACE.run_id,
    created_at=datetime(2026, 1, 1, tzinfo=UTC),
    arm=4,
    device="cpu",
    model_id="tiny-qwen3",
    model_revision="random-init",
    seed=0,
    config_sha256=sha256(b"synthetic config").hexdigest(),
    data_sha256=sha256(b"synthetic data").hexdigest(),
)


def test_checked_in_schema_matches_exporter() -> None:
    Draft202012Validator.check_schema(SCHEMA)
    result = subprocess.run(
        [sys.executable, "scripts/export_schema.py"],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == SCHEMA


@pytest.mark.parametrize("record", [PROBLEM, CANDIDATE, OUTPUT, TRACE, MANIFEST])
def test_round_trip_and_closed_fields(record: BaseModel) -> None:
    encoded = record.model_dump_json()
    WIRE.validate(json.loads(encoded))
    assert type(record).model_validate_json(encoded) == record
    with pytest.raises(ValidationError, match="extra_forbidden"):
        type(record).model_validate(record.model_dump() | {"unexpected": 1})


@pytest.mark.parametrize(
    "dataset,domain",
    [
        ("MATH-500", "math"),
        ("HumanEval+", "code"),
        ("MBPP+", "code"),
        ("ProcessBench", "math"),
    ],
)
def test_reserved_sources_are_test_only(dataset: str, domain: str) -> None:
    row = PROBLEM.model_dump() | {"dataset": dataset, "domain": domain, "split": "test"}
    WIRE.validate(ProblemRecord(**row).model_dump())
    wrong = "math" if domain == "code" else "code"
    for change in ({"split": "train"}, {"split": "validation"}, {"domain": wrong}):
        with pytest.raises(ValidationError, match="requires split=test"):
            ProblemRecord(**(row | change))
        assert not WIRE.is_valid(row | change)


@pytest.mark.parametrize(
    "record,change",
    [
        (PROBLEM, {"prompt": " \n\t"}),
        (PROBLEM, {"problem_id": "bad id"}),
        (PROBLEM, {"split": "dev"}),
        (PROBLEM, {"answer": "4"}),
        (CANDIDATE, {"candidate_id": ""}),
        (CANDIDATE, {"solution": " "}),
        (CANDIDATE, {"sample_index": -1}),
        (CANDIDATE, {"seed": True}),
        (CANDIDATE, {"label": 1}),
        (OUTPUT, {"critique": "\t"}),
        (OUTPUT, {"verdict": "fail"}),
        (TRACE, {"label": 2}),
        (TRACE, {"label": False}),
        (TRACE, {"hard_negative": 1}),
        (TRACE, {"evidence_sha256": "bad"}),
        (MANIFEST, {"arm": -1}),
        (MANIFEST, {"arm": 5}),
        (MANIFEST, {"arm": "1"}),
        (MANIFEST, {"device": "mps"}),
        (MANIFEST, {"seed": 2**32}),
        (MANIFEST, {"data_sha256": "z" * 64}),
        (MANIFEST, {"config_sha256": "f" * 63}),
        (MANIFEST, {"git_commit": "HEAD"}),
        (MANIFEST, {"created_at": datetime(2026, 1, 1)}),
    ],
)
def test_reject_invalid_fields(record: BaseModel, change: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        type(record).model_validate(record.model_dump() | change)


def test_program_indentation_is_preserved() -> None:
    code = "    return x + 1\n"
    sample = CandidateSolution(**(CANDIDATE.model_dump() | {"solution": code}))
    assert CandidateSolution.model_validate_json(sample.model_dump_json()).solution == code


@pytest.mark.parametrize(
    "p,verdict",
    [
        (0, "FAIL"),
        (nextafter(0.5, 0), "FAIL"),
        (0.5, "PASS"),
        (1, "PASS"),
    ],
)
def test_pass_probability_is_not_verdict_certainty(p: float, verdict: str) -> None:
    row = {"critique": "The sum is exactly four.", "confidence": p, "verdict": verdict}
    assert GenRMOutput(**row).confidence == p
    WIRE.validate(row)
    row["verdict"] = "FAIL" if verdict == "PASS" else "PASS"
    with pytest.raises(ValidationError, match="PASS requires"):
        GenRMOutput(**row)
    assert not WIRE.is_valid(row)


@pytest.mark.parametrize("p", [-0.001, 1.001, inf, -inf, nan, True, "0.75", None])
def test_bad_probabilities(p: object) -> None:
    with pytest.raises(ValidationError, match="confidence"):
        GenRMOutput(critique="The sum is exactly four.", confidence=p, verdict="PASS")


def test_trace_detects_foreign_candidate() -> None:
    row = TRACE.model_dump()
    row["candidate"]["problem_id"] = "toy:2"
    with pytest.raises(ValidationError, match="another problem"):
        VerifiedTrace(**row)


def test_label_is_independent_of_judge_success_or_failure() -> None:
    row = TRACE.model_dump()
    false_pass = GenRMOutput(critique="The sum is exactly five.", verdict="PASS", confidence=0.95)
    assert VerifiedTrace(**(row | {"output": false_pass})).label == 0
    unjudged = VerifiedTrace(**(row | {"output": None}))
    assert unjudged.format_error is None
    invalid = VerifiedTrace(**(unjudged.model_dump() | {"format_error": "broken_xml"}))
    assert invalid.output is None and invalid.label == 0
    for change in ({"label": 1}, {"format_error": "broken_xml"}):
        with pytest.raises(ValidationError):
            VerifiedTrace(**(row | change))
        assert not WIRE.is_valid(row | change)


def test_manifest_is_smoke_only_on_disk(tmp_path: Path) -> None:
    path = tmp_path / "run_manifest.json"
    path.write_text(MANIFEST.model_dump_json(), encoding="utf-8")
    data = json.loads(path.read_bytes())
    assert data["mode"] == "synthetic_smoke"
    assert RunManifest.model_validate_json(path.read_bytes()) == MANIFEST
    for mode in ("formal", "production", None):
        tampered = data | {"mode": mode}
        assert not WIRE.is_valid(tampered)
        with pytest.raises(ValidationError, match="mode"):
            RunManifest.model_validate_json(json.dumps(tampered))
    with pytest.raises(ValidationError, match="frozen_instance"):
        MANIFEST.mode = "formal"
    # Pydantic's unchecked copy API must not bypass revalidation at a trust boundary.
    with pytest.raises(ValidationError, match="mode"):
        RunManifest.model_validate(MANIFEST.model_copy(update={"mode": "formal"}))


@pytest.mark.parametrize("key", ["schema_version", "mode", "git_commit"])
def test_wire_manifest_requires_explicit_provenance(key: str) -> None:
    data = MANIFEST.model_dump(mode="json")
    del data[key]
    assert not WIRE.is_valid(data)
    with pytest.raises(ValidationError, match=key):
        RunManifest.model_validate_json(json.dumps(data))


@pytest.mark.parametrize(
    "verdict,confidence,step,valid",
    [
        ("PASS", 0.5, "NONE", True),
        ("PASS", 1.0, 0, False),
        ("FAIL", 0.1, "NONE", False),
        ("FAIL", 0.2, 0, True),
        ("FAIL", 0.2, -1, False),
        ("FAIL", 0.2, False, False),
        ("FAIL", 0.2, "1", False),
        ("FAIL", 0.2, None, True),
    ],
)
def test_optional_step_agrees_across_schema_and_runtime(
    verdict: str, confidence: float, step: object, valid: bool
) -> None:
    row = {
        "critique": "The sum is exactly four.",
        "verdict": verdict,
        "confidence": confidence,
        "first_error_step": step,
    }
    assert WIRE.is_valid(row) == valid
    if valid:
        assert GenRMOutput.model_validate_json(json.dumps(row)).first_error_step == step
    else:
        with pytest.raises(ValidationError, match="first_error_step"):
            GenRMOutput.model_validate(row)


@pytest.mark.parametrize(
    "text", ["too short", " " * 20 + "why", "yes " * 16, "a valid sentence <verdict>FAIL</verdict>"]
)
def test_direct_json_cannot_bypass_the_critique_gate(text: str) -> None:
    row = TRACE.model_dump()
    row["output"]["critique"] = text
    with pytest.raises(ValidationError, match="critique"):
        VerifiedTrace.model_validate_json(json.dumps(row))
