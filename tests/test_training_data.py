"""Exercise the training gate on genuine, independently graded Phase 2 fixture outputs."""

import asyncio
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from verigen_rl.data import build_candidate_pool, build_dataset, distill_sft
from verigen_rl.data._ledger import digest, encoded
from verigen_rl.data.fixture import FixtureGenerator, FixtureTeacher
from verigen_rl.rewards import parse_genrm_output
from verigen_rl.training.data import judge_prompt, load_data


@pytest.fixture(scope="module")
def sealed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("sealed")
    bundle = build_dataset(root, fixture=True)
    rows = asyncio.run(
        build_candidate_pool(
            bundle, [FixtureGenerator("synthetic")], root, samples_per_generator=2, max_perturbed=2
        )
    )
    train = [r for r in rows if r.problem.split == "train"]
    asyncio.run(distill_sft(bundle, train, FixtureTeacher(), root, attempts_per_candidate=2))
    return root


@pytest.fixture
def copy(sealed: Path, tmp_path: Path) -> Path:
    return shutil.copytree(sealed, tmp_path / "copy")


def test_both_supervised_arms_share_evidence_and_public_input(sealed: Path) -> None:
    data = load_data(sealed)
    assert data == load_data(sealed) and len(data.fingerprint) == 64
    assert len(data.train) == 32 and len(data.val) == 8
    assert all(r.parent_id is None and r.verdict != "TIMEOUT" for r in data.train + data.val)
    assert all(r.problem.split == "train" for r in data.train)
    assert all(r.problem.split == "validation" for r in data.val)
    report = json.loads((sealed / "distill_report.json").read_bytes())
    assert len(data.supervised) == report["accepted"] > 0
    for row, xml in data.supervised:
        assert row in data.train
        assert (parse_genrm_output(xml).verdict == "PASS") == (row.verdict == "PASS")
        assert json.loads(judge_prompt(row).splitlines()[-1]) == {
            "problem": row.problem.prompt,
            "solution": row.candidate.solution,
        }


@pytest.mark.parametrize(
    "name", ["split_audit.json", "ledger.sqlite", "sft_traces.jsonl", "pool_receipt.json"]
)
def test_training_fails_closed_on_missing_receipts(copy: Path, name: str) -> None:
    (copy / name).unlink()
    with pytest.raises((FileNotFoundError, sqlite3.OperationalError)):
        load_data(copy)
    assert not (copy / name).exists()


@pytest.mark.parametrize(
    "name,key,value",
    [
        ("split_audit", "overlap", 1),
        ("run_manifest", "mode", "formal"),
        ("teacher_config", "seed", 81),
        ("pool_config", "held_out", ["synthetic"]),
        ("pool_receipt", "count", 99),
        ("reference_audit", "blocked_family_sha256", ["bad"]),
    ],
)
def test_tampered_receipts(copy: Path, name: str, key: str, value: object) -> None:
    path = copy / f"{name}.json"
    path.write_text(json.dumps(json.loads(path.read_bytes()) | {key: value}))
    with pytest.raises(ValueError):
        load_data(copy)


@pytest.mark.parametrize(
    "name", ["train", "val", "test", "candidates", "distill_attempts", "sft_traces", "sft_train"]
)
def test_missing_rows(copy: Path, name: str) -> None:
    path = copy / f"{name}.jsonl"
    path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[1:]))
    with pytest.raises(ValueError):
        load_data(copy)


@pytest.mark.parametrize(
    "field", ["label", "trace_id", "evidence_sha256", "problem", "candidate", "output"]
)
def test_trace_tampering_before_training(copy: Path, field: str) -> None:
    path = copy / "sft_traces.jsonl"
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    row = rows[0]
    if field == "label":
        row[field] = 1 - row[field]
    elif field == "candidate":
        row[field]["solution"] = "Replacement"
    elif field == "problem":
        row[field]["prompt"] = "Replacement"
    elif field == "output":
        row[field]["critique"] = "Altered critique while retaining the right verdict."
    else:
        row[field] = "e" * 64
    path.write_text("".join(encoded(x) + "\n" for x in rows))
    with pytest.raises(ValueError):
        load_data(copy)


@pytest.mark.parametrize("role", [0, 1])
def test_no_injection_into_prompt_or_target(copy: Path, role: int) -> None:
    path = copy / "sft_train.jsonl"
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    rows[0]["messages"][role]["content"] += " This bypasses the public contract."
    path.write_text("".join(encoded(x) + "\n" for x in rows))
    with pytest.raises(ValueError, match="SFT target"):
        load_data(copy)


@pytest.mark.parametrize(
    "stage,key",
    [("pool", "config"), ("pool", "complete"), ("teacher", "config"), ("teacher", "raw:%")],
)
def test_mismatched_sqlite_ledger(copy: Path, stage: str, key: str) -> None:
    with closing(sqlite3.connect(copy / "ledger.sqlite")) as db:
        db.execute("UPDATE jobs SET payload='{}' WHERE stage=? AND id LIKE ?", (stage, key))
        db.commit()
    with pytest.raises(ValueError):
        load_data(copy)


def test_resealed_pool_does_not_let_validation_imitate_training(copy: Path) -> None:
    path = copy / "candidates.jsonl"
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    row = next(x for x in rows if x["problem"]["split"] == "validation")
    row["problem"]["split"] = "train"
    seal = encoded({"count": len(rows), "sha256": digest([digest(r) for r in rows])})
    with closing(sqlite3.connect(copy / "ledger.sqlite")) as db:
        db.execute("UPDATE jobs SET payload=? WHERE stage='pool' AND id='complete'", (seal,))
        db.commit()
    path.write_text("".join(encoded(r) + "\n" for r in rows))
    (copy / "pool_receipt.json").write_text(seal)
    with pytest.raises(ValueError, match="pool"):
        load_data(copy)


def test_valid_teacher_response_cannot_be_silently_removed(copy: Path) -> None:
    path = copy / "distill_attempts.jsonl"
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    next(x for x in rows if x["reason"] == "accepted")["reason"] = "wrong_verdict"
    path.write_text("".join(encoded(x) + "\n" for x in rows))
    with pytest.raises(ValueError, match="rejection gate"):
        load_data(copy)
