"""All budget tests use the synthetic 24-item contract, never a provider endpoint."""

import asyncio
import json
import sqlite3
from collections import Counter
from contextlib import closing

import pytest

from verigen_rl.data import build_candidate_pool, build_dataset, distill_sft
from verigen_rl.data._ledger import digest, encoded
from verigen_rl.data.balanced import select_dev
from verigen_rl.data.fixture import FixtureGenerator, FixtureTeacher, fixture_bundle
from verigen_rl.schemas import ProblemRecord
from verigen_rl.training.data import load_data

LIMITS = {"synthetic-math": 6, "synthetic-code": 6}
BUDGET = {"dev_limits": LIMITS, "distill_limit": 20}


def test_family_and_split_aware_development_limits():
    b = fixture_bundle()
    rows = b.train + b.val
    assert select_dev(rows, None) == rows == select_dev(rows, {"synthetic-code": 999})
    selected = select_dev(rows, LIMITS)
    assert set(selected) == set(select_dev(rows[::-1], dict(reversed(LIMITS.items()))))
    assert Counter((p.dataset, p.split) for p in selected) == {
        (k, s): n for k in LIMITS for s, n in [("train", 5), ("validation", 1)]
    }
    twin = ProblemRecord.model_validate(b.train[0].model_dump() | {"problem_id": "sibling"})
    for cap in range(1, 12):
        chosen = select_dev((*rows, twin), {"synthetic-math": cap})
        assert (b.train[0] in chosen) == (twin in chosen)
        assert sum(x.domain == "math" for x in chosen) <= cap
        assert sum(x.domain == "code" for x in chosen) == 10


@pytest.mark.parametrize(
    "change",
    [
        {"distill_limit": 0},
        {"distill_limit": True},
        {"dev_limits": {"MATH-500": 2}},
        {"dev_limits": {"synthetic-code": False}},
        {"dev_limits": {"synthetic-code": -2}},
    ],
)
def test_invalid_budget_before_generation(tmp_path, change):
    bundle = build_dataset(tmp_path, fixture=True)
    model = FixtureGenerator("a")
    with pytest.raises(ValueError):
        asyncio.run(build_candidate_pool(bundle, [model], tmp_path, **change))
    assert not model.calls and not (tmp_path / "ledger.sqlite").exists()


@pytest.fixture(scope="module")
def capped(tmp_path_factory):
    root = tmp_path_factory.mktemp("budget")
    b = build_dataset(root, fixture=True)
    models = [FixtureGenerator("a"), FixtureGenerator("b")]
    rows = asyncio.run(build_candidate_pool(b, models, root, **BUDGET))
    assert len(rows) == sum(m.calls for m in models) == 120
    assert {r.problem for r in rows} == set(select_dev(b.train + b.val, LIMITS))
    assert json.loads((root / "split_audit.json").read_bytes())["counts"] == {"train": 16, "validation": 4, "test": 4}
    train = [r for r in rows if r.problem.split == "train"]
    teacher = FixtureTeacher()
    report = asyncio.run(distill_sft(b, train, teacher, root, **BUDGET))
    assert teacher.calls == report["attempts"] == 20
    assert report == asyncio.run(distill_sft(b, train[::-1], teacher, root, concurrency=1, **BUDGET))
    assert teacher.calls == 20
    return root, b, train


def test_sealed_selection_and_replay(capped):
    root, b, train = capped
    data = load_data(root)
    assert data == load_data(root)
    assert data.train == train and len(data.val) == 20 and data.supervised
    attempts = list(map(json.loads, (root / "distill_attempts.jsonl").read_bytes().splitlines()))
    ids = {x["candidate_id"] for x in attempts}
    selected = [r for r in train if r.candidate.candidate_id in ids]
    assert len(selected) == len(ids) == 20
    assert Counter(r.verdict for r in selected) == {"PASS": 10, "HARD_FAIL": 7, "EASY_FAIL": 3}
    assert Counter(r.candidate.generator_id for r in selected) == {"a": 10, "b": 10}
    audit = json.loads((root / "reference_audit.json").read_bytes())
    assert audit == {
        "count": 12,
        "blocked_family_sha256": [],
        "selected_sha256": digest([p.problem_id for p in select_dev(b.train + b.val, LIMITS)]),
    }
    with closing(sqlite3.connect(root / "ledger.sqlite")) as db:
        for stage in ("pool", "teacher"):
            spec = json.loads((root / f"{stage}_config.json").read_bytes())
            assert spec.items() >= BUDGET.items()
            assert db.execute("SELECT payload FROM jobs WHERE stage=? AND id='config'", (stage,)).fetchone() == (encoded(spec),)


@pytest.mark.parametrize("change", [{"distill_limit": 19}, {"dev_limits": LIMITS | {"synthetic-math": 7}}])
def test_changed_budget_rejected_by_both_stages(capped, change):
    root, b, train = capped
    with pytest.raises(ValueError, match="config changed"):
        asyncio.run(build_candidate_pool(b, [FixtureGenerator("a"), FixtureGenerator("b")], root, **(BUDGET | change)))
    teacher = FixtureTeacher()
    with pytest.raises(ValueError, match="config changed"):
        asyncio.run(distill_sft(b, train, teacher, root, **(BUDGET | change)))
    assert teacher.calls == 0


@pytest.mark.parametrize("kind", ["reference", "unselected", "raw", "extra", "graded", "teacher", "heldout"])
def test_capped_replay_still_requires_exact_evidence(capped, kind, tmp_path):
    import shutil

    source, b, train = capped
    root = shutil.copytree(source, tmp_path / "data")
    if kind == "reference":
        path = root / "reference_audit.json"
        path.write_text(encoded(json.loads(path.read_bytes()) | {"count": 20}) + "\n")
    elif kind in ("unselected", "heldout"):
        row = b.test[0] if kind == "heldout" else next(r for r in b.train if r not in select_dev(b.train + b.val, LIMITS))
        path = root / ("test.jsonl" if kind == "heldout" else "train.jsonl")
        path.write_text(path.read_text().replace(row.prompt, "Changed outside budget"))
    else:
        with closing(sqlite3.connect(root / "ledger.sqlite")) as db:
            if kind == "extra":
                db.execute("INSERT INTO jobs VALUES ('pool','reference:extra','PASS')")
            elif kind == "graded":
                db.execute("DELETE FROM jobs WHERE stage='pool' AND id=?", (train[0].candidate.candidate_id,))
            else:
                db.execute(
                    "UPDATE jobs SET payload='{}' WHERE stage=? AND id LIKE 'raw:%'", ("teacher" if kind == "teacher" else "pool",)
                )
            db.commit()
    with pytest.raises(ValueError):
        load_data(root)


def test_yaml_budget_bound_to_both_stage_hashes(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from run_4090_pipeline import Pipeline, parse

    path = tmp_path / "providers.yaml"
    pipeline = Pipeline(
        parse(
            ["--run-dir", str(tmp_path / "run"), "--cache-dir", str(tmp_path / "cache"), "--providers", str(path), "prepare-data"]
        )
    )
    for stage in ("sample-pool", "distill-sft"):
        path.write_text("samples: 5\n")
        config = pipeline.config(stage)
        assert config["budget"] == dict.fromkeys(BUDGET)
        path.write_text(json.dumps(BUDGET))
        assert pipeline.config(stage)["budget"] == BUDGET and digest(pipeline.config(stage)) != digest(config)
