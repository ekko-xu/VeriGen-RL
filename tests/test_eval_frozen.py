"""An evaluation rerun can use old weights and identical verifier outcomes, never optimizer code."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from verigen_rl.data._ledger import digest
from verigen_rl.utils.seal import seal


@pytest.fixture
def frozen(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("eval_frozen")


def test_frozen_arm0_must_exist(frozen, tmp_path):
    p = object.__new__(frozen.FrozenPipeline)
    p.root = tmp_path
    with pytest.raises(FileNotFoundError):
        p.stage("arm0")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stage", ["prepare-data", "sample-pool", "distill-sft", *(f"arm{i}" for i in range(1, 5))])
def test_forbid_training_and_sampling(frozen, stage):
    p = object.__new__(frozen.FrozenPipeline)
    with pytest.raises(ValueError, match="cannot train"):
        p.stage(stage)


def test_frozen_handoff_rejects_stale_inputs_before_gpu(frozen, tmp_path):
    folder = tmp_path / "eval-all"
    folder.mkdir()
    seal(folder / "frozen.json", {"parents": {"arm4": "old"}})
    with pytest.raises(ValueError, match="CPU admission"):
        frozen.execute(tmp_path, tmp_path, tmp_path, {"parents": {"arm4": "new"}}, 16)


def test_cache_import_rechecks_every_unchanged_job_and_ignores_mbpp(frozen, tmp_path):
    pool = importlib.import_module("evaluate_pool")
    out = tmp_path / "new"
    public = {name: SimpleNamespace(dataset=name) for name in ("MATH-500", "MBPP+", "HumanEval+")}
    jobs = [{"candidate": {"candidate_id": i, "problem_id": name}, "limits": {"timeout": 30}} for i, name in enumerate(public)]
    for i, job in enumerate(jobs):
        row = {"input": digest(job), "result": {"candidate_id": i, "verdict": "PASS"}, "tokens": {}}
        seal(tmp_path / f"{i:06}.json", row | {"sha256": digest(row)})
    for _ in range(2):
        pool._import_grades(tmp_path, out, jobs, public)
        assert sorted(p.name for p in out.rglob("*.json")) == ["000000.json", "000002.json"]
    jobs[-1]["limits"]["timeout"] = 1
    with pytest.raises(ValueError, match="incompatible previous"):
        pool._import_grades(tmp_path, out, jobs, public)


def test_pregrade_parallel_then_sequential_no_duplicate(frozen, tmp_path):
    pool = importlib.import_module("evaluate_pool")
    calls = []
    jobs = [{"domain": domain, "i": i} for i, domain in enumerate(("math", "code", "code"))]

    def grade(job):
        calls.append(job["i"])
        return job

    pool._pregrade(tmp_path, jobs, grade, 2)
    assert sorted(calls) == [1, 2]
    for _ in range(2):
        assert pool.stream(tmp_path, "verdicts", jobs, grade, {}) == jobs
    assert sorted(calls) == [0, 1, 2]


@pytest.mark.parametrize("arm", [3, 4])
def test_real_rl_export_scientific_notation_round_trip(tmp_path, arm):
    from verigen_rl.training.config import TrainConfig

    yaml = Path(__file__).parents[1] / f"configs/4090/arm{arm}.yaml"
    cfg = TrainConfig.read(yaml, model_path="/fixture/model")
    target = tmp_path / "config.json"
    target.write_text(cfg.model_dump_json())
    assert cfg.lr == 5e-6 and '"lr":5e-6' in target.read_text()
    assert TrainConfig.read(target) == cfg
    target.write_text(target.read_text().replace('"lr":5e-6', '"lr":"5e-6"'))
    with pytest.raises(ValueError):
        TrainConfig.read(target)


def test_card_recheck_after_cpu_verification(frozen, tmp_path, monkeypatch):
    folder = tmp_path / "eval-all"
    folder.mkdir()
    verdicts = folder / "verdicts.jsonl"
    verdicts.write_text("")
    seal(folder / "frozen.json", {"verdicts": frozen.checksum(verdicts)})
    monkeypatch.setattr(frozen, "FrozenPipeline", lambda _: object())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("VERIGEN_SHARED_UUID", "original")
    monkeypatch.setattr(frozen.preflight_4090.shared_window, "_idle_uuid", lambda _: "changed")
    with pytest.raises(RuntimeError, match="ownership changed"):
        frozen.execute(tmp_path, tmp_path, tmp_path, {}, 32)


def test_parallel_vote_warmup_preserves_question_order_and_ignores_code(frozen, monkeypatch):
    pool = importlib.import_module("evaluate_pool")
    groups = []
    monkeypatch.setattr(pool, "_classes", groups.append)
    pool.warm_votes(
        [
            {"domain": "math", "problem_id": "a", "solution": "x"},
            {"domain": "code", "problem_id": "c", "solution": "def f(): pass"},
            {"domain": "math", "problem_id": "b", "solution": "z"},
            {"domain": "math", "problem_id": "a", "solution": "y"},
        ]
    )
    assert sorted(groups) == [("x", "y"), ("z",)]
