"""Exercise batched pool replay with a real frozen CPU Qwen3 and injected interruptions."""

import asyncio
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from verigen_rl.data import AnswerKey, build_candidate_pool, build_dataset, distill_sft
from verigen_rl.data.fixture import FixtureGenerator, FixtureTeacher
from verigen_rl.eval.judge import Judge
from verigen_rl.training.config import TrainConfig
from verigen_rl.training.engine import run

ROOT = Path(__file__).parents[1]
EMPTY = {"prompt_tokens": 0, "completion_tokens": 0}


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("evaluate_pool")


@pytest.fixture(scope="module")
def judge(tmp_path_factory):
    root = tmp_path_factory.mktemp("batches")
    inputs = root / "inputs"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data = build_dataset(inputs, fixture=True)
        candidates = asyncio.run(build_candidate_pool(data, [FixtureGenerator("smoke")], inputs))
        asyncio.run(distill_sft(data, [r for r in candidates if r.problem.split == "train"], FixtureTeacher(), inputs))
        cfg = TrainConfig.read(ROOT / "configs/smoke/arm0.yaml", model_id="tiny-qwen3")
        run(cfg, inputs, root / "arm0")
        yield Judge(root / "arm0")
    finally:
        torch.set_num_threads(threads)


def requests(lengths):
    return [{"prompt": f"p{i}", "solution": "x" * n} for i, n in enumerate(lengths)]


def test_interrupt_between_row_seals_then_replay_in_draw_order(pool, tmp_path, judge, monkeypatch):
    rows = requests([3, 70, 42, 300, 200, 1600])
    saved = []
    original = pool.seal

    def interrupt(path, entry):
        if len(saved) == 2:
            raise InterruptedError
        original(path, entry)
        saved.append(path.name)

    usage = EMPTY.copy()
    with monkeypatch.context() as patch:
        patch.setattr(pool, "seal", interrupt)
        with pytest.raises(InterruptedError):
            pool.batch_stream(tmp_path, "predictions", rows, judge, usage)
    assert saved == ["000005.json", "000003.json"]
    assert not (tmp_path / "predictions.jsonl").exists() and usage == EMPTY
    batches = []
    with judge.model.register_forward_pre_hook(lambda _, args, kw: batches.append(len(kw["input_ids"])), with_kwargs=True):
        result = pool.batch_stream(tmp_path, "predictions", rows, judge, usage, batch_size=3)
        assert batches == [3] * 11 + [1] * 11
        batches.clear()
        restored = EMPTY.copy()
        assert pool.batch_stream(tmp_path, "predictions", rows, judge, restored, batch_size=1) == result
        assert not batches
    assert [r["prompt"] for r in result] == [r["prompt"] for r in rows]
    assert result[-1]["p"] is None and result[-1]["error"] == "overlength"
    assert usage == restored and usage["completion_tokens"] == 55
    assert list(map(json.loads, (tmp_path / "predictions.jsonl").read_bytes().splitlines())) == result


@pytest.mark.parametrize("change", ["input", "result"])
def test_changed_progress_is_fatal(pool, tmp_path, judge, change):
    rows = requests([3])
    pool.batch_stream(tmp_path, "process", rows, judge, EMPTY.copy())
    if change == "input":
        rows[0]["solution"] = "different"
    else:
        path = tmp_path / ".progress/process/000000.json"
        value = json.loads(path.read_bytes())
        value["result"]["p"] = 0.77
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="changed evaluation"):
        pool.batch_stream(tmp_path, "process", rows, judge, EMPTY.copy())


def test_padded_width_and_full_decode_allowance_bound_every_batch(pool, tmp_path, judge):
    longest = 960 - pool._token_budget(requests([0])[0], judge, False)
    rows = requests([longest, 100, 250, 10] * 10)
    shapes = []

    def capture(module, args, kwargs):
        if kwargs["past_key_values"] is None:
            shapes.append(tuple(kwargs["input_ids"].shape))

    with judge.model.register_forward_pre_hook(capture, with_kwargs=True):
        result = pool.batch_stream(tmp_path, "process", rows, judge, EMPTY.copy())
    assert 1 < shapes[0][0] < 32 and sum(b for b, _ in shapes) == len(rows)
    assert all(b * (w + judge.cfg.max_new_tokens) <= 28_000 for b, w in shapes)
    assert all(r["p"] is not None for r in result)


def test_oom_during_revisions_halves_and_replays_all_three_audits_without_double_charge(pool, tmp_path, judge):
    rows = [
        dict(
            r,
            problem_id=str(i),
            candidate_id=f"slot-{i}",
            label=1,
            p=0.8,
            hard=False,
            kind="sum",
            domain="math",
            critique="Double check this arithmetic before proceeding.",
        )
        for i, r in enumerate(requests([40, 3, 20, 1]))
    ]
    keys = {r["problem_id"]: AnswerKey(answer="2") for r in rows}
    batches = []

    def oom(module, args, kwargs):
        if kwargs["past_key_values"] is None:
            batches.append(len(kwargs["input_ids"]))
            if len(batches) == 2:
                raise torch.OutOfMemoryError("injected after stress")

    usage = EMPTY.copy()
    with judge.model.register_forward_pre_hook(oom, with_kwargs=True):
        result = pool.batch_stream(tmp_path, "audits", rows, judge, usage, keys=keys)
    assert batches == [4, 4] + [2] * 6
    assert [r["problem_id"] for r in result] == ["0", "1", "2", "3"]
    assert all(r["stress_raw"] and r["revision"] is not None and r["flip_raw"] for r in result)
    assert usage == {k: sum(r["usage"][k] for r in result) for k in usage}
    assert usage["completion_tokens"] <= len(rows) * (11 + 11 + 6)


@pytest.mark.parametrize("exc", [torch.OutOfMemoryError, RuntimeError])
def test_singleton_failures_do_not_become_invalid_predictions(pool, tmp_path, judge, exc):
    def fail(*args):
        raise exc("injected")

    with judge.model.register_forward_pre_hook(fail), pytest.raises(exc, match="injected"):
        pool.batch_stream(tmp_path, "process", requests([1]), judge, EMPTY.copy())
    assert not any((tmp_path / ".progress/process").iterdir())


@pytest.mark.parametrize("n", [0, -1, True, 1.5])
def test_invalid_size_rejected_before_grading(pool, tmp_path, n):
    with pytest.raises(ValueError, match="batch_size"):
        pool.evaluate(tmp_path, None, None, batch_size=n)


@pytest.mark.parametrize("fraction", [1.0, 0.55])
def test_cuda_allocator_cap_restored_on_missing_export(pool, tmp_path, monkeypatch, fraction):
    applied = []
    monkeypatch.setattr(pool, "grade_pool", lambda *a, **kw: ([], {}, []))
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda: fraction)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=24_000_000_000))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", applied.append)
    with pytest.raises(FileNotFoundError):
        pool.evaluate(tmp_path, tmp_path, tmp_path)
    assert applied == [min(fraction, 18.9 / 24), fraction]
