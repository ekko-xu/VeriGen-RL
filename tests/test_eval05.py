"""Read-only verdict replay, accelerated checkpoint ordering and cross-attempt accounting."""

import importlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from verigen_rl.data._ledger import digest, encoded, publish
from verigen_rl.utils.seal import checksum, seal


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("evaluate_pool"), importlib.import_module("eval_runtime")


def test_frozen_grades_replay_exact_bytes_no_write_and_order(modules, tmp_path, monkeypatch):
    pool, _ = modules
    samples = [SimpleNamespace(candidate_id=str(i)) for i in range(16672)]
    data = [{"candidate_id": c.candidate_id, "verdict": "PASS"} for c in samples]
    target = tmp_path / "verdicts.jsonl"
    publish(target, map(encoded, data))
    before = target.stat().st_mtime_ns
    seal(tmp_path / "frozen.json", {"rows": 16672, "process": 3400, "verdicts": checksum(target)})
    for method in ("grade_solution", "publish", "_pregrade", "stream"):
        monkeypatch.setattr(pool, method, lambda *a, **k: pytest.fail("wrote results or called sandbox"))
    assert pool._sealed_verdicts(tmp_path, samples, 3400) == data
    assert before == target.stat().st_mtime_ns
    for altered in (samples[::-1], samples[:-1], [samples[0]] * len(samples)):
        with pytest.raises(ValueError):
            pool._sealed_verdicts(tmp_path, altered, 3400)
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest"):
        pool._sealed_verdicts(tmp_path, samples, 3400)


def test_import_repaired_cache_checks_both_independent_seals(modules, tmp_path):
    pool, _ = modules
    prior = tmp_path / "prior"
    path = prior / ".progress/verdicts"
    path.mkdir(parents=True)
    job = {"candidate": {"candidate_id": 1, "problem_id": "x"}}
    result = {"candidate_id": 1, "verdict": "PASS"}
    payload = {"input": digest(job), "result": result, "tokens": {}}
    seal(path / "000000.json", payload | {"sha256": digest(payload)})
    publish(prior / "verdicts.jsonl", [encoded(result)])
    seal(prior / "frozen.json", {"rows": 1, "verdicts": checksum(prior / "verdicts.jsonl")})
    assert pool._import_grades(path, tmp_path, [job], {}) == [result]
    with pytest.raises(ValueError, match="incompatible"):
        pool._import_grades(path, tmp_path, [job | {"changed": True}], {})
    (prior / "verdicts.jsonl").write_text("")
    with pytest.raises(ValueError, match="seal"):
        pool._import_grades(path, tmp_path, [job], {})


def test_accelerated_rows_sealed_in_original_order_and_resumed(modules, tmp_path):
    pool, _ = modules
    data = [{"prompt": str(n), "solution": "a"} for n in range(513)]
    calls = []

    def batch(reqs):
        calls.append(len(reqs))
        return [
            {"p": 0.1, "raw": p, "critique": None, "error": None, "prompt_tokens": 1, "completion_tokens": 2} for p, _, _ in reqs
        ]

    judge = SimpleNamespace(batch=batch, cfg=SimpleNamespace(device="cpu"))
    for _ in range(2):
        tokens = {"prompt_tokens": 0, "completion_tokens": 0}
        rows = pool.batch_stream(tmp_path, "predictions", data, judge, tokens, batch_size=512, accelerated=True)
        assert tokens == {"prompt_tokens": 513, "completion_tokens": 1026}
        assert [r["raw"] for r in rows] == [str(i) for i in range(513)]
        assert len(list((tmp_path / ".progress/predictions").glob("*.json"))) == 513
    assert calls == [512, 1]


def test_cumulative_peak_and_wall_include_failed_attempts(modules, tmp_path):
    _, runtime = modules
    (tmp_path / ".state").mkdir()
    backend = {"backend": "vllm", "version": "stub", "flags": {"enable_prefix_caching": True}}
    first = runtime.Attempts(tmp_path, backend, None, "first", time.monotonic() - 3)
    first.monitor.reserve(19_900_000_000)
    failed = first.snapshot("failed")
    second = runtime.Attempts(tmp_path, backend, None, "second", time.monotonic() - 2)
    second.monitor.smi = 17_000_000_000
    total = second.snapshot("complete")
    assert total["wall_seconds"] >= failed["wall_seconds"] + 2
    assert total["peak_vram_bytes"] == 19_900_000_000 and total["attempts"] == 2
    assert [json.loads(s)["backend"] for s in first.path.read_text().splitlines()] == [backend, backend]
    with pytest.raises(ValueError):
        runtime.Attempts(tmp_path, {"backend": "hf"}, None, "changed", time.monotonic())


@pytest.mark.parametrize("source", ["smi", "reserved"])
def test_failed_attempt_at_limit_blocks_next_invocation(modules, tmp_path, source):
    _, runtime = modules
    (tmp_path / ".state").mkdir()
    first = runtime.Attempts(tmp_path, {}, None, "first", time.monotonic())
    setattr(first.monitor, source, 20_000_000_000)
    with pytest.raises(RuntimeError, match="20 GB"):
        first.monitor.reserve(0)
    first.snapshot("failed")
    with pytest.raises(RuntimeError, match="20 GB"):
        runtime.Attempts(tmp_path, {}, None, "second", time.monotonic())


def test_monitor_queries_only_visible_gpu_and_sums_contexts(modules, monkeypatch):
    _, runtime = modules

    def query(args, **kwargs):
        assert args[1:3] == ["-i", "GPU-expected"]
        return f"{os.getpid()}, 9200\n{os.getpid()}, 125\n"

    monkeypatch.setattr(runtime.subprocess, "check_output", query)
    assert runtime.process_bytes("GPU-expected") == 9325 * 2**20


def test_publish_does_not_leave_hashable_partial_file(tmp_path):
    def partial():
        yield "first"
        assert [f.suffix for f in tmp_path.iterdir()] == [".tmp"]
        raise InterruptedError

    with pytest.raises(InterruptedError):
        publish(tmp_path / "results.jsonl", partial())
    assert not list(tmp_path.iterdir())


def test_probe_balanced_short_inputs_even_when_contiguous_ranges_are_over_budget(modules, monkeypatch):
    probe = importlib.import_module("eval_probe")
    monkeypatch.setattr(probe, "_token_budget", lambda row, *_: row["size"])
    rows = [
        {"domain": domain, "slot": slot, "size": 2048 if i < 32 else 875, "idx": i}
        for domain in ("math", "code")
        for i in range(64)
        for slot in (0, 1)
    ]
    chosen = probe.select_prompts(rows, None)
    assert [r["domain"] for r in chosen] == ["math"] * 16 + ["code"] * 16
    assert all(r["slot"] == 0 and r["size"] <= 875 for r in chosen)
    assert [r["idx"] for r in chosen[:16]] == list(range(32, 64, 2))
    with pytest.raises(ValueError, match="insufficient"):
        probe.select_prompts(rows[:128], None)
