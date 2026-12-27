"""Only temporary synthetic examples and HTTP MockTransport. Never mint a benchmark receipt."""

import asyncio
import importlib
import json
from pathlib import Path

import httpx
import pytest

from verigen_rl.data._ledger import digest
from verigen_rl.schemas import CandidateSolution, ProblemRecord


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("prepare_holdout")


def records():
    return [
        ProblemRecord(problem_id=pid, family_id=pid, prompt=prompt, split="test", revision="1" * 64, domain=domain, dataset=name)
        for pid, prompt, name, domain in (
            ("m", "Add one and two.", "MATH-500", "math"),
            ("c", "Return the input.", "HumanEval+", "code"),
            ("p", "Inspect this proof.", "ProcessBench", "math"),
        )
    ]


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def inputs(folder):
    keys = [
        {"problem_id": "m", "answer": "3"},
        {"problem_id": "c", "base_tests": ["assert f(27) == 27"], "plus_tests": ["assert f(-4) == -4"]},
    ]
    process = [{"problem_id": "p", "first_error_step": -1, "solution": "This is a complete demonstration."}]
    write(folder / "keys.jsonl", keys)
    write(folder / "process.jsonl", process)
    return keys, process


def candidate(i):
    return {
        "candidate_id": f"id{i}",
        "problem_id": "m",
        "sample_index": i,
        "generator_id": "unseen",
        "generator_revision": "r1",
        "seed": i,
        "solution": "complete proposal",
        "temperature": 0.7,
        "prompt_tokens": 20,
        "completion_tokens": 30,
    }


def test_private_coverage_and_json_keys(gate, tmp_path):
    inputs(tmp_path)
    assert set(gate._check_keys(tmp_path, records())) == {"m", "c"}
    with pytest.raises(ValueError, match="complete"):
        gate._sources(records())
    (tmp_path / "keys.jsonl").write_text('{"problem_id":"m","answer":"3","answer":"4"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        gate._check_keys(tmp_path, records())


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "duplicate",
        "no_plus",
        "no_assert",
        "broken_math",
        "no_chain",
        "duplicate_chain",
        "bad_step",
        "bool_step",
        "bad_pid",
        "empty_chain",
    ],
)
def test_bad_private_inputs(gate, tmp_path, issue):
    keys, pb = inputs(tmp_path)
    if issue == "missing":
        keys.pop()
    if issue == "duplicate":
        keys.append(keys[-1])
    if issue == "no_plus":
        keys[-1].pop("plus_tests")
    if issue == "no_assert":
        keys[-1]["base_tests"] = ["x = 42"]
    if issue == "broken_math":
        keys[0]["answer"] = "not a mathematical answer"
    if issue == "no_chain":
        pb.clear()
    if issue == "duplicate_chain":
        pb.append(pb[0])
    if issue == "bad_step":
        pb[0]["first_error_step"] = -2
    if issue == "bool_step":
        pb[0]["first_error_step"] = True
    if issue == "bad_pid":
        pb[0]["problem_id"] = "m"
    if issue == "empty_chain":
        pb[0]["solution"] = " "
    write(tmp_path / "keys.jsonl", keys)
    write(tmp_path / "process.jsonl", pb)
    with pytest.raises(ValueError):
        gate._check_keys(tmp_path, records())


@pytest.mark.parametrize(
    "patch",
    [
        {"sample_index": 1},
        {"candidate_id": "id1"},
        {"generator_id": "teacher"},
        {"generator_revision": "r2"},
        {"generator_revision": "MOCK-v3"},
        {"completion_tokens": 0},
        {"problem_id": "p"},
        None,
    ],
)
def test_pool_rejects_missing_duplicate_or_untrusted_slots(gate, patch):
    rows = [candidate(i) for i in range(16)]
    public = {"m": records()[0]}
    gate._check_pool(map(CandidateSolution.model_validate, rows), public, {"unseen"})
    if patch is None:
        rows.pop()
    else:
        rows[0].update(patch)
    with pytest.raises(ValueError):
        gate._check_pool(map(CandidateSolution.model_validate, rows), public, {"unseen"})


@pytest.mark.parametrize("held", ["trained", "teacher", "ALIAS", "fixture", "mock", "tiny-qwen", "synthetic"])
def test_registered_ids_and_model_names_must_be_disjoint(gate, held):
    spec = {"backend": "OpenAICompatibleGenerator", "revision": "r1", "generator_id": "trained", "api_model": "alias"}
    with pytest.raises(ValueError):
        gate._reserved({"models": [spec], "held_out": [held]}, {"teacher": spec | {"generator_id": "teacher"}})
    with pytest.raises(ValueError):
        gate._reserved({"models": [spec], "held_out": ["unseen"]}, {"teacher": spec | {"backend": "FixtureTeacher"}})


def spec(path, **changes):
    cfg = {"base_url": "http://127.0.0.1:9378/v1", "generator_id": "unseen", "revision": "r1", **changes}
    path.write_text(json.dumps({"ood": cfg}))
    return path


@pytest.mark.parametrize(
    "patch",
    [
        {"base_url": "https://example.invalid/v1"},
        {"base_url": "https://127.0.0.1.example.invalid/v1"},
        {"base_url": "http://secret@127.0.0.1/v1"},
        {"api_key": "private-value"},
        {"client": "a-client"},
        {"generator_id": "other"},
        {"revision": "tiny"},
        {"model": "teacher"},
    ],
)
def test_private_sampling_restricts_endpoint_model_and_credentials(gate, tmp_path, patch):
    with pytest.raises(ValueError):
        gate._provider(spec(tmp_path / "providers.yaml", **patch), {"unseen"}, {"teacher"})


def test_interrupted_sqlite_cache_sends_only_public_question(gate, tmp_path, monkeypatch):
    monkeypatch.setenv("OOD_LOCAL_KEY", "secret-value-for-unit-test")
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    inputs(private)
    public = gate._check_keys(private, records())
    model = gate._provider(spec(tmp_path / "providers.yaml", key_env="OOD_LOCAL_KEY"), {"unseen"}, {"teacher"})
    received = []
    first = True

    async def handle(request):
        nonlocal first
        data = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer secret-value-for-unit-test"
        (message,) = data["messages"]
        prompt = message["content"]
        assert prompt.splitlines()[0] in {r.prompt for r in public.values()}
        assert "assert" not in prompt and "first_error_step" not in prompt and "demonstration" not in prompt
        if first and len(received) == 5:
            first = False
            raise InterruptedError
        received.append(data["seed"])
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "a sampled response"}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 3},
            },
        )

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            model.client = client
            config = {"mode": "synthetic_smoke", "private": digest("test only")}
            with pytest.raises(InterruptedError):
                await gate._sample(private, public, model, config)
            rows = await gate._sample(private, public, model, config)
            assert rows == await gate._sample(private, public, model, config)
            assert len(rows) == len(received) == len(set(received)) == 32
            assert [r.sample_index for r in rows] == list(range(16)) * 2
            with pytest.raises(ValueError, match="config changed"):
                await gate._sample(private, public, model, {"mode": "synthetic_smoke", "private": "changed"})
            return rows

    rows = asyncio.run(exercise())
    path = private / "pool.jsonl"
    gate._write_pool(path, rows)
    with pytest.raises(FileExistsError):
        gate._write_pool(path, rows[:1])
    assert rows == [CandidateSolution.model_validate(r) for r in gate._rows(path)]
    assert not (private / "manifest.json").exists()
    for file in private.iterdir():
        assert b"secret-value-for-unit-test" not in file.read_bytes()


def test_cli_rejects_smoke_before_any_sampling_or_reading_heldout_content(gate, tmp_path, monkeypatch):
    root = tmp_path / "run"
    folder = tmp_path / "holdout"
    root.mkdir(mode=0o700)
    folder.mkdir(mode=0o700)
    (root / "distill-sft").mkdir()
    (root / "distill-sft/manifest.json").write_text(
        json.dumps({"stage": "distill-sft", "mode": "synthetic_smoke", "exit_status": 0})
    )
    args = ["--run-dir", str(root), "--holdout", str(folder)]
    monkeypatch.setattr(gate, "provider", lambda *_: pytest.fail("premature model request"))
    with pytest.raises(SystemExit):
        gate.main([*args, "--sample"])
    with pytest.raises(SystemExit):
        gate.main([*args, "--providers", "config.yaml"])
    for flags in ([], ["--sample", "--providers", "config.yaml"]):
        with pytest.raises(ValueError, match="manifest"):
            gate.main([*args, *flags])
    assert not (folder / "manifest.json").exists()
    assert not (folder / "ledger.sqlite").exists()


def test_mbpp_contract_and_repair_import_only_identical_non_target_slots(gate, tmp_path):
    repair = importlib.import_module("repair_mbpp")
    m, c, p = records()
    b = c.model_copy(update={"dataset": "MBPP+", "problem_id": "b"})
    keys, _ = inputs(tmp_path)
    keys.append(dict(keys[1], problem_id="b", entry_point="f", reference_code="private reference"))
    write(tmp_path / "keys.jsonl", keys)
    legacy = gate._check_keys(tmp_path, [m, c, b, p], legacy=True)
    current = gate._check_keys(tmp_path, [m, c, b, p])
    assert current["m"] == m and current["c"] == c
    assert current["b"].prompt.endswith("named exactly f.") and b.prompt == c.prompt
    assert not any(s in current["b"].prompt for s in ("assert", "27", "reference", "-4"))
    model = gate._provider(spec(tmp_path / "providers.yaml"), {"unseen"}, {"teacher"})
    evidence = {"mode": "synthetic_smoke"}
    config = gate._config(model, evidence, 4)
    calls = []

    async def handle(req):
        calls.append(json.loads(req.content)["messages"][0]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "def f(a): return a"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    async def exercise():
        old, new = tmp_path / "old", tmp_path / "new"
        old.mkdir()
        new.mkdir()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            model.client = client
            source = await gate._sample(old, legacy, model, evidence)
            assert len(calls) == 48
            for _ in range(2):
                assert repair.import_unaffected(new, current, source, config) == 32
            final = await gate._sample(new, current, model, evidence)
            assert final == await gate._sample(new, current, model, evidence)
            assert len(calls) == 64 and all("named exactly f." in prompt for prompt in calls[48:])
            assert source[:32] == final[:32]
            assert all(a.candidate_id != b.candidate_id for a, b in zip(source[32:], final[32:], strict=True))
            gate._sampling_record(new, evidence, current, final, config)
            with pytest.raises(ValueError):
                gate._sampling_record(new, evidence, current, source, config)

    asyncio.run(exercise())


@pytest.mark.parametrize("name", [None, "", "x()", "print\nsecret", "if"])
def test_mbpp_invalid_interface_fails_before_sampling(gate, name):
    problem = records()[1].model_copy(update={"dataset": "MBPP+"})
    with pytest.raises(ValueError):
        gate.with_interface(problem, name)


def test_failed_remote_slot_drains_other_paid_responses(gate, tmp_path):
    model = gate._provider(spec(tmp_path / "provider.yaml"), {"unseen"}, {"teacher"})
    calls, failed = [], []

    async def handle(req):
        seed = json.loads(req.content)["seed"]
        calls.append(seed)
        if not failed:
            failed.append(seed)
            await asyncio.sleep(0)
            return httpx.Response(400)
        await asyncio.sleep(0.001)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "solution"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        )

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            model.client = client
            args = tmp_path, {"m": records()[0]}, model, {"mode": "synthetic_smoke"}
            with pytest.raises(RuntimeError, match="HTTP 400"):
                await gate._sample(*args)
            assert len(calls) == 4
            assert len(await gate._sample(*args)) == 16
            assert len(calls) == 17 and calls.count(failed[0]) == 2 and len(set(calls)) == 16

    asyncio.run(exercise())
