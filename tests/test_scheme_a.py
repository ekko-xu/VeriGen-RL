"""Scheme A uses only synthetic problems and MockTransport, including integration tests."""

import asyncio
import importlib
import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from verigen_rl.data import build_dataset
from verigen_rl.data.fixture import FixtureGenerator, FixtureTeacher, fixture_bundle
from verigen_rl.schemas.records import read_manifest
from verigen_rl.training.data import load_data

ROOT = Path(__file__).parents[1]
EXAMPLE = ROOT / "configs/4090/providers.scheme_a.example.yaml"


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return tuple(importlib.import_module(name) for name in ("provider_config", "run_4090_pipeline", "prepare_holdout"))


@pytest.fixture
def cfg(cli):
    return cli[0].load_yaml(EXAMPLE)


@pytest.fixture
def env(monkeypatch):
    values = {name: uuid4().hex for name in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY")}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return values


@pytest.fixture
def transport(monkeypatch):
    original = httpx.AsyncClient
    clients = []

    def setup(handler):
        def make(**options):
            assert options["trust_env"] is False
            client = original(transport=httpx.MockTransport(handler), **options)
            clients.append(client)
            return client

        monkeypatch.setattr(httpx, "AsyncClient", make)
        return clients

    return setup


def test_offline_validation_and_missing_credential_exit(cli, cfg, capsys, env, monkeypatch, transport):
    config, pipeline, _ = cli
    clients = transport(lambda _: pytest.fail("validator must be offline"))
    assert cfg["samples"] == 5 and cfg["concurrency"] == 12 and cfg["distill_limit"] == 2000
    assert cfg["dev_limits"] == {"MBPP": 374, "MATH": 800, "GSM8K": 300}
    assert [g["model"] for g in cfg["generators"]] == ["deepseek-chat", "deepseek-reasoner"]
    assert cfg["teacher"]["model"] == "deepseek-chat"
    assert cfg["held_out"] == [cfg["ood"]["generator_id"]] == ["openai-gpt-4.1-mini"]
    assert cfg["ood"]["model"] == "gpt-4.1-mini"
    assert config.concurrency({}) == 4
    args = ["--check-providers", "--providers", str(EXAMPLE)]
    pipeline.main(args)
    assert json.loads(capsys.readouterr().out)["env_present"] == dict.fromkeys(env, True)
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(SystemExit) as exc:
        pipeline.main(args)
    assert exc.value.code != 0
    assert json.loads(capsys.readouterr().out)["env_present"] == {"DEEPSEEK_API_KEY": True, "OPENAI_API_KEY": False}
    with pytest.raises(SystemExit):
        pipeline.main([*args, "sample-pool"])
    assert not clients


@pytest.mark.parametrize("role", ["teacher", "generator"])
@pytest.mark.parametrize("host", ["api.openai.com", "OpenAI.com.", "ChAt.OpenAI.com:443", "a.b.openai.com."])
def test_openai_rejected_before_either_stage_or_env_resolution(cli, cfg, tmp_path, role, host):
    config, pipeline, _ = cli
    spec = cfg["teacher"] if role == "teacher" else cfg["generators"][1]
    spec["base_url"] = f"https://{host}/v1"
    path = tmp_path / "providers.yaml"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="non-distillation"):
        pipeline.provider(spec)
    with pytest.raises(ValueError, match="non-distillation"):
        config.check_providers(path)
    args = pipeline.parse(["--run-dir", str(tmp_path / "r"), "--providers", str(path), "--cache-dir", "unused", "sample-pool"])
    job = pipeline.Pipeline(args)
    for stage in ("sample-pool", "distill-sft"):
        with pytest.raises(ValueError, match="non-distillation"):
            job.prepare(stage, job.config(stage))


@pytest.mark.parametrize("n", [-1, 0, True, 2.0, 33, "8", None])
def test_invalid_concurrency_rejected_by_both_clis(cli, cfg, tmp_path, n):
    config, _, gate = cli
    path = tmp_path / "providers.yaml"
    path.write_text(json.dumps(cfg | {"concurrency": n}))
    with pytest.raises(ValueError, match="concurrency"):
        config.check_providers(path)
    with pytest.raises(ValueError, match="concurrency"):
        gate._provider(path, set(cfg["held_out"]), set(), allow_remote_ood=True)


@pytest.mark.parametrize(
    "patch",
    [
        {"key_env": None},
        {"base_url": "http://api.openai.com/v1"},
        {"base_url": "https://x@api.openai.com"},
        {"base_url": "https://api.openai.com?x=1"},
        {"api_key": "forbidden"},
        {"client": {}},
        {"model": "DEEPSEEK-CHAT"},
        {"generator_id": "unregistered"},
        {"revision": "synthetic"},
        {"send_temperature": 1},
        {"send_seed": "no"},
        {"model": 5},
        {"max_new_tokens": 0},
        {"unknown": "field"},
    ],
)
def test_remote_opt_in_still_checks_policy_and_identity(cli, cfg, env, patch):
    config, _, gate = cli
    cfg["ood"].update(patch)
    with pytest.raises(ValueError):
        config.validate(cfg)
    with pytest.raises(ValueError):
        gate._provider(cfg, set(cfg["held_out"]), {"deepseek-chat"}, allow_remote_ood=True)


@pytest.mark.parametrize(
    "patch",
    [
        {"held_out": ["DEEPSEEK-REASONER"]},
        {"distill_limit": False},
        {"dev_limits": {"ProcessBench": 1}},
        {"samples": 0},
        {"generators": []},
        {"teacher": None},
        {"held_out": "id"},
        {"typo": 4},
    ],
)
def test_bad_schema_is_rejected(cli, cfg, tmp_path, patch):
    path = tmp_path / "providers.yaml"
    path.write_text(json.dumps(cfg | patch))
    with pytest.raises(ValueError):
        cli[0].check_providers(path)


def test_yaml_error_does_not_echo_input(cli, tmp_path):
    marker = uuid4().hex
    path = tmp_path / "providers.yaml"
    for bad in (f"teacher: [{marker}", f"teacher: {marker}\nteacher: duplicate"):
        path.write_text(bad)
        with pytest.raises(ValueError) as exc:
            cli[0].load_yaml(path)
        assert marker not in str(exc.value)


def test_ood_flag_and_loopback_defaults(cli, cfg, tmp_path, env):
    _, _, gate = cli
    args = ["--run-dir", str(tmp_path), "--holdout", str(tmp_path), "--allow-remote-ood"]
    for flags in ([], ["--sample"], ["--providers", str(EXAMPLE)]):
        with pytest.raises(SystemExit):
            gate.main([*args, *flags])
    held = set(cfg["held_out"])
    with pytest.raises(ValueError, match="loopback"):
        gate._provider(EXAMPLE, held, set())
    model = gate._provider(EXAMPLE, held, set(), allow_remote_ood=True)
    with pytest.raises(ValueError, match="opt-in"):
        asyncio.run(gate._sample(tmp_path, {}, model, {}))
    assert not (tmp_path / "ledger.sqlite").exists()
    for endpoint in ("http://127.0.0.1:8000", "http://[::1]/v1"):
        model = gate._provider({"ood": cfg["ood"] | {"base_url": endpoint}}, held, set())
        assert not gate._config(model, {}, 4)["remote_ood"]


def test_remote_ood_pool_journal_replay_and_provenance(cli, cfg, tmp_path, env, transport):
    _, _, gate = cli
    public = {p.problem_id: p for p in fixture_bundle().test}
    model = gate._provider(EXAMPLE, set(cfg["held_out"]), set(), allow_remote_ood=True)
    active = peak = count = 0

    async def handler(request):
        nonlocal active, peak, count
        active += 1
        count += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        body = json.loads(request.content)
        assert request.url.host == "api.openai.com" and body["model"] == "gpt-4.1-mini"
        assert body["max_completion_tokens"] == 512
        (msg,) = body["messages"]
        assert any(msg["content"].startswith(p.prompt + "\n") for p in public.values())
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "example"}}], "usage": {"prompt_tokens": 6, "completion_tokens": 1}}
        )

    clients = transport(handler)
    inputs = {"mode": "synthetic_smoke"}
    rows = asyncio.run(gate._sample(tmp_path, public, model, inputs, concurrency=12, allow_remote_ood=True))
    assert count == len(rows) == 64 and peak == 12 and len(clients) == 1 and clients[0].is_closed
    assert model.client is None
    spec = json.loads((tmp_path / "ood_config.json").read_bytes())
    assert spec["concurrency"] == 12 and spec["remote_ood"] is True and spec["endpoint_host"] == "api.openai.com"
    assert spec["provider"]["send_temperature"] is True
    info = gate._sampling_record(tmp_path, inputs, public, rows, None)
    assert info["remote_ood"] is True and info["endpoint_host"] == spec["endpoint_host"]
    assert info["ood_config_sha256"] == gate.checksum(tmp_path / "ood_config.json")
    with pytest.raises(ValueError, match="config changed"):
        gate._sampling_record(tmp_path, inputs, public, rows, spec | {"remote_ood": False})
    rows[0] = type(rows[0])(**(rows[0].model_dump() | {"solution": "changed"}))
    with pytest.raises(ValueError, match="differs"):
        gate._sampling_record(tmp_path, inputs, public, rows, None)
    for f in tmp_path.iterdir():
        assert all(value.encode() not in f.read_bytes() for value in env.values())


def test_development_stages_pool_both_models_and_close_one_client_per_stage(cli, cfg, tmp_path, env, transport):
    _, pipeline, _ = cli
    args = pipeline.parse(["--run-dir", str(tmp_path), "sample-pool"])
    job = pipeline.Pipeline(args)
    bundle = build_dataset(job.data, fixture=True)
    calls = []
    active = peak = 0

    async def handler(request):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        payload = json.loads(request.content)
        assert request.url.host == "api.deepseek.com" and "seed" not in payload
        assert ("temperature" in payload) == (payload["model"] == "deepseek-chat")
        prompt = payload["messages"][0]["content"]
        teacher = prompt.startswith("Evaluate the proposed solution")
        calls.append((teacher, payload["model"]))
        backend = FixtureTeacher() if teacher else FixtureGenerator("smoke")
        answer = await backend.generate(prompt, seed=5)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": answer.text}}],
                "usage": {"prompt_tokens": answer.prompt_tokens, "completion_tokens": answer.completion_tokens},
            },
        )

    clients = transport(handler)
    opts = cfg | {"samples": 1, "concurrency": 3}
    for i, stage in enumerate(("sample-pool", "distill-sft"), 1):
        peak = 0
        asyncio.run(job._generate(stage, {"budget": {"distill_limit": 6}}, opts, bundle))
        assert len(clients) == i and clients[-1].is_closed and peak == 3
    assert calls.count((True, "deepseek-chat")) == 6
    assert calls.count((False, "deepseek-chat")) == calls.count((False, "deepseek-reasoner")) == 20
    assert read_manifest(job.data / "run_manifest.json").mode == "synthetic_smoke"
    assert load_data(job.data).supervised
    pool = json.loads((job.data / "pool_config.json").read_bytes())
    assert [g["send_temperature"] for g in pool["models"]] == [True, False]
    for f in job.data.iterdir():
        assert all(value.encode() not in f.read_bytes() for value in env.values())
