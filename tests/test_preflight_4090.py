"""Run the probe's real model code on CPU; no test issues a positive GPU receipt."""

import hashlib
import importlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch

from verigen_rl.schemas import RunManifest
from verigen_rl.training.config import TrainConfig


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("preflight_4090")


def test_disposable_probe_uses_real_qwen3_and_full_token_budget(gate):
    cfg = TrainConfig.read(
        gate.ROOT / "configs/smoke/arm4.yaml",
        model_id="tiny-qwen3",
        max_seq_len=32,
        group_size=2,
        microbatch=1,
        dtype="bfloat16",
    )
    with torch.random.fork_rng(devices=[]):
        r = gate._step(cfg)
    assert r["optimizer_steps"] == 1 and r["grad_norm"] > 0
    assert r["seq_len"] == 32 and r["generated_tokens"] == 2 * cfg.max_new_tokens
    assert r["sampled_device_peak_bytes"] == 0
    assert r["rollout_tokens_per_second"] > 0 and r["step_tokens_per_second"] > 0
    assert not gate._valid_probe(r | {"allocated_bytes": 0, "reserved_bytes": 0})


@pytest.mark.parametrize("host", ["shared-host.example", "node-ExampleNode.lab"])
@pytest.mark.parametrize("visible", ["", "0", "1", "2,3", "4"])
def test_window_blocks_before_any_cuda_call(gate, host, visible, monkeypatch):
    monkeypatch.setattr(gate.shared_window.socket, "gethostname", lambda: host)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    with pytest.raises(RuntimeError, match="single visible GPU"):
        gate._card(False)


def test_missing_inputs_block_and_leave_immutable_receipt(gate, tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    path = tmp_path / "missing"
    args = ["--out", str(tmp_path), "--model-path", str(path), "--need-key", "--min-disk-gib", "999999999", "--shared"]
    assert gate.main(args) == 2
    raw = (tmp_path / "preflight.json").read_bytes()
    r = json.loads(raw)
    m = RunManifest.model_validate_json((tmp_path / "run_manifest.json").read_bytes())
    assert m.mode == r["mode"] == "synthetic_smoke"
    assert m.data_sha256 == hashlib.sha256(raw).hexdigest()
    assert r["status"] == "blocked" and not r["allow_long_run"]
    for text in ("cache", "device", "DEEPSEEK_API_KEY", "output space"):
        assert text in str(r["errors"])
    with pytest.raises(ValueError, match="unsuccessful"):
        gate.require_pass(tmp_path, path)
    with pytest.raises(SystemExit):
        gate.main(args)
    assert (tmp_path / "preflight.json").read_bytes() == raw


def test_static_checks_do_not_serialize_key_or_lift_gate(gate, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "never-print-this")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert gate.main(["--out", str(tmp_path), "--model-path", str(tmp_path), "--checks-only", "--shared", "--need-key"]) == 2
    receipt = tmp_path / "preflight.json"
    assert "never-print-this" not in receipt.read_text() + capsys.readouterr().out
    r = json.loads(receipt.read_bytes())
    assert r["key_present"] and not r["allow_long_run"]
    receipt.write_text(json.dumps(r | {"allow_long_run": True, "status": "passed"}))
    with pytest.raises(ValueError, match="corrupt"):
        gate.require_pass(receipt, tmp_path)


def test_cache_checks_all_shards_and_tokenizer(gate, tmp_path):
    for name in ("tokenizer_config.json", "tokenizer.json"):
        (tmp_path / name).write_text("{}")
    (tmp_path / "config.json").write_text('{"model_type":"qwen3"}')
    index = tmp_path / "model.safetensors.index.json"
    index.write_text('{"weight_map":{"a":"../x.safetensors"}}')
    with pytest.raises(ValueError, match="shard map"):
        gate._cache_digest(tmp_path)
    index.write_text('{"weight_map":{"a":"x.safetensors","b":"y.safetensors"}}')
    (tmp_path / "x.safetensors").write_bytes(b"1")
    with pytest.raises(FileNotFoundError):
        gate._cache_digest(tmp_path)
    shard = tmp_path / "y.safetensors"
    shard.touch()
    with pytest.raises(ValueError, match="empty"):
        gate._cache_digest(tmp_path)
    shard.write_bytes(b"2")
    old = gate._cache_digest(tmp_path)
    shard.write_bytes(b"3")
    changed = gate._cache_digest(tmp_path)
    assert changed != old
    (tmp_path / "tokenizer_config.json").write_text('{"changed":true}')
    assert changed != gate._cache_digest(tmp_path)


@pytest.mark.parametrize("invalid", ["allocated_bytes", "reserved_bytes", "sampled_device_peak_bytes"])
def test_threshold_is_strict_for_every_peak(gate, invalid):
    assert gate.LIMIT == 20_000_000_000
    peaks = {"allocated_bytes": 1, "reserved_bytes": 1, "sampled_device_peak_bytes": 1}
    for value in (0, gate.LIMIT, gate.LIMIT + 1):
        assert not gate._valid_probe(peaks | {invalid: value})


@pytest.mark.parametrize(("hour", "minute", "left"), [(0, 0, 21300), (5, 54, 60), (5, 55, 0), (6, 0, 0), (23, 59, 0)])
def test_shanghai_cutoff(gate, hour, minute, left):
    w = gate.shared_window
    now = datetime(2026, 1, 1, hour, minute, tzinfo=w.SHANGHAI)
    if left:
        assert w._remaining(now) == left
        assert w._remaining(now.astimezone(UTC)) == left
    else:
        with pytest.raises(RuntimeError, match="outside Shanghai"):
            w._remaining(now)


@pytest.mark.parametrize(("used", "util", "pid"), [("256", "0", ""), ("3", "1", ""), ("10", "0", "12"), ("N/A", "0", "")])
def test_reject_occupied_or_unknown_card(gate, monkeypatch, used, util, pid):
    w = gate.shared_window

    def telemetry(cmd, **kwargs):
        assert cmd[:3] == ["nvidia-smi", "-i", "3"]
        if "compute-apps" in cmd[3]:
            return pid
        return f"3,GPU-11111111-1111-1111-1111-111111111111,NVIDIA GeForce RTX 4090,{used},{util}"

    monkeypatch.setattr(w.subprocess, "check_output", telemetry)
    with pytest.raises((RuntimeError, ValueError)):
        w._idle_uuid("3")


def test_static_failure_does_not_touch_shared(gate, monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "_card", lambda *_: pytest.fail("unexpected CUDA access"))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    checks = gate._checks(tmp_path, tmp_path, True, 1, True)
    assert "skipped on shared" in str(checks["errors"])


def test_preflight_config_is_the_frozen_4b_profile(gate, tmp_path, monkeypatch):
    cfg = gate._config(tmp_path)
    assert cfg.dtype == "bfloat16" and cfg.rank == 32 and cfg.alpha == 64
    assert (cfg.group_size, cfg.max_seq_len, cfg.max_new_tokens) == (8, 2048, 512)
    monkeypatch.setattr(gate, "PROFILE", gate.ROOT / "configs/smoke/arm4.yaml")
    with pytest.raises(ValueError, match="unsupported preflight configuration"):
        gate._config(tmp_path)
