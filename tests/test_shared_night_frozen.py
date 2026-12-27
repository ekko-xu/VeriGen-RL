"""Offline admission checks: no CUDA, no model files and no successful benchmark receipts written."""

import hashlib
import importlib
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def night(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    controller = importlib.import_module("shared_night")
    checkout = tmp_path / "checkout"
    checkout.mkdir(mode=0o700)
    monkeypatch.setattr(controller, "ROOT", checkout)
    monkeypatch.setattr(controller, "_now", lambda: datetime(2026, 1, 1, 0, 0, 20, tzinfo=controller.window.SHANGHAI))
    return controller


@pytest.fixture
def args(night, tmp_path):
    exe = tmp_path / "venv/bin/python"
    exe.parent.mkdir(parents=True)
    exe.symlink_to(sys.executable)
    flags = ["--eval-only", "--python", str(exe), "--batch-size", "16"]
    for dst in ("run-dir", "holdout", "model-path"):
        p = tmp_path / dst
        p.mkdir(mode=0o700)
        flags.extend(["--" + dst, str(p)])
    return night._parse(flags)


def test_frozen_plan_never_retrains_or_replaces_venv(night, args, tmp_path):
    plan = night._plan(args, tmp_path)
    assert plan == [
        (
            "eval-only",
            [
                str(tmp_path / "venv/bin/python"),
                "scripts/eval_frozen.py",
                "--run-dir",
                str(args.run_dir),
                "--holdout",
                str(args.holdout),
                "--model-path",
                str(args.model_path),
                "--batch-size",
                "16",
                "--shared",
            ],
        )
    ]
    assert args.uv is None


@pytest.mark.parametrize(
    "opts",
    [
        ["--eval-only"],
        ["--uv", "uv", "--eval-only", "--python", "/py"],
        ["--eval-only", "--python", "py"],
        ["--eval-only", "--python", "/py", "--batch-size", "0"],
        ["--uv", "uv", "--batch-size", "16"],
        ["--uv", "uv", "--python", "/py"],
    ],
)
def test_conflicting_options_never_fall_back_to_training(night, opts):
    with pytest.raises(SystemExit):
        night._parse([*opts, "--run-dir", "r", "--holdout", "h", "--model-path", "m"])


def test_slow_checks_follow_midnight_selection_and_precede_gpu(night, args, monkeypatch):
    events = []
    now = night._now()

    def rehash(_):
        assert events == ["2"]
        events.append("rehash")
        monkeypatch.setattr(night, "_now", lambda: now + timedelta(minutes=1))

    def child(cmd, env, log, budget):
        assert cmd[1] == "scripts/eval_frozen.py"
        assert Path(log.name).name == "eval-only.log"
        assert env["VERIGEN_SHARED_DAY"] == "2026-01-01" and env["VERIGEN_SHARED_UUID"] == "test-uuid"
        assert env["CUDA_VISIBLE_DEVICES"] == "2"
        assert env["PYTHONPATH"] == str(night.ROOT / "src")
        assert env["UV_OFFLINE"] == "1"
        assert not {"OPENAI_API_KEY", "HTTPS_PROXY", "UV_INDEX_URL"}.intersection(env)
        assert budget == 5 * 3600 + 53 * 60 + 30 - 80
        events.append("eval")

    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setattr(night.window, "_idle_uuid", lambda idx: events.append(idx) or "test-uuid")
    monkeypatch.setattr(night, "_verify_holdout", rehash)
    monkeypatch.setattr(night, "_child", child)
    night._launch(args, "2026-01-01")
    assert events == ["2", "rehash", "2", "eval"]


def test_device_changed_after_selection_is_fatal(night, args, monkeypatch):
    ids = iter(["original", "other"])
    monkeypatch.setattr(night.window, "_idle_uuid", lambda idx: next(ids))
    monkeypatch.setattr(night, "_verify_holdout", lambda *_: None)
    monkeypatch.setattr(night, "_child", lambda *_: pytest.fail("started with a different GPU"))
    with pytest.raises(RuntimeError, match="GPU changed"):
        night._launch(args, "2026-01-01")


def test_late_selection_never_starts_evaluator(night, args, monkeypatch):
    now = night._now()

    def select():
        monkeypatch.setattr(night, "_now", lambda: now + timedelta(seconds=40))
        return "2", "uuid"

    monkeypatch.setattr(night, "_select", select)
    monkeypatch.setattr(night, "_verify_holdout", lambda *_: pytest.fail("late admission"))
    with pytest.raises(RuntimeError, match="00:00"):
        night._launch(args, "2026-01-01")


def test_duplicate_releases_cannot_choose_two_devices(night, args, monkeypatch):
    monkeypatch.setattr(night, "sys", SimpleNamespace(platform="linux", version_info=(3, 12)))
    monkeypatch.setattr(night.window, "is_shared", lambda: True)
    monkeypatch.setattr(night, "_validate", lambda *_: None)
    monkeypatch.setattr(night, "_launch", lambda *_: pytest.fail("second controller launch"))
    fd = os.open(night.ROOT.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        night.fcntl.flock(fd, night.fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            night._run(args)
    finally:
        os.close(fd)


def test_admission_defers_hashes_and_rejects_changed_snapshot(night, args, monkeypatch):
    """Receipts are simulated entirely in memory, only generic nonempty payloads go on disk."""
    monkeypatch.setattr(night.shutil, "disk_usage", lambda _: SimpleNamespace(free=50 * night.GIB))
    payload = b"f"
    sha = hashlib.sha256(payload).hexdigest()
    manifest = {"mode": "benchmark"}
    files = {file: sha for file in ("keys.jsonl", "pool.jsonl", "process.jsonl")}
    files_in_memory = {
        args.run_dir / "distill-sft/manifest.json": manifest,
        args.run_dir / "data/run_manifest.json": manifest,
        args.holdout / "manifest.json": {"mode": "benchmark", "files": files, "distill_sha256": sha},
        args.model_path / "config.json": {"model_type": "qwen3"},
    }
    for i in range(5):
        stage = f"arm{i}"
        stub = {f"{stage}/{f}": sha for f in ("config.json", "run_manifest.json", "summary.json", "best.safetensors")}
        files_in_memory[args.run_dir / stage / "manifest.json"] = manifest | {
            "stage": stage,
            "exit_status": 0,
            "files": stub,
            "model_sha256": sha,
        }
    dummy = args.run_dir / "payload"
    dummy.write_bytes(payload)

    def get_required(path):
        if path == args.python:
            return path
        if path not in files_in_memory:
            return dummy
        return SimpleNamespace(read_bytes=lambda: json.dumps(files_in_memory[path]).encode(), open=dummy.open)

    monkeypatch.setattr(night, "_required", get_required)
    with monkeypatch.context() as m:
        m.setattr(night.hashlib, "file_digest", lambda *_: pytest.fail("premature hash"))
        night._validate(args)
    night._verify_holdout(args)
    files["pool.jsonl"] = "0" * 64
    with pytest.raises(ValueError, match="pool.jsonl"):
        night._verify_holdout(args)
    files_in_memory[args.run_dir / "arm2/manifest.json"]["mode"] = "synthetic_smoke"
    with pytest.raises(ValueError, match="frozen arm"):
        night._validate(args)


def test_previous_night_environment_cannot_start_gpu(night, monkeypatch):
    window = night.window
    monkeypatch.setattr(window, "is_shared", lambda: True)
    monkeypatch.setattr(window, "datetime", SimpleNamespace(now=lambda zone: night._now()))
    monkeypatch.setattr(window, "sys", SimpleNamespace(platform="linux", implementation=SimpleNamespace(name="cpython")))
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("VERIGEN_SHARED_UUID", "previous")
    monkeypatch.setenv("VERIGEN_SHARED_DAY", "2025-12-31")
    with pytest.raises(RuntimeError, match="midnight"):
        window.ensure_window()
