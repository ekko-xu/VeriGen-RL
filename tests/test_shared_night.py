"""Offline tests for night admission and actual timeout of our own local process group."""

import importlib
import subprocess
import sys
from argparse import Namespace
from datetime import UTC, datetime
from pathlib import Path

import pytest


@pytest.fixture
def night(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("shared_night")


def test_only_midnight_minute_shanghai(night):
    assert night._night(datetime(2026, 1, 1, 16, 0, 59, tzinfo=UTC)) == "2026-01-02"
    for hour, minute in [(15, 59), (16, 1), (17, 0), (22, 0)]:
        with pytest.raises(RuntimeError, match="00:00"):
            night._night(datetime(2026, 1, 1, hour, minute, tzinfo=UTC))


def test_selection_never_uses_other_devices(night, monkeypatch):
    checked = []

    def busy(index):
        checked.append(index)
        raise RuntimeError("occupied")

    monkeypatch.setattr(night.window, "_idle_uuid", busy)
    with pytest.raises(RuntimeError, match="neither"):
        night._select()
    assert checked == ["2", "3"]


def test_private_directory_and_input_required(night, tmp_path):
    night._private(tmp_path)
    tmp_path.chmod(0o750)
    with pytest.raises(PermissionError):
        night._private(tmp_path)
    tmp_path.chmod(0o700)
    f = tmp_path / "empty"
    f.touch()
    with pytest.raises(ValueError):
        night._required(f)


def test_smoke_and_bad_disk_fail_without_gpu(night, tmp_path, monkeypatch):
    monkeypatch.setattr(night, "ROOT", tmp_path)
    args = Namespace(run_dir=tmp_path, holdout=tmp_path, model_path=tmp_path, uv=Path(sys.executable), min_disk_gib=40)
    monkeypatch.setattr(night.shutil, "disk_usage", lambda p: Namespace(free=10 * night.GIB))
    with pytest.raises(RuntimeError, match="40 GiB"):
        night._validate(args)
    monkeypatch.setattr(night.shutil, "disk_usage", lambda p: Namespace(free=80 * night.GIB))
    for name in (
        "uv.lock",
        "pyproject.toml",
        "scripts/preflight_4090.py",
        "scripts/run_4090_pipeline.py",
        "distill-sft/manifest.json",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"mode":"synthetic_smoke"}')
    with pytest.raises(ValueError, match="benchmark provenance"):
        night._validate(args)


def test_plan_uses_uv_and_single_receipt_outside_stages(night, tmp_path):
    args = Namespace(uv=tmp_path / "uv", run_dir=tmp_path / "run", model_path=tmp_path / "model", holdout=tmp_path / "holdout")
    jobs = dict(night._plan(args, tmp_path / "night"))
    assert list(jobs) == ["sync", "preflight", "orm", "sft", "rlvr_bin", "rlvr_calib", "eval-all", "build-report"]
    assert jobs["sync"] == [str(args.uv), "sync", "--locked", "--extra", "gpu"]
    probe = jobs["preflight"]
    receipt = probe[probe.index("--out") + 1]
    assert "--checks-only" not in probe and "--shared" in probe
    assert not Path(receipt).is_relative_to(args.run_dir)
    for stage, cmd in list(jobs.items())[2:]:
        assert cmd[cmd.index("--preflight") + 1] == receipt
        assert cmd[cmd.index("--run-dir") + 1] == str(args.run_dir)
        assert cmd[-1] == stage and "--shared" in cmd


def test_failed_child_stops_and_flushes_log(night, tmp_path):
    log = tmp_path / "stage"
    with log.open("x") as fp, pytest.raises(subprocess.CalledProcessError) as err:
        night._child([sys.executable, "-c", "print('stage'); raise SystemExit(3)"], {}, fp, 5)
    assert err.value.returncode == 3 and log.read_text() == "stage\n"


def test_timeout_terminates_real_isolated_cpu_child(night, tmp_path, monkeypatch):
    monkeypatch.setattr(night, "GRACE", 0.05)
    log = tmp_path / "stage"
    cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
    with log.open("x") as fp:
        with pytest.raises(TimeoutError):
            night._child(cmd, {}, fp, 0)
        with pytest.raises(subprocess.TimeoutExpired):
            night._child(cmd, {}, fp, 0.2)


def test_child_uses_private_home_cache_and_single_device(night, tmp_path, monkeypatch):
    monkeypatch.setattr(night, "ROOT", tmp_path / "checkout")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    monkeypatch.setenv("VIRTUAL_ENV", "/other")
    env = night._environment("3", "fixture-uuid")
    assert not {"OPENAI_API_KEY", "DEEPSEEK_API_KEY", "VIRTUAL_ENV"}.intersection(env)
    assert env["HOME"] == str(tmp_path)
    assert env["UV_PYTHON"] == sys.executable
    assert env["CUDA_VISIBLE_DEVICES"] == "3" and env["VERIGEN_SHARED_UUID"] == "fixture-uuid"
    for key in ("UV_CACHE_DIR", "HF_HOME", "UV_PROJECT_ENVIRONMENT"):
        assert Path(env[key]).is_relative_to(tmp_path)
