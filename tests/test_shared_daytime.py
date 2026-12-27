"""Exercise the explicit daytime grant with simulated telemetry and no live GPU or signals."""

import fcntl
import importlib
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def lease(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    w = importlib.import_module("shared_window")
    state = SimpleNamespace(now=12.0, free=101 * 2**30, alarm=0.0, calls=[])

    def set_timer(kind, seconds):
        assert kind == w.signal.ITIMER_REAL
        state.alarm = seconds

    for key in (
        "VERIGEN_SHARED_DAYTIME",
        "VERIGEN_SHARED_UUID",
        "VERIGEN_SHARED_OWNER",
        "VERIGEN_SHARED_DEADLINE",
        "VERIGEN_SHARED_DEVICE",
    ):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(w, "_LEASE", None)
    monkeypatch.setattr(w, "_DAYTIME", None)
    monkeypatch.setattr(w, "datetime", SimpleNamespace(now=lambda zone: datetime(2026, 1, 1, 13, tzinfo=zone)))
    monkeypatch.setattr(w, "time", SimpleNamespace(monotonic=lambda: state.now))
    monkeypatch.setattr(w, "sys", SimpleNamespace(platform="linux", implementation=SimpleNamespace(name="cpython")))
    monkeypatch.setattr(w, "is_shared", lambda: True)
    monkeypatch.setattr(w, "shutil", SimpleNamespace(disk_usage=lambda p: state))
    monkeypatch.setattr(w.signal, "getitimer", lambda kind: (state.alarm, 0))
    monkeypatch.setattr(w.signal, "setitimer", set_timer)
    monkeypatch.setattr(w.signal, "getsignal", lambda kind: w.signal.SIG_DFL)
    monkeypatch.setattr(w.signal, "pthread_sigmask", lambda *args: set())
    monkeypatch.setattr(w, "_idle_uuid", lambda idx: state.calls.append(idx) or "gpu-uuid")
    try:
        yield w, state
    finally:
        if w._LEASE is not None:
            os.close(w._LEASE[-1])


def test_environment_alone_cannot_grant_daytime(lease, monkeypatch):
    w, state = lease
    monkeypatch.setenv("VERIGEN_SHARED_DAYTIME", "1")
    with pytest.raises(RuntimeError, match="outside Shanghai"):
        w.ensure_window()
    assert state.calls == [] and not state.alarm


@pytest.mark.parametrize("hours", [None, 0, -1, float("nan"), float("inf"), 8.01])
def test_requires_explicit_bounded_duration(lease, hours, tmp_path):
    w, state = lease
    with pytest.raises(ValueError, match="duration"):
        w.authorize_daytime(hours, tmp_path)
    assert state.calls == [] and not state.alarm


@pytest.mark.parametrize(("device", "order"), [("2,3", "PCI_BUS_ID"), ("0", "PCI_BUS_ID"), ("3", "FASTEST_FIRST")])
def test_invalid_visible_device_blocked_before_telemetry(lease, device, order, monkeypatch, tmp_path):
    w, state = lease
    w.authorize_daytime(1, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", device)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", order)
    with pytest.raises(RuntimeError, match="single visible"):
        w.ensure_window()
    assert state.calls == [] and not state.alarm


def test_lease_cannot_extend_or_change_gpu(lease, tmp_path, monkeypatch):
    w, state = lease
    w.authorize_daytime(8, tmp_path)
    state.now += 15
    assert w.ensure_window() == "gpu-uuid"
    assert state.calls == ["3"] and state.alarm == 8 * 3600 - 15
    assert os.environ["VERIGEN_SHARED_DAYTIME"] == "1"
    assert os.environ["VERIGEN_SHARED_UUID"] == "gpu-uuid"
    assert os.environ["VERIGEN_SHARED_OWNER"] == str(os.getpid())
    assert float(os.environ["VERIGEN_SHARED_DEADLINE"]) == 12 + 8 * 3600
    state.now += 100
    state.alarm -= 100
    assert w.ensure_window() == "gpu-uuid" and state.alarm == 8 * 3600 - 115
    with pytest.raises(RuntimeError, match="fresh process"):
        w.authorize_daytime(8, tmp_path)
    with (tmp_path / ".cache/accelerator-locks/shared-gpu3.lock").open("rb") as handle, pytest.raises(BlockingIOError):
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    with pytest.raises(RuntimeError, match="changed"):
        w.ensure_window()
    assert state.calls == ["3"]


def test_reject_low_space_or_expired_lease(lease, tmp_path):
    w, state = lease
    w.authorize_daytime(1, tmp_path)
    state.free = 100 * 2**30
    with pytest.raises(RuntimeError, match="free"):
        w.ensure_window()
    state.free += 1
    state.now += 3600
    with pytest.raises(RuntimeError, match="expired"):
        w.ensure_window()
    assert state.calls == [] and not state.alarm


def test_pinned_uuid_mismatch_aborts(lease, tmp_path, monkeypatch):
    w, state = lease
    monkeypatch.setenv("VERIGEN_SHARED_UUID", "different")
    w.authorize_daytime(1, tmp_path)
    with pytest.raises(RuntimeError, match="GPU changed"):
        w.ensure_window()
    assert state.calls == ["3"] and not state.alarm and w._LEASE is None


def test_worker_binds_to_live_parent_and_original_deadline(lease, monkeypatch):
    w, state = lease
    with pytest.raises(RuntimeError, match="missing"):
        w.protect_worker()
    calls = []
    libc = SimpleNamespace(prctl=lambda *args: calls.append(args) or 0)
    monkeypatch.setattr(w.ctypes, "CDLL", lambda _: libc)
    monkeypatch.setattr(w.signal, "signal", lambda *args: calls.append(args))
    monkeypatch.setenv("VERIGEN_SHARED_DEADLINE", str(state.now + 11))
    monkeypatch.setenv("VERIGEN_SHARED_OWNER", str(os.getppid()))
    monkeypatch.setenv("VERIGEN_SHARED_UUID", "gpu-uuid")
    monkeypatch.setenv("VERIGEN_SHARED_DEVICE", "2")
    with pytest.raises(RuntimeError, match="GPU differs"):
        w.protect_worker()
    monkeypatch.setenv("VERIGEN_SHARED_DEVICE", "3")
    w.protect_worker()
    assert state.alarm == 11
    assert calls == [(1, w.signal.SIGKILL, 0, 0, 0), (w.signal.SIGALRM, w.signal.SIG_DFL)]
    state.now += 11
    with pytest.raises(RuntimeError, match="deadline"):
        w.protect_worker()
    monkeypatch.setenv("VERIGEN_SHARED_OWNER", "-1")
    with pytest.raises(RuntimeError, match="owner"):
        w.protect_worker()
