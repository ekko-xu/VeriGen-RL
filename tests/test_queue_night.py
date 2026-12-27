"""The waiter never queries a GPU and can only dispatch a single, date-bound evaluation."""

import importlib
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

DAY = date(2026, 12, 28)
START = datetime(2026, 12, 27, 16, tzinfo=UTC)


@pytest.fixture
def queue(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    q = importlib.import_module("queue_night")
    repo = tmp_path / "repository"
    repo.mkdir(mode=0o700)
    (tmp_path / "run").mkdir(mode=0o700)
    monkeypatch.setattr(q.night, "ROOT", repo)
    monkeypatch.setattr(q.night.window, "is_shared", lambda: True)
    monkeypatch.setattr(q.night, "_select", lambda: pytest.fail("waiter tried to probe a GPU"))
    monkeypatch.setattr(q.night, "_frozen_arms", lambda path: None)
    monkeypatch.setattr(q, "sys", SimpleNamespace(version_info=(3, 12), platform="linux", stderr=sys.stderr))
    return q


@pytest.fixture
def cli(tmp_path):
    return [
        "--date",
        DAY.isoformat(),
        "--",
        "--eval-only",
        "--python",
        sys.executable,
        "--run-dir",
        str(tmp_path / "run"),
        "--holdout",
        str(tmp_path / "holdout"),
        "--model-path",
        str(tmp_path / "model"),
        "--batch-size",
        "12",
    ]


@pytest.mark.parametrize("bad", ["20261228", "2026-12-32", "2026-2-03", "tonight", "2026-12-28T00:00:00+08:00"])
def test_date_must_be_explicit(queue, cli, bad):
    cli[1] = bad
    with pytest.raises(SystemExit):
        queue._parse(cli)


def test_cannot_delegate_training(queue, cli):
    for args in (cli[:2] + cli[3:], cli[:3] + ["--uv", sys.executable] + cli[6:], cli + ["--uv", sys.executable]):
        with pytest.raises(SystemExit):
            queue._parse(args)


def test_wait_release_exactly_once(queue, cli, monkeypatch):
    calls = []
    clock = [START - timedelta(seconds=61.25)]

    def sleep(seconds):
        assert not calls and 0 < seconds <= 30
        clock[0] += timedelta(seconds=seconds)

    monkeypatch.setattr(queue.night, "_now", lambda: clock[0])
    monkeypatch.setattr(queue, "time", SimpleNamespace(monotonic=lambda: 0, sleep=sleep))
    monkeypatch.setattr(queue.night, "_run", lambda args: calls.append((clock[0], args)))
    assert queue.main(cli) == 0
    (launch,) = calls
    assert launch[0] == START and launch[1].eval_only and launch[1].batch_size == 12


@pytest.mark.parametrize("late", [timedelta(seconds=60), timedelta(hours=1), timedelta(days=1)])
def test_missed_midnight_does_not_requeue(queue, cli, monkeypatch, late):
    monkeypatch.setattr(queue.night, "_now", lambda: START + late)
    monkeypatch.setattr(queue.night, "_run", lambda *_: pytest.fail("late dispatch"))
    monkeypatch.setattr(queue, "time", SimpleNamespace(sleep=lambda *_: pytest.fail("no compensation sleep")))
    assert queue.main(cli) == 2


def test_suspend_after_wait_never_rolls_over(queue, cli, monkeypatch):
    now = iter([START, START + timedelta(days=1)])
    monkeypatch.setattr(queue.night, "_now", lambda: next(now))
    monkeypatch.setattr(queue.night, "_run", lambda *_: pytest.fail("overnight rollover"))
    with pytest.raises(RuntimeError, match="scheduled date"):
        queue._once(*queue._parse(cli))


def test_missing_frozen_arm_stops_before_sleep(queue, cli, monkeypatch):
    def missing(_):
        raise ValueError("missing arm4")

    monkeypatch.setattr(queue.night, "_frozen_arms", missing)
    monkeypatch.setattr(queue, "_wait", lambda *_: pytest.fail("should not wait"))
    assert queue.main(cli) == 2


def test_duplicate_waiter_or_previous_launch_does_not_enter(queue, cli, monkeypatch):
    monkeypatch.setattr(queue, "_wait", lambda *_: pytest.fail("duplicate waiter"))
    fd = os.open(queue.night.ROOT, os.O_RDONLY | os.O_DIRECTORY)
    try:
        queue.fcntl.flock(fd, queue.fcntl.LOCK_EX)
        assert queue.main(cli) == 2
    finally:
        os.close(fd)
    (queue.night.ROOT / "artifacts/shared-night" / DAY.isoformat()).mkdir(parents=True)
    assert queue.main(cli) == 2


def test_cancel_reports_signal_status(queue):
    with pytest.raises(SystemExit) as exc:
        queue._stop(15, None)
    assert exc.value.code == 143
