"""Wait locally on SHARED for one explicit Shanghai midnight, then run the frozen evaluation controller once."""

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

if __package__:
    from . import shared_night as night
else:
    if sys.flags.safe_path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import shared_night as night


def _parse(argv: list[str] | None = None) -> tuple[date, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--date", required=True, metavar="YYYY-MM-DD", help="Shanghai date at the start of the night")
    parser.add_argument("controller", nargs=argparse.REMAINDER, help="-- --eval-only --python ... --run-dir ... --holdout ...")
    args = parser.parse_args(argv)
    try:
        day = date.fromisoformat(args.date)
    except ValueError:
        parser.error("expected a calendar date YYYY-MM-DD")
    if day.isoformat() != args.date:
        parser.error("use the exact date format YYYY-MM-DD")
    if args.controller[:1] != ["--"] or "--eval-only" not in args.controller:
        parser.error("pass frozen evaluation options after -- including --eval-only")
    controller = night._parse(args.controller[1:])
    if not controller.eval_only:
        parser.error("training is unavailable through the midnight queue")
    return day, controller


def _wait(day: date) -> None:
    """Recheck wall time after every wake, including host suspension and clock changes."""
    start = datetime.combine(day, datetime.min.time(), tzinfo=night.window.SHANGHAI)
    next_message = 0.0
    while True:
        now = night._now()
        remaining = (start - now).total_seconds()
        if remaining <= 0:
            if remaining <= -60:
                raise RuntimeError(f"missed {start.isoformat()} launch window, no retry")
            return
        if time.monotonic() >= next_message:
            print(f"{now.isoformat()} PID {os.getpid()} waiting for {start.isoformat()} (no GPU)", flush=True)
            next_message = time.monotonic() + 900
        time.sleep(min(30.0, remaining))


def _once(day: date, args: argparse.Namespace) -> None:
    """Keep a single waiter per checkout. GPU selection and deadlines belong to shared_night."""
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12) or not night.window.is_shared():
        raise RuntimeError("run only with Python 3.12 on shared Linux")
    if not args.eval_only or not os.access(night._required(args.python), os.X_OK):
        raise ValueError("an executable Python and --eval-only are required")
    for path in (night.ROOT.parent, night.ROOT, args.run_dir):
        night._private(path)
    fd = os.open(night.ROOT, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (night.ROOT / "artifacts/shared-night" / day.isoformat()).exists():
            raise RuntimeError("night already admitted for this date")
        # The OOD replacement may still be underway. Its receipt is required at admission.
        night._frozen_arms(args.run_dir)
        _wait(day)
        if night._night(night._now()) != day.isoformat():
            raise RuntimeError("outside the scheduled date, no retry")
        print(f"{night._now().isoformat()} handing off to shared_night --eval-only", flush=True)
        night._run(args)
    finally:
        os.close(fd)


def main(argv: list[str] | None = None) -> int:
    day, args = _parse(argv)
    try:
        _once(day, args)
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"{night._now().isoformat()} queue stopped: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


def _stop(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    os.umask(0o077)
    signal.signal(signal.SIGTERM, _stop)
    raise SystemExit(main())
