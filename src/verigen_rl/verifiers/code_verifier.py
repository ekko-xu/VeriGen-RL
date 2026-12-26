"""Run two assertion suites in fresh, resource-limited Python processes.

For local, curated algorithm tasks only. The OS filter is mandatory. A denied
candidate is a failure, whereas an unavailable filter is a verifier error.
"""

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from contextlib import suppress
from enum import StrEnum
from pathlib import Path

import psutil


class CodeVerdict(StrEnum):
    """A timeout is always distinct from an assertion or policy failure."""

    PASS = "PASS"
    HARD_FAIL = "HARD_FAIL"
    EASY_FAIL = "EASY_FAIL"
    TIMEOUT = "TIMEOUT"


class VerifierError(RuntimeError):
    """A broken verification environment must never become a training label."""


def _suite(tests: str | Sequence[str]) -> str:
    """Test programs are trusted, but absent or empty test tiers are not valid."""
    if isinstance(tests, str):
        tests = (tests,)
    if not isinstance(tests, Sequence) or not tests or len(tests) > 4096:
        raise ValueError("each tier needs a non-empty sequence of assertion programs")
    if not all(isinstance(s, str) and s.strip() for s in tests):
        raise ValueError("expected non-empty Python test strings")
    if sum(map(len, tests)) > 1_000_000:
        raise ValueError("test tier too large")
    return "\n".join(tests)


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Terminate the entire private session and reap its leader on every exit path."""
    if process.poll() is None:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _run_tier(code: str, tests: str, deadline: float, memory: int) -> bool:
    """Check one tier. The result channel is an exit code, never candidate output."""
    with (
        tempfile.TemporaryDirectory(prefix="verigen-") as cwd,
        tempfile.TemporaryFile(dir=cwd) as src,
    ):
        src.write(json.dumps([code, tests]).encode("ascii"))
        src.seek(0)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        command = [
            sys.executable,
            "-P",
            "-S",
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).with_name("_code_worker.py").resolve()),
            str(math.ceil(remaining)),
            str(memory),
        ]
        # -P and -S exclude cwd, site hooks and user packages. Only a fixed seed
        # and locale survive. No inherited credentials, shell or output pipes.
        with subprocess.Popen(
            command,
            cwd=cwd,
            stdin=src,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={"PYTHONHASHSEED": "0", "LC_ALL": "C"},
            start_new_session=True,
            close_fds=True,
        ) as process:
            try:
                child = psutil.Process(process.pid)
                while process.poll() is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    if child.memory_info().rss > memory:
                        return False
                    try:
                        process.wait(timeout=min(remaining, 0.01))
                    except subprocess.TimeoutExpired:
                        continue
            except psutil.NoSuchProcess:
                process.wait()
            finally:
                _stop(process)
            status = process.returncode
    if status == -signal.SIGXCPU or time.monotonic() > deadline:
        raise TimeoutError
    if status == 20:
        return True
    if status == 21:
        return False
    if status == 22:
        raise ValueError("each test suite must run valid Python assertions")
    raise VerifierError(f"worker setup or isolation failed (exit {status})")


def verify_code(
    code: str,
    base_tests: str | Sequence[str],
    plus_tests: str | Sequence[str],
    *,
    timeout: float = 3.0,
    memory_mb: int = 256,
) -> CodeVerdict:
    """Grade Python against trusted base and enhanced assertions within one deadline.

    The two tiers start from fresh interpreters. Syntax, resource, policy, runtime
    and assertion failures belong to the tier in which they occurred. No hidden
    test strings are placed on the command line or in the candidate namespace.
    """
    if type(timeout) not in (int, float) or not 0 < timeout <= 3600:
        raise ValueError("timeout must be in (0, 3600] seconds")
    if type(memory_mb) is not int or not 32 <= memory_mb <= 65536:
        raise ValueError("memory_mb must be an integer in [32, 65536]")
    base, plus = _suite(base_tests), _suite(plus_tests)
    if not isinstance(code, str) or len(code) > 131072 or not code.strip():
        return CodeVerdict.EASY_FAIL
    deadline = time.monotonic() + timeout
    try:
        if not _run_tier(code, base, deadline, memory_mb << 20):
            return CodeVerdict.EASY_FAIL
        if not _run_tier(code, plus, deadline, memory_mb << 20):
            return CodeVerdict.HARD_FAIL
    except TimeoutError:
        return CodeVerdict.TIMEOUT
    return CodeVerdict.PASS
