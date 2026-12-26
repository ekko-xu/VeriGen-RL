"""Run real, bounded child processes against synthetic Python assertion suites."""

import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from verigen_rl.verifiers import CodeVerdict, VerifierError, verify_code
from verigen_rl.verifiers import _code_worker as worker
from verigen_rl.verifiers import code_verifier as controller

BASE = ["assert f(1) == 1", "assert f(3) == 3"]
PLUS = ["assert f(0) == 0", "assert f(-3) == 3"]
CORRECT = "def f(x): return abs(x)"


@pytest.mark.parametrize(
    "program,expected",
    [
        (CORRECT, "PASS"),
        ("import math\ndef f(x): return math.sqrt(x*x)", "PASS"),
        ("from typing import List\ndef f(x:int) -> int: return abs(x)", "PASS"),
        ("from collections import Counter\ndef f(x): return sum(Counter('a').values())*abs(x)", "PASS"),
        ("def f(x): return x", "HARD_FAIL"),
        ("def f(x): return x if x else 1/0", "HARD_FAIL"),
        ("def f(x): return x if x > 0 else abs(x) + 1", "HARD_FAIL"),
        ("", "EASY_FAIL"),
        ("if True:", "EASY_FAIL"),
        ("raise RuntimeError()", "EASY_FAIL"),
        ("def f(x): return 3", "EASY_FAIL"),
        ("def f(x): return x // 0", "EASY_FAIL"),
        ("def g(x): return x", "EASY_FAIL"),
        ("print('PASS')", "EASY_FAIL"),
        ("def f(x): return f(x)", "EASY_FAIL"),
    ],
)
def test_independent_code_labels(program: str, expected: str) -> None:
    verdict = verify_code(program, BASE, PLUS)
    assert isinstance(verdict, CodeVerdict)
    assert verdict == expected


@pytest.mark.parametrize(
    "source",
    [
        "import socket",
        "import os",
        "import pathlib",
        "import subprocess",
        "import sys",
        "from ctypes import CDLL",
        "from urllib import request",
        "from . import sibling",
        "from math import *",
        "open('unexpected', 'w')",
        "eval('42')",
        "exec('x=1')",
        "input()",
        "__import__('os')",
        "globals()",
        "getattr(1, 'real')",
    ],
)
def test_denied_capabilities_are_rejected_even_in_dead_code(source: str) -> None:
    assert verify_code(f"if False:\n    {source}\n{CORRECT}", BASE, PLUS) == "EASY_FAIL"


def test_two_tiers_have_separate_module_state() -> None:
    program = "values = []\ndef f(x):\n    values.append(x)\n    return len(values)"
    check = "assert f(0) == 1\nassert f(1) == 2"
    assert verify_code(program, check, check) == "PASS"


def test_test_builtins_not_shadowed_by_solution() -> None:
    program = "len = lambda x: 1\ndef f(x): return []"
    assert verify_code(program, "assert len(f(1)) == 1", PLUS) == "EASY_FAIL"


def test_helper_and_loop_assertions() -> None:
    base = "def check(fn):\n    for i in range(5):\n        assert fn(i) == i\ncheck(f)"
    assert verify_code(CORRECT, base, PLUS) == "PASS"
    assert verify_code("def f(x): return 0", base, PLUS) == "EASY_FAIL"


@pytest.mark.parametrize("scope", ["module", "base", "plus"])
def test_wall_deadline_and_reaping(scope: str) -> None:
    program = {
        "module": "while True: pass",
        "base": "def f(x):\n    while True: pass",
        "plus": "def f(x):\n    while x < 0: pass\n    return x",
    }[scope]
    before = {p.pid for p in psutil.Process().children()}
    start = time.monotonic()
    assert verify_code(program, BASE, PLUS, timeout=0.45) == "TIMEOUT"
    assert time.monotonic() - start < 3
    assert {p.pid for p in psutil.Process().children()} <= before
    assert verify_code(CORRECT, BASE, PLUS) == "PASS"


def test_memory_excess_cannot_pass() -> None:
    program = "buffer = bytearray(64 * 1024 * 1024)\n" + CORRECT
    assert verify_code(program, BASE, PLUS, memory_mb=48) == "EASY_FAIL"


def test_stdout_is_not_a_verdict_channel() -> None:
    program = "print('PASS' * 200_000)\ndef f(x): return 0"
    assert verify_code(program, BASE, PLUS) == "EASY_FAIL"


@pytest.mark.parametrize("suite", ["", [], [" "], ["assert"], "pass", "if False:\n    assert False", "1/0\nassert f(0)==0"])
def test_empty_broken_or_unexecuted_tests_raise(suite: str | list[str]) -> None:
    with pytest.raises(ValueError, match="test|assertion"):
        verify_code(CORRECT, BASE, suite)


@pytest.mark.parametrize(
    "options",
    [
        {"timeout": 0},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
        {"timeout": True},
        {"memory_mb": -1},
        {"memory_mb": 0},
        {"memory_mb": False},
    ],
)
def test_resource_parameters_fail_closed(options: dict) -> None:
    with pytest.raises(ValueError):
        verify_code(CORRECT, BASE, PLUS, **options)


def test_startup_failure_is_not_a_label(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(controller, "__file__", "/nonexistent/verigen/code_verifier.py")
    with pytest.raises(VerifierError, match="isolation failed"):
        verify_code(CORRECT, BASE, PLUS)


def test_scrubbed_environment_and_cwd_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Observe the actual launch arguments without replacing the child with a stub.
    marker = "VERIGEN_TEST_ENV_SENTINEL"
    monkeypatch.setenv(marker, "not-for-candidates")
    original = subprocess.Popen
    dirs = []

    def observe(command, **kwargs):
        assert marker not in kwargs["env"] and "PYTHONPATH" not in kwargs["env"]
        assert kwargs["close_fds"] and kwargs["start_new_session"]
        assert BASE[0] not in " ".join(command)
        dirs.append(Path(kwargs["cwd"]))
        assert dirs[-1].is_dir() and dirs[-1] != Path.cwd()
        return original(command, **kwargs)

    monkeypatch.setattr(controller.subprocess, "Popen", observe)
    assert verify_code(CORRECT, BASE, PLUS) == "PASS"
    assert len(set(dirs)) == 2 and not any(path.exists() for path in dirs)


def test_os_filter_and_resource_limits_in_real_child(tmp_path: Path) -> None:
    # This trusted probe exercises kernel denial independently of the AST gate.
    probe = """
import resource, runpy, socket, sys
worker = runpy.run_path(sys.argv[1])
worker["_limit"](2, 256 << 20)
assert resource.getrlimit(resource.RLIMIT_CPU) == (2, 3)
assert resource.getrlimit(resource.RLIMIT_FSIZE) == (0, 0)
if sys.platform == "linux":
    assert resource.getrlimit(resource.RLIMIT_AS) == (256 << 20, 256 << 20)
worker["_lock_down"]()
try:
    with open("/dev/null", "rb"):
        raise AssertionError("unexpected file access")
except PermissionError:
    pass
try:
    with socket.socket() as stream:
        stream.bind(("127.0.0.1", 0))
        raise AssertionError("unexpected socket access")
except PermissionError:
    pass
"""
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", probe, worker.__file__], cwd=tmp_path, env={}, timeout=5, check=True)


@settings(derandomize=True, max_examples=8, deadline=None)
@given(st.integers(1, 10000))
def test_sign_boundary_changes_only_enhanced_label(n: int) -> None:
    program = "def f(x): return x"
    positive = f"assert f({n}) == {n}"
    negative = f"assert f(-{n}) == {n}"
    assert verify_code(program, positive, negative) == "HARD_FAIL"
    assert verify_code(program, negative, positive) == "EASY_FAIL"


@pytest.mark.parametrize(
    "source",
    [
        "import cmath\ndef f(input): return cmath.sqrt(input*input).real",
        "from operator import eq\ndef f(x): return abs(x) if eq(type(x),int) else 0",
        "import sys\ndef f(x): return abs(x) if sys.maxsize > 5 else 0",
    ],
)
def test_limited_standard_interfaces(source):
    assert verify_code(source, BASE, PLUS) == "PASS"


def test_module_facades_and_trusted_builtin_entry():
    for code in (
        "import sys\nx=sys.maxsize\ny=sys.modules",
        "from sys import stdin",
        "from operator import attrgetter",
        "from hashlib import file_digest",
    ):
        assert verify_code(code + "\n" + CORRECT, BASE, PLUS) == "EASY_FAIL"
    suite = "# entry-point: sum\nassert sum(5)==10"
    assert verify_code("def sum(x): return x*2", suite, suite) == "PASS"
    assert verify_code(CORRECT, suite, suite) == "EASY_FAIL"
