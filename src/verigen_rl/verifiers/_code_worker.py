"""Private, stdlib-only worker. Never import third-party code or run in the host."""

import ast
import builtins
import ctypes
import errno
import json
import os
import resource
import sys
from types import ModuleType, SimpleNamespace

# Exit zero is deliberately not a successful verdict. Parent receives no stdout.
_PASS, _FAIL, _BAD_TESTS = 20, 21, 22
_NAMES = {
    "typing": "Any Callable Dict Iterable Iterator List Literal Mapping Optional Sequence Set Tuple Union",
    "operator": "eq itemgetter",
    "sys": "maxsize getsizeof",
    "datetime": "date",
    "random": "randint",
    "hashlib": "md5",
}
_MODULES = {"math", "cmath", "itertools", "collections", "functools", "heapq", "bisect", "re", "statistics", "fractions", "decimal"}
_DENIED = frozenset(
    "open exec eval compile globals locals vars dir getattr setattr delattr breakpoint help exit quit memoryview".split()  # noqa: SIM905
)
_BUILTINS = """
abs all any ascii bin bool bytearray bytes callable chr complex dict divmod enumerate
filter float format frozenset hash hex int isinstance issubclass iter len list map
max min next object oct ord pow print range repr reversed round set slice sorted str sum
tuple zip __build_class__ classmethod property staticmethod super
Exception ArithmeticError AssertionError IndexError KeyError LookupError OverflowError
RuntimeError StopIteration TypeError ValueError ZeroDivisionError
""".split()  # noqa: SIM905 - group permitted builtins by purpose


def _limit(cpu: int, memory: int) -> None:
    """Bound CPU, files and core dumps. Darwin also needs a parent RSS watchdog."""
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    for limit in (resource.RLIMIT_CORE, resource.RLIMIT_FSIZE):
        resource.setrlimit(limit, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
    stack = min(8 << 20, resource.getrlimit(resource.RLIMIT_STACK)[0])
    if stack > 0:
        resource.setrlimit(resource.RLIMIT_STACK, (stack, stack))
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))


def _lock_down() -> None:
    """Install default-deny OS restrictions after importing the permitted stdlib."""
    if sys.platform == "darwin":
        lib = ctypes.CDLL("/usr/lib/libsandbox.dylib")
        error = ctypes.c_char_p()
        if lib.sandbox_init(b"(version 1)(deny default)", 0, ctypes.byref(error)):
            raise RuntimeError("macOS sandbox unavailable")
    elif sys.platform == "linux":
        lib = ctypes.CDLL("libseccomp.so.2")
        lib.seccomp_init.restype = ctypes.c_void_p
        # SCMP_ACT_ERRNO(EPERM) by default. Permit memory and interpreter
        # housekeeping, never open, socket, fork, exec or process control.
        ctx = ctypes.c_void_p(lib.seccomp_init(0x00050000 | errno.EPERM))
        if not ctx:
            raise RuntimeError("seccomp initialization failed")
        allowed = b"""
            read write close fstat lseek brk mmap mremap munmap mprotect madvise
            rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack clock_gettime
            futex sched_yield getrusage getpid gettid getrandom exit exit_group
        """
        try:
            for name in allowed.split():
                number = lib.seccomp_syscall_resolve_name(name)
                if number < 0 or lib.seccomp_rule_add(ctx, 0x7FFF0000, number, 0):
                    raise RuntimeError("seccomp rule failed")
            if lib.seccomp_load(ctx):
                raise RuntimeError("seccomp load failed")
        finally:
            lib.seccomp_release(ctx)
    else:
        raise RuntimeError("unsupported OS")


def _namespace() -> dict:
    """Limit imports to selected public symbols and provide fresh builtins."""
    modules = {}
    for name in sorted(_MODULES | _NAMES.keys()):
        module = __import__(name)
        names = _NAMES[name].split() if name in _NAMES else getattr(module, "__all__", vars(module))
        modules[name] = SimpleNamespace(
            **{
                key: getattr(module, key)
                for key in names
                if not key.startswith("_") and not isinstance(getattr(module, key), ModuleType)
            }
        )

    def limited_import(
        name: str, globals: dict | None = None, locals: dict | None = None, fromlist: tuple[str, ...] | None = None, level: int = 0
    ) -> SimpleNamespace:
        if level or name not in modules or any(s.startswith("_") for s in fromlist or ()):
            raise ImportError("module not permitted")
        return modules[name]

    safe = {name: getattr(builtins, name) for name in _BUILTINS}
    safe.update(__import__=limited_import, type=lambda x: type(x))
    return {"__builtins__": safe, "__name__": "solution"}


def _candidate(source: str) -> ast.Module:
    """Reject dangerous capabilities even in code paths not taken by a test."""
    tree = ast.parse(source, "<solution>")
    # Never expose stdin or the interpreter module. A parameter may be called input.
    denied = _DENIED if any(isinstance(n, ast.arg) and n.arg == "input" for n in ast.walk(tree)) else _DENIED | {"input"}
    sys_used = any(isinstance(n, ast.Attribute) and n.attr in ("maxsize", "getsizeof") for n in ast.walk(tree))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = [node.module] if isinstance(node, ast.ImportFrom) else [n.name for n in node.names]
            if "sys" in names and isinstance(node, ast.Import) and not sys_used:
                raise ValueError("disallowed import")
            if getattr(node, "level", 0) or any(n not in _MODULES and n not in _NAMES for n in names):
                raise ValueError("disallowed import")
            if any(n.name.startswith("_") or n.name == "*" for n in node.names):
                raise ValueError("unsafe import")
        if isinstance(node, ast.Name) and (node.id in denied or node.id.startswith("__")):
            raise ValueError("unsafe name")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_")
            or not isinstance(node.ctx, ast.Load)
            or node.attr in {"gi_frame", "cr_frame", "ag_frame", "tb_frame", "f_globals", "f_locals"}
        ):
            raise ValueError("unsafe attribute")
    return tree


def _main() -> int:
    """Compile and execute the two inputs separately, with no shared builtins."""
    cpu, memory = map(int, sys.argv[1:])
    _limit(cpu, memory)
    source, tests = json.load(sys.stdin)
    sys.stdin.close()
    solution_ns, test_ns = _namespace(), _namespace()
    _lock_down()
    try:
        suite = ast.parse(tests, "<tests>")
        if not any(isinstance(node, ast.Assert) for node in ast.walk(suite)):
            return _BAD_TESTS
        # Ensure an assertion actually runs, including in loops and check() helpers.
        for node in ast.walk(suite):
            if isinstance(node, ast.Assert):
                mark = ast.Call(ast.Name("__mark", ast.Load()), [], [])
                node.test = ast.BoolOp(ast.And(), [mark, node.test])
        checks = compile(ast.fix_missing_locations(suite), "<tests>", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return _BAD_TESTS
    # Deliberately execute only here, after installing OS restrictions.
    try:
        exec(compile(_candidate(source), "<solution>", "exec"), solution_ns)  # noqa: S102
    except Exception:  # noqa: BLE001 - submission syntax or initialization failure
        return _FAIL
    required = {node.id for node in ast.walk(suite) if isinstance(node, ast.Name)}
    exports = required.difference(test_ns["__builtins__"]).intersection(solution_ns)
    # Only the trusted suite can explicitly designate a callable that shadows a builtin.
    if tests.startswith("# entry-point: "):
        entry = tests.splitlines()[0].split(": ", 1)[1]
        if entry not in solution_ns or not callable(solution_ns[entry]):
            return _FAIL
        exports.add(entry)
    test_ns.update({k: solution_ns[k] for k in exports if not k.startswith("__")})
    checked = False

    def mark() -> bool:
        nonlocal checked
        checked = True
        return True

    test_ns["__mark"] = mark
    try:
        exec(checks, test_ns)  # noqa: S102 - trusted assertions in the confined worker
    except (AssertionError, NameError):
        return _FAIL
    except Exception as exc:  # noqa: BLE001 - distinguish a broken test setup from a candidate error
        tb = exc.__traceback__
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == "<solution>":
                return _FAIL
            tb = tb.tb_next
        return _FAIL if checked else _BAD_TESTS
    if not checked:
        return _BAD_TESTS
    if sys.platform == "darwin" and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > memory:
        return _FAIL
    return _PASS


if __name__ == "__main__":
    os._exit(_main())
