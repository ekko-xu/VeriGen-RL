"""Build isolated evaluation keys from immutable public snapshots. This command never samples."""

import argparse
import ast
import gzip
import json
import math
import os
import re
import tempfile
import textwrap
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import httpx

from verigen_rl.data._ledger import encoded
from verigen_rl.data.dataset_builder import _SOURCES
from verigen_rl.schemas import ProblemRecord
from verigen_rl.utils.seal import checksum, verify
from verigen_rl.verifiers import CodeVerdict, _code_worker, verify_code, verify_math

if __package__:
    from . import prepare_holdout
else:
    import prepare_holdout

REPO = Path(__file__).resolve().parents[1]
# HF packages both tiers as one program. Pin the upstream split, never infer a cut point.
# https://github.com/evalplus/evalplus/tree/master/evalplus/data
RELEASES = {
    "HumanEval+": ("HumanEvalPlus", "v0.1.10", "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"),
    "MBPP+": ("MbppPlus", "v0.2.0", "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63"),
}
HF_FILES = {
    "MATH-500": ["test.jsonl"],
    "ProcessBench": [s + ".json" for s in _SOURCES["ProcessBench"].splits],
    "HumanEval+": ["data/test-00000-of-00001-5973903632b82d40.parquet"],
    "MBPP+": ["data/test-00000-of-00001-d5781c9c51e02795.parquet"],
}
# Pin private fields too. A prompt projection alone cannot detect a changed answer.
HF_SHA256 = {
    "HumanEval+-test-00000-of-00001-5973903632b82d40.parquet": "4436f5c03d77c17e0cbc57543b90665b5c1266f55a43992a5ed7922cd34a7558",
    "MATH-500-test.jsonl": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
    "MBPP+-test-00000-of-00001-d5781c9c51e02795.parquet": "dc20030b3788fccf617444edcb34138ef13d7e4fafd17bfcb8c1279dbb12399b",
    "ProcessBench-gsm8k.json": "fb1c59dfd1e83e1c5a48dbe598db27e4bc0b8bc524a09445f2d4b69178f61349",
    "ProcessBench-math.json": "60cb0d7a69cbec98d43cf50855b9b7e7294599c3c9a24bdd031abd18c3b6b136",
    "ProcessBench-olympiadbench.json": "e9d801c9f3c03f949adbfa08e90cb21ad85c0b9224bc5e98326f8215c218aa55",
    "ProcessBench-omnimath.json": "e8d7cf4512c82168dae2fe48b1718069a3002e7910af1d180a27ee0d9948ba47",
}
PREDICATES = {"check_str", "text_match_three", "text_starta_endb"}
UNORDERED = {
    "similar_elements",
    "find_char_long",
    "common_in_nested_lists",
    "extract_singly",
    "larg_nnum",
    "intersection_array",
    "find_dissimilar",
    "Diff",
}


def _private(folder: Path, sources: Path, root: Path) -> None:
    """Reject redirected, shared, overlapping or already published destinations."""
    if folder.is_symlink():
        raise ValueError("redirected holdout")
    folder = folder.resolve()
    for path in (REPO, sources.resolve(), root.resolve()):
        if folder.is_relative_to(path) or path.is_relative_to(folder):
            raise ValueError("holdout must be separate from repository, sources and run")
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    for path in (root, sources, folder):
        if path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o777 != 0o700:
            raise PermissionError("private directories must have mode 0700")
    if any(
        p.is_symlink() or p.name in {"manifest.json", "pool.jsonl", "keys.jsonl", "process.jsonl", "export.json"}
        for p in folder.iterdir()
    ):
        raise ValueError("redirected or already published holdout")


def _fetch(path: Path, url: str, offline: bool, expected: str | None = None) -> Path:
    """All evaluation fields stay under the private holdout. Never use a shared Hub cache."""
    if not path.exists() and not offline:
        response = httpx.get(url, follow_redirects=True, timeout=90)
        if response.status_code != 200 or response.url.scheme != "https":
            raise ValueError(f"download failed for {path.name} (HTTP {response.status_code})")
        with path.open("xb") as f:
            f.write(response.content)
    if path.is_symlink() or path.stat().st_mode & 0o077 or (expected and checksum(path) != expected):
        raise ValueError(f"untrusted snapshot {path.name}")
    return path


def _official(folder: Path, sources: Path, name: str, sha: str, offline: bool, provenance: dict) -> list[dict]:
    """Reproduce the exact public projection before using any private field."""
    import pyarrow.parquet as pq

    spec = _SOURCES[name]
    meta = json.loads((sources / f"{name}.source.json").read_bytes())
    rev = meta["revision"]
    if meta["repo"] != spec.repo or not re.fullmatch("[0-9a-f]{40}", rev) or sha != meta["sha256"]:
        raise ValueError("source identity mismatch")
    rows = []
    for filename in HF_FILES[name]:
        url = f"https://huggingface.co/datasets/{spec.repo}/resolve/{rev}/{filename}"
        local = folder / (name + "-" + Path(filename).name)
        path = _fetch(local, url, offline, HF_SHA256[local.name])
        provenance[path.name] = checksum(path)
        if path.suffix == ".parquet":
            rows.extend(pq.read_table(path).to_pylist())
        elif name == "ProcessBench":
            rows.extend(r | {"subset": path.stem.split("-", 1)[1]} for r in json.loads(path.read_bytes()))
        else:
            rows.extend(prepare_holdout._rows(path))
    fields = {spec.field, "id", "unique_id", "task_id", "subset"}
    projected = "".join(encoded({k: v for k, v in r.items() if k in fields}) + "\n" for r in rows)
    if len(rows) != spec.count or sha256(projected.encode()).hexdigest() != sha or checksum(sources / f"{name}.jsonl") != sha:
        raise ValueError(f"{name} public projection does not match")
    return rows


def _release(folder: Path, name: str, offline: bool, provenance: dict) -> dict:
    package, version, sha = RELEASES[name]
    url = f"https://github.com/evalplus/{package.lower()}_release/releases/download/{version}/{package}.jsonl.gz"
    path = _fetch(folder / f"{package}-{version}.jsonl.gz", url, offline, sha)
    provenance[path.name] = sha
    with gzip.open(path) as f:
        rows = [json.loads(line) for line in f]
    index = {int(r["task_id"].split("/")[-1]): r for r in rows}
    if len(index) != len(rows) or len(rows) != _SOURCES[name].count:
        raise ValueError("invalid release coverage")
    return index


class _Literal(ast.NodeTransformer):
    """The only named constant in the pinned test vectors is math.inf."""

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id == "set":
            return node  # literal_eval permits only set() with no arguments
        if node.id != "inf":
            raise ValueError("nonliteral official input")
        return ast.Constant(math.inf)


def _literal(value: object) -> str:
    """Render infinities as Python numeric literals, never as unresolved names."""
    result = repr(value)
    if "inf" in result and not isinstance(value, str):
        return ast.unparse(_Literal().visit(ast.parse(result, mode="eval")))
    return result


def _identity(args: list, task: str) -> str:
    """Compare serialized release inputs with the typed HF vectors."""
    if task == "Mbpp/124":
        args = [str(float(args[0])), str(complex(args[1]))]
    if task == "Mbpp/252":
        args = [str(complex(args[0]))]
    if task == "Mbpp/115":
        args = [[sorted(v) if v else [] for v in args[0]]]
    return json.dumps(args, sort_keys=True)


def _vectors(row: dict, task: dict) -> tuple[list, list, str]:
    """Partition every pinned HF assertion, preserving order and verifying every distinct base input."""
    tree = ast.parse(row["test"])
    arrays = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in {"inputs", "results"}:
            name = node.targets[0].id
            if name in arrays:
                raise ValueError("duplicate official array")
            arrays[name] = ast.literal_eval(_Literal().visit(node.value))
    helper = ""
    if "results" not in arrays:
        # The official HF programs for large outputs use a reference function.
        # Never run source text in this process, even for official data.
        parts = [
            n
            for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name == "ref_func")
            or (isinstance(n, ast.ImportFrom) and n.module in {"typing", "itertools"})
            or (isinstance(n, ast.Import) and n.names[0].name == "collections")
        ]
        helper = ast.unparse(ast.Module(parts, type_ignores=[]))
        if not any(isinstance(n, ast.FunctionDef) for n in parts):
            raise ValueError("missing official oracle")
        _code_worker._candidate(helper)
    task_id = task["task_id"]
    base = Counter(_identity(v, task_id) for v in task["base_input"])
    first, extra = [], []
    for args, expected in zip(arrays["inputs"], arrays.get("results", [None] * len(arrays["inputs"])), strict=True):
        key = _identity(args, task_id)
        if base[key] > 0:
            first.append((args, expected))
            base[key] -= 1
        else:
            extra.append((args, expected))
    if set(base) - {_identity(a, task_id) for a, _ in first}:
        raise ValueError("missing distinct release base input")
    return first, extra, helper


def _tests(entry: str, inputs: list, expected: list, atol: float, helper: str = "") -> list[str]:
    """Emit standalone assertions using EvalPlus float and special comparison rules."""
    if not entry.isidentifier() or not inputs or not math.isfinite(atol) or atol < 0 or len(inputs) != len(expected):
        raise ValueError("invalid assertion inputs")
    checks = []
    for args, value in zip(inputs, expected, strict=True):
        call = f"{entry}(*{_literal(args)})"
        literal = _literal(value)
        if entry == "find_zero":
            check = f"abs(sum(c*x**i for i,c in enumerate({args[0]!r}))) <= {atol} or x==ref_func(*{_literal(args)})"
        elif helper and "combinations_with_replacement" in helper:
            # Compare a large official list to an iterator, including exact length.
            check = (
                f"isinstance(x,list) and all(a==b for a,b in zip(x,combinations_with_replacement(*{_literal(args)}),strict=True))"
            )
        elif helper:
            check = f"x==ref_func(*{_literal(args)})"
        elif entry in UNORDERED:
            check = f"set(x)==set({value!r})"
        elif entry in PREDICATES:
            check = f"(x if isinstance(x,bool) else x is not None)=={value!r}"
        elif isinstance(value, float) and not math.isfinite(value):
            check = f"x=={literal}"
        elif isinstance(value, (float, complex)):
            check = f"x=={literal} or (isinstance(x,{type(value).__name__}) and abs(x-({value!r}))<={(atol or 1e-6) + 1e-7 * abs(value)!r})"
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, float) for v in value):
            check = (
                f"isinstance(x,{type(value).__name__}) and len(x)=={len(value)} and "
                f"all(abs(a-b)<={atol or 1e-6}+1e-7*abs(b) for a,b in zip(x,{value!r}))"
            )
        else:
            check = f"x=={literal}"
            if entry == "sum_div":
                check += " or x==0"
            if entry == "digit_distance_nums":
                a, b = map(str, args)
                n = max(len(a), len(b))
                check += f" or x=={sum(abs(int(x) - int(y)) for x, y in zip(a.zfill(n), b.zfill(n), strict=True))}"
            if entry == "surface_Area":
                a, b = args
                check += f" or x=={round(a * a + 2 * a * math.hypot(a / 2, b))}"
        checks.append(f"assert (lambda x: {check})({call})")
    if helper:
        checks[0] = helper + "\n" + checks[0]
    if entry == "sum":
        checks[0] = "# entry-point: sum\n" + checks[0]
    return checks


def _process(pid: str, row: dict) -> dict:
    steps, step = row["steps"], row["label"]
    if (
        not isinstance(steps, list)
        or not steps
        or not all(isinstance(x, str) and x.strip() for x in steps)
        or type(step) != int
        or not -1 <= step < len(steps)
    ):
        raise ValueError("invalid process steps or index")
    return {"problem_id": pid, "solution": "\n\n".join(steps), "first_error_step": step}


# One reference constructs an expression from integer operands. Replace its unsafe
# terminal call only, never enable general Python expression evaluation in the sandbox.
_ARITHMETIC = r"""
def bounded_arithmetic(expr):
    import re
    tokens = re.findall(r'\d+|\*\*|//|[-+*]', expr)
    assert ''.join(tokens) == expr and 1 <= len(tokens) <= 63
    for ops in [('**',), ('*','//'), ('+','-')]:
        while any(t in ops for t in tokens):
            indices = [i for i,t in enumerate(tokens) if t in ops]
            i = indices[-1] if '**' in ops else indices[0]
            a, op, b = int(tokens[i-1]), tokens[i], int(tokens[i+1])
            if op == '**':
                assert b >= 0 and (abs(a)<=1 or b*a.bit_length()<=16384)
                v = a**b
            elif op == '*':
                v = a*b
            elif op == '//':
                v = a//b
            else:
                v = a+b if op=='+' else a-b
            tokens[i-1:i+2] = [v]
    assert len(tokens)==1
    return int(tokens[0])
"""


def _code(pid: str, row: dict, task: dict) -> tuple[dict, list[str]]:
    """Bind both release tiers to the HF task ID, public interface and reference body."""
    entry = task["entry_point"]
    body = row.get("code") or row["canonical_solution"]
    if body.strip() != task["canonical_solution"].strip() or entry != row.get("entry_point", entry):
        raise ValueError("canonical mismatch")
    code = body if "code" in row else row["prompt"] + body
    notes = []
    if task["task_id"] == "HumanEval/160":
        last = ast.parse(code).body[-1].body[-1]
        if not (
            isinstance(last, ast.Return)
            and isinstance(last.value, ast.Call)
            and isinstance(last.value.func, ast.Name)
            and last.value.func.id == "eval"
            and len(last.value.args) == 1
            and isinstance(last.value.args[0], ast.Name)
            and last.value.args[0].id == "exp"
            and not last.value.keywords
        ):
            raise ValueError("unexpected expression reference")
        last.value.func.id = "bounded_arithmetic"
        code = "\n".join(code.splitlines()[: last.lineno - 1]) + "\n    " + ast.unparse(last) + "\n" + _ARITHMETIC
        notes.append("bounded integer arithmetic substituted for prohibited dynamic evaluation")
    base, plus, helper = _vectors(row, task)
    if entry == "find_zero" or task["task_id"] == "Mbpp/590":
        _code_worker._candidate(code)
        helper = "def ref_func(*args):\n" + textwrap.indent(code, "    ") + f"\n    return {entry}(*args)"
        notes.append(
            "multiple roots: polynomial residual or exact isolated canonical output"
            if entry == "find_zero"
            else "nested complex result: exact local canonical comparison to avoid libm drift"
        )
    if not plus and task["task_id"] == "Mbpp/793":
        # The HF test_list contains a distinct, directly asserted official case.
        for test in row["test_list"]:
            node = ast.parse(test).body[0]
            if (
                not isinstance(node, ast.Assert)
                or not isinstance(node.test, ast.Compare)
                or not isinstance(node.test.ops[0], ast.Eq)
            ):
                raise TypeError("unexpected supplementary assertion")
            call = node.test.left
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != entry:
                raise ValueError("unexpected supplementary entry")
            args = [ast.literal_eval(arg) for arg in call.args]
            if all(a != args for a, _ in base):
                plus.append((args, ast.literal_eval(node.test.comparators[0])))
        notes.append("empty release plus_input, extra distinct pinned HF test_list case")

    def suite(tier: list) -> list[str]:
        return _tests(entry, [args for args, _ in tier], [value for _, value in tier], task["atol"], helper)

    keys = {"problem_id": pid, "entry_point": entry, "base_tests": suite(base), "plus_tests": suite(plus)}
    # Reference compatibility only. Do not change ordinary candidate limits or reclassify timeouts.
    memory = 1536 if task["task_id"] == "Mbpp/255" else 512
    result = verify_code(code, keys["base_tests"], keys["plus_tests"], timeout=120, memory_mb=memory)
    if result != CodeVerdict.PASS:
        raise ValueError("canonical " + str(result))
    return keys, notes


def export(root: Path, sources: Path, folder: Path, *, offline: bool = False, workers: int = 3) -> None:
    """Check complete coverage before publishing either file. Failures only leave diagnostics."""
    os.umask(0o077)
    _private(folder, sources, root)
    receipt = verify(root, "prepare-data", "benchmark")
    if "data/test.jsonl" not in receipt["files"]:
        raise ValueError("missing sealed test split")
    test = [ProblemRecord.model_validate(r) for r in prepare_holdout._rows(root / "data/test.jsonl")]
    snapshots = prepare_holdout._sources(test)
    public = {p.problem_id: p for p in test}
    provenance = {}
    process, jobs = [], []
    for name, sha in snapshots.items():
        rows = _official(folder, sources, name, sha, offline, provenance)
        split = _release(folder, name, offline, provenance) if name in RELEASES else {}
        for i, r in enumerate(rows):
            uid = r.get("task_id", r.get("unique_id"))
            if name == "ProcessBench":
                uid = f"{r['subset']}:{r['id']}:{i}"
            pid = f"{name}:{uid}"
            if public.pop(pid).prompt != r[_SOURCES[name].field]:
                raise ValueError("mismatched question")
            if name == "ProcessBench":
                process.append(_process(pid, r))
            else:
                jobs.append((pid, r, split.pop(int(str(uid).split("/")[-1])) if name in RELEASES else None))
        if split:
            raise ValueError("unmatched official cases")
    if public:
        raise ValueError("missing held-out inputs")

    def convert(job: tuple) -> tuple:
        pid, r, task = job
        try:
            if task is not None:
                return _code(pid, r, task)
            if not verify_math(r["answer"], r["answer"]):
                raise ValueError("unsupported mathematical key")
            return {"problem_id": pid, "answer": r["answer"]}, []
        except (ArithmeticError, KeyError, TypeError, ValueError, RuntimeError, SyntaxError, TimeoutError) as exc:
            # No private code, answers, or inputs in logs.
            reason = str(exc) if type(exc) == ValueError and re.fullmatch("[a-zA-Z ()_0-9-]+", str(exc)) else type(exc).__name__
            return None, reason[:100]

    keys, issues, notes = [], {}, {}
    with ThreadPoolExecutor(workers) as pool:
        for i, ((pid, _, _), (record, info)) in enumerate(zip(jobs, pool.map(convert, jobs), strict=True), 1):
            if record:
                keys.append(record)
                if info:
                    notes[pid] = info
            else:
                issues[pid] = info
            if i % 100 == 0:
                print(f"checked {i}/{len(jobs)}, failures {len(issues)}", flush=True)
    counts = Counter(r["problem_id"].split(":")[0] for r in keys)
    report = {
        "reference_limits": {"seconds": 120, "memory_mib": 512, "Mbpp/255_memory_mib": 1536},
        "source_revisions": {name: json.loads((sources / f"{name}.source.json").read_bytes())["revision"] for name in snapshots},
        "verified": counts,
        "unmodified_programs": {
            name: counts[name]
            - sum(k.startswith(name + ":") and any("substituted" in note for note in v) for k, v in notes.items())
            for name in RELEASES
        },
        "process": len(process),
        "exceptions": notes,
        "errors": issues,
        "snapshots": snapshots,
        "artifacts": provenance,
        "base": sum(len(k.get("base_tests", [])) for k in keys),
        "plus": sum(len(k.get("plus_tests", [])) for k in keys),
    }
    if issues:
        (folder / f"failed-{time.time_ns()}.json").write_text(encoded(report) + "\n")
        raise ValueError(f"{len(issues)} keys failed, see private diagnostics")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        for file, records in (("keys.jsonl", keys), ("process.jsonl", process)):
            with (stage / file).open("w", encoding="utf-8") as out:
                for record in records:
                    out.write(encoded(record) + "\n")
        prepare_holdout._check_keys(stage, test)
        report["files"] = {file.name: checksum(file) for file in stage.iterdir()}
        (stage / "export.json").write_text(encoded(report) + "\n")
        for file in ("keys.jsonl", "process.jsonl", "export.json"):
            os.link(stage / file, folder / file)
    prepare_holdout._check_keys(folder, test)
    print("Verified", dict(counts), "ProcessBench", len(process), "documented exceptions", len(notes), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run-dir", "sources-dir", "holdout"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    a = parser.parse_args()
    export(a.run_dir, a.sources_dir, a.holdout, offline=a.offline, workers=a.workers)


if __name__ == "__main__":
    main()
