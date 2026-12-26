"""Synthetic assertions and metadata only. No cached questions, hub or inference calls."""

import ast
import importlib
import json
from pathlib import Path

import pytest

from verigen_rl.data._ledger import encoded
from verigen_rl.schemas import ProblemRecord
from verigen_rl.utils.seal import checksum
from verigen_rl.verifiers import verify_code


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("export_holdout_keys")


def example():
    body = "def double(x): return x*2"
    row = {"prompt": "Return twice the input", "code": body, "test": "inputs = [[-7], [2], [9]]\nresults = [-14,4,18]"}
    task = {
        "task_id": "toy/0",
        "entry_point": "double",
        "canonical_solution": body,
        "base_input": [[2]],
        "plus_input": [[-7], [9]],
        "atol": 0,
    }
    return row, task


def test_matching_hf_assertions_and_private_schema(exporter, tmp_path):
    row, task = example()
    key, notes = exporter._code("c", row, task)
    assert not notes and key["entry_point"] == "double"
    assert [len(key[k]) for k in ("base_tests", "plus_tests")] == [1, 2]
    for assertion in key["base_tests"] + key["plus_tests"]:
        assert isinstance(ast.parse(assertion).body[0], ast.Assert)
    assert verify_code("def double(x): return 4", key["base_tests"], key["plus_tests"]) == "HARD_FAIL"
    process = exporter._process("p", {"steps": ["start", "then finish"], "label": 1})
    assert process == {"problem_id": "p", "solution": "start\n\nthen finish", "first_error_step": 1}
    (tmp_path / "process.jsonl").write_text(encoded(process) + "\n")
    math = {"problem_id": "m", "answer": r"\frac{3}{4}"}
    (tmp_path / "keys.jsonl").write_text(encoded(math) + "\n" + encoded(key) + "\n")
    test = [
        ProblemRecord(
            dataset=name, problem_id=k, family_id=k, prompt="Example only.", revision="f" * 64, domain=domain, split="test"
        )
        for k, name, domain in [("m", "MATH-500", "math"), ("c", "HumanEval+", "code"), ("p", "ProcessBench", "math")]
    ]
    assert set(exporter.prepare_holdout._check_keys(tmp_path, test)) == {"c", "m"}
    (tmp_path / "keys.jsonl").write_text(encoded(math | {"answer": "1/0"}) + "\n" + encoded(key) + "\n")
    with pytest.raises(ValueError, match="unsupported"):
        exporter.prepare_holdout._check_keys(tmp_path, test)


@pytest.mark.parametrize("label,steps", [(1, ["first"]), (-2, ["first"]), (True, ["first"]), (-1, []), (0, [""]), (0, "bad")])
def test_process_validation(exporter, label, steps):
    with pytest.raises(ValueError, match="process"):
        exporter._process("x", {"steps": steps, "label": label})


@pytest.mark.parametrize(
    "expected,good,bad",
    [
        (1.0, 1.00001, 1.1),
        ([2.5], [2.50001], [2.6]),
        ((5.5,), (5.50001,), (5.6,)),
        (float("inf"), float("inf"), 9.0),
        (set(), set(), {1}),
    ],
)
def test_tolerance_and_literals(exporter, expected, good, bad):
    checks = exporter._tests("f", [[2]], [expected], 0.0001)
    assert verify_code("def f(x):return " + exporter._literal(good), checks, checks) == "PASS"
    assert verify_code("def f(x):return " + exporter._literal(bad), checks, checks) == "EASY_FAIL"


def test_official_helpers_and_empty_set(exporter):
    r, t = example()
    r["test"] = "def ref_func(x): return x+x\ninputs=[[2],[3]]"
    key, _ = exporter._code("t", r, t)
    assert "def ref_func" in key["plus_tests"][0]
    r["test"] = "inputs=[[2],[3]]\nresults=[set(),{1}]"
    assert exporter._vectors(r, t)[0] == [([2], set())]


@pytest.mark.parametrize("case", ["missing", "duplicate", "mismatch", "untrusted", "empty", "wrong", "bad_callable"])
def test_incomplete_or_untrusted_vectors_never_pass(exporter, case, tmp_path):
    row, task = example()
    marker = tmp_path / "forbidden"
    if case == "missing":
        task["base_input"] = [[11]]
    if case == "duplicate":
        row["test"] += "\ninputs=[[2]]"
    if case == "mismatch":
        row["code"] += "\n# changed"
    if case == "untrusted":
        row["test"] = f"inputs=[[open({str(marker)!r},'w')]]\nresults=[0]"
    if case == "empty":
        row["test"] = "inputs=[[2]]\nresults=[4]"
    if case == "wrong":
        row["test"] = row["test"].replace("-14", "-13")
    if case == "bad_callable":
        task["entry_point"] = "do()"
    with pytest.raises(ValueError):
        exporter._code("t", row, task)
    assert not marker.exists()


def test_absolute_guards_and_no_overwrite(exporter, tmp_path):
    root, sources, folder = (tmp_path / k for k in ("run", "cache", "keys"))
    for path in (root, sources):
        path.mkdir(mode=0o700)
    for path in (root, root / "holdout", sources / "nested", tmp_path, exporter.REPO / "forbidden"):
        with pytest.raises(ValueError):
            exporter._private(path, sources, root)
    folder.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError):
        exporter._private(folder, sources, root)
    folder.unlink()
    exporter._private(folder, sources, root)
    assert folder.stat().st_mode & 0o777 == 0o700
    folder.chmod(0o755)
    with pytest.raises(PermissionError):
        exporter._private(folder, sources, root)
    folder.chmod(0o700)
    (folder / "keys.jsonl").write_text("original")
    with pytest.raises(ValueError):
        exporter._private(folder, sources, root)
    assert (folder / "keys.jsonl").read_text() == "original"


def test_offline_checks_pinned_answer_and_projection(exporter, tmp_path, monkeypatch):
    folder, sources = tmp_path / "private", tmp_path / "sources"
    folder.mkdir(mode=0o700)
    sources.mkdir(mode=0o700)
    name = "MATH-500"
    row = {"problem": "What is four plus two?", "unique_id": "toy"}
    path = folder / "MATH-500-test.jsonl"
    path.write_text(encoded(row | {"answer": "6"}) + "\n")
    path.chmod(0o600)
    public = sources / "MATH-500.jsonl"
    public.write_text(encoded(row) + "\n")
    spec = exporter._SOURCES[name]
    meta = {"repo": spec.repo, "revision": "e" * 40, "sha256": checksum(public)}
    public.with_suffix(".source.json").write_text(json.dumps(meta))
    monkeypatch.setitem(exporter.HF_SHA256, path.name, checksum(path))
    monkeypatch.setitem(exporter._SOURCES, name, spec._replace(count=1))
    assert exporter._official(folder, sources, name, checksum(public), True, {}) == [row | {"answer": "6"}]
    path.write_text(encoded(row | {"answer": "7"}) + "\n")
    with pytest.raises(ValueError, match="untrusted"):
        exporter._official(folder, sources, name, checksum(public), True, {})
    assert json.loads(public.read_bytes()) == row


def test_exporter_rejects_unsealed_runs_without_fetching(exporter, tmp_path):
    root, sources, folder = (tmp_path / k for k in ("run", "sources", "keys"))
    for p in (root, sources):
        p.mkdir(mode=0o700)
    with pytest.raises(FileNotFoundError):
        exporter.export(root, sources, folder, offline=True)
    assert not list(folder.iterdir())
