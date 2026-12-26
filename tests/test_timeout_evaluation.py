"""Retain ungraded slots through selection, audits and the paired report."""

import importlib
import json
from pathlib import Path

import pytest

from verigen_rl.data import AnswerKey, build_dataset
from verigen_rl.data.candidate_pool import grade_solution
from verigen_rl.eval import causal_audits, report_builder
from verigen_rl.eval.tts_evaluator import KS, tts_evaluate
from verigen_rl.stats.metrics import metrics
from verigen_rl.verifiers import CodeVerdict, VerifierError


@pytest.fixture
def evaluation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("evaluate_pool")


def setup_run(root):
    data = root / "data"
    build_dataset(data, fixture=True)
    (root / "run_manifest.json").write_bytes((data / "run_manifest.json").read_bytes())
    (data / "pool_config.json").write_text(json.dumps({"held_out": ["fixture-ood"]}))


def test_limits_forwarded_and_dynamic_evaluation_still_rejected(monkeypatch):
    key = AnswerKey(base_tests=("assert f() == 1",), plus_tests=("assert f() == 1",))
    assert grade_solution("code", key, "def f(): return eval('1')", 1) == CodeVerdict.EASY_FAIL
    calls = []

    def check(code, base, plus, **kwargs):
        calls.append(kwargs)
        return CodeVerdict.TIMEOUT

    monkeypatch.setattr("verigen_rl.data.candidate_pool.verify_code", check)
    assert grade_solution("code", key, "while True: pass", 2, memory_mb=384) == CodeVerdict.TIMEOUT
    assert causal_audits.regrade("code", "while True: pass", key) is None
    assert calls == [{"timeout": 2, "memory_mb": 384}, {"timeout": 30, "memory_mb": 2048}]


def test_grade_pool_real_infinite_loop_stable_on_resume(tmp_path, evaluation, monkeypatch):
    setup_run(tmp_path)
    original = evaluation.fixture_inputs

    def infinite(test):
        keys, pool, pb = original(test)
        pool[32] = type(pool[32])(**(pool[32].model_dump() | {"solution": "while True: pass"}))
        return keys, pool, pb

    def grade(domain, key, solution, **limits):
        if domain == "code":
            assert limits == {"timeout": 30, "memory_mb": 2048}
        else:
            assert limits == {"timeout": 3}
        if solution == "while True: pass":
            return grade_solution(domain, key, solution, 0.2, memory_mb=limits["memory_mb"])
        return grade_solution(domain, key, solution, **limits)

    monkeypatch.setattr(evaluation, "fixture_inputs", infinite)
    monkeypatch.setattr(evaluation, "grade_solution", grade)
    rows, keys, _ = evaluation.grade_pool(tmp_path, None)
    assert len(rows) == 64
    (timeout,) = [r for r in rows if r["verdict"] == "TIMEOUT"]
    assert timeout["label"] is None and not timeout["hard"] and timeout["slot"] == 0
    assert timeout["solution"] == "while True: pass"
    coverage = json.loads((tmp_path / "eval-all/pool_grading.json").read_bytes())
    assert coverage["by_domain"]["code"] == {"total_count": 32, "timeout_count": 1, "graded_count": 31}
    assert coverage["by_dataset"]["synthetic-code"] == coverage["by_domain"]["code"]
    assert coverage["by_dataset"]["synthetic-math"]["timeout_count"] == 0
    assert coverage["graded_count"] == 63 and coverage["timeout_count"] == 1
    monkeypatch.setattr(evaluation, "grade_solution", lambda *a, **kw: pytest.fail("already frozen"))
    assert evaluation.grade_pool(tmp_path, None)[0] == rows
    assert not causal_audits.run_audits([timeout | {"p": 0.75}], lambda *_: pytest.fail("no gold"), None, keys)


def test_infrastructure_errors_are_never_timeouts(tmp_path, evaluation, monkeypatch):
    setup_run(tmp_path)

    def broken(*args, **kwargs):
        raise VerifierError("isolation unavailable")

    monkeypatch.setattr(evaluation, "grade_solution", broken)
    with pytest.raises(VerifierError):
        evaluation.grade_pool(tmp_path, None)
    assert not (tmp_path / "eval-all/pool_grading.json").exists()


def predictions(all_timeout=False):
    rows = []
    for pid in ("a", "b"):
        for i in range(16):
            timeout = all_timeout or (pid, i) in {("a", 0), ("a", 1), ("b", 3)}
            rows.append(
                {
                    "problem_id": pid,
                    "candidate_id": f"{pid}-{i}",
                    "prompt": pid,
                    "solution": str(i),
                    "kind": "synthetic-code",
                    "domain": "code",
                    "slot": i,
                    "p": 1.0 if timeout else 0.75,
                    "verdict": "TIMEOUT" if timeout else "PASS" if i == 2 else "HARD_FAIL",
                    "label": None if timeout else int(i == 2),
                    "hard": not timeout and i != 2,
                }
            )
    return rows


def test_timeout_never_changes_selection_or_prefix_and_counts_for_solver():
    pool = predictions()[:16]
    result = tts_evaluate(pool)
    assert [r["k"] for r in result] == list(KS)
    assert all(r["selected"]["bon"] == ["a-0"] and r["bon"] == 0 and r["pass1"] == 1 / 16 for r in result)
    assert all(r["timeout_selections"]["bon"] == 1 and not r["fallback"] for r in result)
    assert result[-1]["timeout_selections"]["top2"] == 2 and not result[-1]["top2"]
    pool[1]["p"] = 0.5
    assert tts_evaluate(pool)[-1]["top2"] == 1
    for r in pool:
        r["p"] = None
    assert all(r["fallback"] and r["timeout_selections"]["bon"] == 1 for r in tts_evaluate(pool))
    for r in pool:
        r.update(label=1, verdict="PASS", hard=False, p=1 if r["slot"] < 2 else 0.75)
    assert [r["selected"] for r in result] == [r["selected"] for r in tts_evaluate(pool)]


@pytest.mark.parametrize("change", [{"hard": True}, {"label": 0}, {"label": 1}, {"verdict": "other"}])
def test_inconsistent_timeout_is_not_silently_excluded(change):
    pool = predictions()[:16]
    pool[0].update(change)
    with pytest.raises(ValueError):
        tts_evaluate(pool)


@pytest.mark.parametrize("all_timeout", [False, True])
def test_report_filters_only_binary_metrics_and_preserves_slot_zero(tmp_path, monkeypatch, all_timeout):
    setup_run(tmp_path)
    pred = predictions(all_timeout)
    audit = [r | {"stress_p": 0.25, "flipped": None, "revised": None} for r in pred[::16] if r["label"] is not None]
    curves = tts_evaluate(pred)
    arms = {
        arm: {"predictions": pred, "audits": audit, "curves": curves, "process": [], "dynamics": []} for arm in report_builder.ARMS
    }
    monkeypatch.setattr(report_builder, "_load", lambda *_: arms)
    out = tmp_path / "diagnostic"
    stats = report_builder.build_report(tmp_path, out)
    md = (out / "report.md").read_text()
    assert "BoN 选中超时" in md and "timeouts" in md and report_builder.SMOKE in md
    assert stats["pool_grading"]["timeout_count"] == (32 if all_timeout else 3)
    assert ("synthetic-code | 0/32 | 32" if all_timeout else "synthetic-code | 29/32 | 3") in md
    for arm in stats["arms"].values():
        assert arm["tts"][16]["bon"]["timeout_selections"] == 2
        assert arm["tts"][16]["bon"]["estimate"] == 0
        assert arm["n"] == (0 if all_timeout else 29)
        assert arm["audit"]["n"] == (0 if all_timeout else 1)
        if all_timeout:
            assert not arm["metrics"] and not stats["paired"]
        else:
            graded = [r for r in pred if r["label"] is not None]
            assert arm["metrics"] == metrics(*[[r[k] for r in graded] for k in ("label", "p", "hard")])
            assert stats["paired"]["base"]["slot0"]["n"] == 1
            assert stats["paired"]["base"]["brier"]["clusters"] == 2


def test_math_comparison_deadline_does_not_remove_a_slot(monkeypatch):
    def timeout(*args):
        raise TimeoutError

    monkeypatch.setattr("verigen_rl.eval.tts_evaluator.verify_math", timeout)
    rows = [r | {"domain": "math", "solution": str(i + 173)} for i, r in enumerate(predictions()[:16])]
    result = tts_evaluate(rows)[-1]
    assert result["selected"]["majority"] == ["a-0"]
    assert result["majority"] == 0 and result["timeout_selections"]["majority"] == 1


def test_draw_order_cannot_change_after_a_timeout():
    rows = predictions()[:16]
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError, match="draw order"):
        tts_evaluate(rows)
