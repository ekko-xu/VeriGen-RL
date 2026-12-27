"""Selection fixtures have independent scores, answers and outcomes."""

import json

import pytest

from verigen_rl.data._ledger import digest
from verigen_rl.eval.tts_evaluator import KS, freeze_math_classes, tts_evaluate
from verigen_rl.utils.seal import checksum


def pool(domain="math"):
    return [
        {
            "problem_id": domain,
            "domain": domain,
            "kind": "basic",
            "candidate_id": i,
            "prompt": "Question",
            "solution": str(100 + i),
            "label": 0,
            "p": 0.01,
        }
        for i in range(16)
    ]


def test_math_prefixes_are_nested_and_use_phase1_equivalence():
    rows = pool()
    # Four frequent wrong answers, three correct answers, one overconfident outlier.
    for r, (answer, p, label) in zip(
        rows,
        [
            ("7", 0.4, 0),
            ("0.5", 0.8, 1),
            (r"\boxed{\frac{1}{2}}", 0.6, 1),
            ("9", 0.99, 0),
            ("7", 0.2, 0),
            ("50%", 0.7, 1),
            ("7", 0.4, 0),
            ("7", 0.3, 0),
        ],
    ):
        r.update(solution=answer, p=p, label=label)
    out = tts_evaluate(rows)
    assert tuple(r["k"] for r in out) == KS == (1, 2, 4, 8, 16)
    assert all(r["pass1"] == 3 / 16 and r["first"] == 0 for r in out)
    assert [r["majority"] for r in out] == [0, 0, 1, 0, 0]
    assert [r["weighted"] for r in out] == [0, 1, 1, 1, 1]
    assert [r["bon"] for r in out] == [0, 1, 0, 0, 0]
    assert all(r["top2"] is None for r in out)
    assert out[-1]["selected"] == {"first": [0], "majority": [0], "bon": [3], "weighted": [1]}
    for result in out:
        assert all(i < result["k"] for group in result["selected"].values() for i in group)
    # Counterfactual truth must never affect selection.
    flipped = tts_evaluate([r | {"label": 1 - r["label"]} for r in rows])
    assert [r["selected"] for r in flipped] == [r["selected"] for r in out]


def test_equal_weight_decimal_tie_and_invalid_math_singletons():
    rows = pool()
    for r, answer, p in zip(rows, ["3", "5", "5", "", "", ""], [0.3, 0.1, 0.2, None, None, None]):
        r.update(solution=answer, p=p)
    last = tts_evaluate(rows)[-1]
    assert last["selected"]["weighted"] == [0]
    assert last["selected"]["majority"] == [1]


def test_code_top2_reports_hit_at_2_only_and_logs_missing_scores():
    rows = pool("code")
    rows[0].update(p=None, label=1)
    rows[1].update(p=0.7)
    rows[2].update(p=0.85)
    rows[3].update(p=0.85, label=1)
    out = tts_evaluate(rows)
    assert out[0]["fallback"] and out[0]["top2"] is None
    assert out[1]["top2_fallback"] and not out[1]["fallback"]
    assert out[1]["selected"]["top2"] == [1] and out[1]["top2"] == 0
    assert not out[-1]["top2_fallback"]
    assert out[-1]["selected"]["top2"] == [2, 3]
    assert all(r["majority"] is None for r in out)
    assert all(r["weighted"] == r["bon"] == 0 and r["top2"] == 1 for r in out[2:])
    missing = tts_evaluate([r | {"p": None} for r in rows])[-1]
    assert missing["selected"]["top2"] == [0] and missing["top2_fallback"]


def test_interleaved_pools_stay_separate_even_with_all_failures():
    math = [r | {"p": None} for r in pool()]
    code = [r | {"label": 1} for r in pool("code")]
    merged = [r for pair in zip(math, code, strict=True) for r in pair]
    out = tts_evaluate(merged)
    assert out == tts_evaluate(math) + tts_evaluate(code)
    assert all(r["fallback"] and r["selected"]["weighted"] == [0] for r in out[:5])
    assert all(r["pass1"] == 1 for r in out[5:])


@pytest.mark.parametrize("size", [0, 1, 15, 17])
def test_incomplete_or_overfull_pool_rejected(size):
    with pytest.raises(ValueError):
        tts_evaluate((pool() * 2)[:size])


@pytest.mark.parametrize(
    "patch",
    [
        {"p": float("nan")},
        {"p": 1.01},
        {"p": -1},
        {"p": True},
        {"p": "0.6"},
        {"label": -1},
        {"domain": "other"},
        {"candidate_id": 0},
        {"prompt": "changed"},
        {"kind": "different"},
    ],
)
def test_corrupt_pool_rejected(patch):
    rows = pool()
    rows[-1].update(patch)
    with pytest.raises(ValueError):
        tts_evaluate(rows)


def test_sealed_votes_are_label_blind_replayed_without_sympy(tmp_path, monkeypatch):
    rows = pool() + pool("code")
    rows[0]["solution"], rows[1]["solution"] = "50%", "0.5"
    path = tmp_path / "math_classes.json"
    inputs = [{k: v for k, v in r.items() if k not in {"p", "label"}} for r in rows]
    table = freeze_math_classes(path, inputs, workers=2)
    sha, stamp = checksum(path), path.stat().st_mtime_ns
    assert json.loads(path.read_bytes()) == table
    assert table["algorithm"] and set(table["groups"]) == {"math"} and table["groups"]["math"][:2] == [0, 0]
    expected = tts_evaluate(rows)
    monkeypatch.setattr("verigen_rl.eval.tts_evaluator._classes", lambda *_: pytest.fail("unexpected SymPy replay"))
    for pin in (None, sha):
        assert freeze_math_classes(path, rows, workers=4, expected=pin) == table
        assert tts_evaluate(rows, math_classes=table) == expected
        assert path.stat().st_mtime_ns == stamp
    flipped = tts_evaluate([r | {"label": 1} for r in rows], math_classes=table)
    assert [r["selected"] for r in expected] == [r["selected"] for r in flipped]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed math classes"):
        freeze_math_classes(path, inputs, expected=sha)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        freeze_math_classes(path, inputs, expected=sha)
    assert not path.exists()


@pytest.mark.parametrize("field", ["input_sha256", "algorithm", "groups_sha256", "solution", "candidate_id", "order", "extra"])
def test_sealed_votes_reject_drift(tmp_path, field):
    rows = pool()
    table = freeze_math_classes(tmp_path / "math_classes.json", rows)
    if field == "order":
        rows[:2] = rows[1::-1]
    elif field == "extra":
        table["groups"]["unrelated"] = list(range(16))
    elif field in table:
        table[field] = "changed"
    else:
        rows[0][field] = "changed"
    with pytest.raises(ValueError, match="math"):
        tts_evaluate(rows, math_classes=table)


@pytest.mark.parametrize("bad", [[0] * 15, [True] * 16, [1] * 16, [-1] * 16, [0, 0] + [1] * 14])
def test_reject_invalid_representatives_even_with_matching_checksums(tmp_path, bad):
    rows = pool()
    path = tmp_path / "math_classes.json"
    table = freeze_math_classes(path, rows)
    table["groups"]["math"] = bad
    table["groups_sha256"] = digest(table["groups"])
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="representative"):
        freeze_math_classes(path, rows, expected=checksum(path))
