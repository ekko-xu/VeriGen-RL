"""Selection fixtures have independent scores, answers and outcomes."""

import pytest

from verigen_rl.eval.tts_evaluator import KS, tts_evaluate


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
