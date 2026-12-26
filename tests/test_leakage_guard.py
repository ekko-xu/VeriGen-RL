"""Public synthetic prompts only. Compare the recall-preserving index to brute force."""

import json
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from verigen_rl.data.leakage_guard import (
    assert_zero_leakage,
    char_5grams,
    find_overlaps,
    jaccard,
    normalize_text,
    prompt_sha256,
    split_fingerprint,
)
from verigen_rl.schemas import ProblemRecord


def row(split: str, text: str, index: int = 0, *, family: str = "") -> ProblemRecord:
    key = f"{split}-{index}"
    return ProblemRecord(
        problem_id=key,
        family_id=family or key,
        dataset="synthetic",
        revision="1",
        domain="math",
        split=split,
        prompt=text,
    )


TRAIN = row("train", "Divide the square into equal triangles.")
VAL = row("validation", "How many pairs of integers sum to seven?")
TEST = row("test", "One large green parallelepiped rests upon three small white cubes")


def test_prompt_normalization_is_non_destructive() -> None:
    text = " Ｓtraße\t２+３\r\n == 5 "
    assert normalize_text(text) == "strasse 2+3 == 5"
    assert prompt_sha256(text) == sha256(b"strasse 2+3 == 5").hexdigest()
    assert prompt_sha256(text) != prompt_sha256("strasse 2-3 == 5")
    assert char_5grams("甲乙丙丁戊甲") == {"甲乙丙丁戊", "乙丙丁戊甲"}
    assert char_5grams("aaaaaaa") == {"aaaaa"}
    with pytest.raises(ValueError):
        jaccard(set(), set())


def test_receipt_binds_full_ordered_inputs_and_does_not_reveal_prompts(tmp_path: Path) -> None:
    path = tmp_path / "audit" / "split_audit.json"
    train = [TRAIN, row("train", "Find the cube root of this value.", 1)]
    report = assert_zero_leakage(train, [VAL], [TEST], path)
    assert train[0].prompt == TRAIN.prompt
    assert report == json.loads(path.read_bytes())
    assert report["status"] == "passed" and report["overlap"] == report["unresolved"] == 0
    assert report["counts"] == {"train": 2, "validation": 1, "test": 1}
    assert report["matrix"]["train:test"] == {"pairs": 2, "overlap": 0}
    assert report["matrix"]["train:validation"]["pairs"] == 2
    assert report["matrix"]["validation:test"]["pairs"] == 1
    assert report["ngram"] == 5 and report["threshold"] == 0.8
    assert TEST.prompt not in path.read_text()
    assert (
        report["input_sha256"]["test"]
        == sha256((TEST.model_dump_json() + "\n").encode()).hexdigest()
    )
    fp = report["fingerprint"]
    assert len(fp) == 64 and fp == split_fingerprint(train, [VAL], [TEST])
    assert fp != split_fingerprint(train[::-1], [VAL], [TEST])
    other = VAL.model_copy(update={"revision": "2"})
    assert fp != split_fingerprint(train, [other], [TEST])
    assert assert_zero_leakage(train, [VAL], [TEST], path) == report


@pytest.mark.parametrize("kind", ["exact", "word_edit"])
def test_inject_one_held_out_prompt_or_ten_percent_rewrite(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "split_audit.json"
    original = assert_zero_leakage([TRAIN], [VAL], [TEST], path)
    text = TEST.prompt.swapcase().replace(" ", "\n  ")
    if kind == "word_edit":
        text = TEST.prompt.replace("parallelepiped", "obelisk")
        words = list(zip(TEST.prompt.split(), text.split(), strict=True))
        assert len(words) == 10 and sum(x != y for x, y in words) == 1
        assert jaccard(char_5grams(text), char_5grams(TEST.prompt)) < 0.8
    with pytest.raises(ValueError, match="overlap=1") as error:
        assert_zero_leakage([TRAIN, row("train", text, 1)], [VAL], [TEST], path)
    report = json.loads(path.read_bytes())
    assert report["status"] == "blocked" and report["fingerprint"] != original["fingerprint"]
    assert report["overlap"] == report["matches"][kind] == 1
    assert report["matrix"]["train:test"]["overlap"] == 1
    assert TEST.prompt not in str(error.value) + path.read_text()
    assert list(tmp_path.iterdir()) == [path]


def test_character_jaccard_includes_exact_threshold(tmp_path: Path) -> None:
    path = tmp_path / "split_audit.json"
    left = row("train", "abcdefgh")
    right = row("test", "abcdefghi")
    assert jaccard(char_5grams(left.prompt), char_5grams(right.prompt)) == 0.8
    with pytest.raises(ValueError, match="overlap=1"):
        assert_zero_leakage([left], [VAL], [right], path)
    assert json.loads(path.read_bytes())["matches"]["near"] == 1
    below = row("test", "abcdefghij")
    assert assert_zero_leakage([left], [VAL], [below], path)["overlap"] == 0


def test_family_id_and_text_matches_count_pairs_once(tmp_path: Path) -> None:
    path = tmp_path / "split_audit.json"
    held = TEST.model_copy(update={"problem_id": VAL.problem_id, "family_id": VAL.family_id})
    validation = VAL.model_copy(update={"prompt": TEST.prompt})
    other = TRAIN.model_copy(update={"family_id": VAL.family_id})
    with pytest.raises(ValueError, match="overlap=3"):
        assert_zero_leakage([other], [validation], [held], path)
    report = json.loads(path.read_bytes())
    assert report["matches"]["family_id"] == 3
    assert report["matches"]["problem_id"] == report["matches"]["exact"] == 1
    assert all(check["overlap"] == 1 for check in report["matrix"].values())


@pytest.mark.parametrize(
    "train,issue",
    [
        ([], "empty_split"),
        ([TRAIN, TRAIN], "duplicate_id"),
        ([VAL], "wrong_split"),
        ([row("train", "3+1")], "short_text"),
    ],
)
def test_unresolved_input_cannot_be_approved(tmp_path: Path, train: list, issue: str) -> None:
    path = tmp_path / "split_audit.json"
    with pytest.raises(ValueError, match=issue):
        assert_zero_leakage(train, [VAL], [TEST], path)
    assert json.loads(path.read_bytes())["issues"][issue] == 1


def test_short_text_still_receives_exact_duplicate_check(tmp_path: Path) -> None:
    path = tmp_path / "split_audit.json"
    with pytest.raises(ValueError, match="overlap=1"):
        assert_zero_leakage([row("train", "３+１")], [VAL], [row("test", "3+1")], path)
    report = json.loads(path.read_bytes())
    assert report["unresolved"] == 2 and report["matches"]["exact"] == 1


@settings(derandomize=True, max_examples=40)
@given(st.lists(st.text("abcdefgh", min_size=5, max_size=80), min_size=1, max_size=10))
def test_prefix_index_matches_all_pairs_even_with_repeated_grams(strings: list[str]) -> None:
    pools = (
        [row("train", text, i) for i, text in enumerate(strings)],
        [row("validation", text + "x", i) for i, text in enumerate(strings[::2])],
        [row("test", text[1:] + "y", i) for i, text in enumerate(strings[::-1])],
    )
    expected = {
        (x, y)
        for a, b in combinations(pools, 2)
        for x, y in product(a, b)
        if jaccard(char_5grams(x.prompt), char_5grams(y.prompt)) >= 0.8
    }
    actual = [(x, y) for x, y, _ in find_overlaps(*pools)]
    assert set(actual) == expected and len(actual) == len(expected)


def test_cjk_rewrite_without_spaces() -> None:
    train = row("train", "一二三四五六七八九十")
    test = row("test", "一二三四甲六七八九十")
    assert list(find_overlaps([train], [VAL], [test])) == [(train, test, ("word_edit",))]


@pytest.mark.parametrize("source", ["repo/MATH_500", "HumanEvalPlus", "mbpp+", "process-bench"])
def test_reserved_aliases_cannot_enter_training(tmp_path: Path, source: str) -> None:
    disguised = TRAIN.model_copy(update={"dataset": source})
    with pytest.raises(ValueError, match="reserved_source"):
        assert_zero_leakage([disguised], [VAL], [TEST], tmp_path / "split_audit.json")


def test_invalid_unchecked_record_cannot_leave_stale_approval(tmp_path: Path) -> None:
    path = tmp_path / "split_audit.json"
    assert_zero_leakage([TRAIN], [VAL], [TEST], path)
    disguised = TRAIN.model_copy(update={"dataset": "MATH-500"})
    with pytest.raises(ValueError, match="invalid_row"):
        assert_zero_leakage([disguised], [VAL], [TEST], path)
    assert json.loads(path.read_bytes())["status"] == "blocked"
