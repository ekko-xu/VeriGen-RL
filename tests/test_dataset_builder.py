"""Synthetic source snapshots and mocked HF transport. No benchmark data is read."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from verigen_rl.data import dataset_builder as builder
from verigen_rl.data.dataset_builder import AnswerKey, build_dataset
from verigen_rl.schemas import ProblemRecord


def _mbpp(index: int, text: str) -> dict:
    return {
        "task_id": index,
        "text": text,
        "test_list": ["assert fn(2)==2", "assert fn(3)==3", "assert fn(-2)==2"],
        "test_setup_code": "import math",
        "challenge_test_list": [],
        "code": "def fn(x): return abs(x)",
    }


@pytest.fixture
def sources(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict]]:
    rows = {
        "GSM8K": [
            {"question": "How many unbroken cups are left?", "answer": "work #### 17"},
            {"question": "Find the total train fare in yen.", "answer": "private #### 45"},
            {"question": "What distance did the swan fly?", "answer": "#### 10"},
        ],
        "MATH": [
            {"problem": "Compute this missing polygon angle.", "solution": r"private \boxed{4}"},
            {"problem": "Count the prime factors of a square.", "solution": r"\boxed{2}"},
        ],
        "MBPP": [
            _mbpp(801, "Reflect a point across the origin."),
            _mbpp(802, "Build a case-sensitive word counter."),
            _mbpp(803, "Split a sentence by its punctuation."),
        ],
        "MATH-500": [{"problem": "Determine the exact logarithm.", "solution": "not public"}],
        "ProcessBench": [
            {"id": 1, "problem": "How heavy is the sculpture?", "label": -1, "steps": ["secret"]},
            {"id": 1, "problem": "How heavy is the sculpture?", "label": 0, "steps": ["other"]},
        ],
        "HumanEval+": [{"prompt": "Find the second smallest decimal.", "test": "secret"}],
        "MBPP+": [{"prompt": "Return three translated characters.", "task_id": "Mbpp/102"}],
    }
    for name, spec in builder._SOURCES.items():
        monkeypatch.setitem(builder._SOURCES, name, spec._replace(count=len(rows[name])))
    return rows


def _cache(root: Path, sources: dict[str, list[dict]]) -> Path:
    cache = root / "private"
    cache.mkdir(exist_ok=True)
    for name, rows in sources.items():
        (cache / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return cache


def test_native_snapshots_keep_answers_private(
    tmp_path: Path, sources: dict[str, list[dict]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "datasets", None)
    cache, out = _cache(tmp_path, sources), tmp_path / "public"
    bundle = build_dataset(out, cache_dir=cache, seed=27)
    assert bundle == build_dataset(out, cache_dir=cache, seed=27)
    for pool in (bundle.train, bundle.val):
        assert {item.dataset for item in pool} == {"GSM8K", "MATH", "MBPP"}
    assert len(bundle.train) + len(bundle.val) == len(bundle.keys) == 8
    assert len(bundle.test) == 5
    assert set(bundle.keys).isdisjoint(p.problem_id for p in bundle.test)
    assert bundle.keys["GSM8K:0"].answer == "17"
    assert bundle.keys["MATH:0"].answer == r"private \boxed{4}"
    assert bundle.keys["MBPP:801"] == AnswerKey(
        base_tests=("import math", "assert fn(2)==2", "assert fn(3)==3"),
        plus_tests=("import math", "assert fn(-2)==2"),
        entry_point="fn",
        reference_code="def fn(x): return abs(x)",
    )
    audit = json.loads((out / "split_audit.json").read_bytes())
    for split, records in (("train", bundle.train), ("val", bundle.val), ("test", bundle.test)):
        raw = (out / f"{split}.jsonl").read_bytes()
        assert tuple(ProblemRecord.model_validate_json(row) for row in raw.splitlines()) == records
        assert not any(x in raw for x in (b"private", b"not public", b"secret", b"assert fn"))
        assert (
            sha256(raw).hexdigest()
            == audit["input_sha256"][{"val": "validation"}.get(split, split)]
        )
    assert audit["overlap"] == 0


def test_explicit_challenge_suite_and_callable_validation() -> None:
    row = _mbpp(1, "Synthetic interface")
    row["challenge_test_list"] = ["assert fn(0)==0"]
    key = builder._key("MBPP", row)
    assert len(key.base_tests) == 4 and key.plus_tests[-1] == "assert fn(0)==0"
    with pytest.raises(ValueError, match="identifier"):
        AnswerKey(entry_point="run()")
    with pytest.raises(ValueError, match="two nonempty"):
        builder._key("MBPP", row | {"test_list": [], "challenge_test_list": []})


def test_shared_family_is_never_split(tmp_path: Path, sources: dict[str, list[dict]]) -> None:
    for row in sources["GSM8K"][:2]:
        row["family_id"] = "manual-family"
    bundle = build_dataset(tmp_path / "out", cache_dir=_cache(tmp_path, sources))
    splits = {p.split for p in bundle.train + bundle.val if p.family_id == "manual-family"}
    assert len(splits) == 1


@pytest.mark.parametrize("kind", ["exact", "family"])
def test_overlap_stops_publication_until_reviewed(
    tmp_path: Path, sources: dict[str, list[dict]], kind: str
) -> None:
    if kind == "exact":
        sources["GSM8K"][0]["question"] = sources["MATH-500"][0]["problem"]
    else:
        sources["MBPP+"][0]["task_id"] = "Mbpp/801"
    cache, out = _cache(tmp_path, sources), tmp_path / "out"
    with pytest.raises(ValueError, match="overlap"):
        build_dataset(out, cache_dir=cache)
    assert not (out / "train.jsonl").exists()
    report = json.loads((out / "split_audit.json").read_bytes())
    blocked = frozenset(report["blocked_family_sha256"])
    assert len(blocked) == report["overlap"] == 1
    clean = build_dataset(out, cache_dir=cache, exclude_families=blocked)
    assert len(clean.keys) == 7 and len(clean.test) == 5
    assert json.loads((out / "excluded_families.json").read_bytes()) == sorted(blocked)


def test_invalid_or_missing_inputs_never_relax_audit(
    tmp_path: Path, sources: dict[str, list[dict]]
) -> None:
    out = tmp_path / "out"
    cache = _cache(tmp_path, sources)
    with pytest.raises(ValueError, match="unknown exclusion"):
        build_dataset(out, cache_dir=cache, exclude_families=frozenset({"nonexistent"}))
    with pytest.raises(ValueError, match="private cache"):
        build_dataset(out, cache_dir=out)
    with pytest.raises(ValueError, match="val_fraction"):
        build_dataset(out, cache_dir=cache, val_fraction=0)
    path = cache / "ProcessBench.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="ProcessBench"):
        build_dataset(out, cache_dir=cache)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        build_dataset(out, cache_dir=cache)
    assert not out.exists()


def test_hf_streaming_is_pinned_cached_and_sanitized(
    tmp_path: Path, sources: dict[str, list[dict]], monkeypatch: pytest.MonkeyPatch
) -> None:
    by_repo = {src.repo: name for name, src in builder._SOURCES.items()}
    calls = []
    sources["ProcessBench"] *= 2
    pb = builder._SOURCES["ProcessBench"]
    monkeypatch.setitem(builder._SOURCES, "ProcessBench", pb._replace(count=4))

    def fake_load(repo, config, *, split, revision, streaming):
        name = by_repo[repo]
        spec = builder._SOURCES[name]
        assert config == spec.config and split in spec.splits
        assert revision == "fixed" and streaming is True
        calls.append((name, split))
        return sources[name][:1] if name == "ProcessBench" else sources[name]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake_load))
    hub = SimpleNamespace(dataset_info=lambda _: SimpleNamespace(sha="fixed"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    out, cache = tmp_path / "out", tmp_path / "cache"
    first = build_dataset(out, cache_dir=cache, offline=False)
    assert len(calls) == 10
    assert first == build_dataset(out, cache_dir=cache)
    assert len(calls) == 10
    pb_cache = cache / "ProcessBench.jsonl"
    assert "secret" not in pb_cache.read_text() and '"label"' not in pb_cache.read_text()
    pb_cache.write_text(pb_cache.read_text() + " ")
    with pytest.raises(ValueError, match="snapshot identity mismatch"):
        build_dataset(out, cache_dir=cache)


def test_fixture_is_audited_and_repeatable(tmp_path: Path) -> None:
    bundle = build_dataset(tmp_path, fixture=True)
    assert len(bundle.train + bundle.val + bundle.test) == 24
    assert bundle == build_dataset(tmp_path, fixture=True)
    assert json.loads((tmp_path / "split_audit.json").read_bytes())["overlap"] == 0
    assert json.loads((tmp_path / "run_manifest.json").read_bytes())["mode"] == "synthetic_smoke"
