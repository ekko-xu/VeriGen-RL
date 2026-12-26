"""Build audited public splits. Raw training sources live only in the private cache."""

import ast
import json
import keyword
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

from verigen_rl.schemas import ProblemRecord

from ._ledger import publish
from .leakage_guard import assert_zero_leakage, prompt_sha256


@dataclass(frozen=True)
class AnswerKey:
    """Private train/dev grading input. Only the public callable name may be prompted."""

    answer: str | None = None
    base_tests: tuple[str, ...] = ()
    plus_tests: tuple[str, ...] = ()
    entry_point: str | None = None
    reference_code: str | None = None

    def __post_init__(self) -> None:
        name = self.entry_point
        if name is not None and (
            not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name)
        ):
            raise ValueError("expected a Python function identifier")


@dataclass(frozen=True)
class DatasetBundle:
    """The public records can be published separately from the private answer keys."""

    train: tuple[ProblemRecord, ...]
    val: tuple[ProblemRecord, ...]
    test: tuple[ProblemRecord, ...]
    keys: dict[str, AnswerKey]


class _Source(NamedTuple):
    repo: str
    config: str
    splits: tuple[str, ...]
    field: str
    count: int


_PB = ("gsm8k", "math", "olympiadbench", "omnimath")
_SOURCES = {
    "GSM8K": _Source("openai/gsm8k", "main", ("train",), "question", 7473),
    "MATH": _Source("SevenAIGmbH/MATH-lighteval", "default", ("train",), "problem", 7500),
    "MBPP": _Source("google-research-datasets/mbpp", "full", ("train",), "text", 374),
    "MATH-500": _Source("HuggingFaceH4/MATH-500", "default", ("test",), "problem", 500),
    "ProcessBench": _Source("Qwen/ProcessBench", "default", _PB, "problem", 3400),
    "HumanEval+": _Source("evalplus/humanevalplus", "default", ("test",), "prompt", 164),
    "MBPP+": _Source("evalplus/mbppplus", "default", ("test",), "prompt", 378),
}
_TRAIN = {"GSM8K", "MATH", "MBPP"}


def _fetch(name: str, spec: _Source, revision: str) -> Iterator[str]:
    """Only fetch named splits. Never cache answers for a held-out source."""
    from datasets import load_dataset

    count = 0
    for split in spec.splits:
        rows = load_dataset(spec.repo, spec.config, split=split, revision=revision, streaming=True)
        for row in rows:
            if name not in _TRAIN:
                fields = {spec.field, "task_id", "id", "unique_id"}
                row = {key: value for key, value in row.items() if key in fields}
                if name == "ProcessBench":
                    row["subset"] = split
            yield json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)
            count += 1
    if count != spec.count:
        raise ValueError(f"{name}: received {count}, expected {spec.count} source rows")


def _source_rows(cache: Path, name: str, spec: _Source, offline: bool) -> tuple[list[dict], str]:
    """Open a raw JSONL snapshot. Offline mode never imports a Hub client."""
    path = cache / f"{name}.jsonl"
    metadata = path.with_suffix(".source.json")
    if not path.exists() and not offline:
        from huggingface_hub import dataset_info

        revision = dataset_info(spec.repo).sha
        if not revision:
            raise ValueError(f"{name}: missing dataset revision")
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        publish(path, _fetch(name, spec, revision))
        identity = {
            "repo": spec.repo,
            "revision": revision,
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
        publish(metadata, [json.dumps(identity, sort_keys=True)])
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if metadata.exists():
        identity = json.loads(metadata.read_text(encoding="utf-8"))
        if identity["sha256"] != digest or identity["repo"] != spec.repo:
            raise ValueError(f"{name}: snapshot identity mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != spec.count:
        raise ValueError(f"{name}: expected {spec.count} source rows, got {len(rows)}")
    return rows, digest


def _key(name: str, row: dict) -> AnswerKey:
    if name != "MBPP":
        answer = row["answer"].rsplit("####", 1)[-1] if name == "GSM8K" else row["solution"]
        if not answer.strip():
            raise ValueError(f"{name}: empty reference")
        return AnswerKey(answer=answer.strip())
    if not isinstance(row["test_list"], list) or not isinstance(
        row.get("challenge_test_list") or [], list
    ):
        raise TypeError("MBPP tests must be lists")
    tests = tuple(row["test_list"])
    extra = tuple(row.get("challenge_test_list") or ())
    if not extra:
        tests, extra = tests[:-1], tests[-1:]  # train-only proxy, never EvalPlus
    if not tests or not extra or not all(isinstance(t, str) and t.strip() for t in tests + extra):
        raise ValueError("MBPP needs two nonempty assertion tiers")
    entry = row.get("entry_point")
    if not entry:
        # Use the public interface name only, never the reference body or assertion arguments.
        functions = {
            m.name for m in ast.parse(row.get("code", "")).body if isinstance(m, ast.FunctionDef)
        }
        calls = [
            n.func.id
            for n in ast.walk(ast.parse(tests[0]))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        ]
        entry = (
            next((f for f in calls if f in functions), None)
            if functions
            else next(iter(calls), None)
        )
    setup = (row["test_setup_code"],) if (row.get("test_setup_code") or "").strip() else ()
    return AnswerKey(
        base_tests=setup + tests,
        plus_tests=setup + extra,
        entry_point=entry,
        reference_code=row.get("code"),
    )


def _standard(
    cache: Path, offline: bool, val_fraction: float, seed: int, exclude: frozenset[str]
) -> DatasetBundle:
    staged, test, keys = [], [], {}
    excluded = set()
    val_families = set()
    for name, spec in _SOURCES.items():
        rows, revision = _source_rows(cache, name, spec, offline)
        families = set()
        for index, row in enumerate(rows):
            if "split" in row and row["split"] not in spec.splits:
                raise ValueError(f"{name}: unexpected source split")
            text = row[spec.field]
            uid = row.get("task_id", row.get("id", row.get("unique_id", index)))
            if name == "ProcessBench":
                uid = f"{row.get('subset', 'merged')}:{uid}:{index}"
            pid = f"{name}:{uid}"
            family = row.get("family_id") or prompt_sha256(text)
            if name in {"MBPP", "MBPP+"}:
                if row.get("task_id") is None:
                    raise ValueError(f"{name}: missing task_id, cannot check family")
                family = f"mbpp:{int(str(row['task_id']).split('/')[-1])}"
            held = name not in _TRAIN
            if not held and (
                hit := exclude.intersection((family, sha256(family.encode()).hexdigest()))
            ):
                excluded.update(hit)
                continue
            item = ProblemRecord(
                problem_id=pid,
                family_id=family,
                prompt=text,
                dataset=name,
                revision=revision,
                split="test" if held else "train",
                domain="code" if name in {"MBPP", "MBPP+", "HumanEval+"} else "math",
            )
            if held:
                test.append(item)
            else:
                families.add(family)
                staged.append(item)
                try:
                    keys[pid] = _key(name, row)
                except (SyntaxError, ValueError, KeyError, TypeError) as exc:
                    raise ValueError(
                        f"invalid private reference for {pid}, family={family}"
                    ) from exc
        if name in _TRAIN:
            if len(families) < 2:
                raise ValueError(f"{name}: at least two usable families required")
            order = sorted(families, key=lambda f: sha256(f"{seed}:{f}".encode()).digest())
            n_val = min(len(order) - 1, max(1, round(len(order) * val_fraction)))
            val_families.update(order[:n_val])
    if exclude - excluded:
        raise ValueError("unknown exclusion or attempt to remove a test-only family")
    train = tuple(r for r in staged if r.family_id not in val_families)
    val = tuple(
        ProblemRecord.model_validate(r.model_dump() | {"split": "validation"})
        for r in staged
        if r.family_id in val_families
    )
    return DatasetBundle(train, val, tuple(test), keys)


def build_dataset(
    output_dir: Path,
    *,
    fixture: bool = False,
    cache_dir: Path | None = None,
    offline: bool = True,
    val_fraction: float = 0.1,
    seed: int = 0,
    exclude_families: frozenset[str] = frozenset(),
) -> DatasetBundle:
    """Build, audit and publish public JSONL. Resolve reviewed train-side exclusions explicitly.

    The private cache contains one native <dataset>.jsonl per source, merging
    ProcessBench's four splits. Pass offline=False only to populate missing snapshots.
    """
    from ._ledger import ensure_manifest

    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must lie in (0, 1)")
    output = Path(output_dir)
    if fixture:
        from .fixture import fixture_bundle

        if exclude_families:
            raise ValueError("the fixed fixture cannot be filtered")
        bundle = fixture_bundle()
    else:
        cache = Path(cache_dir) if cache_dir else Path.home() / ".cache/verigen-rl"
        if cache.resolve().is_relative_to(output.resolve()):
            raise ValueError("private cache must be outside the public output directory")
        bundle = _standard(cache, offline, val_fraction, seed, exclude_families)
    if set(bundle.keys) != {p.problem_id for p in bundle.train + bundle.val}:
        raise ValueError("private keys must cover exactly the development pools")
    output.mkdir(parents=True, exist_ok=True)
    audit = assert_zero_leakage(
        bundle.train, bundle.val, bundle.test, audit_path=output / "split_audit.json"
    )
    ensure_manifest(output, audit["fingerprint"], seed=seed)
    for split, rows in (("train", bundle.train), ("val", bundle.val), ("test", bundle.test)):
        publish(output / f"{split}.jsonl", (r.model_dump_json() for r in rows))
    publish(output / "excluded_families.json", [json.dumps(sorted(exclude_families))])
    return bundle
