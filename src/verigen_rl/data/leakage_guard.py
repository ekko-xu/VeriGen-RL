"""Deterministic, exhaustive cross-split auditing without revealing held-out text."""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

from verigen_rl.schemas import ProblemRecord

_SPLITS = ("train", "validation", "test")
_THRESHOLD = 0.80
_HELD_OUT = {"math500", "humanevalplus", "mbppplus", "processbench"}
_WORDS = re.compile(r"[\u3400-\u9fff]|[^\s\u3400-\u9fff]+")
type Pool = Sequence[ProblemRecord]
type Match = tuple[ProblemRecord, ProblemRecord, tuple[str, ...]]


def normalize_text(text: str) -> str:
    """Normalize a copy, preserving digits, operators and punctuation."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def prompt_sha256(text: str) -> str:
    """Fingerprint the normalized text independently of its source and ID."""
    return sha256(normalize_text(text).encode()).hexdigest()


def char_5grams(text: str) -> set[str]:
    """Deduplicate consecutive five-character windows of normalized text."""
    return {text[i : i + 5] for i in range(len(text) - 4)}


def jaccard(left: set[str], right: set[str]) -> float:
    """Compute set Jaccard. Two absent windows require review, not a zero score."""
    common = len(left & right)
    union = len(left) + len(right) - common
    if not union:
        raise ValueError("no 5-grams available for comparison")
    return common / union


class _Features:
    """Index keys are candidate filters. Only verified predicates count as matches."""

    def __init__(self, row: ProblemRecord) -> None:
        self.row = row
        text = normalize_text(row.prompt)
        self.exact = sha256(text.encode()).hexdigest()
        self.grams = char_5grams(text)
        self.words = tuple(_WORDS.findall(text))

    def keys(self, frequency: Counter[str]) -> Iterator[tuple]:
        yield "problem_id", self.row.problem_id
        yield "family_id", self.row.family_id
        yield "exact", self.exact
        # J >= 4/5 implies at most floor(n/5) unmatched grams in each set.
        # The first shared gram in a common ordering must be in both prefixes.
        ordered = sorted(self.grams, key=lambda g: (frequency[g], g))
        for gram in ordered[: len(ordered) // 5 + 1]:
            yield "gram", gram
        # At most k substitutions leave at least one of k+1 blocks unchanged.
        n = len(self.words)
        if n >= 10:
            blocks = n // 10 + 1
            for i in range(blocks):
                yield "word", n, i, self.words[n * i // blocks : n * (i + 1) // blocks]

    def reasons(self, other: "_Features") -> tuple[str, ...]:
        reasons = []
        if self.row.problem_id == other.row.problem_id:
            reasons.append("problem_id")
        if self.row.family_id == other.row.family_id:
            reasons.append("family_id")
        if self.exact == other.exact:
            reasons.append("exact")
        elif self.grams and other.grams and jaccard(self.grams, other.grams) >= _THRESHOLD:
            reasons.append("near")
        elif len(self.words) == len(other.words) >= 10:
            differences = sum(a != b for a, b in zip(self.words, other.words, strict=True))
            if differences * 10 <= len(self.words):
                reasons.append("word_edit")
        return tuple(reasons)


def _cross(left: Pool, right: Pool) -> Iterator[Match]:
    """Index only the smaller pool. The shared rare-first order prunes common boilerplate."""
    swapped = len(left) > len(right)
    small, large = (right, left) if swapped else (left, right)
    indexed = [_Features(row) for row in small]
    frequency = Counter(g for item in indexed for g in item.grams)
    postings = defaultdict(list)
    for i, item in enumerate(indexed):
        for key in item.keys(frequency):
            postings[key].append(i)
    for row in large:
        probe = _Features(row)
        hits = {i for key in probe.keys(frequency) for i in postings.get(key, ())}
        for i in sorted(hits):
            a, b = (probe, indexed[i]) if swapped else (indexed[i], probe)
            if reasons := a.reasons(b):
                yield a.row, b.row, reasons


def find_overlaps(train: Pool, val: Pool, test: Pool) -> Iterator[Match]:
    """For isolated manual review only. This iterator includes protected records."""
    for left, right in combinations((train, val, test), 2):
        yield from _cross(left, right)


def _identity(train: Pool, val: Pool, test: Pool) -> dict:
    hashes = {}
    for name, rows in zip(_SPLITS, (train, val, test), strict=True):
        digest = sha256()
        for row in rows:
            digest.update((row.model_dump_json() + "\n").encode())
        hashes[name] = digest.hexdigest()
    identity = {
        "input_sha256": hashes,
        "guard_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "normalization": f"NFKC-casefold-whitespace-v1/{unicodedata.unidata_version}",
        "ngram": 5,
        "threshold": _THRESHOLD,
        "word_edit_max_ratio": 0.10,
    }
    identity["fingerprint"] = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return identity


def split_fingerprint(train: Pool, val: Pool, test: Pool) -> str:
    """Bind ordered JSONL inputs, implementation and normalization version."""
    return _identity(train, val, test)["fingerprint"]


def _publish(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        tmp = Path(file.name)
        json.dump(report, file, sort_keys=True, indent=2)
        file.write("\n")
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def assert_zero_leakage(
    train: Pool, val: Pool, test: Pool, audit_path: Path = Path("split_audit.json")
) -> dict:
    """Atomically replace the receipt, including on overlap, and block any unresolved pool."""
    try:
        # Revalidate even frozen rows: model_copy(update=...) skips Pydantic validation.
        train, val, test = (
            tuple(ProblemRecord.model_validate(row) for row in rows) for rows in (train, val, test)
        )
    except (ValueError, TypeError):
        _publish(
            Path(audit_path), {"status": "blocked", "unresolved": 1, "issues": {"invalid_row": 1}}
        )
        raise ValueError("split leakage audit blocked: invalid_row") from None
    pools = dict(zip(_SPLITS, (train, val, test), strict=True))
    issues = Counter()
    for name, rows in pools.items():
        if not rows:
            issues["empty_split"] += 1
        ids = set()
        for row in rows:
            if row.problem_id in ids:
                issues["duplicate_id"] += 1
            ids.add(row.problem_id)
            if row.split != name:
                issues["wrong_split"] += 1
            source = normalize_text(row.dataset.rsplit("/", 1)[-1]).replace("+", "plus")
            if name != "test" and re.sub(r"[-_ ]", "", source) in _HELD_OUT:
                issues["reserved_source"] += 1
            if len(normalize_text(row.prompt)) < 5:
                issues["short_text"] += 1

    matrix = {}
    blocked = set()
    matches = Counter(dict.fromkeys(("exact", "near", "word_edit", "family_id", "problem_id"), 0))
    overlap = 0
    for a, b in combinations(_SPLITS, 2):
        count = 0
        for earlier, _, reasons in _cross(pools[a], pools[b]):
            count += 1
            matches.update(reasons)
            blocked.add(sha256(earlier.family_id.encode()).hexdigest())
        matrix[f"{a}:{b}"] = {"pairs": len(pools[a]) * len(pools[b]), "overlap": count}
        overlap += count

    report = {
        **_identity(train, val, test),
        "status": "blocked" if overlap or issues else "passed",
        "counts": {s: len(rows) for s, rows in pools.items()},
        "sources": {s: Counter(r.dataset for r in rows) for s, rows in pools.items()},
        "matrix": matrix,
        "overlap": overlap,
        "matches": matches,
        "blocked_family_sha256": sorted(blocked),
        "issues": issues,
        "unresolved": issues.total(),
    }
    _publish(Path(audit_path), report)
    if overlap or issues:
        raise ValueError(f"split leakage audit blocked: overlap={overlap}, issues={dict(issues)}")
    return report
