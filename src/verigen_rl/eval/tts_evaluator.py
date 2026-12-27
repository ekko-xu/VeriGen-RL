"""Frozen, nested K-prefix selection. Gold labels are read only after selection."""

import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from verigen_rl.data._ledger import digest
from verigen_rl.utils.seal import seal
from verigen_rl.verifiers import extract_answer, verify_math

KS = (1, 2, 4, 8, 16)


def _check(row: dict) -> float | None:
    gold = {"PASS": (1, False), "EASY_FAIL": (0, False), "HARD_FAIL": (0, True), "TIMEOUT": (None, False)}
    if "verdict" in row and gold.get(row["verdict"]) != (row["label"], row.get("hard", False)):
        raise ValueError("inconsistent candidate verdict")
    if row["domain"] not in {"math", "code"} or (row.get("verdict") != "TIMEOUT" and row["label"] not in (0, 1)):
        raise ValueError("expected math/code and binary gold")
    p = row["p"]
    if p is not None and (type(p) not in (float, int) or not 0 <= p <= 1):
        raise ValueError("invalid probability; use None for format failures")
    return p


@lru_cache(maxsize=1024)
def _classes(solutions: tuple[str, ...]) -> tuple[int, ...]:
    """Compare to the earliest representative. Unparseable answers are singletons."""
    reps, groups = {}, []
    equal = lru_cache(maxsize=128)(verify_math)
    for i, text in enumerate(solutions):
        match = i
        if value := extract_answer(text):
            try:
                match = next((j for j, other in reps.items() if equal(value, other)), i)
                reps.setdefault(match, value)
            except TimeoutError:
                match = i  # Unresolved comparison is a singleton, independent of the gold verdict.
        groups.append(match)
    return tuple(groups)


def _pick(prob: list, groups: tuple[int, ...]) -> dict[str, list[int]]:
    """Break ties by draw order. If no scores are available, fall back to slot zero."""
    valid = [i for i, p in enumerate(prob) if p is not None]
    ranked = sorted(valid, key=prob.__getitem__, reverse=True)
    first = ranked[:1] or [0]
    picks = {"first": [0], "bon": first, "weighted": first}
    if groups:
        picks["majority"] = [max(groups, key=groups.count)]
        if valid:
            sums = {}
            for i in valid:
                g = groups[i]
                sums[g] = sums.get(g, Decimal(0)) + Decimal(str(prob[i]))
            winner = max(sums, key=sums.get)
            picks["weighted"] = [next(i for i in ranked if groups[i] == winner)]
    elif len(prob) >= 2:
        picks["top2"] = ranked[:2] or [0]
    return picks


def _pools(rows: list[dict]) -> dict:
    pools = {}
    for row in rows:
        pools.setdefault(row["problem_id"], []).append(row)
    if not pools:
        raise ValueError("empty pool")
    for pool in pools.values():
        if len(pool) != 16 or len({r["candidate_id"] for r in pool}) != 16:
            raise ValueError("expected exactly 16 distinct candidate IDs per problem")
        if len({(r["domain"], r["kind"], r["prompt"]) for r in pool}) != 1:
            raise ValueError("inconsistent problem identity")
        if any(r.get("slot", i) != i for i, r in enumerate(pool)):
            raise ValueError("unexpected draw order")
    return pools


def _record(pools: dict, groups: dict) -> dict:
    """Bind ordered candidate identities and contents, excluding labels and predictions."""
    if not isinstance(groups, dict) or groups.keys() != {pid for pid, p in pools.items() if p[0]["domain"] == "math"}:
        raise ValueError("misaligned math problems")
    for g in groups.values():
        if type(g) is not list or len(g) != 16 or any(type(j) is not int or not 0 <= j <= i or g[j] != j for i, j in enumerate(g)):
            raise ValueError("invalid math representative")
    fields = ("problem_id", "domain", "kind", "prompt", "candidate_id", "solution")
    inputs = digest([[r[k] for k in fields] for pool in pools.values() for r in pool])
    return {"algorithm": "first-representative-v1", "input_sha256": inputs, "groups": groups, "groups_sha256": digest(groups)}


def freeze_math_classes(path: Path, rows: list[dict], workers: int = 2, *, expected: str | None = None) -> dict:
    """Publish once. A frozen replay must already exist and match the original file byte for byte."""
    pools = _pools(rows)
    if expected is None and not path.exists():
        jobs = {pid: tuple(r["solution"] for r in pool) for pid, pool in pools.items() if pool[0]["domain"] == "math"}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            groups = dict(zip(jobs, map(list, executor.map(_classes, jobs.values())), strict=True))
        seal(path, _record(pools, groups))
    raw = path.read_bytes()
    if expected is not None and sha256(raw).hexdigest() != expected:
        raise ValueError("changed math classes")
    table = json.loads(raw)
    if not isinstance(table, dict) or table != _record(pools, table.get("groups")):
        raise ValueError("misaligned math classes")
    return table


def tts_evaluate(rows: list[dict], math_classes: dict | None = None) -> list[dict]:
    """Each question has 16 ordered candidates. Pass@1 is the uniform one-draw expectation."""
    pools = _pools(rows)
    if math_classes is not None and math_classes != _record(pools, math_classes.get("groups")):
        raise ValueError("misaligned math classes")
    result = []
    for pid, pool in pools.items():
        domain, probs = pool[0]["domain"], [_check(row) for row in pool]
        groups = ()
        if domain == "math":
            groups = (
                tuple(math_classes["groups"][pid]) if math_classes is not None else _classes(tuple(r["solution"] for r in pool))
            )
        for k in KS:
            support = sum(p is not None for p in probs[:k])
            selected = _pick(probs[:k], groups[:k])
            selected_ids = {method: [pool[j]["candidate_id"] for j in ids] for method, ids in selected.items()}
            scores = {method: int(any(pool[j]["label"] == 1 for j in ids)) for method, ids in selected.items()}
            timeouts = {method: sum(pool[j]["label"] is None for j in ids) for method, ids in selected.items()}
            identity = {"problem_id": pid, "domain": domain, "kind": pool[0]["kind"], "k": k}
            flags = {"fallback": support == 0, "top2_fallback": "top2" in selected and support < 2}
            hits = {"pass1": sum(r["label"] == 1 for r in pool) / 16, "majority": None, "top2": None, **scores}
            result.append(identity | flags | hits | {"selected": selected_ids, "timeout_selections": timeouts})
    return result
