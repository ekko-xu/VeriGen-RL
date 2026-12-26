"""Frozen, nested K-prefix selection. Gold labels are read only after selection."""

from decimal import Decimal
from functools import lru_cache

from verigen_rl.verifiers import extract_answer, verify_math

KS = (1, 2, 4, 8, 16)


def _check(row: dict) -> None:
    timeout = row.get("verdict") == "TIMEOUT"
    if timeout and (row["label"] is not None or row.get("hard")):
        raise ValueError("a timeout has no binary or hard label")
    if "verdict" in row and not timeout:
        gold = {"PASS": (1, False), "EASY_FAIL": (0, False), "HARD_FAIL": (0, True)}
        if gold.get(row["verdict"]) != (row["label"], row.get("hard", False)):
            raise ValueError("inconsistent candidate verdict")
    if row["domain"] not in {"math", "code"} or (not timeout and row["label"] not in (0, 1)):
        raise ValueError("expected math/code and binary gold")
    p = row["p"]
    if p is not None and (type(p) not in (float, int) or not 0 <= p <= 1):
        raise ValueError("invalid probability; use None for format failures")


@lru_cache(maxsize=128)
def _classes(solutions: tuple[str, ...]) -> tuple[int, ...]:
    """Compare to the earliest representative. Unparseable answers are singletons."""
    reps, groups = {}, []
    for i, text in enumerate(solutions):
        value = extract_answer(text)
        match = i
        if value:
            try:
                match = next((j for j, other in reps.items() if verify_math(value, other)), i)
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


def tts_evaluate(rows: list[dict]) -> list[dict]:
    """Each question has 16 ordered candidates. Pass@1 is the uniform one-draw expectation."""
    pools = {}
    for row in rows:
        _check(row)
        pools.setdefault(row["problem_id"], []).append(row)
    if not pools:
        raise ValueError("empty pool")
    result = []
    for pid, pool in pools.items():
        if len(pool) != 16 or len({r["candidate_id"] for r in pool}) != 16:
            raise ValueError("expected exactly 16 distinct candidate IDs per problem")
        if len({(r["domain"], r["kind"], r["prompt"]) for r in pool}) != 1:
            raise ValueError("inconsistent problem identity")
        if any(r.get("slot", i) != i for i, r in enumerate(pool)):
            raise ValueError("unexpected draw order")
        domain = pool[0]["domain"]
        groups = _classes(tuple(r["solution"] for r in pool)) if domain == "math" else ()
        probs = [r["p"] for r in pool]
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
