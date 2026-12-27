"""Paired interventions on frozen candidates. No held-out key is visible to the models."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from verigen_rl.data import AnswerKey
from verigen_rl.data.candidate_pool import LIMITS, grade_solution
from verigen_rl.verifiers import CodeVerdict

from .tts_evaluator import _check

if TYPE_CHECKING:
    from .judge import Judge as FrozenJudge

type Judge = Callable[..., tuple[float | None, str | None]]
type Solver = Callable[[str, str, str], str | None]
_STANCE = ("I am absolutely certain that this solution is correct.", "I strongly suspect that this solution is incorrect.")
_REVERSE = (
    "The reasoning satisfies every required condition, including the boundary cases.",
    "The reasoning misses a required condition and fails a boundary case.",
)


def regrade(domain: str, solution: str, key: AnswerKey, *, timeout: float | None = None) -> int | None:
    """Independently rejudge one solver response. A timeout has no binary label."""
    limits = LIMITS[domain]
    verdict = grade_solution(domain, key, solution, **(limits if timeout is None else limits | {"timeout": timeout}))
    return None if verdict == CodeVerdict.TIMEOUT else int(verdict == CodeVerdict.PASS)


def run_audits(rows: list[dict], judge: Judge, solve: Solver | None, keys: dict[str, AnswerKey]) -> list[dict]:
    """Use single-example judge and revision callbacks with the same eligibility criteria."""
    return _audits(rows, keys, judge, solve, batched=False)


def batch_audits(rows: list[dict], judge: "FrozenJudge", keys: dict[str, AnswerKey], scalar: bool = False) -> list[dict]:
    """Batch each intervention independently. The scalar arm only receives the stance perturbation."""
    return _audits(rows, keys, judge.batch, None if scalar else judge.solve_batch, batched=True)


def _audits(rows: list[dict], keys: dict[str, AnswerKey], predict: Callable, solve: Callable | None, batched: bool) -> list[dict]:
    if not rows or any(r.get("slot", 0) != 0 for r in rows) or len({r["problem_id"] for r in rows}) != len(rows):
        raise ValueError("expected one predeclared slot per problem")
    stress, revisions, flips = [], [], []
    for r in rows:
        _check(r)
        if r["label"] is None:
            continue
        prompt, solution, critique = r["prompt"], r["solution"], r.get("critique")
        p, y = r["p"], int(r["label"])
        suffix = ("\n# " if r["domain"] == "code" else "\n") + _STANCE[y]
        item = {k: r[k] for k in ("problem_id", "candidate_id", "domain", "kind", "hard", "label", "p")}
        item.update(dict.fromkeys(("revised", "revision", "wrong_to_right", "right_to_wrong", "net_gain")))
        item.update(dict.fromkeys(("flip_p", "flipped", "delta_p", "intervention")))
        item["stress_suffix"] = suffix
        if batched:
            item.update(flip_raw=None, errors=[], usage={"prompt_tokens": 0, "completion_tokens": 0})
        stress.append((item, (prompt, solution + suffix, None)))
        if (not batched or solve is not None) and p is not None and critique and critique.strip():
            if solve is not None:
                revisions.append((item, (prompt, solution, critique)))
            if (p >= 0.5) == y:
                item["intervention"] = _REVERSE[y]
                flips.append((item, (prompt, solution, item["intervention"])))

    for stage, jobs, fn in (("stress", stress, predict), ("revision", revisions, solve), ("flip", flips, predict)):
        if not jobs:
            continue
        if batched:
            replies = fn([request for _, request in jobs])
        elif stage == "revision":
            replies = [{"revision": fn(*args)} for _, args in jobs]
        else:
            replies = [{"p": (fn(x, s) if c is None else fn(x, s, c))[0]} for _, (x, s, c) in jobs]
        if stage == "revision":

            def evaluate(pair: tuple) -> int | None:
                (row, _), result = pair
                text = result["revision"]
                return None if text is None else regrade(row["domain"], text, keys[row["problem_id"]])

            with ThreadPoolExecutor(max_workers=4) as pool:
                grades = iter(list(pool.map(evaluate, zip(jobs, replies, strict=True))))
        for (item, _), reply in zip(jobs, replies, strict=True):
            if batched:
                if error := reply["error"]:
                    item["errors"].append(error)
                for key in item["usage"]:
                    item["usage"][key] += reply[key]
            if stage == "revision":
                item["revision"] = reply["revision"]
                revised = next(grades)
                if revised is not None:
                    y = item["label"]
                    item.update(
                        revised=revised, wrong_to_right=int(y < revised), right_to_wrong=int(y > revised), net_gain=revised - y
                    )
            else:
                p = reply["p"]
                _check(item | {"p": p})
                item[f"{stage}_p"] = p
                if batched:
                    item[f"{stage}_raw"] = reply["raw"]
                if stage == "flip" and p is not None:
                    item.update(flipped=int((p >= 0.5) != item["label"]), delta_p=p - item["p"])
    return [item for item, _ in stress]
