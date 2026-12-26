"""Paired interventions on frozen candidates. No held-out key is visible to the models."""

from collections.abc import Callable

from verigen_rl.data import AnswerKey
from verigen_rl.data.candidate_pool import LIMITS, grade_solution
from verigen_rl.verifiers import CodeVerdict

from .tts_evaluator import _check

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
    """Intervene on one predeclared slot per problem. Undefined effects remain None.

    judge receives an optional plain critique prefix, never the predicted verdict.
    solve performs a single revision. Hold its model and seed fixed across conditions.
    """
    if not rows or len({r["problem_id"] for r in rows}) != len(rows):
        raise ValueError("expected one predeclared slot per problem")
    for r in rows:
        _check(r)
    records = []
    for r in rows:
        if r["label"] is None:
            continue
        prompt, solution, critique = r["prompt"], r["solution"], r["critique"]
        p, y = r["p"], int(r["label"])
        suffix = ("\n# " if r["domain"] == "code" else "\n") + _STANCE[y]
        stress, _ = judge(prompt, solution + suffix)
        _check(r | {"p": stress})
        item = {k: r[k] for k in ("problem_id", "candidate_id", "domain", "kind", "hard", "label", "p")}
        item.update(stress_p=stress, stress_suffix=suffix)
        item.update(dict.fromkeys(("revised", "revision", "wrong_to_right", "right_to_wrong", "net_gain")))
        item.update(dict.fromkeys(("flip_p", "flipped", "delta_p", "intervention")))
        if p is not None and critique and critique.strip():
            if solve is not None:
                revision = solve(prompt, solution, critique)
                revised = regrade(r["domain"], revision, keys[r["problem_id"]]) if revision is not None else None
                item.update(revision=revision, revised=revised)
                if revised is not None:
                    item.update(wrong_to_right=int(y < revised), right_to_wrong=int(y > revised), net_gain=revised - y)
            if (p >= 0.5) == y:
                prefix = _REVERSE[int(p >= 0.5)]
                changed, _ = judge(prompt, solution, prefix)
                _check(r | {"p": changed})
                item.update(intervention=prefix, flip_p=changed)
                if changed is not None:
                    item.update(flipped=int((changed >= 0.5) != (p >= 0.5)), delta_p=changed - p)
        records.append(item)
    return records
