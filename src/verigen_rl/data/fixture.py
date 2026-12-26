"""Synthetic 24-problem smoke fixture. Never use its responses as model evidence."""

import asyncio
import json
import operator
import re
from pathlib import Path

from verigen_rl.schemas import ProblemRecord

from .dataset_builder import AnswerKey, DatasetBundle
from .generators import Generation

# Ordered fixtures: eight training and two validation items per domain.
_TABLES = json.loads(Path(__file__).with_suffix(".json").read_bytes())
_MATH, _CODE, _EXPRESSIONS, _HOLDOUT = (_TABLES[k] for k in ("_MATH", "_CODE", "_EXPRESSIONS", "_HOLDOUT"))


def fixture_bundle() -> DatasetBundle:
    """Create 16 train, 4 validation and 4 held-out prompts, two domains per split."""
    math_gold = (84, 65, 55, 88, 35, 69, 84, 43, 79, 90)
    vectors = ((5, 3), (True, False), (5, 0), (1, 1), (2, -2), (5, 3), (1, -1), (25, 9), (True, True), (5, 21))
    records = []
    keys = {}

    def add(domain: str, prompt: str, key: AnswerKey | None = None) -> None:
        pid = f"toy-{domain}-{len(records):02}"
        records.append(
            ProblemRecord(
                problem_id=pid,
                family_id=pid,
                dataset=f"synthetic-{domain}",
                revision="fixture-v1",
                domain=domain,
                prompt=prompt,
                split="test" if key is None else ("train" if len(records) < 16 else "validation"),
            )
        )
        if key is not None:
            keys[pid] = key

    for question, gold, name, (base, plus) in zip(_MATH, math_gold, _CODE, vectors, strict=True):
        add("math", question, AnswerKey(answer=str(gold)))
        add(
            "code",
            f"Implement {name}(x) for integer x. {_CODE[name]}",
            AnswerKey(entry_point=name, base_tests=(f"assert {name}(5) == {base}",), plus_tests=(f"assert {name}(-3) == {plus}",)),
        )
    for domain, prompt in _HOLDOUT:
        add(domain, prompt)
    return DatasetBundle(tuple(records[:16]), tuple(records[16:20]), tuple(records[20:]), keys)


def _arithmetic(question: str) -> tuple[str, int]:
    match = re.search(r"(\d+) ([+*-]) (\d+)", question)
    if not match:
        raise ValueError("unknown synthetic arithmetic prompt")
    operation = {"+": operator.add, "-": operator.sub, "*": operator.mul}[match[2]]
    return match[0], operation(int(match[1]), int(match[3]))


def _reply(prompt: str, response: str) -> Generation:
    """Use whitespace units exclusively for simulated API usage counters."""
    return Generation(response, len(prompt.split()), len(response.split()))


class FixtureGenerator:
    """Deterministic asynchronous test double. Never given a private answer key."""

    revision = "fixture-v1"
    temperature = 0.7

    def __init__(self, generator_id: str) -> None:
        self.generator_id = generator_id
        self.calls = 0

    async def generate(self, prompt: str, *, seed: int) -> Generation:
        """Leave one easy negative and at least one hard negative per five samples."""
        self.calls += 1
        await asyncio.sleep(0)
        question = prompt.splitlines()[0]
        slot = seed % 5
        if question in _MATH:
            expression, value = _arithmetic(question)
            value += int(slot != 0)
            if slot == 4:
                return _reply(prompt, str(value))
            lead = ("Use", "Use", "Set", "Put")[slot]
            text = (
                f"Step 1: {expression:<7} = {value}\n"
                f"Step 2: {lead} this result as the requested integer in the final box.\n"
                f"\\boxed{{{value}}}"
            )
        else:
            name = question.split("(")[0].removeprefix("Implement ")
            good, broken = _EXPRESSIONS[name]
            body = (good, f"({good})", f"(({good}))", broken, "None")[slot]
            text = f"def {name}(x):\n    return {body}"
        return _reply(prompt, text)


class FixtureTeacher(FixtureGenerator):
    """Inject deterministic rejection cases using only the two public input fields."""

    def __init__(self) -> None:
        super().__init__("fixture-teacher")

    async def generate(self, prompt: str, *, seed: int) -> Generation:
        self.calls += 1
        await asyncio.sleep(0)
        request = json.loads(prompt.splitlines()[-1])
        if request.keys() != {"problem", "solution"}:
            raise ValueError("teacher input must contain only the public question and solution")
        question, solution = request["problem"], request["solution"]
        if question in _MATH:
            _, number = _arithmetic(question)
            valid = solution.endswith(f"\\boxed{{{number}}}")
            reason = _MATH[question] + (
                " The calculation matches that operation." if valid else " Recomputing the operation gives a different result."
            )
        else:
            name = question.split("(")[0].removeprefix("Implement ")
            good = _EXPRESSIONS[name][0]
            valid = solution.partition("return ")[2] in (good, f"({good})", f"(({good}))")
            reason = _CODE[name] + (
                " The return expression respects this rule on both sides of zero."
                if valid
                else " The return expression fails this rule for a negative input."
            )
        case = seed % 11
        if case == 0:
            return _reply(prompt, "<verdict>PASS</verdict>")
        if case == 1:
            valid = not valid
        elif case == 2:
            reason = "The correct answer is provided by the reference solution."
        elif case == 3:
            reason = "This solution uses a sound approach and gives a clear explanation throughout."
        verdict, p = ("PASS", "0.90") if valid else ("FAIL", "0.10")
        return _reply(
            prompt,
            f"<verification><critique>{reason}</critique><verdict>{verdict}</verdict><confidence>{p}</confidence></verification>",
        )
