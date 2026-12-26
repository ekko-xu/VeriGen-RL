"""Synthetic 24-problem smoke fixture. Never use its responses as model evidence."""

import asyncio
import json
import operator
import re

from verigen_rl.schemas import ProblemRecord

from .dataset_builder import AnswerKey, DatasetBundle
from .generators import Generation

# The first eight of each domain are training rows, the next two are validation.
# Hand-calculated gold answers stay separate from the mock's arithmetic.
_MATH = {
    "Count the seeds in six trays of fourteen. Compute 6 * 14.": "Equal tray sizes call for multiplication.",
    "An archive receives two boxes of files. Evaluate 37 + 28 for the total.": "Both boxes contribute to the file count.",
    "A bus loses passengers at a stop. Find the remaining count from 91 - 36.": "Departures reduce the initial passenger count.",
    "Measure a rectangular rug in square feet using the product 8 * 11.": "Area multiplies the two perpendicular lengths.",
    "How far apart are the two milestones? Calculate 82 - 47.": "The distance is the gap between the two markers.",
    "Combine two shifts of volunteer time in minutes by computing 26 + 43.": "Disjoint work periods contribute additively.",
    "A cyclist repeats an identical lap. Find the distance given by 7 * 12.": "Each lap adds the same length to the route.",
    "Subtract a coupon from a purchase. What amount is 75 - 32?": "The discount must reduce the amount paid.",
    "Two alloys are poured into a mold. Compute the combined mass 31 + 48.": "No material leaves the mold during mixing.",
    "Find the edge count of a complete bipartite graph from 9 * 10.": "Every vertex on one side pairs with each opposite vertex.",
}
_CODE = {
    "magnitude": "Return the distance from zero on the number line.",
    "eligible": "Decide if a bank balance is nonnegative, counting zero as eligible.",
    "floor_zero": "Replace negative readings with zero and leave all other readings intact.",
    "digits": "Count decimal digits without counting a minus sign.",
    "half_floor": "Divide the signed integer by two, rounding down even below zero.",
    "units": "Extract the rightmost decimal digit of the magnitude of a signed amount.",
    "direction": "Encode negative, zero and positive movements by minus one, zero and one.",
    "square": "Compute the square of the signed input, which is always nonnegative.",
    "odd": "Test whether an integer, including a negative one, is odd.",
    "clock": "Wrap a signed hour offset into the twenty-four hour clock starting at midnight.",
}

# Candidate templates contain no assertions. Private test vectors are supplied
# only to the builder. Inputs in the two columns are 5 and -3, respectively.
_EXPRESSIONS = {
    "magnitude": ("abs(x)", "x"),
    "eligible": ("x >= 0", "True"),
    "floor_zero": ("max(x, 0)", "x"),
    "digits": ("len(str(abs(x)))", "len(str(x))"),
    "half_floor": ("x // 2", "int(x / 2)"),
    "units": ("abs(x) % 10", "x % 10"),
    "direction": ("(x > 0) - (x < 0)", "int(x > 0)"),
    "square": ("x ** 2", "x * abs(x)"),
    "odd": ("x % 2 != 0", "x > 0 and x % 2 != 0"),
    "clock": ("x % 24", "abs(x) % 24"),
}
_HOLDOUT = (
    ("math", "Find the least positive multiple shared by six and eight."),
    ("math", "A proof says 3 + 4 = 7, then 7 < 6. Locate the first incorrect step."),
    ("code", "Design a Python routine that reverses the vowels of a string."),
    ("code", "Merge overlapping time intervals and output disjoint ranges in order."),
)


def fixture_bundle() -> DatasetBundle:
    """Create 16 train, 4 validation and 4 held-out prompts, two domains per split."""
    math_gold = (84, 65, 55, 88, 35, 69, 84, 43, 79, 90)
    vectors = (
        (5, 3),
        (True, False),
        (5, 0),
        (1, 1),
        (2, -2),
        (5, 3),
        (1, -1),
        (25, 9),
        (True, True),
        (5, 21),
    )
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
            AnswerKey(
                entry_point=name,
                base_tests=(f"assert {name}(5) == {base}",),
                plus_tests=(f"assert {name}(-3) == {plus}",),
            ),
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
                " The calculation matches that operation."
                if valid
                else " Recomputing the operation gives a different result."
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
            f"<verification><critique>{reason}</critique><verdict>{verdict}</verdict>"
            f"<confidence>{p}</confidence></verification>",
        )
