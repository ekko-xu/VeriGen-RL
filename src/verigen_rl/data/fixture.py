"""Synthetic 24-problem smoke fixture. Never use its responses as model evidence."""

import asyncio
import json
from pathlib import Path

from verigen_rl.schemas import ProblemRecord

from .dataset_builder import AnswerKey, DatasetBundle
from .generators import Generation

_ROWS = json.loads(Path(__file__).with_suffix(".json").read_bytes())
_CASES = {r["problem"]["prompt"]: (r["responses"], r["critiques"]) for r in _ROWS if "responses" in r}


def fixture_bundle() -> DatasetBundle:
    """Create 16 train, 4 validation and 4 held-out prompts, two domains per split."""
    records = tuple(ProblemRecord(**r["problem"]) for r in _ROWS)
    keys = {}
    for row in _ROWS:
        if key := row.get("key"):
            keys[row["problem"]["problem_id"]] = AnswerKey(**{k: tuple(v) if isinstance(v, list) else v for k, v in key.items()})
    return DatasetBundle(records[:16], records[16:20], records[20:], keys)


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
        responses, _ = _CASES[prompt.splitlines()[0]]
        return _reply(prompt, responses[seed % 5])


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
        responses, critiques = _CASES[request["problem"]]
        solution = request["solution"]
        if responses[0].startswith("def "):
            valid = solution.partition("return ")[2] in {s.partition("return ")[2] for s in responses[:3]}
        else:
            valid = solution.endswith(responses[0].splitlines()[-1])
        reason = critiques["PASS" if valid else "FAIL"]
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
        xml = f"<verification><critique>{reason}</critique><verdict>{verdict}</verdict><confidence>{p}</confidence></verification>"
        return _reply(prompt, xml)
