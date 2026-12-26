"""Audited asynchronous generation, independent verification and hard-negative mining."""

import asyncio
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from verigen_rl.schemas import CandidateSolution, ProblemRecord, RunManifest
from verigen_rl.verifiers import CodeVerdict, extract_answer, verify_code, verify_math

from ._ledger import Ledger, bounded, checked_run, digest, encoded, journal, publish, replay, settings
from .balanced import BalancedGroupSampler, select_dev
from .dataset_builder import AnswerKey, DatasetBundle
from .generators import Generation, Generator
from .leakage_guard import normalize_text

LIMITS = {"code": {"timeout": 30.0, "memory_mb": 2048}, "math": {"timeout": 3.0}}
__all__ = ["BalancedGroupSampler", "PoolItem", "build_candidate_pool", "hard_negative_stratify"]


class PoolItem(BaseModel):
    """An outcome, including timeouts, before conversion to any binary training label."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, revalidate_instances="always")
    problem: ProblemRecord
    candidate: CandidateSolution
    verdict: CodeVerdict
    hard_source: Literal["natural_hard", "perturbed_hard"] | None = None
    parent_id: str | None = None

    @model_validator(mode="after")
    def check_lineage(self) -> Self:
        if self.problem.problem_id != self.candidate.problem_id or self.candidate.temperature is None:
            raise ValueError("missing usage or mismatched problem")
        if (self.verdict == CodeVerdict.HARD_FAIL) != (self.hard_source is not None):
            raise ValueError("only hard failures have a hard source")
        if (self.parent_id is not None) != (self.hard_source == "perturbed_hard"):
            raise ValueError("a perturbed example requires its natural parent")
        if self.parent_id is not None and (
            self.problem.split != "train"
            or self.problem.domain != "math"
            or not self.parent_id
            or self.parent_id == self.candidate.candidate_id
        ):
            raise ValueError("perturb only natural training math solutions")
        return self


_STEP = re.compile(
    r"(?m)^(?:Step \d+:[ \t]*)?(-?\d{1,12})[ \t]*([+*\-])[ \t]*"
    r"(-?\d{1,12})[ \t]*=[ \t]*(-?\d{1,24})[. \t]*$"
)
_BOX = re.compile(r"\\boxed\{(.+)\}(?:\s*(?:\\[\]\)]|\$\$?|\*\*|\.|!))*\s*$")


def _bad_step(text: str) -> bool:
    for a, op, b, c in _STEP.findall(text):
        x, y = int(a), int(b)
        if {"+": x + y, "-": x - y, "*": x * y}[op] != int(c):
            return True
    return False


def _answer(text: str) -> str | None:
    value = extract_answer(text)
    if value is None:
        return None
    if not re.fullmatch(r"[+\-0-9./]+", value):
        return normalize_text(value)
    try:
        return str(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return None


def _perturb(row: PoolItem, reference: str) -> PoolItem | None:
    """Edit one explicit arithmetic result and propagate it to an integer final box."""
    c = row.candidate
    step, box = _STEP.search(c.solution), _BOX.search(c.solution)
    if not step or not box or step[4] != box[1] or c.solution.count(r"\boxed") != 1 or _bad_step(c.solution):
        return None
    value = str(int(step[4]) + 1)
    text = c.solution[: step.start(4)] + value + c.solution[step.end(4) : box.start(1)] + value + c.solution[box.end(1) :]
    if verify_math(text, reference) or not _bad_step(text):
        return None
    # Usage belongs to the original call. No additional model tokens were consumed.
    new = CandidateSolution(**(c.model_dump() | {"solution": text, "candidate_id": digest([c.candidate_id, text])}))
    return PoolItem(
        problem=row.problem, candidate=new, verdict=CodeVerdict.HARD_FAIL, hard_source="perturbed_hard", parent_id=c.candidate_id
    )


def hard_negative_stratify(
    rows: Sequence[PoolItem], *, keys: dict[str, AnswerKey] | None = None, max_perturbed: int = 0, held_out: bool = False
) -> list[PoolItem]:
    """Compute medians per split and majority per problem. Held-out mode is isolated and never perturbs."""
    if type(max_perturbed) is not int or max_perturbed < 0 or (max_perturbed and not keys):
        raise ValueError("a nonnegative perturbation budget and private train keys are required")
    rows = [PoolItem.model_validate(r) for r in rows]
    problems = {}
    lengths, totals, votes, answers = {}, Counter(), Counter(), {}
    for row in rows:
        p, c = row.problem, row.candidate
        if problems.setdefault(p.problem_id, p) != p:
            raise ValueError("same problem ID with inconsistent records or splits")
        if (p.split == "test") != held_out or row.parent_id is not None or c.candidate_id in answers:
            raise ValueError("expected unique natural development samples")
        answers[c.candidate_id] = None
        if p.domain == "math" and row.verdict != CodeVerdict.TIMEOUT:
            lengths.setdefault(p.split, []).append(len(c.solution.strip()))
            totals[p.problem_id] += 1
            if row.verdict != CodeVerdict.PASS and (answer := _answer(c.solution)):
                answers[c.candidate_id] = answer
                votes[p.problem_id, answer] += 1
    thresholds = {s: median(values) for s, values in lengths.items()}
    result, extra = [], []
    for row in rows:
        c, p = row.candidate, row.problem
        if p.domain == "math" and row.verdict in (CodeVerdict.EASY_FAIL, CodeVerdict.HARD_FAIL):
            answer = answers[c.candidate_id]
            hard = (
                answer is not None
                and c.solution.count(r"\boxed") == 1
                and (box := _BOX.search(c.solution)) is not None
                and box[1].strip() == extract_answer(c.solution)
                and len(c.solution.strip()) >= thresholds[p.split]
                and (votes[p.problem_id, answer] >= min(3, (totals[p.problem_id] // 2) + 1) or _bad_step(c.solution))
            )
            verdict = CodeVerdict.HARD_FAIL if hard else CodeVerdict.EASY_FAIL
            row = PoolItem(problem=p, candidate=c, verdict=verdict, hard_source="natural_hard" if hard else None)
        result.append(row)
        if (
            keys
            and len(extra) < max_perturbed
            and p.split == "train"
            and p.domain == "math"
            and row.verdict == CodeVerdict.PASS
            and (reference := keys[p.problem_id].answer)
            and (child := _perturb(row, reference))
        ):
            extra.append(child)
    return result + extra


def _grade(problem: ProblemRecord, key: AnswerKey, solution: str, timeout: float, memory_mb: int = 256) -> CodeVerdict:
    return grade_solution(problem.domain, key, solution, timeout, memory_mb=memory_mb)


def grade_solution(domain: str, key: AnswerKey, solution: str, timeout: float, *, memory_mb: int = 256) -> CodeVerdict:
    """Grade candidates and revisions under exactly the same decoder and sandbox."""
    if domain == "math":
        if not key.answer:
            raise ValueError("missing mathematical reference")
        try:
            passed = verify_math(solution, key.answer, timeout=timeout)
        except TimeoutError:
            return CodeVerdict.TIMEOUT
        return CodeVerdict.PASS if passed else CodeVerdict.EASY_FAIL
    if domain != "code":
        raise ValueError("unknown domain")
    wrapped = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n```", solution.strip(), re.DOTALL)
    return verify_code(wrapped[1] if wrapped else solution, key.base_tests, key.plus_tests, timeout=timeout, memory_mb=memory_mb)


def _references(data: tuple, bad: list) -> str:
    return encoded({"blocked_family_sha256": bad, "selected_sha256": digest([p.problem_id for p in data]), "count": len(data)})


async def _check_references(bundle: DatasetBundle, data: tuple, log: Ledger, root: Path, limits: dict, concurrency: int) -> None:
    """Reject unsupported golds before spending any generation budget."""

    async def check(p: ProblemRecord) -> str | None:
        key = bundle.keys[p.problem_id]
        cache_id = "reference:" + p.problem_id
        if log.read(cache_id) == "PASS":
            return None
        if p.dataset == "synthetic-code" and not key.reference_code:
            return None  # Fixture assertion pairs have no reference program.
        reference = key.answer if p.domain == "math" else key.reference_code
        try:
            ok = reference and await asyncio.to_thread(_grade, p, key, reference, **limits[p.domain]) == CodeVerdict.PASS
        except ValueError:
            ok = False
        if not ok:
            return sha256(p.family_id.encode()).hexdigest()
        log.commit(cache_id, "PASS")
        return None

    results = await bounded(data, check, concurrency)
    bad = sorted({x for x in results if x})
    publish(root / "reference_audit.json", [_references(data, bad)])
    if bad:
        raise ValueError(f"{len(bad)} unsupported reference families; review reference_audit.json")


def _request(p: ProblemRecord, model: dict, i: int, spec: dict) -> tuple[str, str, int]:
    prompt = p.prompt
    if p.domain == "math":
        prompt += "\nShow your work, then give the final answer in \\boxed{...}."
    else:
        if entry := spec["entries"].get(p.problem_id):
            prompt += "\nEntry point: " + entry
        prompt += "\nReturn only executable Python source."
    seed = (spec["seed"] + i) % 2**32
    return digest([p.problem_id, prompt, seed, i, model]), prompt, seed


def _candidate(cid: str, pid: str, model: dict, i: int, seed: int, response: Generation) -> CandidateSolution:
    fields = {"generator_id": model["generator_id"], "generator_revision": model["revision"], "temperature": model["temperature"]}
    usage = {"prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens}
    return CandidateSolution(candidate_id=cid, problem_id=pid, seed=seed, sample_index=i, solution=response.text, **fields, **usage)


def read_pool(root: Path, bundle: DatasetBundle, run: RunManifest) -> tuple[dict, list[PoolItem]]:
    """Reconstruct every selected slot and compare both raw and independently graded jobs."""
    rows = list(map(PoolItem.model_validate_json, (root / "candidates.jsonl").read_bytes().splitlines()))
    receipt = _receipt(rows)
    with replay(root, "pool", run) as (log, spec):
        if run.mode == "benchmark" and spec.get("limits") != LIMITS:
            raise ValueError("unexpected benchmark grading limits")
        if log.require("complete") != receipt or (root / "pool_receipt.json").read_text() != receipt + "\n":
            raise ValueError("candidate file differs from sealed pool")
        data = select_dev(bundle.train + bundle.val, spec["dev_limits"])
        if (root / "reference_audit.json").read_text() != _references(data, []) + "\n":
            raise ValueError("invalid reference audit")
        saved = []
        count = 2
        for p in data:
            if p.dataset != "synthetic-code" or p.problem_id in spec["programs"]:
                if log.require("reference:" + p.problem_id) != "PASS":
                    raise ValueError("invalid reference")
                count += 1
            for model in spec["models"]:
                for i in range(spec["n"]):
                    cid, prompt, seed = _request(p, model, i, spec)
                    row = PoolItem.model_validate_json(log.require(cid))
                    raw = log.response(cid, prompt, seed)
                    expected = _candidate(cid, p.problem_id, model, i, seed, raw)
                    if row.problem != p or row.candidate != expected or expected.generator_id in spec["held_out"]:
                        raise ValueError("invalid pool response")
                    saved.append(row)
        log.check_size(count + 2 * len(saved))
        if hard_negative_stratify(saved) != [r for r in rows if not r.parent_id]:
            raise ValueError("pool judgments differ")
        return spec, rows


def _receipt(rows: list[PoolItem]) -> str:
    return encoded({"count": len(rows), "sha256": digest([digest(r.model_dump(mode="json")) for r in rows])})


async def build_candidate_pool(
    bundle: DatasetBundle,
    generators: Sequence[Generator],
    output_dir: Path,
    *,
    samples_per_generator: int = 5,
    seed: int = 0,
    concurrency: int = 4,
    timeout: float = 3.0,
    max_perturbed: int = 0,
    held_out_generators: frozenset[str] = frozenset(),
    dev_limits: dict[str, int] | None = None,
    distill_limit: int | None = None,
) -> list[PoolItem]:
    """Generate on train/dev only. A changed pool, model, key or decoding spec requires a new run."""
    root = Path(output_dir)
    from .generators import OpenAICompatibleGenerator, TransformersGenerator

    run = checked_run(bundle, root)
    if run.mode == "benchmark" and any(type(g) not in (OpenAICompatibleGenerator, TransformersGenerator) for g in generators):
        raise ValueError("cannot mix synthetic providers into a pinned dataset")
    ids = {m.generator_id for m in generators}
    if not ids or len(ids) != len(generators) or ids & held_out_generators:
        raise ValueError("duplicate, absent or held-out generator")
    if type(samples_per_generator) is not int or samples_per_generator < 1 or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("invalid sample count or seed")
    if type(max_perturbed) is not int or max_perturbed < 0 or type(timeout) not in (int, float) or not 0 < timeout <= 3600:
        raise ValueError("invalid perturbation budget or timeout")
    data = bundle.train + bundle.val
    if set(bundle.keys) != {p.problem_id for p in data}:
        raise ValueError("expected train and validation keys only")
    data = select_dev(data, dev_limits)
    if len({p.split for p in data}) != 2 or (distill_limit is not None and (type(distill_limit) != int or distill_limit < 1)):
        raise ValueError("invalid budget or empty split")
    spec = {"version": 3, "run_id": run.run_id, "data": run.data_sha256, "seed": seed}
    if run.mode == "benchmark" and timeout != 3.0:
        raise ValueError("only smoke permits a custom grading timeout")
    limits = LIMITS if run.mode == "benchmark" else {"code": {"timeout": timeout, "memory_mb": 256}, "math": {"timeout": timeout}}
    spec.update(dev_limits=dev_limits, distill_limit=distill_limit, max_perturbed=max_perturbed, limits=limits)
    spec.update(models=[settings(m) for m in generators], n=samples_per_generator, held_out=sorted(held_out_generators))
    spec["keys"] = digest({k: asdict(v) for k, v in bundle.keys.items()})
    spec["entries"] = {p.problem_id: k.entry_point for p in data if (k := bundle.keys[p.problem_id]).entry_point}
    spec["programs"] = [p.problem_id for p in data if p.dataset == "synthetic-code" and bundle.keys[p.problem_id].reference_code]
    with journal(root, "pool", spec) as log:
        await _check_references(bundle, data, log, root, limits, concurrency)

        async def one(job: tuple[ProblemRecord, Generator, int]) -> PoolItem:
            p, model, i = job
            key = bundle.keys[p.problem_id]
            cid, prompt, sample_seed = _request(p, settings(model), i, spec)
            if saved := log.read(cid):
                return PoolItem.model_validate_json(saved)
            response = await log.call(cid, model, prompt, sample_seed)
            candidate = _candidate(cid, p.problem_id, settings(model), i, sample_seed, response)
            verdict = await asyncio.to_thread(_grade, p, key, response.text, **limits[p.domain])
            source = "natural_hard" if verdict == CodeVerdict.HARD_FAIL else None
            item = PoolItem(problem=p, candidate=candidate, verdict=verdict, hard_source=source)
            log.commit(cid, item.model_dump_json())
            return item

        tasks = ((p, g, i) for p in data for g in generators for i in range(samples_per_generator))
        natural = await bounded(tasks, one, concurrency)
        pool = await asyncio.to_thread(hard_negative_stratify, natural, keys=bundle.keys, max_perturbed=max_perturbed)
        receipt = _receipt(pool)
        if previous := log.read("complete"):
            if receipt != previous:
                raise ValueError("candidate pool differs from the previous run")
        else:
            log.commit("complete", receipt)
        publish(root / "candidates.jsonl", (r.model_dump_json() for r in pool))
        publish(root / "pool_receipt.json", [receipt])
        return pool
