"""Read the isolated evaluation export after training and stream each arm to a private directory."""

import gc
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from verigen_rl.data import AnswerKey, PoolItem, hard_negative_stratify
from verigen_rl.data._ledger import digest, encoded, publish
from verigen_rl.data.candidate_pool import LIMITS, grade_solution
from verigen_rl.eval.causal_audits import run_audits
from verigen_rl.eval.judge import Judge
from verigen_rl.eval.report_builder import ARMS, pool_grading
from verigen_rl.eval.tts_evaluator import tts_evaluate
from verigen_rl.schemas import CandidateSolution, ProblemRecord
from verigen_rl.training.codec import TooLong
from verigen_rl.utils.seal import checksum, seal
from verigen_rl.verifiers import CodeVerdict


def fixture_inputs(test: list) -> tuple:
    """Handwritten, test-only sandbox inputs, never used to select policies or prompts."""
    keys = [
        AnswerKey(answer="24"),
        AnswerKey(answer="1"),
        AnswerKey(base_tests=("assert f('hello') == 'holle'",), plus_tests=("assert f('Air') == 'iAr'",)),
        AnswerKey(base_tests=("assert f([[1,3],[2,4]]) == [[1,4]]",), plus_tests=("assert f([[5,7],[1,2]]) == [[1,2],[5,7]]",)),
    ]
    reverse = """def f(s):
    a=[c for c in s if c.lower() in 'aeiou']
    return ''.join(a.pop() if c.lower() in 'aeiou' else c for c in s)"""
    merge = """def f(s):
    out=[]
    for a,b in sorted(s):
        if out and a<=out[-1][1]:
            out[-1][1]=max(out[-1][1],b)
        else:
            out.append([a,b])
    return out"""
    choices = [
        [r"\boxed{24}", "6 * 4 = 25\n" + r"\boxed{25}", r"\boxed{48}", r"\boxed{24}"],
        ["3 + 4 = 8\n" + r"\boxed{0}", r"\boxed{1}", r"\boxed{0}", r"\boxed{1}"],
        [reverse.replace(".lower()", ""), reverse, "def f(s): return s", reverse],
        [merge, "def f(s): return [[min(a for a,b in s),max(b for a,b in s)]]", "def f(s): return s", merge],
    ]
    samples = [
        CandidateSolution(
            problem_id=p.problem_id,
            candidate_id=digest([p.problem_id, i]),
            generator_id="fixture-ood",
            generator_revision="fixture-v1",
            solution=c[i % 4],
            seed=i,
            sample_index=i,
            temperature=0.0,
            prompt_tokens=0,
            completion_tokens=0,
        )
        for p, c in zip(test, choices, strict=True)
        for i in range(16)
    ]
    return dict(zip([p.problem_id for p in test], keys, strict=True)), samples, []


def read_holdout(path: Path, test: list) -> tuple:
    """Only accept a complete, pinned, privately exported OOD pool and official key snapshot."""
    info = json.loads((path / "manifest.json").read_bytes())
    expected = {n: checksum(path / n) for n in ("pool.jsonl", "keys.jsonl", "process.jsonl")}
    if info["mode"] != "benchmark" or info["files"] != expected or info["sources"] != {p.dataset: p.revision for p in test}:
        raise ValueError("held-out snapshot mismatch")
    config = path / "ood_config.json"
    if config.exists() or "remote_ood" in info or "ood_config_sha256" in info:
        if not config.is_file() or checksum(config) != info.get("ood_config_sha256"):
            raise ValueError("unverified OOD configuration")
        spec = json.loads(config.read_bytes())
        if any(spec[k] != info[k] for k in ("remote_ood", "endpoint_host")):
            raise ValueError("inconsistent OOD endpoint provenance")
    keys = {}
    for line in (path / "keys.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        pid = row.pop("problem_id")
        if pid in keys:
            raise ValueError("duplicate answer")
        keys[pid] = AnswerKey(**row)
    samples = [CandidateSolution.model_validate_json(line) for line in (path / "pool.jsonl").read_bytes().splitlines()]
    process = [json.loads(line) for line in (path / "process.jsonl").read_bytes().splitlines()]
    return keys, samples, process


def grade_pool(root: Path, holdout: Path | None) -> tuple:
    """Freeze each outcome once, retaining timed-out slots for all five judges."""
    test = [ProblemRecord.model_validate_json(line) for line in (root / "data/test.jsonl").read_bytes().splitlines()]
    if holdout:
        if json.loads((holdout / "manifest.json").read_bytes()).get("distill_sha256") != checksum(
            root / "distill-sft/manifest.json"
        ):
            raise ValueError("private pool belongs to a different development run")
        keys, samples, process = read_holdout(holdout, test)
    else:
        keys, samples, process = fixture_inputs(test)
    held = set(json.loads((root / "data/pool_config.json").read_bytes())["held_out"])
    public = {p.problem_id: p for p in test if p.dataset != "ProcessBench"}
    steps = {p.problem_id: p for p in test if p.dataset == "ProcessBench"}
    if Counter(r["problem_id"] for r in process) != Counter(steps.keys()) or set(keys) != set(public):
        raise ValueError("incomplete or overlapping test key export")
    if Counter((c.problem_id, c.sample_index) for c in samples) != Counter((pid, i) for pid in public for i in range(16)):
        raise ValueError("expected 16 OOD slots per problem")
    if {c.generator_id for c in samples} - held or any(c.temperature is None for c in samples):
        raise ValueError("unexpected generator or missing usage")
    samples.sort(key=lambda x: (x.problem_id, x.sample_index))
    key_hashes = {pid: digest(asdict(key)) for pid, key in keys.items()}
    jobs = [
        {
            "candidate": c.model_dump(),
            "key_sha256": key_hashes[c.problem_id],
            "domain": public[c.problem_id].domain,
            "limits": LIMITS,
        }
        for c in samples
    ]

    def grade(job: dict) -> dict:
        c = job["candidate"]
        p, key = public[c["problem_id"]], keys[c["problem_id"]]
        if p.domain == "code" and not (key.base_tests and key.plus_tests):
            raise ValueError("both code tiers required")
        verdict = grade_solution(p.domain, key, c["solution"], **LIMITS[p.domain])
        return {"candidate_id": c["candidate_id"], "verdict": verdict}

    out = root / "eval-all"
    candidates = []
    for c, raw in zip(samples, stream(out, "verdicts", jobs, grade, {}), strict=True):
        if raw["candidate_id"] != c.candidate_id:
            raise ValueError("misaligned grading result")
        verdict = CodeVerdict(raw["verdict"])
        candidates.append(
            PoolItem(
                problem=public[c.problem_id],
                candidate=c,
                verdict=verdict,
                hard_source="natural_hard" if verdict == "HARD_FAIL" else None,
            )
        )
    rows = []
    for item in hard_negative_stratify(candidates, held_out=True):
        p, c = item.problem, item.candidate
        rows.append(
            {
                "problem_id": p.problem_id,
                "candidate_id": c.candidate_id,
                "prompt": p.prompt,
                "solution": c.solution,
                "domain": p.domain,
                "kind": p.dataset,
                "verdict": item.verdict,
                "label": None if item.verdict == CodeVerdict.TIMEOUT else int(item.verdict == "PASS"),
                "hard": item.verdict == "HARD_FAIL",
                "generator_id": c.generator_id,
                "slot": c.sample_index,
            }
        )
    pb = []
    for r in process:
        p = steps[r["problem_id"]]
        if type(r["first_error_step"]) is not int or r["first_error_step"] < -1 or not r["solution"].strip():
            raise ValueError("invalid process label")
        pb.append(
            {
                "problem_id": p.problem_id,
                "candidate_id": digest(r),
                "prompt": p.prompt,
                "solution": r["solution"],
                "label": int(r["first_error_step"] == -1),
                "hard": False,
                "domain": "math",
                "kind": p.dataset,
            }
        )
    publish(out / "pool_grading.json", [encoded(pool_grading(rows))])
    return rows, keys, pb


def stream(directory: Path, name: str, rows: list, fn, tokens: dict) -> list:
    """One atomic JSON per completed unit, replay checked against frozen inputs on restart."""
    cache = directory / ".progress" / name
    cache.mkdir(parents=True, exist_ok=True)
    results = []
    for i, row in enumerate(rows):
        path = cache / f"{i:06}.json"
        if not path.exists():
            before = tokens.copy()
            result = fn(row)
            payload = {"input": digest(row), "result": result, "tokens": {k: v - before[k] for k, v in tokens.items()}}
            seal(path, payload | {"sha256": digest(payload)})
        else:
            payload = json.loads(path.read_bytes())
            for key, count in payload["tokens"].items():
                tokens[key] += count
        entry = json.loads(path.read_bytes())
        if entry.pop("sha256") != digest(entry) or entry["input"] != digest(row):
            raise ValueError("changed evaluation inputs")
        results.append(entry["result"])
        if (i + 1) % 32 == 0:
            print(directory.name, name, i + 1, flush=True)
    publish(directory / f"{name}.jsonl", map(encoded, results))
    return results


def evaluate(root: Path, holdout: Path | None, model_path: Path | None) -> None:
    """Five sequential loads share the ordered candidate pool. Never load the solver separately."""
    import torch

    rows, keys, pb = grade_pool(root, holdout)
    for i, arm in enumerate(ARMS):
        out = root / "eval-all" / arm
        out.mkdir(exist_ok=True, parents=True)
        print("Evaluating", arm, flush=True)
        train = root / f"arm{i}"
        judge = Judge(train, model_path=model_path)

        def score(row: dict, j=judge) -> dict:
            try:
                p, critique = j(row["prompt"], row["solution"])
            except TooLong:
                return row | {"p": None, "critique": None, "raw": None, "error": "overlength"}
            return row | {"p": p, "critique": critique, "raw": j.last_xml}

        pred = stream(out, "predictions", rows, score, judge.tokens)
        stream(out, "process", pb, score, judge.tokens)

        def audit(row: dict, j=judge, scalar=i == 1) -> dict:
            errors = []

            def checked(fn, fallback):
                def call(*args):
                    try:
                        return fn(*args)
                    except TooLong:
                        errors.append("overlength")
                        return fallback

                return call

            solver = None if scalar else checked(j.solve, None)
            return run_audits([row], checked(j, (None, None)), solver, keys)[0] | {"errors": errors}

        stream(out, "audits", [r for r in pred[::16] if r["label"] is not None], audit, judge.tokens)
        publish(out / "curves.jsonl", map(encoded, tts_evaluate(pred)))
        publish(out / "dynamics.jsonl", (train / "train.jsonl").read_text().splitlines() if i >= 3 else [])
        publish(out / "usage.json", [encoded(judge.tokens)])
        del judge, score, audit
        gc.collect()
        if model_path:
            torch.cuda.empty_cache()
