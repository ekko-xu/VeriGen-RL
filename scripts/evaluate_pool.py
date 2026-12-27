"""Read the isolated evaluation export after training and stream each arm to a private directory."""

import gc
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from verigen_rl.data import AnswerKey, PoolItem, hard_negative_stratify
from verigen_rl.data._ledger import digest, encoded, publish
from verigen_rl.data.candidate_pool import LIMITS, grade_solution
from verigen_rl.data.sft_distill import _INSTRUCTIONS
from verigen_rl.eval.causal_audits import batch_audits
from verigen_rl.eval.judge import Judge
from verigen_rl.eval.report_builder import ARMS, pool_grading
from verigen_rl.eval.tts_evaluator import _classes, freeze_math_classes, tts_evaluate
from verigen_rl.schemas import CandidateSolution, ProblemRecord
from verigen_rl.training.codec import TooLong
from verigen_rl.utils.seal import checksum, seal
from verigen_rl.verifiers import CodeVerdict

if __package__:
    from .holdout_interface import with_interface
    from .vllm_eval_worker import VLLMJudge
else:
    from holdout_interface import with_interface
    from vllm_eval_worker import VLLMJudge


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
    if config.is_file():
        if __package__:
            from .prepare_holdout import _sampling_record
        else:
            from prepare_holdout import _sampling_record

        public = {p.problem_id: with_interface(p, keys[p.problem_id].entry_point) for p in test if p.dataset != "ProcessBench"}
        inputs = {"distill": info["distill_sha256"], **{n: expected[n] for n in ("keys.jsonl", "process.jsonl")}}
        _sampling_record(path, inputs, public, samples, spec)
    return keys, samples, process


def grade_pool(
    root: Path, holdout: Path | None, *, workers: int = 1, reuse: Path | None = None, frozen_verdicts: bool = False
) -> tuple:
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
    if holdout:
        public = {pid: with_interface(p, keys[pid].entry_point) for pid, p in public.items()}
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
    if frozen_verdicts:
        if reuse or holdout is None:
            raise ValueError("read-only replay requires a sealed holdout and forbids cache imports")
        grades = _sealed_verdicts(out, samples, len(process))
    else:
        if (out / "frozen.json").exists():
            raise ValueError("sealed verdicts require read-only replay")
        grades = _import_grades(reuse, out, jobs, public) if reuse is not None else None
        if grades is None:
            if workers > 1:
                _pregrade(out, jobs, grade, workers)
            grades = stream(out, "verdicts", jobs, grade, {})
        else:
            publish(out / "verdicts.jsonl", map(encoded, grades))
    candidates = []
    for c, raw in zip(samples, grades, strict=True):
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
    coverage = out / "pool_grading.json"
    grading = pool_grading(rows)
    if frozen_verdicts:
        if json.loads(coverage.read_bytes()) != grading:
            raise ValueError("changed frozen grading coverage")
    else:
        publish(coverage, [encoded(grading)])
    return rows, keys, pb


def _sealed_verdicts(out: Path, samples: list, process_count: int) -> list:
    """Hash the bytes we actually parse. Frozen replay has no cache or grading fallback."""
    proof = json.loads((out / "frozen.json").read_bytes())
    raw = (out / "verdicts.jsonl").read_bytes()
    if (len(samples), process_count, sha256(raw).hexdigest()) != (16672, 3400, proof["verdicts"]):
        raise ValueError("frozen verdict digest or population mismatch")
    grades = list(map(json.loads, raw.splitlines()))
    ids = [c.candidate_id for c in samples]
    if (
        (proof["rows"], proof["process"]) != (len(ids), process_count)
        or len(set(ids)) != len(ids)
        or [r["candidate_id"] for r in grades] != ids
    ):
        raise ValueError("incomplete or misaligned frozen verdicts")
    return grades


def _import_grades(previous: Path, out: Path, jobs: list, public: dict) -> list | None:
    """MBPP+ reuse also requires a complete repaired pool with a sealed verdict stream."""
    prior = previous.parent.parent
    frozen = prior / "frozen.json"
    sealed = None
    if frozen.is_file():
        proof = json.loads(frozen.read_bytes())
        raw = (prior / "verdicts.jsonl").read_bytes()
        if sha256(raw).hexdigest() != proof["verdicts"] or proof["rows"] != len(jobs):
            raise ValueError("inconsistent previous verdict seal")
        sealed = list(map(json.loads, raw.splitlines()))
        if len(sealed) != len(jobs):
            raise ValueError("incomplete previous verdicts")
    target = out / ".progress/verdicts"
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    for i, job in enumerate(jobs):
        c = job["candidate"]
        if sealed is None and public[c["problem_id"]].dataset == "MBPP+":
            continue
        name = f"{i:06}.json"
        path = previous / name
        if sealed is None and not path.is_file():
            continue
        entry = json.loads(path.read_bytes())
        if sealed is not None and sealed[i] != entry["result"]:
            raise ValueError("unsealed previous verification")
        checksum_value = entry.pop("sha256")
        if (digest(entry), entry["input"], entry["result"]["candidate_id"]) != (checksum_value, digest(job), c["candidate_id"]):
            raise ValueError("incompatible previous verification")
        if sealed is not None:
            count += 1
            continue
        if not (target / name).exists():
            seal(target / name, entry | {"sha256": checksum_value})
        elif checksum(path) != checksum(target / name):
            raise ValueError("conflicting verification cache")
        count += 1
    print("Reused verified grades", count, flush=True)
    return sealed


def _pregrade(out: Path, jobs: list, grade, workers: int) -> None:
    """Bound CPU parallelism to independent code sandboxes. Replay in canonical order via stream."""
    cache = out / ".progress/verdicts"
    cache.mkdir(parents=True, exist_ok=True)

    def finish(pair: tuple[int, dict]) -> None:
        i, job = pair
        path = cache / f"{i:06}.json"
        if job["domain"] == "code" and not path.exists():
            payload = {"input": digest(job), "result": grade(job), "tokens": {}}
            seal(path, payload | {"sha256": digest(payload)})

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(finish, enumerate(jobs)):
            pass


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


def _token_budget(row: dict, judge: Judge, audit: bool) -> int:
    """Estimate one padded row including the full generation allowance and any intervention."""
    scalar = judge.cfg.arm == 1
    text = _INSTRUCTIONS + encoded({"problem": row["prompt"], "solution": row["solution"]})
    try:
        n = len(judge.codec.prompt(text, root=not scalar))
    except TooLong:
        return judge.codec.limit  # Judge records the actual failure without dropping the row.
    if audit:
        n += 96 + len(judge.codec.encode(encoded(row.get("critique") or "")))
    return min(judge.codec.limit, n + (0 if scalar else judge.cfg.max_new_tokens))


def _infer(rows: list[dict], judge: Judge, keys: dict | None) -> list[tuple[dict, dict]]:
    """Return results and individual usage, excluding any partial attempts lost to OOM."""
    if keys is not None:
        audits = batch_audits(rows, judge, keys, scalar=judge.cfg.arm == 1)
        return [(r, r["usage"]) for r in audits]
    replies = judge.batch([(r["prompt"], r["solution"], None) for r in rows])
    results = []
    for row, reply in zip(rows, replies, strict=True):
        fields = {k: reply[k] for k in ("p", "critique", "raw")}
        if reply["error"]:
            fields["error"] = reply["error"]
        results.append((row | fields, {k: reply[k] for k in ("prompt_tokens", "completion_tokens")}))
    return results


def batch_stream(
    directory: Path,
    name: str,
    rows: list[dict],
    judge: Judge,
    tokens: dict,
    *,
    batch_size: int = 32,
    keys: dict | None = None,
    accelerated: bool = False,
    monitor=None,
) -> list[dict]:
    """Sort pending work by length, atomically seal each row, publish in frozen input order."""
    import torch

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    cache = directory / ".progress" / name
    cache.mkdir(parents=True, exist_ok=True)
    results, pending, usage = {}, [], Counter()
    for i, row in enumerate(rows):
        path = cache / f"{i:06}.json"
        if not path.exists():
            pending.append((1 if accelerated else _token_budget(row, judge, keys is not None), i))
            continue
        entry = json.loads(path.read_bytes())
        if entry.pop("sha256", None) != digest(entry) or entry["input"] != digest(row):
            raise ValueError("changed evaluation inputs or progress")
        results[i] = entry["result"]
        usage.update(entry["tokens"])
    pending.sort(key=lambda x: -x[0])
    print(directory.name, name, f"cached={len(results)}/{len(rows)}", flush=True)
    start, budget, clock = 0, 28_000, time.monotonic()
    while start < len(pending):
        width = pending[start][0]
        count = min(batch_size, max(1, budget // width), len(pending) - start)
        indices = [i for _, i in pending[start : start + count]]
        try:
            replies = _infer([rows[i] for i in indices], judge, keys)
        except torch.OutOfMemoryError:
            if count == 1 or accelerated:
                raise
            budget = width * (count // 2)
            print(directory.name, name, f"OOM at batch={count}, retrying with {count // 2}", flush=True)
        else:
            if monitor:
                monitor.check()
            if len(replies) != count:
                raise ValueError("incomplete evaluation batch")
            for i, (result, counts) in zip(indices, replies, strict=True):
                payload = {"input": digest(rows[i]), "result": result, "tokens": counts}
                seal(cache / f"{i:06}.json", payload | {"sha256": digest(payload)})
                results[i] = result
                usage.update(counts)
            start += count
            speed = start / max(time.monotonic() - clock, 1e-6)
            peak = max(monitor.peak if monitor else 0, torch.cuda.max_memory_reserved() if judge.cfg.device == "cuda" else 0)
            print(
                directory.name,
                name,
                f"{len(results)}/{len(rows)} batch={count} budget={budget}",
                f"rows_s={speed:.3f} peak_vram_bytes={peak}",
                flush=True,
            )
            continue
        # Exit the exception scope first so the traceback no longer pins the failed KV cache.
        gc.collect()
        if judge.cfg.device == "cuda":
            torch.cuda.empty_cache()
    ordered = [results[i] for i in range(len(rows))]
    publish(directory / f"{name}.jsonl", map(encoded, ordered))
    for key, value in usage.items():
        tokens[key] += value
    return ordered


def warm_votes(rows: list[dict], workers: int = 2) -> None:
    """Prepare the math-only equivalence cache without inspecting model probabilities or labels."""
    by_id = {}
    for row in rows:
        if row["domain"] == "math":
            by_id.setdefault(row["problem_id"], []).append(row["solution"])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(_classes, map(tuple, by_id.values())):
            pass


def evaluate(
    root: Path,
    holdout: Path | None,
    model_path: Path | None,
    *,
    batch_size: int = 32,
    workers: int = 1,
    reuse: Path | None = None,
    frozen_verdicts: bool = False,
    backend: str = "hf",
    vllm_python: Path | None = None,
    eager: bool = False,
    monitor=None,
    chunk_size: int = 512,
) -> dict:
    """Evaluate five policies sequentially. Replay immutable CPU results in a frozen run."""
    import torch

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if backend not in ("hf", "vllm") or (backend == "vllm" and not (vllm_python and model_path and monitor)):
        raise ValueError("vLLM requires a local model, interpreter and memory monitor")
    rows, keys, pb = grade_pool(root, holdout, workers=workers, reuse=reuse, frozen_verdicts=frozen_verdicts)
    folder = root / "eval-all"
    if model_path is not None:
        original = torch.cuda.get_per_process_memory_fraction()
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(original, 18_900_000_000 / total))
    runtime = {}
    try:
        expected = json.loads((folder / "frozen.json").read_bytes())["math_classes"] if frozen_verdicts else None
        table = freeze_math_classes(folder / "math_classes.json", rows, workers=workers, expected=expected) if rows else None
        for i, arm in enumerate(ARMS):
            out = folder / arm
            out.mkdir(exist_ok=True, parents=True)
            print("Evaluating", arm, flush=True)
            train = root / f"arm{i}"
            fast = backend == "vllm" and i != 1
            size = chunk_size if fast else 64 if i == 1 and model_path else batch_size
            if monitor:
                monitor.check()
            tokens = {"prompt_tokens": 0, "completion_tokens": 0}
            context = (
                VLLMJudge(
                    train,
                    model_path=model_path,
                    python=vllm_python,
                    scratch=root / ".state",
                    on_peak=monitor.reserve,
                    external_peak=lambda: monitor.smi,
                    eager=eager,
                )
                if fast
                else nullcontext(Judge(train, model_path=model_path))
            )
            with context as judge:
                kw = {"batch_size": size, "accelerated": fast, "monitor": monitor}
                pred = batch_stream(out, "predictions", rows, judge, tokens, **kw)
                batch_stream(out, "process", pb, judge, tokens, **kw)
                first = [r for r in pred[::16] if r["label"] is not None]
                batch_stream(out, "audits", first, judge, tokens, keys=keys, **kw)
                runtime[arm] = (judge.runtime if fast else {"backend": "hf", "adapter": "default" if i else "base"}) | {
                    "batch_size": size
                }
            del judge, context
            gc.collect()
            if model_path is not None:
                torch.cuda.empty_cache()
            publish(out / "curves.jsonl", map(encoded, tts_evaluate(pred, math_classes=table)))
            publish(out / "dynamics.jsonl", (train / "train.jsonl").read_text().splitlines() if i >= 3 else [])
            publish(out / "usage.json", [encoded(tokens)])
        return runtime
    finally:
        if model_path is not None:
            torch.cuda.set_per_process_memory_fraction(original)
