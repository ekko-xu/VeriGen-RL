"""Validate a private OOD export. Only explicit --sample contacts a loopback chat endpoint."""

import argparse
import ast
import asyncio
import fcntl
import json
import os
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
import yaml

from verigen_rl.data import AnswerKey, OpenAICompatibleGenerator
from verigen_rl.data._ledger import bounded, digest, journal, settings
from verigen_rl.data.dataset_builder import _SOURCES, _TRAIN
from verigen_rl.schemas import CandidateSolution, ProblemRecord
from verigen_rl.schemas.records import read_manifest
from verigen_rl.training.data import load_data
from verigen_rl.utils.seal import checksum, seal, verify
from verigen_rl.verifiers import verify_math
from verigen_rl.verifiers.code_verifier import _suite

if __package__:
    from .run_4090_pipeline import FILES, PREP, provider
else:
    from run_4090_pipeline import FILES, PREP, provider

SLOTS = range(16)
SYNTHETIC = re.compile("fixture|synthetic|smoke|tiny|mock|dummy|random", re.IGNORECASE)


def _object(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _rows(path: Path) -> Iterator[dict]:
    with path.open("rb") as f:
        for line in f:
            record = json.loads(line, object_pairs_hook=_object)
            if not isinstance(record, dict):
                raise TypeError("expected a JSON object per line")
            yield record


def _sources(test: list[ProblemRecord]) -> dict:
    counts = {name: s.count for name, s in _SOURCES.items() if name not in _TRAIN}
    if Counter(p.dataset for p in test) != counts or len({p.problem_id for p in test}) != len(test):
        raise ValueError("need complete, unique benchmark records")
    snapshots = {}
    for p in test:
        if not re.fullmatch("[0-9a-f]{64}", p.revision) or snapshots.setdefault(p.dataset, p.revision) != p.revision:
            raise ValueError("inconsistent held-out source digest")
    return snapshots


def _reserved(pool: dict, teacher: dict) -> tuple[set[str], set[str]]:
    seen = set()
    if not pool["models"]:
        raise ValueError("missing sampling providers")
    for model in [*pool["models"], teacher["teacher"]]:
        ids = {model["generator_id"], model.get("api_model") or model["generator_id"]}
        if model["backend"] not in {"OpenAICompatibleGenerator", "TransformersGenerator"} or any(
            SYNTHETIC.search(k) for k in (*ids, model["revision"], model.get("model_path") or "")
        ):
            raise ValueError("synthetic upstream provider")
        seen.update(k.casefold() for k in ids)
    held = set(pool["held_out"])
    if not held or any(not k or k.casefold() in seen or SYNTHETIC.search(k) for k in held):
        raise ValueError("reserve a generator distinct from training and teacher")
    return held, seen


def _upstream(root: Path) -> tuple:
    seen = set()
    for stage in reversed(PREP):
        receipt = verify(root, stage, "benchmark", seen)
        if not {f"data/{n}" for n in FILES[stage].split()} <= receipt["files"].keys():
            raise ValueError("incomplete data stage")
    data = root / "data"
    if read_manifest(data / "run_manifest.json").mode != "benchmark":
        raise ValueError("only benchmark data may enter this command")
    test = [ProblemRecord.model_validate(r) for r in _rows(data / "test.jsonl")]
    sources = _sources(test)
    held, used = _reserved(*(json.loads((data / f"{k}_config.json").read_bytes()) for k in ("pool", "teacher")))
    load_data(data)  # Recheck the split audit, candidate journal and distillation receipts.
    return test, sources, held, used


def _check_keys(folder: Path, test: list[ProblemRecord]) -> dict[str, ProblemRecord]:
    """Check complete coverage and syntax. Never execute private Python tests in this process."""
    public = {p.problem_id: p for p in test if p.dataset != "ProcessBench"}
    pending = set(public)
    for row in _rows(folder / "keys.jsonl"):
        pid = row.pop("problem_id")
        if pid not in pending:
            raise ValueError("duplicate or unexpected key")
        pending.remove(pid)
        key = AnswerKey(**row)
        if public[pid].domain == "math":
            if not isinstance(key.answer, str) or key.base_tests or key.plus_tests or not verify_math(key.answer, key.answer):
                raise ValueError(f"unsupported mathematical key for {pid}")
        else:
            if key.answer is not None:
                raise ValueError("unexpected answer on code key")
            for tier in (key.base_tests, key.plus_tests):
                tree = ast.parse(_suite(tier))
                if not any(isinstance(n, ast.Assert) for n in ast.walk(tree)):
                    raise ValueError(f"missing assertion tier for {pid}")
    if pending:
        raise ValueError("incomplete keys")
    missing = {p.problem_id for p in test if p.dataset == "ProcessBench"}
    for r in _rows(folder / "process.jsonl"):
        if set(r) != {"problem_id", "first_error_step", "solution"} or r["problem_id"] not in missing:
            raise ValueError("duplicate or unexpected ProcessBench record")
        step, text = r["first_error_step"], r["solution"]
        if type(step) is not int or step < -1 or not isinstance(text, str) or not text.strip():
            raise ValueError("invalid ProcessBench record")
        missing.remove(r["problem_id"])
    if missing:
        raise ValueError("incomplete ProcessBench export")
    return public


def _check_pool(rows: Iterable[CandidateSolution], public: dict, held: set[str]) -> None:
    slots = {(pid, i) for pid in public for i in SLOTS}
    ids, revisions = set(), {}
    for c in rows:
        slot = (c.problem_id, c.sample_index)
        if slot not in slots or c.candidate_id in ids:
            raise ValueError("unexpected or duplicate candidate")
        ids.add(c.candidate_id)
        slots.remove(slot)
        if c.generator_id not in held or SYNTHETIC.search(c.generator_revision):
            raise ValueError("unexpected OOD source")
        if revisions.setdefault(c.generator_id, c.generator_revision) != c.generator_revision:
            raise ValueError("inconsistent generator revision")
        if c.temperature is None or not c.prompt_tokens or not c.completion_tokens:
            raise ValueError("missing generation usage")
    if slots:
        raise ValueError("incomplete 16-slot pool")


def _provider(path: Path, held: set[str], used: set[str]) -> OpenAICompatibleGenerator:
    spec = yaml.safe_load(path.read_text())["ood"]
    if "client" in spec or "api_key" in spec:
        raise ValueError("only environment key names via key_env are allowed")
    url = httpx.URL(spec["base_url"])
    if url.host not in {"127.0.0.1", "::1"}:
        raise ValueError("OOD sampling requires a literal loopback endpoint")
    model = provider(spec)
    if (
        model.generator_id not in held
        or (model.model or model.generator_id).casefold() in used
        or any(SYNTHETIC.search(x) for x in (model.generator_id, model.model or "", model.revision))
    ):
        raise ValueError("unexpected OOD provider")
    return model


async def _sample(folder: Path, public: dict, model: OpenAICompatibleGenerator, inputs: dict) -> list[CandidateSolution]:
    """Only the public question and a fixed domain instruction enter a request."""
    identity = settings(model)
    count = 0
    with journal(folder, "ood", {"provider": identity, "inputs": inputs, "version": 1}) as log:

        async def generate(pair: tuple[ProblemRecord, int]) -> CandidateSolution:
            nonlocal count
            p, i = pair
            instruction = (
                r"Show your work and end with \boxed{...}." if p.domain == "math" else "Return only executable Python source."
            )
            prompt = p.prompt + "\n" + instruction
            cid = digest([p.problem_id, prompt, i, identity])
            seed = int(cid[:8], 16)
            response = await log.call(cid, model, prompt, seed)
            count += 1
            if count % 32 == 0:
                print(f"OOD {count}/{len(public) * 16}", flush=True)
            return CandidateSolution(
                problem_id=p.problem_id,
                candidate_id=cid,
                sample_index=i,
                seed=seed,
                solution=response.text,
                generator_id=model.generator_id,
                generator_revision=model.revision,
                temperature=model.temperature,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
            )

        return await bounded(((p, i) for p in public.values() for i in SLOTS), generate, 4)


def _write_pool(path: Path, rows: list[CandidateSolution]) -> None:
    with NamedTemporaryFile(dir=path.parent) as f:
        for c in rows:
            f.write(c.model_dump_json().encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def prepare(root: Path, folder: Path, providers: Path | None) -> None:
    """Publish at most one immutable manifest and never replace supplied private files."""
    test, sources, held, used = _upstream(root)
    upstream = root / "distill-sft/manifest.json"
    receipt = checksum(upstream)
    manifest, pool = folder / "manifest.json", folder / "pool.jsonl"
    files = {name: checksum(folder / name) for name in ("keys.jsonl", "process.jsonl")}
    public = _check_keys(folder, test)
    if providers is not None and not pool.exists() and not manifest.exists():
        model = _provider(providers, held, used)
        samples = asyncio.run(_sample(folder, public, model, {"distill": receipt, **files}))
        _check_pool(samples, public, held)
        _write_pool(pool, samples)
    files[pool.name] = checksum(pool)
    _check_pool((CandidateSolution.model_validate(r) for r in _rows(pool)), public, held)
    if any(checksum(folder / name) != sha for name, sha in files.items()) or checksum(upstream) != receipt:
        raise ValueError("inputs changed during preparation")
    record = {"mode": "benchmark", "files": files, "sources": sources, "distill_sha256": receipt}
    if manifest.exists():
        if json.loads(manifest.read_bytes()) != record:
            raise ValueError("existing holdout receipt differs")
    else:
        seal(manifest, record)
    print("Verified private OOD export", manifest, flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--sample", action="store_true", help="generate only a missing pool using providers.ood")
    parser.add_argument("--providers", type=Path)
    args = parser.parse_args(argv)
    if bool(args.providers) != args.sample:
        parser.error("--sample and --providers must be supplied together")
    root, folder = args.run_dir.resolve(), args.holdout.resolve()
    if folder == root or folder.is_relative_to(root / "data") or root.is_relative_to(folder):
        raise ValueError("use a distinct private holdout directory")
    for d in (root, folder):
        if d.stat().st_uid != os.getuid() or d.stat().st_mode & 0o077:
            raise PermissionError("expected private directories with mode 0700")
    if any(p.is_symlink() for p in folder.iterdir()):
        raise ValueError("refuse redirected holdout inputs")
    with (folder / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(root, folder, args.providers if args.sample else None)


if __name__ == "__main__":
    os.umask(0o077)
    main()
