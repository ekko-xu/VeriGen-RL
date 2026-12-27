"""Validate a private OOD export. Remote HTTPS requires --sample --allow-remote-ood."""

import argparse
import ast
import asyncio
import fcntl
import json
import os
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

from verigen_rl.data import AnswerKey, OpenAICompatibleGenerator
from verigen_rl.data._ledger import Ledger, bounded, digest, encoded, journal, settings
from verigen_rl.data.dataset_builder import _SOURCES, _TRAIN
from verigen_rl.schemas import CandidateSolution, ProblemRecord
from verigen_rl.schemas.records import read_manifest
from verigen_rl.training.data import load_data
from verigen_rl.utils.seal import checksum, seal, verify
from verigen_rl.verifiers import verify_math
from verigen_rl.verifiers.code_verifier import _suite

if __package__:
    from .holdout_interface import with_interface
    from .provider_config import LOOPBACK, SYNTHETIC, check_ood, load_yaml, pooled, provider, validate
    from .provider_config import concurrency as request_limit
    from .provider_config import reserved as _reserved
    from .run_4090_pipeline import FILES, PREP
else:
    from holdout_interface import with_interface
    from provider_config import LOOPBACK, SYNTHETIC, check_ood, load_yaml, pooled, provider, validate
    from provider_config import concurrency as request_limit
    from provider_config import reserved as _reserved
    from run_4090_pipeline import FILES, PREP

SLOTS = range(16)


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


def _check_keys(folder: Path, test: list[ProblemRecord], *, legacy: bool = False) -> dict[str, ProblemRecord]:
    """Check complete coverage and syntax. Never execute private Python tests in this process."""
    public = {p.problem_id: p for p in test if p.dataset != "ProcessBench"}
    pending = set(public)
    for row in _rows(folder / "keys.jsonl"):
        pid = row.pop("problem_id")
        if pid not in pending:
            raise ValueError("duplicate or unexpected key")
        pending.remove(pid)
        key = AnswerKey(**row)
        if not legacy:
            public[pid] = with_interface(public[pid], key.entry_point)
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


def _provider(
    path: Path | dict, held: set[str], used: set[str], *, allow_remote_ood: bool = False, resolve: bool = True
) -> OpenAICompatibleGenerator:
    cfg = load_yaml(path) if isinstance(path, Path) else path
    if cfg.keys() & {"generators", "teacher"}:
        validate(cfg, require_ood=True)
    model = provider(cfg.get("ood"), ood=True, allow_remote_ood=allow_remote_ood, resolve=resolve)
    check_ood(model, held, used)
    return model


def _config(model: OpenAICompatibleGenerator, inputs: dict, concurrency: int) -> dict:
    host = httpx.URL(model.base_url).host
    return {
        "provider": settings(model),
        "inputs": inputs,
        "version": 2,
        "concurrency": concurrency,
        "remote_ood": host not in LOOPBACK,
        "endpoint_host": host,
    }


def _request(p: ProblemRecord, i: int, identity: dict) -> tuple[str, str, int]:
    instruction = r"Show your work and end with \boxed{...}." if p.domain == "math" else "Return only executable Python source."
    prompt = p.prompt + "\n" + instruction
    cid = digest([p.problem_id, prompt, i, identity])
    return cid, prompt, int(cid[:8], 16)


async def _sample(
    folder: Path,
    public: dict,
    model: OpenAICompatibleGenerator,
    inputs: dict,
    *,
    concurrency: int = 4,
    allow_remote_ood: bool = False,
) -> list[CandidateSolution]:
    """Only the public question and a fixed domain instruction enter a request."""
    config = _config(model, inputs, concurrency)
    if config["remote_ood"] and not (allow_remote_ood and model.api_key and httpx.URL(model.base_url).scheme == "https"):
        raise ValueError("remote OOD requires explicit opt-in, HTTPS and credentials")
    count = 0
    failures = []
    with journal(folder, "ood", config) as log:

        async def generate(pair: tuple[ProblemRecord, int]) -> CandidateSolution | None:
            nonlocal count
            p, i = pair
            cid, prompt, seed = _request(p, i, config["provider"])
            if failures:
                return None
            try:
                response = await log.call(cid, model, prompt, seed)
            except (RuntimeError, ValueError) as exc:
                # Stop dispatch, but let other paid requests reach the durable journal.
                print(f"Failed OOD slot {cid} ({type(exc).__name__})", flush=True)
                failures.append(exc)
                return None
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

        async with pooled([model], concurrency):
            rows = await bounded(((p, i) for p in public.values() for i in SLOTS), generate, concurrency)
            if failures:
                raise failures[0]
            return rows


def _sampling_record(folder: Path, inputs: dict, public: dict, samples: list[CandidateSolution], expected: dict | None) -> dict:
    """Recover provenance after pool publication, including a restart without credentials."""
    path, ledger = folder / "ood_config.json", folder / "ledger.sqlite"
    if not path.exists() and not ledger.exists():
        if expected:
            raise ValueError("cannot assign a provider to a pre-existing unjournaled pool")
        return {}  # Separately supplied, offline export.
    config = json.loads(path.read_bytes(), object_pairs_hook=_object)
    if config["inputs"] != inputs or (expected is not None and config != expected):
        raise ValueError("OOD config changed")
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        log = Ledger(db, "ood")
        if log.require("config") != encoded(config):
            raise ValueError("OOD config differs from journal")
        log.check_size(len(samples) + 1)
        model = config["provider"]
        for c in samples:
            cid, prompt, seed = _request(public[c.problem_id], c.sample_index, model)
            raw = log.response(cid, prompt, seed)
            if (c.candidate_id, c.seed, c.solution, c.prompt_tokens, c.completion_tokens) != (
                cid,
                seed,
                raw.text,
                raw.prompt_tokens,
                raw.completion_tokens,
            ) or (c.generator_id, c.generator_revision, c.temperature) != (
                model["generator_id"],
                model["revision"],
                model["temperature"],
            ):
                raise ValueError("OOD pool differs from journal")
    return {"remote_ood": config["remote_ood"], "endpoint_host": config["endpoint_host"], "ood_config_sha256": checksum(path)}


def _write_pool(path: Path, rows: list[CandidateSolution]) -> None:
    with NamedTemporaryFile(dir=path.parent) as f:
        for c in rows:
            f.write(c.model_dump_json().encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def prepare(root: Path, folder: Path, providers: Path | None, *, allow_remote_ood: bool = False) -> None:
    """Publish at most one immutable manifest and never replace supplied private files."""
    test, sources, held, used = _upstream(root)
    upstream = root / "distill-sft/manifest.json"
    receipt = checksum(upstream)
    manifest, pool = folder / "manifest.json", folder / "pool.jsonl"
    files = {name: checksum(folder / name) for name in ("keys.jsonl", "process.jsonl")}
    public = _check_keys(folder, test)
    inputs = {"distill": receipt, **files}
    expected = None
    if providers is not None:
        cfg = load_yaml(providers)
        n = request_limit(cfg)
        missing = not pool.exists() and not manifest.exists()
        model = _provider(cfg, held, used, allow_remote_ood=allow_remote_ood, resolve=missing)
        expected = _config(model, inputs, n)
        if missing:
            samples = asyncio.run(_sample(folder, public, model, inputs, concurrency=n, allow_remote_ood=allow_remote_ood))
            _check_pool(samples, public, held)
            _write_pool(pool, samples)
    files[pool.name] = checksum(pool)
    samples = [CandidateSolution.model_validate(r) for r in _rows(pool)]
    _check_pool(samples, public, held)
    provenance = _sampling_record(folder, inputs, public, samples, expected)
    if any(checksum(folder / name) != sha for name, sha in files.items()) or checksum(upstream) != receipt:
        raise ValueError("inputs changed during preparation")
    record = {"mode": "benchmark", "files": files, "sources": sources, "distill_sha256": receipt, **provenance}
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
    parser.add_argument("--allow-remote-ood", action="store_true", help="permit evaluation-only HTTPS sampling using key_env")
    args = parser.parse_args(argv)
    if args.allow_remote_ood and not args.sample:
        parser.error("--allow-remote-ood requires --sample and --providers")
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
        prepare(root, folder, args.providers, allow_remote_ood=args.allow_remote_ood)


if __name__ == "__main__":
    os.umask(0o077)
    main()
