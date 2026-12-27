"""Rebuild exactly the MBPP+ slots in a fresh directory, retaining the sealed v3 pool."""

import argparse
import asyncio
import fcntl
import json
import os
import re
from dataclasses import asdict
from pathlib import Path

import httpx

from verigen_rl.data._ledger import digest, encoded, journal
from verigen_rl.data.generators import Generation
from verigen_rl.schemas import CandidateSolution
from verigen_rl.utils.seal import checksum, seal

if __package__:
    from . import prepare_holdout as ood
else:
    import prepare_holdout as ood


def import_unaffected(target: Path, public: dict, samples: list, config: dict) -> int:
    """Copy verified responses into a new journal without editing the original ledger."""
    count = 0
    with journal(target, "ood", config) as log:
        for c in samples:
            p = public[c.problem_id]
            if p.dataset == "MBPP+":
                continue
            cid, prompt, seed = ood._request(p, c.sample_index, config["provider"])
            if (cid, seed) != (c.candidate_id, c.seed):
                raise ValueError("unchanged slot lost its request identity")
            key = "raw:" + digest([cid, prompt, seed])
            value = encoded(asdict(Generation(c.solution, c.prompt_tokens, c.completion_tokens)))
            if log.read(key) is None:
                log.commit(key, value)
            if log.require(key) != value:
                raise ValueError("conflict in imported response")
            count += 1
    return count


async def _status(response: httpx.Response) -> None:
    """Limit diagnostics to service error identifiers. Never log headers, prompts or provider messages."""
    if response.status_code != 400:
        return
    await response.aread()
    try:
        error = response.json()["error"]
        fields = [str(error.get(k)) for k in ("code", "type", "param")]
        if all(re.fullmatch(r"[a-zA-Z0-9_]{1,40}", v) for v in fields):
            print("HTTP 400", *fields, flush=True)
    except (ValueError, KeyError, TypeError, AttributeError):
        return


async def _resume(target: Path, affected: dict, model, inputs: dict, count: int) -> list:
    async with ood.pooled([model], count):
        model.client.event_hooks["response"].append(_status)
        return await ood._sample(target, affected, model, inputs, concurrency=count, allow_remote_ood=True)


def repair(root: Path, source: Path, target: Path, providers: Path, *, send: bool = False) -> None:
    test, sources, held, used = ood._upstream(root)
    old = json.loads((source / "manifest.json").read_bytes())
    distill = checksum(root / "distill-sft/manifest.json")
    if old["mode"] != "benchmark" or old["distill_sha256"] != distill or old["sources"] != sources:
        raise ValueError("unexpected source run")
    files = {name: checksum(source / name) for name in ("keys.jsonl", "process.jsonl", "pool.jsonl")}
    if old["files"] != files or checksum(source / "ood_config.json") != old["ood_config_sha256"]:
        raise ValueError("damaged v3 holdout")
    cfg = ood.load_yaml(providers)
    count = ood.request_limit(cfg)
    model = ood._provider(cfg, held, used, allow_remote_ood=True, resolve=False)
    inputs = {"distill": distill, **{k: files[k] for k in ("keys.jsonl", "process.jsonl")}}
    config = ood._config(model, inputs, count)
    if (config["endpoint_host"], config["provider"]["api_model"]) != ("api.openai.com", "gpt-4.1-mini"):
        raise ValueError("unexpected OOD endpoint or model")
    original = ood._check_keys(source, test, legacy=True)
    samples = [CandidateSolution.model_validate(r) for r in ood._rows(source / "pool.jsonl")]
    ood._check_pool(samples, original, held)
    evidence = ood._sampling_record(source, inputs, original, samples, config)
    if not evidence or any(old[k] != v for k, v in evidence.items()):
        raise ValueError("missing or inconsistent OOD receipts")
    for name in ("keys.jsonl", "process.jsonl"):
        if not (target / name).exists():
            with (target / name).open("xb") as dest:
                dest.write((source / name).read_bytes())
        if checksum(target / name) != files[name]:
            raise ValueError("modified private key export")
    public = dict(original)
    for row in ood._rows(target / "keys.jsonl"):
        pid = row["problem_id"]
        if public[pid].dataset == "MBPP+":
            public[pid] = ood.with_interface(public[pid], row.get("entry_point"))
    affected = {pid: p for pid, p in public.items() if p.dataset == "MBPP+"}
    if len(affected) != 378 or any(public[k].prompt == original[k].prompt for k in affected):
        raise ValueError("unexpected affected set")
    active = target / "pool.jsonl"
    if not active.exists():
        if (target / "manifest.json").exists():
            raise ValueError("sealed pool is missing")
        n = import_unaffected(target, public, samples, config)
        print(f"Original verified. Reused {n} slots. Rebuild {len(affected) * 16} MBPP+ slots.", flush=True)
        if not send:
            return
        model = ood._provider(cfg, held, used, allow_remote_ood=True)
        generated = asyncio.run(_resume(target, affected, model, inputs, count))
        index = {(c.problem_id, c.sample_index): c for c in generated}
        merged = [index.get((c.problem_id, c.sample_index), c) for c in samples]
        ood._check_pool(merged, public, held)
        ood._sampling_record(target, inputs, public, merged, config)
        ood._write_pool(active, merged)
    final = [CandidateSolution.model_validate(r) for r in ood._rows(active)]
    for a, b in zip(samples, final, strict=True):
        changed = a.problem_id in affected
        if (
            (a.problem_id, a.sample_index) != (b.problem_id, b.sample_index)
            or (changed and a.candidate_id == b.candidate_id)
            or (not changed and a != b)
        ):
            raise ValueError("unexpected slot replacement")
    ood.prepare(root, target, None)
    record = {
        "mode": "benchmark",
        "source": checksum(source / "manifest.json"),
        "target": checksum(target / "manifest.json"),
        "scope": "MBPP+",
        "replaced": len(affected) * 16,
        "reused": len(samples) - len(affected) * 16,
        "public_prompt_sha256": digest({pid: p.prompt for pid, p in affected.items()}),
    }
    path = target / "repair.json"
    if not path.exists():
        seal(path, record)
    if json.loads(path.read_bytes()) != record:
        raise ValueError("inconsistent repair provenance")
    print("Verified MBPP+ repair", encoded(record), flush=True)


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run-dir", "source", "target", "providers"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--allow-remote-ood", action="store_true", help="Permit sampling only missing MBPP+ requests")
    a = parser.parse_args()
    root, source, target = (d.resolve() for d in (a.run_dir, a.source, a.target))
    if any(target.is_relative_to(d) or d.is_relative_to(target) for d in (root, source)):
        parser.error("use a fresh independent directory")
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    for d in (root, source, target):
        if d.stat().st_uid != os.getuid() or d.stat().st_mode & 0o077 or any(f.is_symlink() for f in d.iterdir()):
            raise PermissionError("expected owned private directories without redirects")
    with (target / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        repair(root, source, target, a.providers, send=a.allow_remote_ood)


if __name__ == "__main__":
    main()
