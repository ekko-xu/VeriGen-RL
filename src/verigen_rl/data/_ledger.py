"""Shared, single-writer journal. Cache responses before doing downstream work."""

import asyncio
import fcntl
import json
import sqlite3
import subprocess
from collections.abc import Awaitable, Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import TYPE_CHECKING

from verigen_rl.schemas.records import BenchmarkManifest, RunManifest, read_manifest

from .generators import Generation, Generator, OpenAICompatibleGenerator, check_training_host
from .leakage_guard import assert_zero_leakage

if TYPE_CHECKING:
    from .dataset_builder import DatasetBundle


def encoded(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(value: object) -> str:
    return sha256(encoded(value).encode()).hexdigest()


def publish(path: Path, lines: Iterable[str]) -> None:
    """Publish a complete snapshot, never append results from previous attempts."""
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
        try:
            for line in lines:
                f.write(line + "\n")
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def ensure_manifest(output: Path, fingerprint: str, *, seed: int, pinned: bool = False, frozen: bool = False) -> RunManifest:
    """Bind this preparation run to the SFT arm. Bind the source tier into the cache key."""
    path = output / "run_manifest.json"
    package = Path(__file__).resolve().parents[1]
    sources = {
        str(file.relative_to(package)): sha256(file.read_bytes()).hexdigest()
        for module in ("data", "schemas", "verifiers", "rewards")
        for file in (package / module).iterdir()
        if file.suffix in {".py", ".json"}
    }
    if frozen:
        # Rebuild the exact preparation fingerprint from the sealed parent commit, never execute historical code.
        rev = json.loads((output.parent / "prepare-data/manifest.json").read_bytes())["git_commit"]
        if not pinned or rev != "8df6a187e4417cee2729fb553e2cef1236ee62eb" or not path.is_file():
            raise ValueError("expected the original v3 benchmark snapshot")
        for k in sources:
            original = subprocess.check_output(["git", "show", f"{rev}:src/verigen_rl/{k}"], cwd=package)
            sources[k] = sha256(original).hexdigest()
    cls = BenchmarkManifest if pinned else RunManifest
    config = digest(["preparation-v2", pinned, fingerprint, seed, sources])
    previous = cls.model_validate_json(path.read_bytes()) if path.exists() else None
    run = {"run_id": "prep-" + config[:20], "mode": "benchmark" if pinned else "synthetic_smoke", "arm": 2, "device": "cpu"}
    run.update(model_id="verigen-data", model_revision="v0.3", seed=seed, config_sha256=config, data_sha256=fingerprint)
    record = cls(**run, created_at=previous.created_at if previous else datetime.now(UTC))
    if previous and previous != record:
        raise ValueError("dataset, implementation or manifest changed; use a fresh directory")
    if not previous and not frozen:
        publish(path, [record.model_dump_json()])
    return record


def checked_run(bundle: "DatasetBundle", output: Path, *, frozen: bool = False) -> RunManifest:
    """Reaudit before dispatch, binding the in-memory records to the exact files."""
    path = output / "split_audit.json"
    prior = json.loads(path.read_text(encoding="utf-8"))
    with TemporaryDirectory() as tmp:
        audit = assert_zero_leakage(bundle.train, bundle.val, bundle.test, Path(tmp) / path.name)
    if prior != audit:
        raise ValueError("stale or inconsistent split audit")
    for split, expected in audit["input_sha256"].items():
        stem = "val" if split == "validation" else split
        if sha256((output / f"{stem}.jsonl").read_bytes()).hexdigest() != expected:
            raise ValueError("public split changed since audit")
    record = read_manifest(output / "run_manifest.json")
    return ensure_manifest(output, audit["fingerprint"], seed=record.seed, pinned=record.mode == "benchmark", frozen=frozen)


def settings(model: Generator) -> dict:
    """Only public identity fields enter the cache key, never client or credential repr."""
    info = {
        k: getattr(model, k, None)
        for k in ("generator_id", "revision", "temperature", "max_new_tokens", "model_path", "token_field", "send_seed", "device")
    }
    if isinstance(model, OpenAICompatibleGenerator):
        info["send_temperature"] = model.send_temperature
    if isinstance(getattr(model, "model", None), str):
        info["api_model"] = model.model
    info["endpoint_sha256"] = digest(getattr(model, "base_url", None))
    info["backend"] = type(model).__qualname__
    return info


class Ledger:
    """Committed rows survive interruption. An uncommitted network call may be retried."""

    def __init__(self, db: sqlite3.Connection, stage: str) -> None:
        self.db, self.stage = db, stage

    def read(self, key: str) -> str | None:
        row = self.db.execute("SELECT payload FROM jobs WHERE stage=? AND id=?", (self.stage, key)).fetchone()
        return row[0] if row else None

    def require(self, key: str) -> str:
        if (value := self.read(key)) is None:
            raise ValueError(f"missing {self.stage} job")
        return value

    def response(self, key: str, prompt: str, seed: int) -> Generation:
        raw = self.require("raw:" + digest([key, prompt, seed]))
        try:
            result = Generation(**json.loads(raw))
        except TypeError as exc:
            raise ValueError("malformed raw response") from exc
        if raw != encoded(asdict(result)):
            raise ValueError("invalid raw response encoding")
        return result

    def check_size(self, n: int) -> None:
        if self.db.execute("SELECT count(*) FROM jobs WHERE stage=?", (self.stage,)).fetchone()[0] != n:
            raise ValueError(f"unexpected {self.stage} jobs")

    def commit(self, key: str, payload: str) -> None:
        self.db.execute("INSERT INTO jobs VALUES (?,?,?)", (self.stage, key, payload))

    async def call(self, key: str, model: Generator, prompt: str, seed: int) -> Generation:
        if self.stage != "ood" and isinstance(model, OpenAICompatibleGenerator):
            check_training_host(model.host)
        request = "raw:" + digest([key, prompt, seed])
        if cached := self.read(request):
            return Generation(**json.loads(cached))
        result = await model.generate(prompt, seed=seed)
        self.commit(request, encoded(asdict(result)))
        return result


@contextmanager
def replay(root: Path, stage: str, run: RunManifest) -> Iterator[tuple[Ledger, dict]]:
    """Check immutable stage identity before reading any cached job."""
    with closing(sqlite3.connect((root / "ledger.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        log = Ledger(db, stage)
        cfg = json.loads((root / f"{stage}_config.json").read_bytes())
        if log.require("config") != encoded(cfg) or (cfg["run_id"], cfg["data"]) != (run.run_id, run.data_sha256):
            raise ValueError(f"invalid {stage} config")
        yield log, cfg


@contextmanager
def journal(path: Path, stage: str, config: dict) -> Iterator[Ledger]:
    """One process at a time, many asynchronous requests within the writer."""
    with (path / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(sqlite3.connect(path / "ledger.sqlite", isolation_level=None)) as db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("CREATE TABLE IF NOT EXISTS jobs(stage TEXT,id TEXT,payload TEXT,PRIMARY KEY(stage,id))")
            ledger = Ledger(db, stage)
            previous = ledger.read("config")
            spec = encoded(config)
            if previous is None:
                ledger.commit("config", spec)
            elif previous != spec:
                raise ValueError(f"{stage} config changed; choose a fresh directory")
            publish(path / f"{stage}_config.json", [spec])
            yield ledger


async def bounded[T, R](jobs: Iterable[T], fn: Callable[[T], Awaitable[R]], concurrency: int) -> list[R]:
    """Bound outstanding tasks, retain deterministic order and drain on failure."""
    if type(concurrency) is not int or not 1 <= concurrency <= 32:
        raise ValueError("concurrency must be in [1, 32]")
    source = iter(enumerate(jobs))
    rows: dict[int, R] = {}

    async def worker() -> None:
        for i, job in source:
            rows[i] = await fn(job)

    workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
    try:
        await asyncio.gather(*workers)
    finally:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    return [rows[i] for i in range(len(rows))]
