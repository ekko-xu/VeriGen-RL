"""Immutable receipts for stages within one private run directory."""

import json
import os
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

from verigen_rl.data._ledger import digest, encoded

DEPS = {
    "prepare-data": (),
    "sample-pool": ("prepare-data",),
    "distill-sft": ("sample-pool",),
    **{f"arm{i}": ("distill-sft",) + (("arm2",) if i >= 3 else ()) for i in range(5)},
    "eval-all": tuple(f"arm{i}" for i in range(5)),
    "build-report": ("eval-all",),
}


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def seal(path: Path, record: dict) -> None:
    """Publish atomically without replacing an earlier success, even on concurrent retries."""
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp") as f:
        f.write((encoded(record) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def verify(root: Path, stage: str, mode: str, seen: set | None = None) -> dict:
    """Recompute every input and output hash before reuse or inclusion in a report."""
    seen = set() if seen is None else seen
    if stage not in DEPS or not (root / stage).resolve().is_relative_to(root.resolve()):
        raise ValueError("external stage")
    record = json.loads((root / stage / "manifest.json").read_bytes())
    if (record["stage"], record["mode"], record["exit_status"]) != (stage, mode, 0) or not record["files"]:
        raise ValueError(f"invalid or mixed manifest: {stage}")
    if set(record["requires"]) != set(DEPS[stage]):
        raise ValueError("missing or extraneous dependencies")
    if stage not in seen:
        seen.add(stage)
        if digest(record["files"]) != record["data_sha256"]:
            raise ValueError("invalid data fingerprint")
        for parent, sha in record["requires"].items():
            verify(root, parent, mode, seen)
            if checksum(root / parent / "manifest.json") != sha:
                raise ValueError("upstream receipt changed")
        for name, sha in record["files"].items():
            if not (root / name).resolve().is_relative_to(root.resolve()) or checksum(root / name) != sha:
                raise ValueError(f"changed artifact: {name}")
    return record
