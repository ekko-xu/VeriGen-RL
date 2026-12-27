"""Verify Phase 2 inputs before loading model weights."""

from dataclasses import dataclass
from pathlib import Path

from verigen_rl.data import DatasetBundle, PoolItem
from verigen_rl.data._ledger import checked_run, digest, replay
from verigen_rl.data.candidate_pool import read_pool
from verigen_rl.data.sft_distill import _INSTRUCTIONS, distilled, judge_prompt, requests
from verigen_rl.schemas import ProblemRecord

__all__ = ["TrainingData", "judge_prompt", "load_data"]


@dataclass(frozen=True)
class TrainingData:
    """Natural candidates and aligned ORM/SFT supervision."""

    fingerprint: str
    train: list[PoolItem]
    val: list[PoolItem]
    supervised: list[tuple[PoolItem, str]]


def load_data(root: Path, *, frozen: bool = False) -> TrainingData:
    """Re-audit full splits and replay the selected pool and every teacher job before loading weights."""
    splits = [(root / f"{k}.jsonl").read_bytes().splitlines() for k in ("train", "val", "test")]
    bundle = DatasetBundle(*(tuple(map(ProblemRecord.model_validate_json, lines)) for lines in splits), {})
    run = checked_run(bundle, root, frozen=frozen)
    pc, rows = read_pool(root, bundle, run)
    train = [r for r in rows if r.problem.split == "train"]
    with replay(root, "teacher", run) as (log, tc):
        if tc["teacher"]["generator_id"] in pc["held_out"] or tc["prompt_sha256"] != digest(_INSTRUCTIONS):
            raise ValueError("unexpected teacher")
        if any(tc[k] != pc[k] for k in ("dev_limits", "distill_limit")):
            raise ValueError("inconsistent budget")
        jobs = requests(train, tc)
        if tc["selection"] != digest([j[1] for j in jobs]):
            raise ValueError("distillation selection changed")
        log.check_size(1 + len(jobs))
        replies = [log.response(tid, prompt, seed) for _, tid, seed, prompt in jobs]
        files, _, supervised = distilled(jobs, replies, tc, run.mode, len(train))
        for name, lines in files.items():
            if (root / name).read_bytes() != b"".join(s.encode() + b"\n" for s in lines):
                raise ValueError(f"invalid rejection gate or SFT target: {name}")
    natural = [r for r in rows if not r.parent_id and r.verdict != "TIMEOUT"]
    val = [r for r in natural if r.problem.split == "validation"]
    if not supervised or not val:
        raise ValueError("empty supervision or validation")
    fingerprint = digest([pc, tc, (root / "pool_receipt.json").read_text(), digest(files)])
    return TrainingData(fingerprint, [r for r in natural if r.problem.split == "train"], val, supervised)
