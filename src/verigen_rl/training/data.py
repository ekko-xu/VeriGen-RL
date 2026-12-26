"""Verify Phase 2 inputs before loading model weights."""

import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from verigen_rl.data import DatasetBundle, PoolItem
from verigen_rl.data._ledger import Ledger, checked_run, digest, encoded
from verigen_rl.data.sft_distill import _INSTRUCTIONS, _screen
from verigen_rl.schemas import ProblemRecord, VerifiedTrace


@dataclass(frozen=True)
class TrainingData:
    """Natural candidates and aligned ORM/SFT supervision."""

    fingerprint: str
    train: list[PoolItem]
    val: list[PoolItem]
    supervised: list[tuple[PoolItem, str]]


def judge_prompt(row: PoolItem) -> str:
    """Expose only the two public fields used for teacher generation."""
    fields = {"problem": row.problem.prompt, "solution": row.candidate.solution}
    return _INSTRUCTIONS + encoded(fields)


def check(ok: bool, context: str) -> None:
    if not ok:
        raise ValueError(f"invalid training data: {context}")


def load_data(root: Path) -> TrainingData:
    """Reaudit all splits and verify accepted XML against the SQLite journal."""

    def lines(name: str) -> list[bytes]:
        return (root / f"{name}.jsonl").read_bytes().splitlines()

    parse = ProblemRecord.model_validate_json
    train, val, test = (tuple(map(parse, lines(k))) for k in ("train", "val", "test"))
    run = checked_run(DatasetBundle(train, val, test, {}), root)
    public = {p.problem_id: p for p in train + val}
    uri = (root / "ledger.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        pool, teacher = Ledger(db, "pool"), Ledger(db, "teacher")

        def config(log: Ledger) -> dict:
            spec = json.loads((root / f"{log.stage}_config.json").read_bytes())
            check(log.read("config") == encoded(spec), log.stage)
            check((spec["run_id"], spec["data"]) == (run.run_id, run.data_sha256), "run")
            return spec

        pc, tc = config(pool), config(teacher)
        m, num = tc["teacher"], tc["attempts"]
        check(tc["prompt_sha256"] == digest(_INSTRUCTIONS), "instructions")
        check(m["generator_id"] not in pc["held_out"], "teacher")
        rows = list(map(PoolItem.model_validate_json, lines("candidates")))
        hashes = {r.candidate.candidate_id: digest(r.model_dump(mode="json")) for r in rows}
        seal = {"count": len(rows), "sha256": digest(list(hashes.values()))}
        check(len(hashes) == len(rows) and encoded(seal) == pool.read("complete"), "pool seal")
        check(seal == json.loads((root / "pool_receipt.json").read_bytes()), "pool receipt")
        refs = json.loads((root / "reference_audit.json").read_bytes())
        check(not refs["blocked_family_sha256"], "references")
        splits = {"train": {}, "validation": {}}
        for r in rows:
            p, c = r.problem, r.candidate
            check(public.get(p.problem_id) == p and c.generator_id not in pc["held_out"], "pool")
            if not r.parent_id and r.verdict != "TIMEOUT":
                splits[p.split][c.candidate_id] = r
        training, validation = splits.values()
        attempts = list(map(json.loads, lines("distill_attempts")))
        query = "SELECT count(*) FROM jobs WHERE stage='teacher' AND id LIKE 'raw:%'"
        ids = sorted({ev["candidate_id"] for ev in attempts})
        check(len(attempts) == db.execute(query).fetchone()[0], "missing responses")
        check(len(attempts) == len(ids) * num and set(ids) <= training.keys(), "selection")
        families, screened = defaultdict(set), []
        for i, ev in enumerate(attempts):
            cid, k = ids[i // num], i % num
            row = training[cid]
            tid = digest([cid, k, tc["seed"], m])
            seed = int(tid[:8], 16)
            raw = teacher.read("raw:" + digest([tid, judge_prompt(row), seed]))
            check(raw == encoded(ev["response"]) and ev["candidate_id"] == cid, "teacher response")
            check(ev["trace_id"] == tid and ev["seed"] == seed, "request")
            check(ev["pool_item_sha256"] == hashes[cid] and ev["verdict"] == row.verdict, "gold")
            check((ev["teacher"], ev["revision"]) == (m["generator_id"], m["revision"]), "source")
            xml = ev["response"]["text"]
            out, _, key = _screen(xml, int(row.verdict == "PASS"))
            if key:
                families[key].add(row.problem.family_id)
            screened.append((ev, row, xml.strip(), out, key))
    chosen, seen, accepted = [], set(), set()
    for ev, row, xml, out, key in screened:
        pair = row.problem.problem_id, key
        cid = row.candidate.candidate_id
        keep = bool(out and len(families[key]) <= 1 and cid not in accepted and pair not in seen)
        check(keep == (ev["reason"] == "accepted"), "rejection gate")
        if keep:
            chosen.append((ev, row, xml, out))
            seen.add(pair)
            accepted.add(cid)
    traces = map(VerifiedTrace.model_validate_json, lines("sft_traces"))
    targets = map(json.loads, lines("sft_train"))
    for (ev, r, xml, out), t, target in zip(chosen, traces, targets, strict=True):
        check(t.run_id == run.run_id and t.trace_id == ev["trace_id"], "trace")
        check(t.evidence_sha256 == digest(ev) and t.output == out, "evidence")
        check(t.problem == r.problem and t.candidate == r.candidate, "membership")
        check((t.label, t.hard_negative) == (r.verdict == "PASS", r.verdict == "HARD_FAIL"), "y")
        check((t.verifier_id, t.verifier_revision) == (r.problem.domain + "-local", "phase1"), "id")
        user = {"role": "user", "content": judge_prompt(r)}
        assistant = {"role": "assistant", "content": xml}
        check(target == {"messages": [user, assistant]}, "SFT target")
    check(bool(chosen and validation), "empty supervision or validation")
    fingerprint = digest([pc, tc, seal, digest(attempts)])
    supervised = [(row, xml) for _, row, xml, _ in chosen]
    return TrainingData(fingerprint, list(training.values()), list(validation.values()), supervised)
