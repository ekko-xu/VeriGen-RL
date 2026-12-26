"""Offline acceptance run. Optionally crash disposable workers and compare every snapshot."""

import argparse
import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from verigen_rl.data._ledger import encoded, publish
from verigen_rl.data.candidate_pool import BalancedGroupSampler, build_candidate_pool
from verigen_rl.data.dataset_builder import DatasetBundle, build_dataset
from verigen_rl.data.fixture import FixtureGenerator, FixtureTeacher
from verigen_rl.data.generators import Generation, TransformersGenerator
from verigen_rl.data.leakage_guard import assert_zero_leakage
from verigen_rl.data.sft_distill import distill_sft
from verigen_rl.schemas import ProblemRecord


def check(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def inject(bundle: DatasetBundle, root: Path) -> dict:
    """Keep the good receipt separate from two independent failing examples."""
    original = bundle.test[0].prompt
    rewritten = original.replace("Find", "Give", 1)
    changes = sum(a != b for a, b in zip(original.split(), rewritten.split(), strict=True))
    check(changes * 10 == len(original.split()), "expected exactly ten percent substitution")
    results = {}
    for kind, prompt in (("exact", original), ("near", rewritten)):
        path = root / f"injected_{kind}.json"
        row = ProblemRecord.model_validate(bundle.train[0].model_dump() | {"prompt": prompt})
        try:
            assert_zero_leakage((row, *bundle.train[1:]), bundle.val, bundle.test, path)
        except ValueError:
            audit = json.loads(path.read_bytes())
            check(
                audit["status"] == "blocked"
                and audit["overlap"] == 1
                and audit["matches"][kind] == 1,
                f"unexpected {kind} audit",
            )
            results[kind] = audit["status"]
        else:
            raise RuntimeError(f"missed injected {kind} question")
    return results


def crash_after(model: FixtureGenerator, limit: int) -> None:
    """Only installed inside a disposable acceptance subprocess."""
    generate = model.generate

    async def crash(prompt: str, *, seed: int) -> Generation:
        if model.calls >= limit:
            print(
                f"Deliberate interruption after {limit} calls to {model.generator_id}", flush=True
            )
            os._exit(75)
        return await generate(prompt, seed=seed)

    model.generate = crash


async def exercise(root: Path, concurrency: int, interrupt: str | None) -> None:
    bundle = build_dataset(root, fixture=True)
    print(f"Audited {len(bundle.train)}/{len(bundle.val)}/{len(bundle.test)} questions", flush=True)
    models = [FixtureGenerator("mock-a"), FixtureGenerator("mock-b")]
    teacher = FixtureTeacher()
    if interrupt == "pool":
        crash_after(models[0], 7)
    if interrupt == "teacher":
        crash_after(teacher, 9)
    pool = await build_candidate_pool(
        bundle, models, root, max_perturbed=2, concurrency=concurrency
    )
    if interrupt == "teacher":
        publish(root / "recovered_pool_calls.json", [encoded(sum(m.calls for m in models))])
    counts = Counter(r.verdict for r in pool if not r.parent_id)
    check(counts == {"PASS": 80, "HARD_FAIL": 80, "EASY_FAIL": 40}, "unexpected natural labels")
    check(
        len({r.candidate.candidate_id for r in pool}) == len(pool) == 202, "missing or repeated IDs"
    )
    print(f"Verified {len(pool)} candidates including two perturbations", flush=True)
    stats = {}
    for split, stem, n in (("train", "train", 40), ("validation", "val", 20)):
        sampler = BalancedGroupSampler([r for r in pool if r.problem.split == split])
        batch = sampler.sample(n)
        check(not any(r.parent_id for r in batch), "a perturbation entered the main sample")
        stats[split] = sampler.last_stats
        check(
            stats[split]["counts"]
            == {"PASS": n // 2, "HARD_FAIL": 7 * n // 20, "EASY_FAIL": 3 * n // 20},
            "incorrect label quotas",
        )
        check(
            sorted(sum(x.values()) for x in stats[split]["by_generator"].values()) == [n // 2] * 2,
            "generator imbalance",
        )
        publish(root / f"balanced_{stem}.jsonl", (r.model_dump_json() for r in batch))
    publish(root / "balance_report.json", [encoded(stats)])
    train = [r for r in pool if r.problem.split == "train"]
    report = await distill_sft(bundle, train, teacher, root, concurrency=concurrency)
    check(report["attempts"] == 160 and 0 < report["accepted"] < 160, "unexpected teacher counts")
    print(f"Accepted {report['accepted']} / {report['attempts']} teacher attempts", flush=True)
    calls = {"pool": sum(m.calls for m in models), "teacher": teacher.calls}
    publish(root / "last_calls.json", [encoded(calls)])
    print(f"New requests {calls}", flush=True)


def snapshots(root: Path) -> dict:
    """Only run timestamps, invocation counters and separate gate receipts vary."""
    names = (
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "split_audit.json",
        "excluded_families.json",
        "pool_config.json",
        "reference_audit.json",
        "candidates.jsonl",
        "pool_receipt.json",
        "balanced_train.jsonl",
        "balanced_val.jsonl",
        "balance_report.json",
        "teacher_config.json",
        "distill_attempts.jsonl",
        "sft_traces.jsonl",
        "sft_train.jsonl",
        "distill_report.json",
    )
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in names}


def verify_resume(baseline: Path, concurrency: int) -> dict:
    """Compare interrupted, resumed and replayed runs to the canonical output."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        command = [sys.executable, __file__, "--output-dir", directory]

        def worker(stage: str | None = None) -> dict:
            args = (
                ["--interrupt", stage, "--concurrency", "1"]
                if stage
                else ["--concurrency", str(concurrency)]
            )
            status = subprocess.run(command + args, check=False).returncode
            check(status == (75 if stage else 0), f"worker exit {status}")
            db = sqlite3.connect(root / "ledger.sqlite")
            try:
                return dict(
                    db.execute(
                        "SELECT stage,count(*) FROM jobs WHERE id LIKE 'raw:%' GROUP BY stage"
                    )
                )
            finally:
                db.close()

        interrupted = [worker("pool"), worker("teacher")]
        recovered_pool = json.loads((root / "recovered_pool_calls.json").read_bytes())
        check(recovered_pool == 188, "missing or duplicated generation after interruption")
        check(interrupted == [{"pool": 12}, {"pool": 200, "teacher": 9}], "wrong checkpoints")
        complete = worker()
        resumed = json.loads((root / "last_calls.json").read_bytes())
        check(
            complete == {"pool": 200, "teacher": 160} and resumed == {"pool": 0, "teacher": 151},
            "missing or duplicated requests on resume",
        )
        check(snapshots(root) == snapshots(baseline), "changed results after resume")
        check(worker() == complete and snapshots(root) == snapshots(baseline), "replay not stable")
        replay = json.loads((root / "last_calls.json").read_bytes())
        check(replay == {"pool": 0, "teacher": 0}, "replay invoked a generator")
        return {
            "interrupted": interrupted,
            "complete": complete,
            "recovered_pool_calls": recovered_pool,
            "resumed_calls": resumed,
            "replay_calls": replay,
            "identical_snapshots": len(snapshots(root)),
        }


async def check_transformers(root: Path) -> None:
    """Exercise local-file decoding on random Qwen3 weights, separate from the fixture."""
    import torch
    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    torch.random.default_generator.manual_seed(3)
    words = ["<pad>", "<unk>", "compute", "two", "plus", "one", "three", "four"]
    words += [str(i) for i in range(24)]
    tokenizer = Tokenizer(
        models.WordLevel(dict(zip(words, range(len(words)), strict=True)), unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>")
    config = Qwen3Config(
        vocab_size=len(words),
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=128,
        pad_token_id=0,
    )
    model = Qwen3ForCausalLM(config).eval()
    with TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        tok.save_pretrained(directory)
        generator = TransformersGenerator(
            model_path=directory,
            generator_id="tiny-qwen3",
            revision="random-seed-3",
            max_new_tokens=8,
            temperature=0.5,
            device="cpu",
        )
        a, b = await asyncio.gather(
            *(generator.generate("compute two plus one", seed=7) for _ in range(2))
        )
        check(
            a == b and a.prompt_tokens == 4 and a.completion_tokens == 8, "tiny decoding mismatch"
        )
        check(generator.model.device.type == "cpu", "expected CPU")
    receipt = {
        "mode": "synthetic_smoke",
        "model": "random Qwen3",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "parameters": model.num_parameters(),
        "same_seed_identical": True,
        "prompt_tokens": a.prompt_tokens,
        "completion_tokens": a.completion_tokens,
    }
    publish(root / "tiny_qwen3.json", [encoded(receipt)])
    print(f"Local decoding passed {receipt}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--verify-resume", action="store_true")
    parser.add_argument(
        "--check-transformers", action="store_true", help="also test tiny Qwen3 on CPU"
    )
    parser.add_argument("--interrupt", choices=("pool", "teacher"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.output_dir
    asyncio.run(exercise(root, args.concurrency, args.interrupt))
    if args.check_transformers:
        asyncio.run(check_transformers(root))
    if args.verify_resume:
        receipts = inject(build_dataset(root, fixture=True), root)
        resume = verify_resume(root, args.concurrency)
        report = {
            "mode": "synthetic_smoke",
            "injected": receipts,
            "resume": resume,
            "sha256": snapshots(root),
        }
        publish(root / "acceptance.json", [json.dumps(report, indent=2, sort_keys=True)])
        print(f"Passed leakage and resume checks in {root}", flush=True)


if __name__ == "__main__":
    main()
