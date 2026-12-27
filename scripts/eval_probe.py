"""Paired, label-blind inference timing on 32 fixed candidates. Never publish evaluation progress."""

import gc
import time
from pathlib import Path

import torch

from verigen_rl.data._ledger import digest
from verigen_rl.eval.judge import Judge
from verigen_rl.utils.seal import checksum, seal

if __package__:
    from .eval_runtime import PeakMonitor
    from .evaluate_pool import _token_budget, grade_pool
    from .vllm_eval_worker import VLLMJudge
else:
    from eval_runtime import PeakMonitor
    from evaluate_pool import _token_budget, grade_pool
    from vllm_eval_worker import VLLMJudge


def measure(judge, prompts: list, monitor: PeakMonitor) -> tuple[list, dict]:
    """Count completed tokens, with synchronized native timing. Exclude weight and engine startup."""
    torch.cuda.synchronize()
    start = time.monotonic()
    replies = judge.batch(prompts)
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    monitor.check()
    if len(replies) != 32 or any(row["error"] for row in replies):
        raise ValueError("expected 32 in-budget responses")
    tokens = sum(r["completion_tokens"] for r in replies)
    stats = {
        "rows": len(replies),
        "seconds": seconds,
        "rows_s": len(replies) / seconds,
        "completion_tokens": tokens,
        "tok_s": tokens / seconds,
        "valid_xml": sum(r["p"] is not None for r in replies),
        "peak_reserved_bytes": getattr(judge, "peak_reserved", torch.cuda.max_memory_reserved()),
    }
    print("measured", judge.cfg.arm, type(judge).__name__, stats, flush=True)
    return replies, stats


def select_prompts(rows: list, judge: Judge) -> list:
    """Evenly sample each domain's eligible slot-zero inputs, never filtering on grades or prior outputs."""
    selected = []
    for domain in ("math", "code"):
        eligible = [r for r in rows if r["domain"] == domain and r["slot"] == 0 and _token_budget(r, judge, False) * 32 <= 28_000]
        if len(eligible) < 16:
            raise ValueError("insufficient single-batch probe inputs")
        selected.extend(eligible[i * len(eligible) // 16] for i in range(16))
    return selected


def probe(root: Path, holdout: Path, model: Path, device: dict, python: Path, out: Path, eager: bool) -> None:
    """Compare the same 16 math and 16 code prompts under the two inference engines."""
    if out.resolve().is_relative_to(root):
        raise ValueError("probe must be outside the evaluation run")
    out.mkdir(mode=0o700)
    start = time.monotonic()
    report = {"purpose": "inference_parity_only", "frozen": checksum(root / "eval-all/frozen.json"), "arms": {}}
    with PeakMonitor(device, out) as monitor:
        torch.cuda.set_per_process_memory_fraction(18_900_000_000 / device["vram_bytes"])
        rows, _, _ = grade_pool(root, holdout, frozen_verdicts=True)
        for i in (0, 2):
            train = root / f"arm{i}"
            native = Judge(train, model_path=model)
            if i == 0:
                selected = select_prompts(rows, native)
                prompts = [(r["prompt"], r["solution"], None) for r in selected]
                report["selection"] = digest([r["candidate_id"] for r in selected])
                report["token_1472"] = native.codec.decode([1472])
            baseline, timing = measure(native, prompts, monitor)
            arm = report["arms"][str(i)] = {"hf": timing}
            seal(out / f"arm{i}-hf.json", timing | monitor.metrics())
            with VLLMJudge(
                train,
                model_path=model,
                python=python,
                scratch=out,
                on_peak=monitor.reserve,
                external_peak=lambda: monitor.smi,
                eager=eager,
                verified=native,
                allow_fallback=True,
            ) as worker:
                fast, stats = measure(worker, prompts, monitor)
                pairs = list(zip(baseline, fast, strict=True))
                arm.update(
                    alternative=stats,
                    runtime=worker.runtime,
                    exact=sum(a == b for a, b in pairs),
                    xml_equal=sum(a["raw"] == b["raw"] for a, b in pairs),
                    p_equal=sum(a["p"] == b["p"] for a, b in pairs),
                    verdict_equal=sum(
                        a["p"] is not None and b["p"] is not None and (a["p"] >= 0.5) == (b["p"] >= 0.5) for a, b in pairs
                    ),
                )
                print("parity", i, arm["exact"], arm["p_equal"], arm["verdict_equal"], flush=True)
            del native, worker
            gc.collect()
            torch.cuda.empty_cache()
            seal(out / f"arm{i}.json", arm | monitor.metrics())
    report.update(monitor.metrics(), wall_seconds=time.monotonic() - start)
    report["vllm_exact"] = all(r["runtime"]["backend"] == "vllm" and r["exact"] == 32 for r in report["arms"].values())
    seal(out / "probe.json", report)
    print("Paired probe complete", monitor.metrics(), flush=True)
