"""Headless five-arm driver. No network downloads, remote jobs or evaluation on holdouts."""

import argparse
import asyncio
import gc
import json
import platform
import time
from pathlib import Path

import torch

from verigen_rl.data import build_candidate_pool, build_dataset, distill_sft
from verigen_rl.data._ledger import encoded, publish
from verigen_rl.data.fixture import FixtureGenerator, FixtureTeacher
from verigen_rl.training.config import TrainConfig
from verigen_rl.training.engine import run
from verigen_rl.training.train_orm import train_orm
from verigen_rl.training.train_rlvr import train_rlvr
from verigen_rl.training.train_sft import train_sft


async def smoke_inputs(root: Path) -> None:
    """Prepare genuine Phase 2 evidence, including sandbox grading, for a clean checkout."""
    bundle = build_dataset(root, fixture=True)
    rows = await build_candidate_pool(bundle, [FixtureGenerator("smoke")], root)
    await distill_sft(bundle, [r for r in rows if r.problem.split == "train"], FixtureTeacher(), root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["smoke", "4090"], default="smoke")
    parser.add_argument("--arm", choices=["all", "0", "1", "2", "3", "4"], default="all")
    parser.add_argument("--steps", type=int, help="Override supervised examples or RL groups per arm")
    parser.add_argument("--data", type=Path, help="Audited Phase 2 run directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--sft-dir", type=Path, help="Parent Arm 2 directory for individual RL arms")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--vllm-python", type=Path, help="Switch RL rollout to a separate vLLM environment")
    args = parser.parse_args()
    start = time.monotonic()
    if args.profile == "smoke":
        torch.set_num_threads(1)
        if args.data is None:
            args.data = args.out / "inputs"
            if not (args.data / "distill_report.json").exists():
                print("Preparing audited CPU fixture", flush=True)
                asyncio.run(smoke_inputs(args.data))
    elif args.data is None:
        parser.error("4090 requires --data with a sealed Phase 2 run")
    else:
        if __package__:
            from . import preflight_4090
        else:
            import preflight_4090
        if preflight_4090.shared_window.is_shared():
            parser.error("on SHARED use scripts/shared_night.py only")
        if not args.preflight or not args.model_path:
            parser.error("4090 requires --preflight and --model-path")
        preflight_4090.require_pass(args.preflight, args.model_path)
    folder = args.config_dir or Path(__file__).resolve().parents[1] / "configs" / args.profile
    entries = [run, train_orm, train_sft, train_rlvr, train_rlvr]
    results = {}
    for arm in range(5) if args.arm == "all" else [int(args.arm)]:
        changes = {}
        if args.steps is not None and arm:
            changes["steps"] = args.steps
        if args.model_path:
            changes["model_path"] = str(args.model_path.resolve())
        if args.vllm_python and arm in (3, 4):
            changes.update(backend="vllm_colocated", vllm_python=str(args.vllm_python.absolute()))
        cfg = TrainConfig.read(folder / f"arm{arm}.yaml", **changes)
        required = (True, "cpu") if args.profile == "smoke" else (False, "cuda")
        if cfg.arm != arm or (cfg.tiny, cfg.device) != required:
            parser.error("arm or hardware profile mismatch")
        out = args.out / f"arm{arm}"
        print(f"Starting arm {arm} on {cfg.device}", flush=True)
        resume = args.resume and (out / "run_manifest.json").exists()
        results[str(arm)] = entries[arm](cfg, args.data, out, sft_dir=args.sft_dir, resume=resume)
        gc.collect()
        if cfg.device == "cuda":
            torch.cuda.empty_cache()
    receipt = {
        "mode": "synthetic_smoke" if args.profile == "smoke" else next(iter(results.values()))["mode"],
        "profile": args.profile,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "elapsed_seconds": time.monotonic() - start,
        "arms": results,
    }
    name = "run_summary.json" if args.arm == "all" else f"arm{args.arm}_summary.json"
    if args.resume:
        name = "resume_" + name
    publish(args.out / name, [json.dumps(receipt, indent=2, allow_nan=False)])
    print(encoded({"elapsed_seconds": receipt["elapsed_seconds"], "output": str(args.out / name)}), flush=True)


if __name__ == "__main__":
    main()
