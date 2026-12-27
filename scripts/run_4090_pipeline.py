"""One auditable stage per invocation. Only training and eval require a real CUDA receipt."""

import argparse
import asyncio
import fcntl
import gc
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Thread

from verigen_rl.data import PoolItem, build_candidate_pool, build_dataset, distill_sft
from verigen_rl.data._ledger import digest, encoded, publish
from verigen_rl.data.dataset_builder import _standard
from verigen_rl.data.fixture import FixtureGenerator, FixtureTeacher, fixture_bundle
from verigen_rl.eval.report_builder import ARMS, build_report
from verigen_rl.schemas.records import read_manifest
from verigen_rl.training.config import TrainConfig
from verigen_rl.utils.seal import DEPS, checksum, seal, verify

if __package__:
    from . import preflight_4090
    from .eval_runtime import Attempts
    from .evaluate_pool import evaluate
    from .provider_config import check_providers, concurrency, load_yaml, pooled, provider, validate
    from .vllm_eval_worker import backend_config
else:
    import preflight_4090
    from eval_runtime import Attempts
    from evaluate_pool import evaluate
    from provider_config import check_providers, concurrency, load_yaml, pooled, provider, validate
    from vllm_eval_worker import backend_config

ROOT = Path(__file__).resolve().parents[1]
PREP = ("prepare-data", "sample-pool", "distill-sft")
FILES = {
    "prepare-data": "train.jsonl val.jsonl test.jsonl split_audit.json excluded_families.json run_manifest.json",
    "sample-pool": "pool_config.json candidates.jsonl pool_receipt.json reference_audit.json",
    "distill-sft": "teacher_config.json sft_traces.jsonl sft_train.jsonl distill_report.json distill_attempts.jsonl ledger.sqlite",
}


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--check-providers", action="store_true", help="validate --providers offline and report env presence")
    for flag in ("model-path", "cache-dir", "preflight", "providers", "holdout", "exclude-families"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--fetch", action="store_true", help="Populate missing public source snapshots")
    parser.add_argument("--smoke", action="store_true", help="Only local fixture and tiny Qwen3")
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--vllm-python", type=Path)
    parser.add_argument("--vllm-eager", action="store_true")
    sub = parser.add_subparsers(dest="cmd")
    for name in (*PREP, "eval-all", "build-report"):
        sub.add_parser(name)
    sub.add_parser("train-arm").add_argument("--arm", choices=ARMS[1:], required=True)
    args = parser.parse_args(argv)
    if args.backend == "vllm" and (args.cmd != "eval-all" or args.smoke or not args.vllm_python):
        parser.error("vLLM needs a benchmark eval-all and --vllm-python")
    if args.check_providers:
        if not args.providers or args.cmd or args.smoke or args.fetch:
            parser.error("--check-providers requires --providers and no execution stage")
    elif not args.run_dir or not args.cmd:
        parser.error("--run-dir and a stage are required")
    return args


class Pipeline:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.root = args.run_dir.resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.root.stat().st_mode & 0o077:
            raise PermissionError("private --run-dir must have mode 0700")
        self.data = self.root / "data"
        self.mode = "synthetic_smoke" if args.smoke else "benchmark"
        self.git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        self.code = digest(
            {
                str(f.relative_to(ROOT)): checksum(f)
                for d in ("src/verigen_rl", "scripts")
                for f in (ROOT / d).rglob("*")
                if f.suffix in {".py", ".json"}
            }
        )
        self.hardware = self.attempts = None
        self.bundle = None
        if args.smoke:
            if args.fetch or args.providers or args.model_path or args.holdout:
                raise ValueError("smoke forbids real sources")
            import torch

            torch.set_num_threads(1)

    def config(self, stage: str) -> dict:
        a = self.args
        spec = {"stage": stage, "mode": self.mode, "implementation": self.code}
        if stage in PREP and not a.smoke:
            if not a.cache_dir:
                raise ValueError("--cache-dir required")
            spec["sources"] = str(a.cache_dir.resolve())
            spec["exclude"] = json.loads(a.exclude_families.read_bytes()) if a.exclude_families else []
            if stage != "prepare-data":
                if not a.providers:
                    raise ValueError("--providers required")
                spec["providers"] = checksum(a.providers)
                options = load_yaml(a.providers)
                spec["budget"] = {k: options.get(k) for k in ("dev_limits", "distill_limit")}
        if stage.startswith("arm"):
            if not a.smoke and not a.model_path:
                raise ValueError("--model-path required")
            profile = "smoke" if a.smoke else "4090"
            kw = {"model_id": "tiny-qwen3"} if a.smoke else {"model_path": str(a.model_path.resolve())}
            cfg = TrainConfig.read(ROOT / f"configs/{profile}/{stage}.yaml", **kw)
            if stage != f"arm{cfg.arm}" or (cfg.tiny, cfg.device) != (a.smoke, "cpu" if a.smoke else "cuda"):
                raise ValueError("hardware profile mismatch")
            spec["train"] = cfg.model_dump()
        if stage == "eval-all":
            import torch
            import transformers

            spec["batch_size"] = a.batch_size
            config = backend_config(a.vllm_python, a.vllm_eager, model_path=a.model_path) if a.backend == "vllm" else {"backend": "hf"}
            spec["backend"] = config | {"parent_torch": str(torch.__version__), "transformers": transformers.__version__}
        if stage == "eval-all" and not a.smoke:
            if not a.holdout:
                raise ValueError("--holdout required")
            spec["export"] = checksum(a.holdout / "manifest.json")
        return spec

    def prepare(self, stage: str, spec: dict) -> None:
        a, root = self.args, self.data
        exclude = frozenset(spec.get("exclude", []))
        if stage == "prepare-data":
            self.bundle = build_dataset(root, fixture=a.smoke, cache_dir=a.cache_dir, offline=not a.fetch, exclude_families=exclude)
            if read_manifest(root / "run_manifest.json").mode != self.mode:
                raise ValueError("expected complete pinned snapshots for all seven sources")
            return
        providers = {} if a.smoke else load_yaml(a.providers)
        if not a.smoke:
            validate(providers)  # Both roles must satisfy the OpenAI non-distillation policy before any call.
            if checksum(a.providers) != spec["providers"]:
                raise ValueError("provider configuration changed")
        bundle = self.bundle or (fixture_bundle() if a.smoke else _standard(a.cache_dir, True, 0.1, 0, exclude))
        asyncio.run(self._generate(stage, spec, providers, bundle))

    async def _generate(self, stage: str, spec: dict, providers: dict, bundle) -> None:
        """One bounded pool for all requests in the stage, including retries."""
        root, smoke = self.data, self.args.smoke
        n = concurrency(providers)
        budget = spec.get("budget", {})
        if stage == "sample-pool":
            gens = [FixtureGenerator("smoke")] if smoke else [provider(g) for g in providers["generators"]]
            unseen = frozenset(["fixture-ood"] if smoke else providers["held_out"])
            async with pooled(gens, n):
                await build_candidate_pool(
                    bundle,
                    gens,
                    root,
                    held_out_generators=unseen,
                    samples_per_generator=providers.get("samples", 5),
                    concurrency=n,
                    **budget,
                )
        else:
            teacher = FixtureTeacher() if smoke else provider(providers["teacher"])
            rows = map(PoolItem.model_validate_json, (root / "candidates.jsonl").read_bytes().splitlines())
            train = [r for r in rows if r.problem.split == "train"]
            async with pooled([teacher], n):
                report = await distill_sft(bundle, train, teacher, root, concurrency=n, **budget)
            verdicts = report["buckets"]["verdict"]
            if not report["accepted"] or (
                self.mode == "benchmark"
                and read_manifest(root / "run_manifest.json").mode == "benchmark"
                and not (
                    verdicts.get("PASS", {}).get("accepted")
                    and (verdicts.get("EASY_FAIL", {}).get("accepted", 0) + verdicts.get("HARD_FAIL", {}).get("accepted", 0))
                )
            ):
                raise ValueError("teacher must produce valid supervision for both PASS and FAIL candidates")

    def dispatch(self, stage: str, spec: dict) -> list[Path]:
        out, a = self.root / stage, self.args
        if stage in PREP:
            self.prepare(stage, spec)
            files = [self.data / n for n in FILES[stage].split()]
            if stage == "prepare-data":
                tag = self.root / "run_manifest.json"
                expected = json.loads((self.data / "run_manifest.json").read_bytes())
                if not tag.exists():
                    seal(tag, expected)
                if json.loads(tag.read_bytes()) != expected:
                    raise ValueError("root run manifest mismatch")
                files.append(tag)
            return files
        if stage == "build-report":
            build_report(self.root, out)
        else:
            if not a.smoke and not self.hardware:
                if not a.preflight or not a.model_path:
                    raise ValueError("require a current --preflight and --model-path")
                self.hardware = preflight_4090.require_pass(a.preflight, a.model_path, shared=a.shared)
            if self.hardware:
                snapshot = self.root / ".state/model.json"
                provenance = {"model_sha256": self.hardware["model_sha256"]}
                if not snapshot.exists():
                    seal(snapshot, provenance)
                if json.loads(snapshot.read_bytes()) != provenance:
                    raise ValueError("snapshot differs from the first training arm")
                for dep in DEPS[stage]:
                    if (
                        dep.startswith("arm")
                        and json.loads((self.root / dep / "manifest.json").read_bytes())["model_sha256"]
                        != self.hardware["model_sha256"]
                    ):
                        raise ValueError("snapshot differs from parent arm")
            if stage == "eval-all":
                monitor = self.attempts.monitor
                if self.hardware:
                    monitor.device = "GPU-" + self.hardware["gpu_uuid"].removeprefix("GPU-")
                with monitor:
                    arms = evaluate(
                        self.root,
                        a.holdout,
                        a.model_path,
                        batch_size=a.batch_size,
                        frozen_verdicts="frozen" in spec,
                        backend=a.backend,
                        vllm_python=a.vllm_python,
                        eager=a.vllm_eager,
                        monitor=monitor,
                    )
                runtime = {"backend": spec["backend"], "arms": arms, "mode": self.mode, **monitor.metrics()}
                publish(out / "runtime.json", [encoded(runtime)])
                if "frozen" in spec:
                    proof = json.loads((out / "frozen.json").read_bytes())
                    if any(
                        checksum(out / name) != proof[key]
                        for name, key in (
                            ("verdicts.jsonl", "verdicts"),
                            ("math_classes.json", "math_classes"),
                            ("pool_grading.json", "pool_grading"),
                        )
                    ):
                        raise ValueError("changed frozen CPU evidence")
            else:
                from verigen_rl.training.engine import run

                result = run(TrainConfig.model_validate(spec["train"]), self.data, out, resume=(out / "run_manifest.json").exists())
                if stage != "arm0" and result["updates"] < 1:
                    raise ValueError("no optimizer update, refusing to publish checkpoint")
            gc.collect()
        return [p for p in out.rglob("*") if p.is_file() and ".progress" not in p.parts and not p.name.endswith(".tmp")]

    def stage(self, stage: str) -> None:
        if stage == "eval-all":
            for arm in ("arm1", "arm2", "arm3", "arm4"):
                if not (self.root / arm / "manifest.json").is_file():
                    raise ValueError(f"missing completed {arm}")
            self.stage("arm0")
        out = self.root / stage
        spec = self.config(stage)
        config = digest(spec)
        receipt = out / "manifest.json"
        if receipt.exists():
            old = verify(self.root, stage, self.mode)
            if old["config_sha256"] != config:
                raise ValueError("changed configuration, choose a new run directory")
            print("Verified, skipping", stage, flush=True)
            return
        parents = {}
        seen = set()
        for dep in DEPS[stage]:
            parent = verify(self.root, dep, self.mode, seen)
            if stage in PREP and parent["config_sha256"] != digest(self.config(dep)):
                raise ValueError(f"changed configuration since {dep}, choose a new run directory")
            parents[dep] = checksum(self.root / dep / "manifest.json")
        run_state = self.root / ".state"
        run_state.mkdir(exist_ok=True)
        intent = run_state / (stage + ".json")
        identity = {"config_sha256": config, "requires": parents, "stage": stage, "mode": self.mode, "git_commit": self.git}
        if not intent.exists():
            seal(intent, identity)
        if json.loads(intent.read_bytes()) != identity:
            raise ValueError("stale partial stage")
        print("Starting", stage, flush=True)
        start = time.monotonic()
        identity["started_at"] = datetime.now(UTC).isoformat()
        stop = Event()

        def heartbeat():
            while not stop.wait(15):
                print(stage, f"{time.monotonic() - start:.0f}s", flush=True)

        Thread(target=heartbeat, daemon=True).start()
        self.attempts = None
        try:
            if stage == "eval-all":
                self.attempts = Attempts(self.root, spec["backend"], self.hardware, identity["started_at"], start)
            files = self.dispatch(stage, spec)
            if self.config(stage) != spec:
                raise ValueError("inputs changed during stage")
            out.mkdir(exist_ok=True)
            hashes = {str(p.relative_to(self.root)): checksum(p) for p in files}
            peak = 0
            if self.hardware:
                import torch

                peak = torch.cuda.max_memory_reserved()
                identity["model_sha256"] = self.hardware["model_sha256"]
                if self.attempts:
                    self.attempts.monitor.reserve(peak)
                if peak >= preflight_4090.LIMIT:
                    raise RuntimeError("20 GB safety margin exceeded")
            accounting = {"wall_seconds": time.monotonic() - start, "peak_vram_bytes": peak}
            if self.attempts:
                accounting = self.attempts.snapshot("complete")
                identity.update(backend=spec["backend"], attempts_sha256=checksum(self.attempts.path))
                hashes[".state/eval-all-attempts.jsonl"] = identity["attempts_sha256"]
                if accounting["peak_vram_bytes"] >= preflight_4090.LIMIT:
                    raise RuntimeError("20 GB safety margin exceeded")
            seal(receipt, identity | {"files": hashes, "data_sha256": digest(hashes), "exit_status": 0, **accounting})
            print("Sealed", stage, flush=True)
        except BaseException as exc:
            if self.attempts:
                monitored = self.attempts.monitor
                status = "unverified" if monitored.error or (monitored.device and not monitored.smi) else "failed"
                identity.update(self.attempts.snapshot(status))
            seal(
                run_state / f"{stage}-{time.time_ns()}.failed.json",
                identity | {"exit_status": 1, "error": type(exc).__name__, "wall_seconds": time.monotonic() - start},
            )
            raise
        finally:
            stop.set()

    def execute(self, stages: list[str]) -> None:
        with (self.root / ".pipeline.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for stage in stages:
                self.stage(stage)


def main(argv: list[str] | None = None) -> None:
    os.umask(0o077)
    args = parse(argv)
    if args.check_providers:
        presence = check_providers(args.providers)
        print(json.dumps({"valid": True, "env_present": presence}, sort_keys=True), flush=True)
        if not all(presence.values()):
            raise SystemExit(1)
        return
    Pipeline(args).execute([f"arm{ARMS.index(args.arm)}" if args.cmd == "train-arm" else args.cmd])


if __name__ == "__main__":
    main()
