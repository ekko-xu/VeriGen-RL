"""Verify sealed v3 parents and a repaired OOD journal. No training or sampling stage."""

import argparse
import json
import os
import sys
from pathlib import Path

from verigen_rl.data._ledger import digest
from verigen_rl.eval.judge import _export
from verigen_rl.eval.tts_evaluator import freeze_math_classes
from verigen_rl.training.data import load_data
from verigen_rl.utils.seal import checksum, seal, verify

if __package__:
    from . import shared_night, preflight_4090, run_4090_pipeline
    from .evaluate_pool import grade_pool
else:
    import shared_night
    import preflight_4090
    import run_4090_pipeline
    from evaluate_pool import grade_pool


def lineage(root: Path, model: Path, holdout: Path) -> dict:
    """Require the original checkpoint, dataset and probe identities even across code releases."""
    shared_night._frozen_arms(root)
    probe = root.parent / "training-probe"
    old = preflight_4090.training_record(probe, model)
    fingerprint = load_data(root / "data", frozen=True).fingerprint
    if preflight_4090._cache_digest(model) != old["model_sha256"]:
        raise ValueError("base weights differ from training probe")
    seen, parents, sft = set(), {}, None
    for i in range(5):
        name = f"arm{i}"
        stage = verify(root, name, "benchmark", seen)
        cfg, run, summary = _export(root / name, sft if i >= 3 else None)
        if i == 2:
            sft = summary["best_sha256"]
        if (cfg.arm, run.mode, run.data_sha256, stage["model_sha256"], stage["git_commit"]) != (
            i,
            "benchmark",
            fingerprint,
            old["model_sha256"],
            old["git_commit"],
        ):
            raise ValueError(f"unrelated frozen parent {name}")
        parents[name] = checksum(root / name / "manifest.json")
    print("Verified all five frozen exports", flush=True)
    return {
        "parents": parents,
        "model_sha256": old["model_sha256"],
        "training_probe": checksum(probe / "preflight.json"),
        "export": checksum(holdout / "manifest.json"),
        "repair": checksum(holdout / "repair.json"),
        "journal": checksum(holdout / "ledger.sqlite"),
        "provider": checksum(holdout / "ood_config.json"),
    }


def prepare(root: Path, holdout: Path, identity: dict, workers: int, previous: Path | None) -> None:
    """Run the answer-key sandbox on CPU and freeze the result before the midnight job."""
    out = root / "eval-all"
    path = out / "frozen.json"
    existing = json.loads(path.read_bytes()) if path.exists() else None
    if existing is not None and not identity.items() <= existing.items():
        raise ValueError("different pregrade inputs")
    previous_seal = previous.parent.parent / "frozen.json" if previous else None
    if previous_seal and previous_seal.is_file() and not identity.items() <= json.loads(previous_seal.read_bytes()).items():
        raise ValueError("source cache belongs to a different frozen evaluation")
    rows, _, pb = grade_pool(
        root, holdout, workers=workers, reuse=previous if existing is None else None, frozen_verdicts=existing is not None
    )
    if (len(rows), len(pb)) != (16672, 3400):
        raise ValueError("unexpected frozen population")
    affected = {r["problem_id"]: r["prompt"] for r in rows if r["kind"] == "MBPP+"}
    repair = json.loads((holdout / "repair.json").read_bytes())
    if (
        repair["mode"],
        repair["target"],
        repair["scope"],
        repair["replaced"],
        repair["reused"],
        repair["public_prompt_sha256"],
    ) != ("benchmark", identity["export"], "MBPP+", 16 * len(affected), len(rows) - 16 * len(affected), digest(affected)) or len(
        affected
    ) != 378:
        raise ValueError("MBPP+ repair proof mismatch")
    print("Verifying math equivalence classes", flush=True)
    freeze_math_classes(out / "math_classes.json", rows, workers, expected=existing["math_classes"] if existing else None)
    record = identity | {
        "verdicts": checksum(out / "verdicts.jsonl"),
        "rows": len(rows),
        "process": len(pb),
        "math_classes": checksum(out / "math_classes.json"),
        "pool_grading": checksum(out / "pool_grading.json"),
    }
    if previous_seal and previous_seal.is_file() and record["verdicts"] != json.loads(previous_seal.read_bytes())["verdicts"]:
        raise ValueError("different imported verdict digest")
    if not path.exists():
        seal(path, record)
    if json.loads(path.read_bytes()) != record:
        raise ValueError("different pregrade receipt")
    print(f"Verified {len(rows)} candidates and {len(pb)} process rows. No GPU requested.", flush=True)


class FrozenPipeline(run_4090_pipeline.Pipeline):
    """Only allow evaluation and reporting. The implicit arm0 prerequisite must already exist."""

    def stage(self, stage: str) -> None:
        if stage == "arm0":
            verify(self.root, "arm0", "benchmark")
            return
        if stage not in {"eval-all", "build-report"}:
            raise ValueError("frozen evaluation cannot train or sample")
        super().stage(stage)

    def config(self, stage: str) -> dict:
        spec = super().config(stage)
        if stage == "eval-all":
            spec["frozen"] = checksum(self.root / stage / "frozen.json")
        return spec


def execute(
    root: Path,
    holdout: Path,
    model: Path,
    identity: dict,
    size: int,
    *,
    backend: str = "hf",
    vllm_python: Path | None = None,
    eager: bool = False,
    probe_dir: Path | None = None,
) -> None:
    path = root / "eval-all"
    proof = json.loads((path / "frozen.json").read_bytes())
    if not identity.items() <= proof.items() or checksum(path / "verdicts.jsonl") != proof["verdicts"]:
        raise ValueError("different inputs since CPU admission")
    a = run_4090_pipeline.parse(
        [
            "--run-dir",
            str(root),
            "--model-path",
            str(model),
            "--holdout",
            str(holdout),
            "--batch-size",
            str(size),
            "--shared",
            "--backend",
            backend,
            *(["--vllm-python", str(vllm_python)] if vllm_python else []),
            *(["--vllm-eager"] if eager else []),
            "eval-all",
        ]
    )
    pipeline = FrozenPipeline(a)
    if probe_dir or not (path / "manifest.json").is_file():
        # The process lease spans CPU checks. Another user could have taken the card meanwhile.
        fresh = preflight_4090.shared_window._idle_uuid(os.environ["CUDA_VISIBLE_DEVICES"])
        if fresh != os.environ["VERIGEN_SHARED_UUID"]:
            raise RuntimeError("GPU ownership changed during verification")
        if any(checksum(path / f"{key}.json") != proof[key] for key in ("math_classes", "pool_grading")):
            raise ValueError("changed CPU admission files")
        device = preflight_4090._card(shared=True)
        old = preflight_4090.training_record(root.parent / "training-probe", model)
        if any(device[k] != old[k] for k in ("torch_version", "cuda_version", "gpu_name")):
            raise ValueError("incompatible inference runtime")
        pipeline.hardware = device | {"model_sha256": identity["model_sha256"]}
        print("Fresh inference admission", json.dumps(device), flush=True)
    if probe_dir:
        if __package__:
            from .eval_probe import probe
        else:
            from eval_probe import probe
        probe(root, holdout, model, pipeline.hardware, vllm_python, probe_dir, eager)
        return
    pipeline.execute(["eval-all"])
    # exec releases the CUDA context before any CPU-only bootstrap or plot work.
    cmd = [sys.executable, run_4090_pipeline.__file__, "--run-dir", str(root), "build-report"]
    os.execve(sys.executable, cmd, os.environ | {"CUDA_VISIBLE_DEVICES": ""})


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run-dir", "model-path", "holdout"):
        parser.add_argument("--" + key, required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true", help="CPU sandbox, no GPU")
    mode.add_argument("--shared", action="store_true", help="Only via the one-night controller")
    mode.add_argument("--daytime-authorized", action="store_true", help="Explicit user-authorized daytime evaluation on shared")
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--vllm-python", type=Path)
    parser.add_argument("--vllm-eager", action="store_true", help="Only after failed or unsafe graph capture")
    parser.add_argument("--probe-dir", type=Path, help="Run paired timing only in a new private directory")
    parser.add_argument("--reuse-verdicts", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--batch-size", type=int, default=32)
    a = parser.parse_args()
    root, model, holdout = (p.resolve() for p in (a.run_dir, a.model_path, a.holdout))
    if a.batch_size < 1 or (not a.prepare_only and a.reuse_verdicts):
        parser.error("positive batch size and CPU-only reuse required")
    if a.daytime_authorized != (a.max_hours is not None):
        parser.error("--daytime-authorized requires an explicit --max-hours")
    if (a.backend == "vllm") != bool(a.vllm_python) or (a.backend == "hf" and (a.probe_dir or a.vllm_eager)):
        parser.error("paired probes and vLLM require --backend vllm --vllm-python")
    if a.prepare_only and a.backend != "hf":
        parser.error("CPU preparation has no inference backend")
    if a.daytime_authorized:
        preflight_4090.shared_window.authorize_daytime(a.max_hours, root)
    if not a.prepare_only:
        preflight_4090.shared_window.ensure_window()
    identity = lineage(root, model, holdout)
    if a.prepare_only:
        prepare(root, holdout, identity, a.workers, a.reuse_verdicts)
    else:
        execute(
            root,
            holdout,
            model,
            identity,
            a.batch_size,
            backend=a.backend,
            vllm_python=a.vllm_python,
            eager=a.vllm_eager,
            probe_dir=a.probe_dir,
        )


if __name__ == "__main__":
    main()
