"""Midnight admission for one GPU. Frozen evaluation uses the existing environment and exports."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TextIO

if __package__:
    from . import shared_window as window
else:
    if sys.flags.safe_path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import shared_window as window

ROOT = Path(__file__).resolve().parents[1]
GRACE = 15
GIB = 2**30


def _now() -> datetime:
    return datetime.now(window.SHANGHAI)


def _night(now: datetime) -> str:
    local = now.astimezone(window.SHANGHAI)
    if local.hour or local.minute:
        raise RuntimeError("shared launch allowed only during Shanghai 00:00")
    return local.date().isoformat()


def _private(path: Path) -> None:
    info = path.stat()
    if not path.is_dir() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f"need a private directory owned by this user (0700): {path}")


def _required(path: Path) -> Path:
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"missing or empty: {path}")
    return path


def _frozen_arms(root: Path) -> None:
    """Cheap admission check only. The evaluator rehashes the full lineage before loading weights."""
    model = None
    for arm in range(5):
        name = f"arm{arm}"
        folder = root / name
        receipt = json.loads(_required(folder / "manifest.json").read_bytes())
        if (receipt["mode"], receipt["stage"], receipt["exit_status"]) != ("benchmark", name, 0):
            raise ValueError(f"unfinished frozen arm: {name}")
        if arm == 0:
            model = receipt["model_sha256"]
        if not isinstance(model, str) or len(model) != 64 or receipt["model_sha256"] != model:
            raise ValueError("frozen arms use different model snapshots")
        required = ["config.json", "run_manifest.json", "summary.json"]
        if arm:
            required.append("best.safetensors")
        for file in required:
            _required(folder / file)
            if f"{name}/{file}" not in receipt["files"]:
                raise ValueError(f"unsealed frozen export: {name}/{file}")


def _holdout_receipt(folder: Path) -> dict:
    receipt = json.loads(_required(folder / "manifest.json").read_bytes())
    if receipt.get("mode") != "benchmark" or set(receipt["files"]) != {"keys.jsonl", "pool.jsonl", "process.jsonl"}:
        raise ValueError("holdout benchmark manifest required")
    return receipt


def _validate(args: argparse.Namespace) -> None:
    """Do not spend the one-minute admission window hashing model shards or large JSONL files."""
    frozen = getattr(args, "eval_only", False)
    executable = args.python if frozen else args.uv
    if not executable or not executable.is_absolute() or not os.access(_required(executable), os.X_OK):
        raise ValueError("provide an absolute path to an executable interpreter or uv")
    if args.min_disk_gib < 20:
        raise ValueError("at least 20 GiB required after environment setup")
    for path in (ROOT.parent, ROOT, args.run_dir, args.holdout):
        _private(path)
    for path, minimum in ((ROOT.parent, args.min_disk_gib), (ROOT, args.min_disk_gib), (args.run_dir, 20)):
        if shutil.disk_usage(path).free < minimum * GIB:
            raise RuntimeError(f"need at least {minimum} GiB free on {path}")
    for path in (ROOT / ".venv", ROOT.parent / ".cache", ROOT / "artifacts", ROOT / "artifacts/shared-night"):
        if path.is_symlink():
            raise ValueError(f"refuse redirected project path {path}")
    scripts = ("scripts/eval_frozen.py",) if frozen else ("scripts/preflight_4090.py", "scripts/run_4090_pipeline.py")
    for name in ("uv.lock", "pyproject.toml", *scripts):
        _required(ROOT / name)
    for name in ("distill-sft/manifest.json", "data/run_manifest.json"):
        m = json.loads(_required(args.run_dir / name).read_bytes())
        if m.get("mode") != "benchmark":
            raise ValueError(f"expected benchmark provenance: {name}")
    if frozen:
        _frozen_arms(args.run_dir)
    for name in _holdout_receipt(args.holdout)["files"]:
        _required(args.holdout / name)
    model = args.model_path
    if json.loads(_required(model / "config.json").read_bytes()).get("model_type") != "qwen3":
        raise ValueError("need Qwen3 snapshot")
    for name in ("tokenizer_config.json", "tokenizer.json"):
        _required(model / name)
    index = model / "model.safetensors.index.json"
    shards = set(json.loads(index.read_bytes())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not shards or any(Path(s).name != s or not s.endswith(".safetensors") for s in shards):
        raise ValueError("invalid model shard list")
    for name in shards:
        _required(model / name)


def _verify_holdout(args: argparse.Namespace) -> None:
    """Rehash after admission; a stale or mismatched export never reaches a CUDA process."""
    receipt = _holdout_receipt(args.holdout)
    for path, expected in (
        (args.run_dir / "distill-sft/manifest.json", receipt["distill_sha256"]),
        *((args.holdout / name, sha) for name, sha in receipt["files"].items()),
    ):
        with _required(path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"holdout snapshot mismatch: {path.name}")


def _select() -> tuple[str, str]:
    for index in ("2", "3"):
        try:
            return index, window._idle_uuid(index)
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            print(f"GPU {index} unavailable: {exc}", flush=True)
    raise RuntimeError("neither GPU 2 nor GPU 3 is idle")


def _plan(args: argparse.Namespace, night: Path) -> list[tuple[str, list[str]]]:
    if getattr(args, "eval_only", False):
        # Closed list, no fallback to training, environment sync or an optimizer probe.
        command = [
            str(args.python),
            "scripts/eval_frozen.py",
            "--run-dir",
            str(args.run_dir),
            "--holdout",
            str(args.holdout),
            "--model-path",
            str(args.model_path),
            "--batch-size",
            str(args.batch_size),
            "--shared",
        ]
        return [("eval-only", command)]
    py = str(ROOT / ".venv/bin/python")
    model = ["--model-path", str(args.model_path)]
    probe = str(night / "preflight")
    pipeline = [
        py,
        "scripts/run_4090_pipeline.py",
        "--run-dir",
        str(args.run_dir),
        *model,
        "--preflight",
        probe,
        "--holdout",
        str(args.holdout),
        "--shared",
    ]
    return [
        ("sync", [str(args.uv), "sync", "--locked", "--extra", "gpu"]),
        ("preflight", [py, "scripts/preflight_4090.py", *model, "--out", probe, "--shared"]),
        *((arm, [*pipeline, "train-arm", "--arm", arm]) for arm in ("orm", "sft", "rlvr_bin", "rlvr_calib")),
        ("eval-all", [*pipeline, "eval-all"]),
        ("build-report", [*pipeline, "build-report"]),
    ]


def _child(cmd: list[str], env: dict[str, str], log: TextIO, budget: float) -> None:
    """Only terminate the new session we own. Keep its leader unreaped until KILL."""
    if budget <= 0:
        raise TimeoutError("05:53:30 stop reached before launch")
    proc = subprocess.Popen(
        cmd, cwd=ROOT, env=env, start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
    )
    try:
        code = proc.wait(timeout=budget)
    finally:
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                time.sleep(GRACE)
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                # macOS returns EPERM for an already terminated group leader awaiting wait().
                if sys.platform != "darwin" or proc.poll() is None:
                    raise
            finally:
                proc.wait(timeout=10)
    if code:
        raise subprocess.CalledProcessError(code, cmd)


def _environment(gpu: str, uuid: str, *, frozen: bool = False) -> dict[str, str]:
    """A private home and explicit interpreter, with no inherited model-provider credentials."""
    keep = {"PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_PATH"}
    if not frozen:
        keep.update(("SSL_CERT_FILE", "UV_DEFAULT_INDEX", "UV_INDEX_URL", "HTTPS_PROXY", "NO_PROXY"))
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update(
        CUDA_VISIBLE_DEVICES=gpu,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        VERIGEN_SHARED_UUID=uuid,
        UV_PROJECT_ENVIRONMENT=str(ROOT / ".venv"),
        HOME=str(ROOT.parent),
        UV_CACHE_DIR=str(ROOT.parent / ".cache/uv"),
        HF_HOME=str(ROOT.parent / ".cache/huggingface"),
        UV_PYTHON=sys.executable,
        PYTHONUNBUFFERED="1",
        PYTHONNOUSERSITE="1",
        HF_HUB_OFFLINE="1",
    )
    if frozen:
        # An editable install in the reused environment may point to a prior checkout.
        env.update(PYTHONPATH=str(ROOT / "src"), HF_DATASETS_OFFLINE="1", UV_OFFLINE="1")
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    return env


def _run(args: argparse.Namespace) -> None:
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12) or not window.is_shared():
        raise RuntimeError("run only with Python 3.12 on shared Linux")
    date = _night(_now())
    _private(args.run_dir)
    final = args.run_dir / "build-report/manifest.json"
    if final.exists():
        m = json.loads(_required(final).read_bytes())
        if (m.get("stage"), m.get("mode"), m.get("exit_status")) != ("build-report", "benchmark", 0):
            raise ValueError("inspect inconsistent final manifest before resuming")
        print("Existing final receipt detected. Leaving it for offline verification without new GPU work.", flush=True)
        return
    _validate(args)
    lock = os.open(ROOT.parent, os.O_DIRECTORY | os.O_RDONLY | os.O_CLOEXEC)
    try:
        # One controller at a time across sibling releases in this user's private workspace.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _launch(args, date)
    finally:
        os.close(lock)


def _launch(args: argparse.Namespace, date: str) -> None:
    if _night(_now()) != date:
        raise RuntimeError("missed midnight")
    night = ROOT / "artifacts" / "shared-night" / date
    night.mkdir(mode=0o700, parents=True, exist_ok=False)  # exclusive once per project/date
    gpu, uuid = _select()
    if _night(_now()) != date:
        raise RuntimeError("missed midnight")
    print(f"{_now().isoformat()} admitted physical GPU {gpu}", flush=True)
    env = _environment(gpu, uuid, frozen=args.eval_only)
    env["VERIGEN_SHARED_DAY"] = date
    _verify_holdout(args)
    if window._idle_uuid(gpu) != uuid:
        raise RuntimeError("physical GPU changed during admission")
    for stage, cmd in _plan(args, night):
        print(f"{_now().isoformat()} GPU {gpu} {stage}", flush=True)
        with (night / f"{stage}.log").open("x") as log:
            print(f"{_now().isoformat()} GPU {gpu} {stage} started", file=log, flush=True)
            try:
                _child(cmd, env, log, window._remaining(_now()) - 90)
            except BaseException as exc:
                print(f"{_now().isoformat()} {stage} stopped: {type(exc).__name__}", file=log, flush=True)
                raise
            print(f"{_now().isoformat()} {stage} exited successfully", file=log, flush=True)
    print("Night run finished", flush=True)


def _parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--uv", type=Path, help="Full pipeline including training")
    mode.add_argument("--eval-only", action="store_true", help="Only evaluate sealed arms with an existing Python environment")
    parser.add_argument("--python", type=Path, help="Absolute Python path for frozen evaluation")
    parser.add_argument("--batch-size", type=int)
    for name in ("run-dir", "model-path", "holdout"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--min-disk-gib", default=40, type=int)
    args = parser.parse_args(argv)
    if args.eval_only:
        if not args.python or not args.python.is_absolute():
            parser.error("--eval-only needs an absolute --python path")
        if args.batch_size is None:
            args.batch_size = 12
        if args.batch_size < 1:
            parser.error("batch size must be positive")
    elif args.python or args.batch_size is not None:
        parser.error("--python and --batch-size are only for --eval-only")
    # Resolving the venv executable itself would select the system interpreter.
    for attr in ("run_dir", "model_path", "holdout"):
        setattr(args, attr, getattr(args, attr).resolve())
    return args


def main() -> int:
    args = _parse()
    os.umask(0o077)

    def stop(signum: int, frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    try:
        _run(args)
    except (RuntimeError, ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Night run stopped: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
