"""One Shanghai-midnight launch. This entrypoint must work before uv creates the GPU venv."""

import argparse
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


def _validate(args: argparse.Namespace) -> None:
    """Cheap checks only. The probe hashes the model and the pipeline revalidates all data."""
    if not args.uv.is_absolute() or not os.access(_required(args.uv), os.X_OK):
        raise ValueError("provide an absolute path to an executable uv")
    if args.min_disk_gib < 20:
        raise ValueError("at least 20 GiB required after environment setup")
    for path in (ROOT.parent, ROOT, args.run_dir, args.holdout):
        _private(path)
    for path, minimum in ((ROOT.parent, args.min_disk_gib), (ROOT, args.min_disk_gib), (args.run_dir, 20)):
        if shutil.disk_usage(path).free < minimum * GIB:
            raise RuntimeError(f"need at least {minimum} GiB free on {path}")
    for path in (ROOT / ".venv", ROOT.parent / ".cache", ROOT / "artifacts"):
        if path.is_symlink():
            raise ValueError(f"refuse redirected project path {path}")
    for name in ("uv.lock", "pyproject.toml", "scripts/preflight_4090.py", "scripts/run_4090_pipeline.py"):
        _required(ROOT / name)
    for name in ("distill-sft/manifest.json", "data/run_manifest.json"):
        m = json.loads(_required(args.run_dir / name).read_bytes())
        if m.get("mode") != "benchmark":
            raise ValueError(f"expected benchmark provenance: {name}")
    files = {}
    for name in ("keys.jsonl", "pool.jsonl", "process.jsonl"):
        with _required(args.holdout / name).open("rb") as f:
            files[name] = hashlib.file_digest(f, "sha256").hexdigest()
    holdout = json.loads(_required(args.holdout / "manifest.json").read_bytes())
    if holdout.get("mode") != "benchmark" or holdout.get("files") != files:
        raise ValueError("holdout benchmark manifest required")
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


def _select() -> tuple[str, str]:
    for index in ("2", "3"):
        try:
            return index, window._idle_uuid(index)
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            print(f"GPU {index} unavailable: {exc}", flush=True)
    raise RuntimeError("neither GPU 2 nor GPU 3 is idle")


def _plan(args: argparse.Namespace, night: Path) -> list[tuple[str, list[str]]]:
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


def _environment(gpu: str, uuid: str) -> dict[str, str]:
    """A private home and explicit interpreter, with no inherited model-provider credentials."""
    keep = {
        "PATH",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "SSL_CERT_FILE",
        "UV_DEFAULT_INDEX",
        "UV_INDEX_URL",
        "HTTPS_PROXY",
        "NO_PROXY",
    }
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
        print("Benchmark report already completed. No new GPU work.", flush=True)
        return
    _validate(args)
    night = ROOT / "artifacts" / "shared-night" / date
    night.mkdir(mode=0o700, parents=True, exist_ok=False)  # exclusive once per project/date
    gpu, uuid = _select()
    if _night(_now()) != date:
        raise RuntimeError("missed midnight")
    env = _environment(gpu, uuid)
    for stage, cmd in _plan(args, night):
        print(f"{_now().isoformat()} GPU {gpu} {stage}", flush=True)
        with (night / f"{stage}.log").open("x") as log:
            _child(cmd, env, log, window._remaining(_now()) - 90)
    print("Night run finished", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uv", required=True, type=Path)
    for name in ("run-dir", "model-path", "holdout"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--min-disk-gib", default=40, type=int)
    args = parser.parse_args()
    for attr in ("run_dir", "model_path", "holdout"):
        setattr(args, attr, getattr(args, attr).resolve())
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
