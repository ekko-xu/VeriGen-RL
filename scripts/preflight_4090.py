"""Offline hardware gate. The disposable synthetic update never exports a checkpoint."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Thread

from packaging.specifiers import SpecifierSet

from verigen_rl.schemas import RunManifest
from verigen_rl.training.config import TrainConfig

if __package__:
    from . import shared_window
else:
    import shared_window

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/4090/arm4.yaml"
LIMIT = 20_000_000_000  # decimal bytes, strictly less than 20 GB
GIB = 2**30


def _cache_digest(path: Path) -> str:
    """Hash a local HF snapshot, including symlinked shards, without querying the Hub."""
    cfg = json.loads((path / "config.json").read_bytes())
    if not isinstance(cfg, dict) or cfg.get("model_type") != "qwen3" or (path / "adapter_config.json").exists():
        raise ValueError("expected a Qwen3 cache")
    files = {"config.json", "tokenizer_config.json", "tokenizer.json"}
    index = path / "model.safetensors.index.json"
    if index.exists():
        obj = json.loads(index.read_bytes())
        if (path / "model.safetensors").exists() or not isinstance(obj, dict) or not isinstance(obj.get("weight_map"), dict):
            raise ValueError("ambiguous or invalid shard map")
        shards = set(obj["weight_map"].values())
        if not shards or any(Path(s).name != s or not s.endswith(".safetensors") for s in shards):
            raise ValueError("invalid shard map")
        files |= shards | {index.name}
    else:
        files.add("model.safetensors")
    files.update(p.name for p in path.iterdir() if p.suffix in {".json", ".txt", ".jinja"})
    digest = hashlib.sha256()
    for name in sorted(files):
        with (path / name).open("rb") as f:
            if not os.fstat(f.fileno()).st_size:
                raise ValueError(f"empty cache file {name}")
            digest.update(name.encode() + b"\0" + hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()


def _card(shared: bool) -> dict:
    expected = shared_window.ensure_window() if shared or shared_window.is_shared() else None
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("need exactly one visible CUDA device")
    card = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    uuid = str(getattr(card, "uuid", "") or "")
    if expected and uuid.removeprefix("GPU-") != expected.removeprefix("GPU-"):
        raise RuntimeError("CUDA ordinal does not match the idle physical GPU")
    if not uuid or not card.name.endswith("RTX 4090") or total < 23 * GIB or free < LIMIT:
        raise RuntimeError(f"need an idle RTX 4090 with UUID, got {card.name}, free={free}/{total}")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 unavailable")
    return {
        "gpu_uuid": uuid,
        "gpu_name": card.name,
        "vram_bytes": total,
        "free_vram_bytes": free,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "bf16": True,
    }


def _checks(path: Path, out: Path, need_key: bool, min_disk: int, shared: bool) -> dict:
    errors = []
    try:
        import sympy

        version = sympy.__version__
        if version not in SpecifierSet(">=1.13.3,<2"):
            errors.append("unsupported SymPy")
    except ImportError:
        version = None
        errors.append("missing SymPy")
    free = shutil.disk_usage(out).free
    key = bool(os.getenv("DEEPSEEK_API_KEY", "").strip())
    if min_disk < 1 or free < min_disk * GIB:
        errors.append(f"require {min_disk} GiB of free output space")
    if need_key and not key:
        errors.append("missing DEEPSEEK_API_KEY")
    result = {
        "errors": errors,
        "min_disk_gib": min_disk,
        "free_disk_bytes": free,
        "sympy_version": version,
        "key_present": key,
        "model_path": str(path),
    }
    for name, check in (
        ("git", lambda: {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}),
        ("cache", lambda: {"model_sha256": _cache_digest(path)}),
        ("device", lambda: _card(shared)),
    ):
        if name == "device" and errors and (shared or shared_window.is_shared()):
            errors.append("device: skipped on shared until prerequisites pass")
            continue
        try:
            result.update(check())
        except (ValueError, RuntimeError, OSError, ImportError, LookupError, TypeError, subprocess.SubprocessError) as e:
            errors.append(f"{name}: {e}")
    return result


def _step(cfg: TrainConfig) -> dict:
    """Force full KV-cache length, then replay eight samples and perform one AdamW update."""
    import torch

    from verigen_rl.models.backbone import build_model, restore, state
    from verigen_rl.training.codec import Codec
    from verigen_rl.training.grpo_loss import group_advantages, grpo_loss
    from verigen_rl.training.rollout import hf_batched, replay
    from verigen_rl.training.train_rlvr import cached_logps

    class FixedLength(Codec):
        def decode(self, tokens: list[int]) -> str:
            return ""  # never stop at the XML boundary during the memory stress test

    codec = FixedLength(cfg)
    codec.grammar, codec.eos = [], -1
    length = cfg.max_seq_len - cfg.max_new_tokens
    prefix = (codec.encode("Check the arithmetic. ") * length)[:length]
    model = build_model(TrainConfig.model_validate(cfg.model_dump() | {"arm": 2}))
    count = sum(p.numel() for k, p in model.named_parameters() if "lora_" not in k)
    if not cfg.tiny and (
        not 3_800_000_000 <= count <= 4_300_000_000 or model.get_input_embeddings().weight.dtype != torch.bfloat16
    ):
        raise ValueError("expected BF16 Qwen3-4B")
    # Preflight starts before SFT exists. Both adapters start at the same initialization.
    model.add_adapter("reference", deepcopy(model.peft_config["default"]))
    for name, module in model.named_modules():
        if name.endswith(".reference") and ".lora_" in name:
            module.float()
    model.set_adapter("default")
    restore(model, state(model), reference=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    samples = []

    def mark() -> float:
        if cfg.device == "cuda":
            torch.cuda.synchronize()
            free, total = torch.cuda.mem_get_info()
            samples.append(total - free)
        return time.monotonic()

    start = mark()
    responses = hf_batched(model, codec, prefix, cfg, cfg.seed)
    generated = mark()
    g, n = cfg.group_size, cfg.max_new_tokens
    if len(prefix) != length or len(responses) != g or any(len(s) != n for s in responses):
        raise RuntimeError("incomplete rollout")
    batches = [[s] for s in responses]
    old, ref = cached_logps(model, codec, prefix, batches, cfg)
    mark()
    # Deterministic stress weights, not task labels or measured rewards.
    adv, _ = group_advantages(torch.arange(g, device=cfg.device)[None, :])
    model.train()
    for i, batch in enumerate(batches):
        logp, mask, _ = replay(model, codec, prefix, batch, cfg, entropy=True)
        loss, _ = grpo_loss(
            logp,
            old[i],
            ref[i],
            mask,
            adv[0, i : i + 1],
            max_completion_length=n,
            denominator=g * n,
            kl_denominator=g * n,
            beta=cfg.beta,
        )
        loss.backward()
        mark()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    if not norm > 0:
        raise RuntimeError("zero probe gradient")
    optimizer.step()
    end = mark()
    return {
        "base_parameters": count,
        "group_size": g,
        "seq_len": cfg.max_seq_len,
        "generated_tokens": g * n,
        "grad_norm": norm,
        "optimizer_steps": 1,
        "rollout_tokens_per_second": g * n / (generated - start),
        "step_tokens_per_second": g * cfg.max_seq_len / (end - start),
        "step_seconds": end - start,
        "sampled_device_peak_bytes": max(samples, default=0),
    }


def _valid_probe(r: dict) -> bool:
    peaks = (r["allocated_bytes"], r["reserved_bytes"], r["sampled_device_peak_bytes"])
    return (
        all(type(v) is int and 0 < v < LIMIT for v in peaks)
        and r["peak_vram_bytes"] == max(peaks)
        and (r["seq_len"], r["group_size"], r["generated_tokens"], r["optimizer_steps"]) == (2048, 8, 4096, 1)
        and 3_800_000_000 <= r["base_parameters"] <= 4_300_000_000
        and all(math.isfinite(r[k]) and r[k] > 0 for k in ("grad_norm", "rollout_tokens_per_second", "step_tokens_per_second"))
    )


def _config(path: Path) -> TrainConfig:
    cfg = TrainConfig.read(PROFILE, model_path=str(path))
    if cfg.tiny or (
        cfg.arm,
        cfg.device,
        cfg.rank,
        cfg.alpha,
        cfg.max_seq_len,
        cfg.max_new_tokens,
        cfg.group_size,
        cfg.microbatch,
        cfg.backend,
        cfg.gradient_checkpointing,
    ) != (4, "cuda", 32, 64, 2048, 512, 8, 1, "hf_batched", True):
        raise ValueError("unsupported preflight configuration")
    return cfg


def training_record(receipt: Path, model_path: Path) -> dict:
    """Validate historical training evidence. Never authorizes a live GPU by itself."""
    path = receipt / "preflight.json" if receipt.is_dir() else receipt
    raw = path.read_bytes()
    m = RunManifest.model_validate_json(path.with_name("run_manifest.json").read_bytes())
    r = json.loads(raw)
    cfg = _config(model_path.resolve())
    if not (
        m.data_sha256 == hashlib.sha256(raw).hexdigest()
        and m.config_sha256 == r["config_sha256"] == hashlib.sha256(PROFILE.read_bytes()).hexdigest()
        and m.mode == r["mode"] == "synthetic_smoke"
        and m.git_commit == r.get("git_commit")
        and m.created_at == datetime.fromisoformat(r["created_at"])
        and m.arm == cfg.arm
        and m.seed == cfg.seed
        and m.device == cfg.device
        and m.model_revision == r.get("model_sha256")
        and m.model_id == cfg.model_id
        and r["status"] == "passed"
        and r["allow_long_run"] is True
        and not r["errors"]
        and _valid_probe(r)
    ):
        raise ValueError("missing, stale, corrupt, or unsuccessful 4090 preflight")
    return r


def require_pass(receipt: Path, model_path: Path, *, shared: bool = False) -> dict:
    """Recheck the receipt, clock, device identity, snapshot and profile before long runs."""
    r = training_record(receipt, model_path)
    if not 0 <= (datetime.now(UTC) - datetime.fromisoformat(r["created_at"])).total_seconds() < 21600:
        raise ValueError("stale 4090 preflight")
    path = receipt / "preflight.json" if receipt.is_dir() else receipt
    fresh = _checks(model_path.resolve(), path.parent, False, r["min_disk_gib"], shared)
    fields = ("gpu_uuid", "model_path", "model_sha256", "git_commit", "torch_version", "cuda_version", "sympy_version")
    if fresh["errors"] or any(fresh[k] != r[k] for k in fields):
        raise ValueError(f"preflight environment changed: {fresh['errors']}")
    return r


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--need-key", action="store_true")
    parser.add_argument("--checks-only", action="store_true", help="never authorizes long runs")
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--min-disk-gib", type=int, default=20)
    args = parser.parse_args(argv)
    out, path = args.out.resolve(), args.model_path.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f).exists() for f in ("preflight.json", "run_manifest.json")):
        parser.error("use a new output directory")
    cfg = _config(path)
    started, stop = time.monotonic(), Event()

    def heartbeat() -> None:
        while not stop.wait(15):
            print(f"4090 preflight running {time.monotonic() - started:.0f}s", flush=True)

    Thread(target=heartbeat, daemon=True).start()
    r = _checks(path, out, args.need_key, args.min_disk_gib, args.shared)
    r.update(
        status="blocked" if r["errors"] else "checks_only",
        allow_long_run=False,
        mode="synthetic_smoke",
        config_sha256=hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
    )
    if not r["errors"] and not args.checks_only:
        import torch

        print("Testing BF16 4B LoRA with 8 × 2048 tokens", flush=True)
        try:
            torch.cuda.reset_peak_memory_stats()
            try:
                r.update(_step(cfg))
            finally:
                r.update(allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())
            r["peak_vram_bytes"] = max(r["allocated_bytes"], r["reserved_bytes"], r["sampled_device_peak_bytes"])
            if not _valid_probe(r):
                raise RuntimeError("incomplete probe or peak >= 20 GB")
            r.update(status="passed", allow_long_run=True)
        except (ValueError, RuntimeError, OSError, ImportError, LookupError, FloatingPointError) as e:
            r["errors"].append(f"probe: {e}")
            r.update(status="blocked")
    stop.set()
    now = datetime.now(UTC)
    r.update(created_at=now.isoformat(), elapsed_seconds=time.monotonic() - started)
    raw = json.dumps(r, allow_nan=False, sort_keys=True, indent=2).encode()
    m = RunManifest(
        run_id=f"probe-{now.timestamp()}",
        created_at=now,
        arm=4,
        device="cuda",
        mode="synthetic_smoke",
        seed=cfg.seed,
        model_id=cfg.model_id,
        model_revision=r.get("model_sha256", "unavailable"),
        git_commit=r.get("git_commit"),
        config_sha256=r["config_sha256"],
        data_sha256=hashlib.sha256(raw).hexdigest(),
    )
    with (out / "preflight.json").open("xb") as f:
        f.write(raw)
    with (out / "run_manifest.json").open("x") as f:
        f.write(m.model_dump_json())
    print(raw.decode(), flush=True)
    return 2 if r["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
