"""Native supervised and online training with re-audited inputs and atomic restart points."""

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from random import Random

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from verigen_rl.data import BalancedGroupSampler, PoolItem
from verigen_rl.data._ledger import digest, encoded, publish
from verigen_rl.models.backbone import build_model, hashes, restore, state
from verigen_rl.schemas.records import BenchmarkManifest, RunManifest, read_manifest
from verigen_rl.utils.seal import checksum

from .codec import Codec, TooLong
from .config import TrainConfig
from .data import TrainingData, judge_prompt, load_data
from .metrics import ece
from .train_orm import orm_logit, orm_loss
from .train_rlvr import online_step
from .train_sft import assistant_tokens, sft_loss, verdict_logit


def _eligible(data: TrainingData, codec: Codec, cfg: TrainConfig, out: Path) -> TrainingData:
    """Record over-budget IDs before sampling. ORM and SFT use the same exact target test."""
    rejected = []

    def fits(row: PoolItem, xml: str | None = None) -> bool:
        try:
            if xml is not None:
                assistant_tokens(codec, judge_prompt(row), xml)
            else:
                codec.prompt(judge_prompt(row), reserve=cfg.max_new_tokens)
        except TooLong:
            rejected.append(row.candidate.candidate_id)
            return False
        return True

    rows = [r for r in data.train if fits(r)] if cfg.arm >= 3 else data.train
    val = [r for r in data.val if fits(r)]
    pairs = [(r, x) for r, x in data.supervised if fits(r, x)] if cfg.arm else data.supervised
    publish(out / "overlength.json", [encoded({"candidate_ids": rejected, "count": len(rejected)})])
    if not (rows and val and pairs):
        raise ValueError("no eligible examples after length filtering")
    return TrainingData(data.fingerprint, rows, val, pairs)


def _parent(path: Path, cfg: TrainConfig, data: TrainingData) -> Path:
    """Both RL arms require a completed, compatible and unmodified SFT export."""
    record = read_manifest(path / "run_manifest.json")
    summary = json.loads((path / "summary.json").read_bytes())
    source = TrainConfig.read(path / "config.json")
    if (
        record.arm != 2
        or record.config_sha256 != digest([source.model_dump(), data.fingerprint, None])
        or record.data_sha256 != data.fingerprint
        or source.arm != 2
        or summary["updates"] < 1
        or summary["run_id"] != record.run_id
        or any(getattr(source, k) != getattr(cfg, k) for k in ("model_id", "rank", "alpha", "seed", "model_path"))
        or checksum(path / "best.safetensors") != summary["best_sha256"]
    ):
        raise ValueError("incompatible or modified SFT checkpoint")
    return path / "best.safetensors"


def _order(data: TrainingData, cfg: TrainConfig) -> list:
    """Aligned ORM/SFT order. Arm 4 samples natural hard negatives without replacement."""
    rows = data.train if cfg.arm >= 3 else data.supervised
    if cfg.arm == 4:
        return BalancedGroupSampler(rows, seed=cfg.seed).sample(cfg.steps)
    rng = Random(cfg.seed)
    return [r for _ in range(math.ceil(cfg.steps / len(rows))) for r in rng.sample(rows, len(rows))][: cfg.steps]


@torch.no_grad()
def _evaluate(model: nn.Module, codec: Codec, rows: list[PoolItem], cfg: TrainConfig) -> dict:
    model.eval()
    predict = orm_logit if cfg.arm == 1 else verdict_logit
    logits = torch.stack([predict(model, codec, r) for r in rows])
    labels = [int(r.verdict == "PASS") for r in rows]
    gold = logits.new_tensor(labels)
    temperature = 1.0
    if cfg.arm == 1 and cfg.temperature_scaling:
        temperature = model.fit_temperature(logits, gold)
    loss = nn.functional.binary_cross_entropy_with_logits(logits / temperature, gold).item()
    return {
        "val_loss": loss,
        "val_ece": ece((logits / temperature).sigmoid().tolist(), labels),
        "temperature": temperature,
        "val_n": len(rows),
    }


@torch.no_grad()
def _probe(model: nn.Module, codec: Codec, row: PoolItem, cfg: TrainConfig) -> torch.Tensor:
    model.eval()
    if cfg.arm == 1:
        raw = orm_logit(model, codec, row)
        return torch.stack((raw, model.probabilities(raw), model.temperature)).cpu()
    ids = torch.tensor([codec.prompt(judge_prompt(row))], device=cfg.device)
    return model(input_ids=ids, logits_to_keep=1, use_cache=False).logits.cpu()


def run(
    cfg: TrainConfig,
    data_dir: Path,
    out: Path,
    *,
    sft_dir: Path | None = None,
    resume: bool = False,
    expected: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict:
    """Entrypoint for fresh runs and restarts. No weight loading before the split audit."""
    if cfg.arm not in expected:
        raise ValueError("wrong arm for this entry point")
    data = load_data(data_dir)
    provenance = read_manifest(data_dir / "run_manifest.json")
    formal = provenance.mode == "benchmark" and not cfg.tiny and cfg.device == "cuda"
    manifest_cls = BenchmarkManifest if formal else RunManifest
    parent = _parent(sft_dir or out.parent / "arm2", cfg, data) if cfg.arm >= 3 else None
    identity = digest([cfg.model_dump(), data.fingerprint, checksum(parent) if parent else None])
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run_manifest.json"
    if resume:
        record = manifest_cls.model_validate_json(manifest.read_bytes())
        if (
            record.config_sha256 != identity
            or record.run_id != "arm" + str(cfg.arm) + "-" + identity[:16]
            or TrainConfig.read(out / "config.json") != cfg
            or record.data_sha256 != data.fingerprint
            or record.arm != cfg.arm
        ):
            raise ValueError("changed config or inputs on restart")
    else:
        if any(out.iterdir()):
            raise FileExistsError("choose an empty directory or --resume")
        record = manifest_cls(
            mode="benchmark" if formal else "synthetic_smoke",
            run_id="arm" + str(cfg.arm) + "-" + identity[:16],
            arm=cfg.arm,
            config_sha256=identity,
            data_sha256=data.fingerprint,
            created_at=datetime.now(UTC),
            seed=cfg.seed,
            device=cfg.device,
            model_id=cfg.model_id,
            model_revision="random" if cfg.tiny else "local",
        )
        publish(manifest, [record.model_dump_json()])
        publish(out / "config.json", [cfg.model_dump_json()])
    if not cfg.tiny and (not cfg.model_path or not Path(cfg.model_path).is_dir()):
        raise ValueError("provide --model-path to a local Qwen3-4B-Instruct-2507 snapshot")
    if cfg.device == "cuda":
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError("expected one visible BF16 CUDA device")
        torch.cuda.reset_peak_memory_stats()
    codec = Codec(cfg)
    data = _eligible(data, codec, cfg, out)
    order = _order(data, cfg)
    val = Random(cfg.seed).sample(data.val, min(cfg.val_size, len(data.val)))
    model = build_model(cfg, parent)
    initial = hashes(model)
    if parent and (
        initial["lora"] != initial["reference"]
        or initial["base"] != json.loads((parent.parent / "summary.json").read_bytes())["after"]["base"]
    ):
        raise ValueError("SFT reference or base mismatch")
    if not cfg.arm:
        summary = {"mode": record.mode, "before": initial, "updates": 0, **_evaluate(model, codec, val, cfg)}
        publish(out / "summary.json", [encoded(summary)])
        return summary
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.steps * (cfg.policy_epochs if cfg.arm >= 3 else 1))
    ckpt = out / "latest.pt"
    history = []
    best, stale = math.inf, 0
    best_probe = None
    if resume and ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        if saved["identity"] != identity or saved["initial"] != initial:
            raise ValueError("restart checkpoint incompatible")
        restore(model, saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["schedule"])
        history, best, stale = saved["history"], saved["best"], saved["stale"]
        best_probe = saved["best_probe"]
        del saved

    def update() -> float:
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        return norm.item()

    publish(out / "train.jsonl", map(encoded, history))
    for i, row in enumerate(order):
        if i < len(history) or stale >= cfg.patience:
            continue
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        if cfg.arm >= 3:
            anchor = data.supervised[i % len(data.supervised)]
            info = online_step(model, codec, row, anchor, cfg, optimizer, cfg.seed + i * (cfg.retries + 1), update)
        else:
            item, xml = row
            loss = orm_loss(model, codec, item) if cfg.arm == 1 else sft_loss(model, codec, item, xml, cfg.chunk_size)
            if not torch.isfinite(loss):
                raise FloatingPointError(item.candidate.candidate_id)
            loss.backward()
            info = {"candidate_id": item.candidate.candidate_id, "loss": loss.item(), "updates": 1, "grad_norm": update()}
        if cfg.arm < 3 and ((i + 1) % cfg.eval_every == 0 or i + 1 == cfg.steps):
            info.update(_evaluate(model, codec, val, cfg))
            criterion = info["val_loss"] + cfg.ece_weight * info["val_ece"]
            stale = 0 if criterion < best else stale + 1
            best = min(criterion, best)
        peak = torch.cuda.max_memory_allocated() / 2**20 if cfg.device == "cuda" else 0.0
        if cfg.device == "cuda" and torch.cuda.max_memory_reserved() >= 20_000_000_000:
            raise RuntimeError("20 GB reserved memory limit exceeded")
        info.update(step=i + 1, lr=lr, arm=cfg.arm, peak_vram_mb=peak, mode=record.mode)
        line = encoded(info)
        # Checkpoint metadata must remain safe to read with torch.load(weights_only=True).
        history.append(json.loads(line))
        saving = (i + 1) % cfg.save_every == 0 or i + 1 == cfg.steps or stale >= cfg.patience
        if (cfg.arm >= 3 and saving and any(h["updates"] for h in history)) or ("val_loss" in info and not stale):
            if cfg.tiny:
                best_probe = _probe(model, codec, val[0], cfg)
            save_file(state(model), out / "best.tmp")
            (out / "best.tmp").replace(out / "best.safetensors")
        if saving:
            torch.save(
                {
                    "weights": state(model),
                    "identity": identity,
                    "initial": initial,
                    "optimizer": optimizer.state_dict(),
                    "schedule": scheduler.state_dict(),
                    "history": history,
                    "best": best,
                    "best_probe": best_probe,
                    "stale": stale,
                },
                out / "next.tmp",
            )
            (out / "next.tmp").replace(ckpt)
        with (out / "train.jsonl").open("a", encoding="utf-8") as log:
            log.write(line + "\n")
        print(f"arm {cfg.arm} step {i + 1}/{cfg.steps} loss={info['loss']} grad_norm={info['grad_norm']:.6f}", flush=True)
        if stale >= cfg.patience:
            break
    after = hashes(model)
    if any(initial.get(k) != after.get(k) for k in ("base", "reference")):
        raise RuntimeError("a frozen parameter changed")
    summary = {
        "run_id": record.run_id,
        "mode": record.mode,
        "before": initial,
        "after": after,
        "updates": sum(h["updates"] for h in history),
        "steps": len(history),
        "peak_vram_mb": max(h["peak_vram_mb"] for h in history),
        "early_stopped": stale >= cfg.patience,
    }
    if summary["updates"]:
        summary["best_sha256"] = checksum(out / "best.safetensors")
        if cfg.tiny:
            fresh = build_model(cfg, parent)
            restore(fresh, load_file(out / "best.safetensors"))
            error = (best_probe - _probe(fresh, codec, val[0], cfg)).abs().max().item()
            if not error < 1e-5:
                raise RuntimeError("checkpoint roundtrip failed")
            summary["reload_max_abs_error"] = error
    publish(out / "summary.json", [encoded(summary)])
    return summary
