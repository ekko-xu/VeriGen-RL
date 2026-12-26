"""Online Dr. GRPO / DAPO on a shared backbone with separate policy and frozen SFT adapters."""

from collections import Counter
from collections.abc import Callable
from pathlib import Path

import torch
from peft import PeftModel

from verigen_rl.data import PoolItem

from .codec import Codec
from .config import TrainConfig
from .data import judge_prompt
from .grpo_loss import group_advantages, grpo_loss
from .metrics import score_group
from .rollout import replay, rollout
from .train_sft import sft_loss


@torch.no_grad()
def cached_logps(
    model: PeftModel, codec: Codec, prefix: list[int], batches: list, cfg: TrainConfig
) -> tuple[list, list]:
    """Switch back before constructing ANY differentiable policy graph or recomputing it."""
    model.eval()

    def collect() -> list:
        return [replay(model, codec, prefix, b, cfg)[0] for b in batches]

    old = collect()
    try:
        model.set_adapter("reference")
        model.requires_grad_(False)
        reference = collect()
    finally:
        model.set_adapter("default")
    return old, reference


def online_step(
    model: PeftModel,
    codec: Codec,
    row: PoolItem,
    anchor: tuple[PoolItem, str],
    cfg: TrainConfig,
    optimizer: torch.optim.Optimizer,
    seed: int,
    update: Callable[[], float],
) -> dict:
    """A single on-policy group, optionally reused for several clipped updates."""
    prefix = codec.prompt(judge_prompt(row), reserve=cfg.max_new_tokens)
    optimizer.zero_grad(set_to_none=True)
    stats = {
        "candidate_id": row.candidate.candidate_id,
        "updates": 0,
        "gold": row.verdict.value,
        "completion_tokens": 0,
        "discarded": [],
    }
    for attempt in range(cfg.retries + 1):
        responses, reports = rollout(model, optimizer, codec, prefix, cfg, seed + attempt)
        rewards, diagnostics = score_group(reports, row.verdict, cfg.arm, cfg.w_fp)
        adv, zero = group_advantages(torch.tensor([rewards], device=cfg.device), cfg.normalize_std)
        stats["completion_tokens"] += sum(map(len, responses))
        if zero and attempt < cfg.retries:
            stats["discarded"].append(
                {"reports": reports, "rewards": rewards, "seed": seed + attempt}
            )
        stats.update(
            diagnostics,
            attempts=attempt + 1,
            prompt_tokens=len(prefix) * cfg.group_size * (attempt + 1),
            zero_adv_group_ratio=(attempt + zero) / (attempt + 1),
            rollout_seed=seed + attempt,
            rewards=rewards,
            reports=reports,
        )
        if not zero:
            break
    else:
        # Skip Adam, weight decay, KL and PTX. Even a zero gradient can move Adam's moments.
        return dict(
            stats,
            grad_norm=0.0,
            loss=None,
            kl_mean=None,
            entropy=None,
            clip_frac_low=None,
            clip_frac_high=None,
            ptx_loss=None,
        )
    batches = [responses[i : i + cfg.microbatch] for i in range(0, len(responses), cfg.microbatch)]
    old, reference = cached_logps(model, codec, prefix, batches, cfg)
    total = sum(map(len, responses))
    denom = cfg.group_size * cfg.max_new_tokens if cfg.variant == "dr_grpo" else total
    model.train()
    for epoch in range(cfg.policy_epochs):
        optimizer.zero_grad(set_to_none=True)
        metrics = Counter()
        for i, batch in enumerate(batches):
            logp, mask, ent = replay(model, codec, prefix, batch, cfg, entropy=True)
            start = i * cfg.microbatch
            loss, terms = grpo_loss(
                logp,
                old[i],
                reference[i],
                mask,
                adv[0, start : start + len(batch)],
                max_completion_length=cfg.max_new_tokens,
                variant=cfg.variant,
                epsilon_low=cfg.epsilon_low,
                epsilon_high=cfg.epsilon_high,
                beta=cfg.beta,
                denominator=denom,
                kl_denominator=total,
            )
            loss.backward()
            metrics["loss"] += loss.item()
            metrics["entropy"] += ent / total
            for key, value in terms.items():
                metrics[key] += value * sum(map(len, batch)) / total
        if cfg.ptx_weight:
            ptx = sft_loss(model, codec, *anchor, cfg.chunk_size)
            if not torch.isfinite(ptx):
                raise FloatingPointError("invalid SFT anchor loss")
            (cfg.ptx_weight * ptx).backward()
            metrics["ptx_loss"] = ptx.item()
            metrics["loss"] += cfg.ptx_weight * ptx.item()
        stats.update(metrics, grad_norm=update(), updates=epoch + 1)
    return stats


def train_rlvr(
    cfg: TrainConfig,
    data_dir: Path,
    out: Path,
    *,
    resume: bool = False,
    sft_dir: Path | None = None,
) -> dict:
    """Run the audited Arm 3/4 entry point."""
    from .engine import run

    return run(cfg, data_dir, out, resume=resume, sft_dir=sft_dir, expected=(3, 4))
