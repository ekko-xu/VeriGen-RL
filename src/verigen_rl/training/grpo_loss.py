"""Token objectives for one or more groups of independent judge completions."""

from math import isfinite

import torch
from torch import Tensor

from .memory_ops import k3


@torch.no_grad()
def group_advantages(rewards: Tensor, normalize: bool = False) -> tuple[Tensor, float]:
    """Center each [B, G] group, optionally scaling by its population deviation."""
    if rewards.ndim != 2 or not rewards.shape[0] or rewards.shape[1] < 2:
        raise ValueError("expected at least one group of two or more rewards")
    if not torch.isfinite(rewards).all():
        raise FloatingPointError("nonfinite reward")
    r = rewards if rewards.dtype == torch.float64 else rewards.float()
    std, mean = torch.std_mean(r, dim=1, correction=0, keepdim=True)
    # An average of identical rounded decimals can differ from the input by one ulp.
    constant = (std == 0) | (r == r[:, :1]).all(dim=1, keepdim=True)
    advantages = (r - mean).masked_fill(constant, 0)
    if normalize:
        advantages = advantages / std.masked_fill(constant, 1)
    if not torch.isfinite(advantages).all():
        raise FloatingPointError("nonfinite advantage")
    return advantages, constant.float().mean().item()


def grpo_loss(
    logp: Tensor,
    old_logp: Tensor,
    ref_logp: Tensor,
    mask: Tensor,
    advantages: Tensor,
    *,
    max_completion_length: int,
    variant: str = "dr_grpo",
    epsilon_low: float = 0.2,
    epsilon_high: float = 0.28,
    beta: float = 0.02,
    denominator: int | None = None,
    kl_denominator: int | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Minimize Clip-Higher loss on [N, T] sampled logprobs with [N] advantages.

    Remove constant groups before splitting into microbatches. Pass the whole
    update's policy and KL denominators to sum partial gradients. Metrics are
    local valid-token means, counting only clipping that binds the surrogate.
    """
    if (
        logp.ndim != 2
        or not logp.numel()
        or any(t.shape != logp.shape for t in (old_logp, ref_logp, mask))
    ):
        raise ValueError("logprobs and mask must share shape [N,T]")
    if advantages.shape != (logp.shape[0],) or variant not in ("dr_grpo", "dapo"):
        raise ValueError("expected [N] advantages and dr_grpo or dapo")
    if any(not isfinite(x) or x < 0 for x in (epsilon_low, epsilon_high, beta)) or epsilon_low >= 1:
        raise ValueError("invalid clipping or KL coefficient")
    if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all():
        raise ValueError("expected a binary token mask")
    valid = mask.bool()
    lengths = valid.sum(1)
    if (
        type(max_completion_length) is not int
        or not ((lengths > 0) & (lengths <= max_completion_length)).all()
    ):
        raise ValueError("empty or overlong completion")
    tokens = int(lengths.sum().item())
    if denominator is None:
        denominator = tokens if variant == "dapo" else logp.shape[0] * max_completion_length
    if kl_denominator is None:
        kl_denominator = tokens
    if any(type(d) is not int or d < tokens for d in (denominator, kl_denominator)):
        raise ValueError("denominators must cover the valid tokens")
    # Discard padding *before* exponentiation. Masking inf or NaN afterwards
    # would still corrupt the backward pass through exp.
    dtype = torch.float64 if logp.dtype == torch.float64 else torch.float32
    policy = logp.to(dtype).masked_fill(~valid, 0)
    old = old_logp.detach().to(dtype).masked_fill(~valid, 0)
    reference = ref_logp.detach().to(dtype).masked_fill(~valid, 0)
    adv = advantages.detach().to(dtype)[:, None].expand_as(logp).masked_fill(~valid, 0)
    if not (torch.isfinite(policy) & torch.isfinite(reference) & torch.isfinite(old)).all():
        raise FloatingPointError("nonfinite sampled logprob")
    ratio = (policy - old).exp()
    low, high = 1 - epsilon_low, 1 + epsilon_high
    objective = torch.minimum(ratio * adv, ratio.clamp(low, high) * adv)
    kl = k3(policy, reference)
    loss = -objective.sum() / denominator + beta * kl.sum() / kl_denominator
    if not torch.isfinite(loss) or not torch.isfinite(ratio).all():
        raise FloatingPointError("nonfinite GRPO loss or importance ratio")
    return loss, {
        "kl_mean": kl.detach().sum().item() / tokens,
        "clip_frac_low": ((ratio < low) & (adv < 0)).sum().item() / tokens,
        "clip_frac_high": ((ratio > high) & (adv > 0)).sum().item() / tokens,
    }
