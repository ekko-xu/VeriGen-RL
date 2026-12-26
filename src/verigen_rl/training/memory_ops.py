"""Bound float32 vocabulary temporaries to one block, including during backward."""

from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F


def _blocks(x: Tensor, size: int) -> Iterator[tuple[int, slice]]:
    """Slice before casting. Flattening non-contiguous [B,T,V] can copy the entire input."""
    if type(size) is not int or size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if x.ndim != 3 or not x.is_floating_point() or not x.size(-1):
        raise ValueError("expected floating [B,T,V] logits with V > 0")
    if x.size(0) == 1:
        size = min(size, max(1, (x.size(1) + 1) // 2))
    for batch in range(x.size(0)):
        for start in range(0, x.size(1), size):
            yield batch, slice(start, start + size)


def _dtype(x: Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _logp(x: Tensor, valid: Tensor | None) -> Tensor:
    x = x.to(_dtype(x))
    if valid is not None:
        x = x.masked_fill(~valid[..., None], 0)
    return F.log_softmax(x, -1)


def _log_ratio(logp: Tensor, logq: Tensor) -> Tensor:
    """Zero policy mass has zero KL contribution, including shared grammar exclusions."""
    return (logp - logq).masked_fill(logp.isneginf(), 0)


class _Rows(torch.autograd.Function):
    """Save only input references. Recompute each block and write gradients in input dtype."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, y: Tensor, valid: Tensor | None, size: int) -> Tensor:
        out = x.new_empty(x.shape[:-1], dtype=_dtype(x))
        for idx in _blocks(x, size):
            mask = None if valid is None else valid[idx]
            p = _logp(x[idx], mask)
            if y.ndim == 2:
                out[idx] = p.gather(1, y[idx][:, None]).squeeze(-1)
            else:
                q = _logp(y[idx], mask)
                out[idx] = (p.exp() * _log_ratio(p, q)).sum(-1).clamp_min(0)
        ctx.save_for_backward(x, y, valid, out)
        ctx.size = size
        return out

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, Tensor | None, None, None]:
        x, y, valid, out = ctx.saved_tensors
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dy = torch.empty_like(y) if ctx.needs_input_grad[1] else None
        for idx in _blocks(x, ctx.size):
            mask = None if valid is None else valid[idx]
            p = _logp(x[idx], mask)
            scale = grad[idx][:, None]
            if y.ndim == 2:
                # d log p_a / dz = one_hot(a) - p
                local = -p.exp()
                local.scatter_add_(1, y[idx][:, None], torch.ones_like(scale))
            else:
                q = _logp(y[idx], mask)
                # d KL(p||q) / dz_p = p * (log(p/q) - KL), d KL / dz_q = q - p
                local = p.exp() * (_log_ratio(p, q) - out[idx][:, None])
                if dy is not None:
                    dy[idx] = (q.exp() - p.exp()) * scale
            if dx is not None:
                dx[idx] = local * scale
        return dx, dy, None, None


def chunked_selective_log_softmax(
    logits: Tensor, target_ids: Tensor, chunk_size: int = 32
) -> Tensor:
    """Gather one log probability per row. Callers align causal positions before this step."""
    if logits.shape[:-1] != target_ids.shape or target_ids.dtype != torch.long:
        raise ValueError("expected one long token ID per logit row")
    if logits.ndim == 2:
        return _Rows.apply(logits[None], target_ids[None], None, chunk_size)[0]
    return _Rows.apply(logits, target_ids, None, chunk_size)


@torch.no_grad()
def chunked_entropy(logits: Tensor, chunk_size: int = 32) -> Tensor:
    """Detached categorical entropy in nats for each position."""
    if logits.ndim == 2:
        return chunked_entropy(logits[None], chunk_size)[0]
    result = logits.new_empty(logits.shape[:-1], dtype=_dtype(logits))
    for idx in _blocks(logits, chunk_size):
        logp = _logp(logits[idx], None)
        result[idx] = -(logp.exp() * logp.masked_fill(logp.isneginf(), 0)).sum(-1)
    return result


def k3(policy_logp: Tensor, ref_logp: Tensor) -> Tensor:
    """Sampled KL(policy || ref) for actions drawn from policy, before masking."""
    if policy_logp.shape != ref_logp.shape:
        raise ValueError("policy/reference shapes must match")
    delta = ref_logp.to(_dtype(ref_logp)) - policy_logp.to(_dtype(policy_logp))
    return torch.expm1(delta) - delta


def chunked_kl_divergence(
    policy_logits: Tensor,
    ref_logits: Tensor,
    mask: Tensor,
    estimator: str = "k3",
    *,
    chunk_size: int = 32,
    target_ids: Tensor | None = None,
) -> Tensor:
    """Masked token mean of KL(policy || ref), with a differentiable zero for an empty mask.

    Selected log probabilities or target_ids estimate KL by sampled k3. Without actions,
    integrate k3 over the vocabulary analytically: sum p*(q/p - 1) = 0. This gives
    exact KL without ever exponentiating unbounded log ratios. The full-distribution
    path is for diagnostics and numerical tests. Training can cache just selected logps.
    """
    p, q, valid = policy_logits, ref_logits, mask.bool()
    if estimator not in ("exact", "k3") or p.shape != q.shape or p.device != q.device:
        raise ValueError("expected k3 or exact and matching distributions")
    if p.shape == mask.shape and p.ndim in (1, 2):
        if target_ids is not None or estimator == "exact":
            raise ValueError("selected log probabilities support only sampled k3")
        values = k3(p.masked_fill(~valid, 0), q.masked_fill(~valid, 0))
    elif p.shape[:-1] != mask.shape or p.ndim not in (2, 3):
        raise ValueError("mask must have one value per position")
    elif target_ids is not None:
        if target_ids.shape != mask.shape or target_ids.dtype != torch.long or estimator == "exact":
            raise ValueError("sampled k3 requires one action per position")
        actions = target_ids.masked_fill(~valid, 0)
        if p.ndim == 2:
            p, q, actions, valid = p[None], q[None], actions[None], valid[None]
        values = k3(*(_Rows.apply(x, actions, valid, chunk_size) for x in (p, q)))
    elif p.ndim == 2:
        values = _Rows.apply(p[None], q[None], valid[None], chunk_size)[0]
    else:
        values = _Rows.apply(p, q, valid, chunk_size)
    return values.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
