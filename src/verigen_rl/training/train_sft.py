"""Teacher-forced critique training and a validation-only binary likelihood probe."""

from pathlib import Path

import torch
from torch import Tensor, nn

from verigen_rl.data import PoolItem
from verigen_rl.rewards import parse_genrm_output

from .codec import STOP, Codec
from .config import TrainConfig
from .data import judge_prompt
from .memory_ops import chunked_selective_log_softmax


def assistant_tokens(codec: Codec, prompt: str, xml: str) -> tuple[Tensor, Tensor]:
    """Construct labels in target-token coordinates, never search for tags in user text."""
    parse_genrm_output(xml)
    body = xml[xml.index("<critique>") : xml.index(STOP) + len(STOP)]
    answer = codec.encode(body)
    prefix = codec.prompt(prompt, reserve=len(answer))
    ids = torch.tensor([prefix + answer], dtype=torch.long)
    labels = ids.clone()
    labels[:, : len(prefix)] = -100
    return ids, labels


def assistant_only_loss(logits: Tensor, labels: Tensor, chunk_size: int = 16) -> Tensor:
    """Mean CE for already aligned predictions. Masked target positions have zero gradient."""
    valid = labels != -100
    if not valid.any():
        raise ValueError("empty assistant span")
    logp = chunked_selective_log_softmax(logits, labels.masked_fill(~valid, 0), chunk_size)
    return -logp[valid].mean()


def sft_loss(model: nn.Module, codec: Codec, row: PoolItem, xml: str, chunk_size: int) -> Tensor:
    """The preceding causal logit predicts each retained target. Never project prompt rows."""
    ids, labels = assistant_tokens(codec, judge_prompt(row), xml)
    device = next(model.parameters()).device
    indices = torch.where(labels[0] != -100)[0]
    logits = model(
        input_ids=ids.to(device), use_cache=False, logits_to_keep=(indices - 1).to(device)
    ).logits
    return assistant_only_loss(logits, labels[:, indices].to(device), chunk_size)


@torch.no_grad()
def verdict_logit(model: nn.Module, codec: Codec, row: PoolItem) -> Tensor:
    """Log odds from a fixed, label-free two-choice prompt. No validation teacher calls."""
    text = judge_prompt(row).split("\n", 1)[1]
    prefix = codec.prompt(
        "Judge the proposed solution. Reply only PASS or FAIL.\n" + text, root=False
    )

    def score(word: str) -> Tensor:
        target = codec.encode(word)
        if len(prefix) + len(target) > codec.limit:
            raise ValueError("validation probe too long")
        ids = torch.tensor([prefix + target], device=next(model.parameters()).device)
        logits = model(input_ids=ids[:, :-1], logits_to_keep=len(target), use_cache=False).logits
        return chunked_selective_log_softmax(logits, ids[:, -len(target) :]).sum()

    return score("PASS") - score("FAIL")


def train_sft(
    cfg: TrainConfig,
    data_dir: Path,
    out: Path,
    *,
    resume: bool = False,
    sft_dir: Path | None = None,
) -> dict:
    """Run the audited Arm 2 entry point."""
    from .engine import run

    return run(cfg, data_dir, out, resume=resume, sft_dir=sft_dir, expected=(2,))
