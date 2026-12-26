"""Online sampling and causal replay. Cache selected probabilities, never full score histories."""

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .codec import ROOT, STOP, Codec
from .config import TrainConfig
from .memory_ops import chunked_entropy, chunked_selective_log_softmax
from .vllm_colocated import sample_vllm


def _restrict(logits: Tensor, support: list[list[int]]) -> Tensor:
    """Apply the very same conditional vocabulary to sampling, reference and policy."""
    if not support:
        return logits
    blocked = torch.ones(logits.shape[1:], dtype=torch.bool, device=logits.device)
    for i, ids in enumerate(support):
        blocked[i, ids] = False
    return logits.masked_fill(blocked, float("-inf"))


@torch.no_grad()
def hf_batched(
    model: nn.Module, codec: Codec, prompt: list[int], cfg: TrainConfig, seed: int
) -> list[list[int]]:
    """One prompt, G independent draws at unit temperature and unrestricted top-p."""
    model.eval()
    rng = torch.Generator(device=cfg.device).manual_seed(seed)
    x = torch.tensor([prompt], device=cfg.device).expand(cfg.group_size, -1)
    result = [[] for _ in range(cfg.group_size)]
    done = set()
    cache = None
    for t in range(len(codec.grammar) or cfg.max_new_tokens):
        out = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        logits = _restrict(out.logits, codec.grammar[t : t + 1])[:, 0, :]
        x = torch.multinomial(logits.float().softmax(-1), 1, generator=rng)
        for i, token in enumerate(x.flatten().tolist()):
            if i not in done:
                result[i].append(token)
                if token == codec.eos or (
                    not codec.grammar and STOP in codec.decode(result[i][-12:])
                ):
                    done.add(i)
        if len(done) == cfg.group_size:
            break
    return result


def rollout(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    codec: Codec,
    prompt: list[int],
    cfg: TrainConfig,
    seed: int,
) -> tuple[list[list[int]], list[str]]:
    """The XML root is protocol framing, never predicted or substituted for missing inner tags."""
    if cfg.backend == "hf_batched":
        ids = hf_batched(model, codec, prompt, cfg, seed)
    else:
        ids = sample_vllm(
            model,
            optimizer,
            prompt,
            python=cfg.vllm_python,
            model_path=cfg.model_path,
            group_size=cfg.group_size,
            max_tokens=cfg.max_new_tokens,
            max_seq_len=cfg.max_seq_len,
            rank=cfg.rank,
            seed=seed,
        )
    reports = []
    for seq in ids:
        text = codec.decode(seq[:-1] if seq[-1] == codec.eos else seq)
        if text.rstrip().endswith(STOP):
            text += "</verification>"
        reports.append(ROOT + text)
    return ids, reports


def replay(
    model: nn.Module,
    codec: Codec,
    prompt: list[int],
    responses: list[list[int]],
    cfg: TrainConfig,
    *,
    entropy: bool = False,
) -> tuple[Tensor, Tensor, float]:
    """Keep just response predictors. Right padding is causally invisible to all real actions."""
    width = max(map(len, responses))
    if (
        not prompt
        or width + len(prompt) > cfg.max_seq_len
        or not all(responses)
        or (codec.grammar and width > len(codec.grammar))
    ):
        raise ValueError("empty or overlong rollout")
    padding = [s[0] for s in codec.grammar[:width]] if codec.grammar else [codec.pad] * width
    ids = torch.tensor([prompt + r + padding[len(r) :] for r in responses], device=cfg.device)
    mask = (
        torch.arange(width, device=cfg.device)[None, :]
        < torch.tensor(list(map(len, responses)), device=cfg.device)[:, None]
    )

    # BF16 can project the response once. On CPU even the projection itself is FP32,
    # so checkpoint the selected positions as blocks instead of saving every projection.
    def project(start: int, end: int) -> tuple[Tensor, Tensor]:
        pos = torch.arange(start, end, device=ids.device) + len(prompt) - 1
        logits = model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=pos).logits
        logits = _restrict(logits, codec.grammar[start:end])
        logp = chunked_selective_log_softmax(logits, ids[:, pos + 1], cfg.chunk_size)
        ent = (
            chunked_entropy(logits, cfg.chunk_size)[mask[:, start:end]].sum()
            if entropy
            else logp.new_zeros(())
        )
        return logp, ent

    if model.get_output_embeddings().weight.dtype != torch.float32:
        selected, ent = project(0, width)
        return selected, mask, ent.item()
    size = min(cfg.chunk_size, (width + 1) // 2)
    parts = []
    total = 0.0
    for start in range(0, width, size):
        end = min(start + size, width)
        logp, ent = (
            checkpoint(project, start, end, use_reentrant=False)
            if torch.is_grad_enabled()
            else project(start, end)
        )
        parts.append(logp)
        total += ent.item()
    return torch.cat(parts, dim=1), mask, total
