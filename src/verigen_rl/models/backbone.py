"""Single Qwen decoder, PEFT adapters and compact state snapshots."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import (
    AutoModelForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from verigen_rl.training.config import TrainConfig

from .scalar_orm import ScalarORM


def state(model: nn.Module) -> dict[str, Tensor]:
    """Only the active LoRA, optional scalar head and calibration temperature."""
    names = {k for k, v in model.named_parameters() if v.requires_grad}
    return {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if k in names or k == "temperature"
    }


@torch.no_grad()
def restore(model: nn.Module, snapshot: dict[str, Tensor], *, reference: bool = False) -> None:
    """Check every adapter key and shape, including the immutable reference copy."""
    if state(model).keys() != snapshot.keys():
        raise ValueError("checkpoint keys do not match the trainable model")
    dest = model.state_dict()
    for key, tensor in snapshot.items():
        target = dest[key.replace(".default.", ".reference.") if reference else key]
        if target.shape != tensor.shape or not torch.isfinite(tensor).all():
            raise ValueError(f"invalid checkpoint tensor {key}")
        target.copy_(tensor)


def hashes(model: nn.Module) -> dict[str, str]:
    """Hash tensors one at a time. Include frozen embeddings, attention, MLP and lm_head."""
    digests = {}
    for name, p in model.named_parameters():
        part = (
            "reference"
            if ".reference." in name
            else "lora"
            if "lora_" in name
            else "head"
            if name.startswith("head.")
            else "base"
        )
        if p.requires_grad != (part in ("lora", "head")):
            raise RuntimeError(f"unexpected trainability: {name}")
        h = digests.setdefault(part, sha256())
        # The scalar wrapper and adapter alias must not change cross-arm identities.
        canonical = name.removeprefix("backbone.").replace(".reference.", ".default.")
        h.update(canonical.encode())
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy())
    return {k: h.hexdigest() for k, h in digests.items()}


def build_model(cfg: TrainConfig, sft: Path | None = None) -> nn.Module:
    """Initialize RL policy and frozen reference from the exact same SFT checkpoint."""
    torch.manual_seed(cfg.seed)
    dtype = getattr(torch, cfg.dtype)
    if cfg.tiny:
        cls, spec = (
            (Qwen3ForCausalLM, Qwen3Config)
            if cfg.model_id == "tiny-qwen3"
            else (Qwen2ForCausalLM, Qwen2Config)
        )
        base = cls(
            spec(
                head_dim=16,
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=cfg.max_seq_len,
                pad_token_id=0,
                eos_token_id=1,
                attention_dropout=0.0,
                tie_word_embeddings=False,
            )
        ).to(dtype=dtype)
    else:
        base = AutoModelForCausalLM.from_pretrained(
            cfg.model_path,
            local_files_only=True,
            trust_remote_code=False,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        if base.config.model_type != "qwen3":
            raise ValueError("expected a local Qwen3 checkpoint")
    base.to(cfg.device).requires_grad_(False)
    base.config.use_cache = False
    if not cfg.arm:
        return base.eval()
    if cfg.gradient_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "up_proj",
            "down_proj",
            "gate_proj",
        ],
        task_type=TaskType.CAUSAL_LM,
    )
    net = get_peft_model(base, lora)
    if cfg.arm >= 3:
        if sft is None:
            raise ValueError("missing supervised checkpoint")
        weights = load_file(sft)
        net.add_adapter("reference", deepcopy(lora))
        # PEFT promotes the first adapter to FP32 but add_adapter can inherit BF16.
        # Match the policy's master weights before copying the frozen SFT snapshot.
        for name, module in net.named_modules():
            if name.endswith(".reference") and ".lora_" in name:
                module.float()
        net.set_adapter("default")
        restore(net, weights)
        restore(net, weights, reference=True)
    return ScalarORM(net) if cfg.arm == 1 else net
