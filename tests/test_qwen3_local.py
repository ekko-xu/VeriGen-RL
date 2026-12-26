"""Offline integration of the non-fixture code path using a tiny local Qwen3 checkpoint."""

from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from verigen_rl.models.backbone import build_model, hashes, state
from verigen_rl.training.codec import Codec
from verigen_rl.training.config import TrainConfig
from verigen_rl.training.rollout import hf_batched, replay
from verigen_rl.training.train_rlvr import cached_logps


def test_real_bf16_qwen3_sdpa_no_grammar_local_files(tmp_path: Path) -> None:
    torch.manual_seed(12)
    base = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=80,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            max_position_embeddings=128,
            pad_token_id=0,
            eos_token_id=1,
        )
    )
    base.save_pretrained(tmp_path)
    words = ["<pad>", "<eos>", "<unk>", "judge", "two", "plus", "one", "verification"]
    words += [str(i) for i in range(64 - len(words))]
    raw = Tokenizer(models.WordLevel({s: i for i, s in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )
    tok.chat_template = "{{messages[0]['content']}} "
    tok.save_pretrained(tmp_path)
    folder = Path(__file__).parents[1] / "configs" / "4090"

    def local(arm: int) -> TrainConfig:
        return TrainConfig.read(
            folder / f"arm{arm}.yaml",
            device="cpu",
            model_path=str(tmp_path),
            max_seq_len=128,
            max_new_tokens=5,
            group_size=3,
        )

    supervised = build_model(local(2))
    path = tmp_path / "sft.safetensors"
    # A real gradient step makes the policy nontrivially different from the base.
    opt = torch.optim.AdamW([p for p in supervised.parameters() if p.requires_grad], lr=1e-3)
    supervised(
        torch.tensor([[3, 4, 5, 6]]), logits_to_keep=1
    ).logits.float().square().mean().backward()
    opt.step()
    save_file(state(supervised), path)
    cfg = local(3)
    model = build_model(cfg, path)
    assert model.config.model_type == "qwen3" and model.config._attn_implementation == "sdpa"
    assert model.get_output_embeddings().weight.dtype == torch.bfloat16
    assert len([m for m in model.modules() if isinstance(m, Qwen3ForCausalLM)]) == 1
    assert set(model.peft_config) == {"default", "reference"}
    assert hashes(model)["lora"] == hashes(model)["reference"] == hashes(supervised)["lora"]
    codec = Codec(cfg)
    prompt = codec.prompt("judge two plus one", reserve=5)
    assert not codec.grammar and codec.hf is not None
    actions = hf_batched(model, codec, prompt, cfg, cfg.seed)
    assert len(actions) == cfg.group_size and all(0 < len(r) <= 5 for r in actions)
    old, ref = cached_logps(model, codec, prompt, [actions], cfg)
    model.train()
    logp, mask, entropy = replay(model, codec, prompt, actions, cfg, entropy=True)
    assert not old[0].requires_grad and not ref[0].requires_grad
    assert torch.equal(old[0], ref[0]) and entropy > 0
    (-logp[mask].mean()).backward()
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.parameters())
