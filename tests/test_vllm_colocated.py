"""Exercise the host handoff and rejection gates only. No vLLM installation or GPU needed."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, PeftModelForCausalLM, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from verigen_rl.training.vllm_colocated import _offload, sample_vllm


@pytest.fixture(scope="module")
def policy() -> PeftModelForCausalLM:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        base = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=96,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=2,
                max_position_embeddings=32,
            )
        )
        config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj"], task_type="CAUSAL_LM")
        return get_peft_model(base, config)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({}, "one visible CUDA"),
        ({"group_size": 1}, "invalid group"),
        ({"rank": 0}, "invalid group"),
        ({"max_seq_len": 5}, "invalid group"),
        ({"max_tokens": 0}, "invalid group"),
        ({"prompt": []}, "prompt IDs"),
        ({"prompt": [-1]}, "prompt IDs"),
        ({"prompt": [True]}, "prompt IDs"),
        ({"prompt": [256]}, "prompt IDs"),
        ({"python": "no-such-interpreter"}, "local weights"),
        ({"model_path": "no-such-snapshot"}, "local weights"),
    ],
)
def test_worker_rejects_before_launch(
    tmp_path: Path, policy: PeftModelForCausalLM, change: dict, reason: str
) -> None:
    config = {
        "python": sys.executable,
        "model_path": str(tmp_path),
        "group_size": 2,
        "max_tokens": 4,
        "max_seq_len": 6,
        "rank": 8,
        "seed": 8,
        "prompt": [2, 3],
    }
    with pytest.raises(ValueError, match=reason):
        sample_vllm(policy, torch.optim.AdamW(policy.parameters()), **(config | change))
    assert not list(tmp_path.iterdir())


def test_handoff_rejects_optimizer_bound_to_another_model(policy: PeftModelForCausalLM) -> None:
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))])
    with pytest.raises(RuntimeError, match="optimizer lost"), _offload(policy, optimizer):
        pytest.fail("worker would run with a stale optimizer")


def test_interrupted_worker_preserves_adam_and_adapter_state(policy: PeftModelForCausalLM) -> None:
    optimizer = torch.optim.AdamW(p for p in policy.parameters() if p.requires_grad)
    ids = torch.tensor([[1, 7, 9]])
    policy(ids, logits_to_keep=1).logits.square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    before = {(p, k): v.clone() for p, s in optimizer.state.items() for k, v in s.items()}
    assert before
    expected = {k: p.clone().detach() for k, p in policy.named_parameters()}
    with pytest.raises(subprocess.CalledProcessError), _offload(policy, optimizer):
        subprocess.run([sys.executable, "-I", "-c", "raise SystemExit(9)"], check=True)
    for (p, k), v in before.items():
        torch.testing.assert_close(optimizer.state[p][k], v, rtol=0, atol=0)
    for k, p in policy.named_parameters():
        torch.testing.assert_close(p, expected[k], rtol=0, atol=0)
    assert policy.active_adapter == "default"
