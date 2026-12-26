"""Real tiny LoRA Qwen decoders, no model downloads or benchmark inputs."""

import math

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from verigen_rl.models.scalar_orm import ScalarORM


def make_orm(qwen3: bool = False) -> ScalarORM:
    config, cls = (Qwen3Config, Qwen3ForCausalLM) if qwen3 else (Qwen2Config, Qwen2ForCausalLM)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = cls(
            config(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                max_position_embeddings=64,
                pad_token_id=0,
            )
        )
        if qwen3:
            model.bfloat16()
        lora = LoraConfig(
            task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]
        )
        return ScalarORM(get_peft_model(model, lora))


@pytest.fixture(scope="module")
def orm() -> ScalarORM:
    return make_orm().eval()


def test_last_valid_token_handles_left_right_and_interior_padding(orm: ScalarORM) -> None:
    ids = torch.tensor([[11, 17, 19, 0], [0, 11, 17, 19], [11, 0, 17, 19]])
    logits = orm(ids, ids.ne(0))
    with torch.no_grad():
        hidden = orm.backbone.get_base_model().model(input_ids=ids[:1, :3]).last_hidden_state
        expected = orm.head(hidden[0, -1]).expand(3)
    torch.testing.assert_close(logits, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("qwen3", [False, True])
def test_lora_and_head_receive_bce_gradients_without_vocab_projection(qwen3: bool) -> None:
    model = make_orm(qwen3).train()
    lm = model.backbone.get_base_model()
    lm.lm_head.register_forward_pre_hook(lambda *_: pytest.fail("vocabulary projection used"))
    ids = torch.tensor([[2, 3, 4]])
    logits = model(ids, torch.ones_like(ids))
    assert logits.shape == (1,) and logits.dtype == torch.float32
    F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits)).backward()
    assert model.head.weight.grad.abs().sum() > 0
    assert any(p.grad.abs().sum() > 0 for k, p in lm.named_parameters() if "lora_B" in k)
    assert all(p.grad is None for k, p in lm.named_parameters() if "lora_" not in k)
    assert not model.temperature.requires_grad


@pytest.mark.parametrize("mask", [[[0, 0, 0]], [[1, 2, 0]], [[1, -1, 0]], [[1, 1]], [1, 1, 1]])
def test_bad_mask_rejected(orm: ScalarORM, mask: list) -> None:
    with pytest.raises(ValueError):
        orm(torch.tensor([[2, 3, 4]]), torch.tensor(mask))


def test_temperature_analytic_optimum_and_state_roundtrip() -> None:
    model = make_orm().eval()
    logits = torch.full((4,), 4.0, requires_grad=True)
    labels = torch.tensor([1, 1, 1, 0])
    ids = torch.tensor([[4, 2, 9]])
    mask = torch.ones_like(ids)
    raw = model(ids, mask)
    assert model.fit_temperature(logits, labels) == pytest.approx(4 / math.log(3))
    assert logits.grad is None
    torch.testing.assert_close(model.probabilities(logits), torch.full((4,), 0.75))
    torch.testing.assert_close(model(ids, mask), raw)
    assert F.binary_cross_entropy(model.probabilities(logits), labels.float()) < (
        F.binary_cross_entropy_with_logits(logits, labels.float())
    )
    restored = make_orm().eval()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored.temperature, model.temperature)
    torch.testing.assert_close(
        restored.probabilities(restored(ids, mask)), model.probabilities(raw)
    )


@pytest.mark.parametrize("x,y,temp", [(0.0, 1, 1.0), (1.0, 1, 0.01), (1.0, 0, 100.0)])
def test_bounded_calibration_for_degenerate_validation(x: float, y: int, temp: float) -> None:
    model = make_orm()
    assert model.fit_temperature(torch.tensor([x]), torch.tensor([y])) == pytest.approx(temp)


@pytest.mark.parametrize("x,y", [([], []), ([0], []), ([float("nan")], [0]), ([1], [2])])
def test_invalid_calibration_inputs(orm: ScalarORM, x: list, y: list) -> None:
    with pytest.raises(ValueError):
        orm.fit_temperature(torch.tensor(x), torch.tensor(y))
