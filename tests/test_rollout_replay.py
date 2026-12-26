"""Cross-check online draws, teacher-forced replay and LoRA gradients on a real tiny Qwen2."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from transformers import Qwen2ForCausalLM

from verigen_rl.models.backbone import build_model
from verigen_rl.training.codec import ROOT, STOP, Codec
from verigen_rl.training.config import TrainConfig
from verigen_rl.training.rollout import replay, rollout

CFG = TrainConfig.read(Path(__file__).parents[1] / "configs/smoke/arm2.yaml")


@pytest.fixture(scope="module")
def policy() -> nn.Module:
    with torch.random.fork_rng(devices=[]):
        model = build_model(CFG)
    assert isinstance(model.get_base_model(), Qwen2ForCausalLM)
    assert model.get_base_model().is_gradient_checkpointing
    return model


@contextmanager
def projections(model: nn.Module) -> Iterator[list[tuple[int, ...]]]:
    """Observe vocabulary projection itself, before downstream slicing can hide extra logits."""
    shapes = []
    head = model.get_base_model().lm_head
    handle = head.register_forward_hook(lambda _m, _i, out: shapes.append(tuple(out.shape)))
    try:
        yield shapes
    finally:
        handle.remove()


def dense_row(
    model: nn.Module, prefix: list[int], answer: list[int], grammar: list[list[int]]
) -> tuple[Tensor, Tensor]:
    """Unpadded full forward on a single sequence, gathering from explicit legal subspaces."""
    logits = model(torch.tensor([prefix + answer]), use_cache=False).logits[0]
    chosen, entropy = [], []
    for i, token in enumerate(answer):
        row = logits[len(prefix) - 1 + i]
        if grammar:
            row = row[grammar[i]]
            token = grammar[i].index(token)
        lp = row.log_softmax(-1)
        chosen.append(lp[token])
        entropy.append(-(lp.exp() * lp).sum())
    return torch.stack(chosen), torch.stack(entropy)


def compare_replay(
    model: nn.Module, codec: Codec, prefix: list[int], answers: list[list[int]]
) -> None:
    model.train()
    params = tuple(p for p in model.parameters() if p.requires_grad)
    width = max(map(len, answers))
    lengths = list(map(len, answers))
    with projections(model) as projected:
        logp, valid, entropy = replay(model, codec, prefix, answers, CFG, entropy=True)
        assert valid.dtype == torch.bool and valid.shape == logp.shape == (len(answers), width)
        assert torch.equal(valid, torch.arange(width)[None, :] < torch.tensor(lengths)[:, None])
        assert torch.isfinite(logp).all()
        assert sum(block for _, block, _ in projected) == width
        selected = logp[valid]
        weights = torch.linspace(-0.8, 1.2, selected.numel())
        actual = torch.autograd.grad(selected @ weights, params)
    # The non-reentrant checkpoint re-executes projections during backward.
    assert all(
        batch == len(answers) and 0 < block <= CFG.chunk_size and block < width and vocab == 256
        for batch, block, vocab in projected
    )
    dense = [dense_row(model, prefix, seq, codec.grammar) for seq in answers]
    expected = torch.cat([lp for lp, _ in dense])
    expected_grads = torch.autograd.grad(expected @ weights, params)
    torch.testing.assert_close(selected, expected, rtol=0, atol=1e-5)
    # Compare entropy per valid token without including right-padding positions.
    dense_entropy = torch.cat([e for _, e in dense])
    assert abs(entropy / selected.numel() - dense_entropy.mean().item()) < 1e-5
    assert any(g.abs().max() > 0 for g in actual)
    for a, b in zip(actual, expected_grads, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)


@pytest.mark.parametrize("prefix_text", ["", "Check the final arithmetic step before accepting."])
def test_replay_alignment_logits_entropy_and_lora_gradients(
    policy: nn.Module, prefix_text: str
) -> None:
    codec = Codec(CFG)
    codec.grammar = []
    prefix = codec.prompt(prefix_text)
    answers = [[codec.eos], [5, 7, 13, codec.eos], [*range(12, 22), codec.eos], [19, 6, 8]]
    compare_replay(policy, codec, prefix, answers)


def test_hf_cache_and_replayed_grammar_are_the_same_policy(
    policy: nn.Module, monkeypatch: pytest.MonkeyPatch
) -> None:
    codec = Codec(CFG)
    prefix = codec.prompt("Evaluate this proposal.", reserve=CFG.max_new_tokens)
    optimizer = torch.optim.AdamW(p for p in policy.parameters() if p.requires_grad)
    draws = []
    sample = torch.multinomial

    def record(prob: Tensor, *args, **kwargs) -> Tensor:
        action = sample(prob, *args, **kwargs)
        draws.append((prob.clone(), action.clone()))
        return action

    monkeypatch.setattr(torch, "multinomial", record)
    with projections(policy) as projected:
        answers, reports = rollout(policy, optimizer, codec, prefix, CFG, seed=42)
    assert projected == [(CFG.group_size, 1, 256)] * len(codec.grammar)
    assert len(draws) == len(codec.grammar) and len(answers) == len(reports) == CFG.group_size
    assert len(set(reports)) > 1
    assert all(
        s.startswith(ROOT + "<critique>") and s.endswith(STOP + "</verification>") for s in reports
    )
    assert torch.cat([action for _, action in draws], dim=1).tolist() == answers
    logps, entropies = [], []
    for (prob, action), allowed in zip(draws, codec.grammar, strict=True):
        assert (prob[:, allowed] > 0).all()
        assert prob.count_nonzero() == len(allowed) * CFG.group_size
        logps.append(prob.gather(1, action).log())
        entropies.append(torch.special.entr(prob[:, allowed]).sum(-1))
    with torch.no_grad():
        selected, valid, entropy = replay(policy, codec, prefix, answers, CFG, entropy=True)
    assert valid.all()
    torch.testing.assert_close(selected, torch.cat(logps, 1), atol=1e-5, rtol=0)
    expected = torch.stack(entropies, 1).mean().item()
    assert abs(entropy / selected.numel() - expected) < 1e-5
    compare_replay(policy, codec, prefix, answers[: CFG.microbatch])


def test_replay_rejects_missing_or_overlong_answers_before_projection(policy: nn.Module) -> None:
    codec = Codec(CFG)
    with projections(policy) as projected:
        for answers in (
            [],
            [[]],
            [[1], []],
            [[2] * CFG.max_seq_len],
            [[2] * (len(codec.grammar) + 1)],
        ):
            with pytest.raises(ValueError):
                replay(policy, codec, codec.prompt("a"), answers, CFG)
        with pytest.raises(ValueError):
            replay(policy, codec, [], [[2]], CFG)
    assert not projected


def test_truncated_grammar_and_right_padding_are_finite(policy: nn.Module) -> None:
    codec = Codec(CFG)
    answers = [[options[-1] for options in codec.grammar[:n]] for n in (1, 3, 7, 10)]
    compare_replay(policy, codec, codec.prompt("Truncated response."), answers)
