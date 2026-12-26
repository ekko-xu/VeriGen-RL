"""Compare gradients against dense PyTorch on tiny tensors and trace working storage."""

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from verigen_rl.training.memory_ops import (
    chunked_entropy,
    chunked_kl_divergence,
    chunked_selective_log_softmax,
    k3,
)


def data(dtype: torch.dtype = torch.float32) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    rng = torch.Generator().manual_seed(17)
    p, q = [
        torch.randn(7, 3, 31, generator=rng).to(dtype).transpose(0, 1).requires_grad_()
        for _ in range(2)
    ]
    return p, q, torch.randint(31, (3, 7), generator=rng), torch.rand(3, 7, generator=rng) > 0.25


def compare(actual: Tensor, expected: Tensor, *params: Tensor) -> None:
    weight = torch.randn(actual.shape, generator=torch.Generator().manual_seed(33))
    left, right = (torch.autograd.grad(value, params, weight) for value in (actual, expected))
    for x, y in zip((actual, *left), (expected, *right), strict=True):
        assert (x - y).abs().max().item() < 1e-5


@pytest.mark.parametrize("size", [1, 4, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_selective_logp_grad_and_detached_entropy(size: int, dtype: torch.dtype) -> None:
    p, _, ids, _ = data(dtype)
    expected = F.log_softmax(p.float(), dim=-1)
    out = chunked_selective_log_softmax(p, ids, size)
    assert out.dtype == torch.float32
    compare(out, expected.gather(-1, ids[..., None]).squeeze(-1), p)
    entropy = chunked_entropy(p, size)
    assert not entropy.requires_grad
    torch.testing.assert_close(entropy, -(expected.exp() * expected).sum(-1), atol=1e-6, rtol=0)


@pytest.mark.parametrize("estimator", ["k3", "exact"])
@pytest.mark.parametrize("size", [1, 4, 32])
def test_full_kl_forward_and_both_gradients(size: int, estimator: str) -> None:
    p, q, _, valid = data()
    logp, logq = p.log_softmax(-1), q.log_softmax(-1)
    dense = (logp.exp() * (logp - logq)).sum(-1)
    result = chunked_kl_divergence(p, q, valid.long(), estimator, chunk_size=size)
    compare(result, dense[valid].mean(), p, q)
    assert result.item() > 0


def test_causal_alignment_and_padding() -> None:
    p, _, ids, valid = data()
    # The first response token at index 2 uses logits from index 1, never index 2.
    generated = ids[:, 2:]
    selected = chunked_selective_log_softmax(p[:, 1:-1], generated, 3)
    reference = F.log_softmax(p, -1)[:, 1:-1].gather(-1, generated[..., None]).squeeze(-1)
    compare(selected * valid[:, 2:], reference * valid[:, 2:], p)
    compare(
        chunked_selective_log_softmax(p[0], ids[0], 3),
        p[0].log_softmax(-1).gather(-1, ids[0, :, None]).squeeze(-1),
        p,
    )


def test_selected_k3_with_and_without_target_ids() -> None:
    p, q, ids, valid = data()
    a, b = (F.log_softmax(x, -1).gather(-1, ids[..., None]).squeeze(-1) for x in (p, q))
    x, y = (t.detach().requires_grad_() for t in (a, b))
    expected = ((y - x).exp() - 1 - (y - x))[valid].mean()
    compare(chunked_kl_divergence(x, y, valid), expected, x, y)
    ids = ids.masked_fill(~valid, -100)
    selected = chunked_kl_divergence(p, q, valid, chunk_size=3, target_ids=ids)
    compare(selected, ((b - a).exp() - 1 - (b - a))[valid].mean(), p, q)


def test_k3_nonnegative_and_expectation_matches_policy_to_reference_kl() -> None:
    p, q, _, valid = data()
    a, b = p.log_softmax(-1), q.log_softmax(-1)
    assert torch.all(k3(a, b) >= 0)
    assert torch.equal(k3(a, a), torch.zeros_like(a))
    expected = (a.exp() * k3(a, b)).sum(-1)[valid].mean()
    integrated = chunked_kl_divergence(p, q, valid)
    compare(integrated, expected, p, q)
    assert abs(integrated.item() - chunked_kl_divergence(q, p, valid).item()) > 1e-4


@pytest.mark.parametrize("sampled", [True, False])
@pytest.mark.parametrize("length", [0, 7])
def test_empty_mask_zero_gradient_including_invalid_padding(sampled: bool, length: int) -> None:
    p = torch.full((2, length, 9), torch.nan, requires_grad=True)
    q = torch.full_like(p, -torch.inf, requires_grad=True)
    mask = torch.zeros(2, length, dtype=torch.bool)
    ids = torch.full_like(mask, -100, dtype=torch.long) if sampled else None
    result = chunked_kl_divergence(p, q, mask, target_ids=ids)
    assert result.item() == 0
    result.backward()
    assert p.grad.count_nonzero() == q.grad.count_nonzero() == 0


class WatchVocab(TorchDispatchMode):
    """Detect even a transient full upcast, including a flattened copy."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for tensor in out if isinstance(out, (list, tuple)) else (out,):
            if (
                isinstance(tensor, Tensor)
                and tensor.dtype == torch.float32
                and tensor.ndim
                and tensor.size(-1) == 31
            ):
                assert tensor.numel() <= 3 * 31, (func, tensor.shape)
        return out


def test_bfloat16_forward_and_backward_never_upcast_or_stash_full_vocab() -> None:
    p, q, ids, valid = data(torch.bfloat16)
    storage = {t.untyped_storage().data_ptr() for t in (p, q)}

    def pack(t: Tensor) -> Tensor:
        if t.ndim and t.shape[-1] == 31:
            assert t.untyped_storage().data_ptr() in storage
        return t

    with WatchVocab(), torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        logp = chunked_selective_log_softmax(p, ids, 3)
        kl = chunked_kl_divergence(p, q, valid, chunk_size=3)
        entropy = chunked_entropy(p, 3)
        (logp.mean() + kl + entropy.mean()).backward()
    assert torch.isfinite(p.grad).all() and torch.isfinite(q.grad).all()


@pytest.mark.parametrize("size", [0, -1, True, 2.5])
def test_reject_invalid_chunk(size: int) -> None:
    p, _, ids, _ = data()
    with pytest.raises(ValueError, match="chunk_size"):
        chunked_selective_log_softmax(p, ids, size)


def test_reject_ambiguous_shapes_and_estimators() -> None:
    p, q, ids, valid = data()
    with pytest.raises(ValueError):
        chunked_selective_log_softmax(p, ids[:, 1:])
    with pytest.raises(ValueError):
        chunked_selective_log_softmax(p, ids.float())
    for bad in (p, valid[:1], valid[..., None]):
        with pytest.raises(ValueError):
            chunked_kl_divergence(p, q, bad)
    with pytest.raises(ValueError):
        chunked_kl_divergence(p, q, valid, "unsupported")
    with pytest.raises(ValueError):
        chunked_kl_divergence(p, q, valid, "exact", target_ids=ids)
    with pytest.raises(ValueError):
        chunked_kl_divergence(p[:, :, 0], q[:, :, 0], valid, "exact")


@pytest.mark.parametrize("available", [1, 3])
def test_restricted_vocabulary_matches_smaller_distribution(available: int) -> None:
    p, q, ids, valid = data()
    ids = ids % available
    denied = torch.arange(31) >= available
    masked_p = p.masked_fill(denied, -torch.inf)
    masked_q = q.masked_fill(denied, -torch.inf)
    a = p[..., :available].log_softmax(-1)
    compare(
        chunked_selective_log_softmax(masked_p, ids, 4), a.gather(-1, ids[..., None]).squeeze(-1), p
    )
    torch.testing.assert_close(chunked_entropy(masked_p), -(a.exp() * a).sum(-1))
    a, b = (x[..., :available].log_softmax(-1) for x in (p, q))
    exact = chunked_kl_divergence(p.masked_fill(denied, -torch.inf), masked_q, valid)
    compare(exact, (a.exp() * (a - b)).sum(-1)[valid].mean(), p, q)
