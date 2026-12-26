"""CPU checks for group centering, token weighting, active clips and sampled KL."""

from math import log

import pytest
import torch

from verigen_rl.training.grpo_loss import group_advantages, grpo_loss


@pytest.mark.parametrize("normalize", [False, True])
def test_group_centering_and_optional_population_scaling(normalize: bool) -> None:
    rewards = torch.tensor(
        [[0.3] * 4, [0.0, 1.0, 0.0, 1.0], [0.6, 0.8, 0.6, 0.8], [1.0] * 4], requires_grad=True
    )
    advantages, fraction = group_advantages(rewards, normalize=normalize)
    assert fraction == 0.5 and not advantages.requires_grad
    assert advantages[[0, 3]].count_nonzero() == 0
    for i, scale in [(1, 0.5), (2, 0.1)]:
        expected = torch.tensor([-1.0, 1.0, -1.0, 1.0]) * (1.0 if normalize else scale)
        torch.testing.assert_close(advantages[i], expected)


@pytest.mark.parametrize("constant", [0.0, 1.0, -1.0, 0.3])
def test_equal_rewards_are_exact_zero_even_for_rounded_decimal(constant: float) -> None:
    advantages, fraction = group_advantages(torch.full((1, 7), constant), normalize=True)
    assert fraction == 1.0 and not advantages.any()
    lp = torch.full((7, 3), -2.0, requires_grad=True)
    loss, metrics = grpo_loss(
        lp, lp, lp, torch.ones_like(lp), advantages.flatten(), max_completion_length=3
    )
    loss.backward()
    assert loss.item() == 0 and metrics["kl_mean"] == 0
    assert torch.equal(lp.grad, torch.zeros_like(lp))


@pytest.mark.parametrize("bad", [torch.ones(2), torch.ones(2, 1), torch.ones(0, 2)])
def test_invalid_groups(bad: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        group_advantages(bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_rewards(bad: float) -> None:
    with pytest.raises(FloatingPointError):
        group_advantages(torch.tensor([[1.0, bad]]))


def test_clip_higher_acts_only_when_it_lowers_the_surrogate() -> None:
    ratios = torch.tensor([[0.6, 0.85, 1.25, 1.4]] * 2, dtype=torch.float64)
    old = torch.full_like(ratios, -2.0, requires_grad=True)
    current = (old.detach() + ratios.log()).requires_grad_()
    ref = current.detach().clone().requires_grad_()
    adv = torch.tensor([1.0, -1.0], requires_grad=True)
    loss, metrics = grpo_loss(current, old, ref, torch.ones_like(old), adv, max_completion_length=4)
    loss.backward()
    assert loss.item() == pytest.approx((0.8 - 0.6 + 1.4 - 1.28) / 8)
    assert metrics == {"clip_frac_low": 1 / 8, "clip_frac_high": 1 / 8, "kl_mean": 0.0}
    expected = (
        torch.tensor([[-0.6, -0.85, -1.25, 0.0], [0.0, 0.85, 1.25, 1.4]], dtype=torch.float64) / 8
    )
    torch.testing.assert_close(current.grad, expected)
    assert old.grad is None and ref.grad is None and adv.grad is None


@pytest.mark.parametrize("variant,denominator", [("dr_grpo", 10), ("dapo", 4)])
def test_fixed_vs_actual_token_normalization_and_padding(variant: str, denominator: int) -> None:
    lp = torch.tensor([[-1.0, -1.0, -1.0], [-1.0, float("-inf"), float("nan")]], requires_grad=True)
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]])
    loss, metrics = grpo_loss(
        lp, lp, lp, mask, torch.tensor([1.0, -1.0]), max_completion_length=5, variant=variant
    )
    loss.backward()
    assert loss.item() == pytest.approx(-2 / denominator)
    assert all(v == 0 for v in metrics.values())
    torch.testing.assert_close(
        lp.grad, torch.tensor([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0]]) / denominator
    )


def test_sampled_kl_sign_and_separate_token_denominator() -> None:
    policy = torch.tensor([[-2.0, -2.0]], requires_grad=True)
    reference = torch.tensor([[-2.0 + log(2), -2.0 - log(2)]], requires_grad=True)
    loss, metrics = grpo_loss(
        policy,
        policy,
        reference,
        torch.ones_like(policy),
        torch.zeros(1),
        max_completion_length=8,
        beta=0.4,
    )
    # E[(exp(delta)-1)-delta] for ratios of 2 and 1/2 is 1/4.
    assert metrics["kl_mean"] == pytest.approx(0.25)
    assert loss.item() == pytest.approx(0.1)
    loss.backward()
    torch.testing.assert_close(policy.grad, torch.tensor([[-0.2, 0.1]]))
    assert reference.grad is None


@pytest.mark.parametrize("variant,denominator", [("dr_grpo", 8), ("dapo", 3)])
def test_microbatch_gradients_are_additive(variant: str, denominator: int) -> None:
    lp = torch.tensor([[-1.0, -1.2], [-1.3, -1.0]], requires_grad=True)
    args = (
        lp,
        torch.full_like(lp, -1.0),
        torch.full_like(lp, -0.7),
        torch.tensor([[1, 1], [1, 0]]),
        torch.tensor([0.5, -0.5]),
    )
    full, _ = grpo_loss(*args, max_completion_length=4, variant=variant)
    (expected,) = torch.autograd.grad(full, lp)
    for i in range(2):
        part, _ = grpo_loss(
            *(x[i : i + 1] for x in args),
            max_completion_length=4,
            variant=variant,
            denominator=denominator,
            kl_denominator=3,
        )
        part.backward()
    torch.testing.assert_close(lp.grad, expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"beta": -1},
        {"beta": float("nan")},
        {"variant": "other"},
        {"epsilon_low": 1.0},
        {"epsilon_high": -0.1},
        {"denominator": 0},
        {"kl_denominator": 1},
    ],
)
def test_invalid_objective_config(kwargs: dict) -> None:
    lp = torch.zeros((1, 2))
    with pytest.raises(ValueError):
        grpo_loss(
            lp, lp, lp, torch.ones_like(lp), torch.zeros(1), max_completion_length=4, **kwargs
        )


@pytest.mark.parametrize("bad", [[0, 0, 0], [1, 1, 1], [1, 0, 2]])
def test_invalid_mask_or_sequence_length(bad: list[int]) -> None:
    lp = torch.zeros((1, 3))
    with pytest.raises(ValueError):
        grpo_loss(lp, lp, lp, torch.tensor([bad]), torch.zeros(1), max_completion_length=2)


@pytest.mark.parametrize("old", [float("inf"), float("nan"), -1000])
def test_nonfinite_valid_token_or_ratio_stops_update(old: float) -> None:
    lp = torch.zeros((1, 1))
    with pytest.raises(FloatingPointError):
        grpo_loss(
            lp,
            torch.full_like(lp, old),
            lp,
            torch.ones_like(lp),
            torch.ones(1),
            max_completion_length=1,
        )


def test_ratios_on_each_boundary_keep_the_gradient() -> None:
    # Both probability pairs are representable without adding an offset to log(ratio).
    current = torch.tensor([[log(0.80)], [0.0]], dtype=torch.float64, requires_grad=True)
    old = torch.tensor([[0.0], [-log(1.28)]], dtype=torch.float64)
    loss, metrics = grpo_loss(
        current,
        old,
        current,
        torch.ones_like(old),
        torch.tensor([-1.0, 1.0]),
        max_completion_length=1,
    )
    loss.backward()
    assert metrics["clip_frac_low"] == metrics["clip_frac_high"] == 0
    torch.testing.assert_close(current.grad, torch.tensor([[0.4], [-0.64]], dtype=current.dtype))


def test_half_precision_inputs_promote_before_exponentiation() -> None:
    logp = torch.tensor([[-1.0], [-1.0]], dtype=torch.float16, requires_grad=True)
    old = torch.full_like(logp, -13.0)
    loss, metrics = grpo_loss(
        logp, old, logp, torch.ones_like(logp), torch.tensor([1.0, 1.0]), max_completion_length=1
    )
    assert loss.dtype == torch.float32 and loss.item() == pytest.approx(-1.28)
    assert metrics["clip_frac_high"] == 1.0
    loss.backward()
    assert torch.equal(logp.grad, torch.zeros_like(logp))
