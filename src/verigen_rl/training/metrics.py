"""Shared validation and rollout diagnostics. Missing denominators are explicit nulls."""

from math import fsum

from verigen_rl.rewards import (
    InvalidGenRMOutput,
    binary_reward,
    calibrated_brier_reward,
    parse_genrm_output,
)


def ece(probs: list[float], labels: list[int]) -> float:
    """Ten equal bins, last one includes one. Return the weighted absolute calibration gap."""
    if not probs or len(probs) != len(labels):
        raise ValueError("expected paired predictions")
    bins = [0.0] * 10
    for p, y in zip(probs, labels, strict=True):
        if not 0 <= p <= 1 or y not in (0, 1):
            raise ValueError("invalid prediction or label")
        bins[min(int(p * 10), 9)] += p - y
    return fsum(map(abs, bins)) / len(probs)


def score_group(
    outputs: list[str], verdict: str, arm: int, w_fp: float = 0.0
) -> tuple[list[float], dict]:
    """Accuracy counts invalid outputs as misses. Calibration needs a parseable probability."""
    label = int(verdict == "PASS")
    rewards, probs = [], []
    for text in outputs:
        try:
            report = parse_genrm_output(text)
        except InvalidGenRMOutput:
            rewards.append(-1.0)
            continue
        probs.append(report.confidence)
        rewards.append(
            binary_reward(report, label)
            if arm == 3
            else calibrated_brier_reward(report, label, w_fp=w_fp)
        )
    n = len(outputs)
    passed = sum(p >= 0.5 for p in probs)
    return rewards, {
        "reward_mean": fsum(rewards) / n,
        "acc": (passed if label else len(probs) - passed) / n,
        "brier": fsum((p - label) ** 2 for p in probs) / len(probs) if probs else None,
        "ece_batch": ece(probs, [label] * len(probs)) if probs else None,
        "format_fail_rate": 1 - len(probs) / n,
        "fp_rate_hard": passed / n if verdict == "HARD_FAIL" else None,
    }
