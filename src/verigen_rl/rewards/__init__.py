"""Public XML parsing, judge rewards and calibration diagnostics."""

from .parser import InvalidGenRMOutput, parse_genrm_output
from .scoring import (
    INVALID_REWARD,
    binary_reward,
    calibrated_brier_reward,
    localization_bonus,
    verify_strict_propriety,
)

__all__ = [
    "INVALID_REWARD",
    "InvalidGenRMOutput",
    "binary_reward",
    "calibrated_brier_reward",
    "localization_bonus",
    "parse_genrm_output",
    "verify_strict_propriety",
]
