"""Per-attempt binary and Brier rewards, plus two explicitly opt-in ablations."""

from fractions import Fraction
from math import isfinite
from sys import float_info

from verigen_rl.schemas.records import ErrorStep, GenRMOutput

from .parser import InvalidGenRMOutput, validate_output

INVALID_REWARD = -1.0
type Attempt = str | GenRMOutput


def _validate_label(label: int) -> None:
    if type(label) is not int or label not in (0, 1):
        raise ValueError("label must be the integer 0 or 1")


def _validate_weights(*weights: float) -> None:
    if any(type(w) not in (int, float) or not 0 <= w <= float_info.max for w in weights):
        raise ValueError("reward weights must be finite and nonnegative")


def _validate_calibrated(w_acc: float, w_brier: float, w_fp: float) -> None:
    _validate_weights(w_acc, w_brier, w_fp)
    if w_brier == 0 or not isfinite(float(w_acc) + float(w_brier)):
        raise ValueError("positive Brier weight and finite total score required")


def binary_reward(output: Attempt, label: int) -> float:
    """Arm 3. A malformed report always loses, including on a negative example."""
    _validate_label(label)
    try:
        report = validate_output(output)
    except InvalidGenRMOutput:
        return INVALID_REWARD
    return float((report.verdict == "PASS") == label)


def _score[T: (float, Fraction)](p: T, y: int, w_acc: T, w_brier: T, w_fp: T) -> T:
    """Use one formula for both training floats and the exact rational grid."""
    passed = p >= 0.5
    return w_acc * (passed == y) + w_brier * (1 - (p - y) ** 2) - w_fp * (passed and y == 0) * p**2


def calibrated_brier_reward(
    output: Attempt,
    label: int,
    *,
    w_acc: float = 0.5,
    w_brier: float = 0.5,
    w_fp: float = 0.0,
) -> float:
    """Arm 4. A positive false-pass penalty is a separate, generally improper ablation."""
    _validate_label(label)
    _validate_calibrated(w_acc, w_brier, w_fp)
    try:
        p = validate_output(output).confidence
    except InvalidGenRMOutput:
        return INVALID_REWARD
    return _score(p, label, w_acc, w_brier, w_fp)


def localization_bonus(
    output: Attempt, first_error_step: ErrorStep | None = None, *, weight: float = 1.0
) -> float:
    """Pay only for an exact annotated position. NONE is explicit, null is unlabelled."""
    _validate_weights(weight)
    if first_error_step is None:
        return 0.0
    if first_error_step != "NONE" and (type(first_error_step) is not int or first_error_step < 0):
        raise ValueError("expected a zero-based step, NONE or no annotation")
    try:
        predicted = validate_output(output).first_error_step
    except InvalidGenRMOutput:
        return 0.0
    return float(weight) if first_error_step == predicted else 0.0


def verify_strict_propriety(
    q: float | None = None,
    *,
    grid_size: int = 100,
    w_acc: float = 0.5,
    w_brier: float = 0.5,
    w_fp: float = 0.0,
) -> bool:
    """Check that every alternative report scores strictly below the true probability.

    With no q, check all interior posteriors on a grid of grid_size intervals.
    With q, add that exact decimal to the reports even when it lies off-grid.
    Rational arithmetic prevents rounding ties. This finite check complements
    the analytic proof, and does not certify a fitted model's calibration.
    """
    _validate_calibrated(w_acc, w_brier, w_fp)
    if w_fp != 0:
        raise ValueError("strict propriety requires w_fp=0 and w_brier>0")
    if type(grid_size) is not int or grid_size < 2:
        raise ValueError("grid_size must specify at least two intervals")
    if q is not None and (type(q) not in (int, float) or not 0 < q < 1):
        raise ValueError("q must be a probability strictly between 0 and 1")
    grid = [Fraction(i, grid_size) for i in range(grid_size + 1)]
    truths = grid[1:-1] if q is None else [Fraction(str(q))]
    weights = tuple(Fraction(str(w)) for w in (w_acc, w_brier, w_fp))
    scores = {p: (_score(p, 0, *weights), _score(p, 1, *weights)) for p in set(grid).union(truths)}
    for truth in truths:
        r0, r1 = scores[truth]
        best = (1 - truth) * r0 + truth * r1
        for report, (r0, r1) in scores.items():
            if report != truth and (1 - truth) * r0 + truth * r1 >= best:
                return False
    return True
