"""Synthetic examples for deterministic extraction and exact mathematical checking."""

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from verigen_rl.verifiers.math_verifier import extract_answer, verify_math


@pytest.mark.parametrize(
    "text, expected",
    [
        (r"First \boxed{1}, then \boxed{\frac{1}{\sqrt{2}}}.", r"\frac{1}{\sqrt{2}}"),
        (r"\boxed{42} is the answer by direct substitution.", "42"),
        (r"\boxed { \{1, \frac{3}{2}\} }", r"\{1, \frac{3}{2}\}"),
        ("Derivation 7\nThe final answer is $-2/3$.\n\n", "-2/3"),
        ("计算过程\n答案为：x^2 + 1。", "x^2 + 1"),
        ("working\n\\[3+2\\]", "3+2"),
        ("", None),
        (" \t\n", None),
        (r"\boxed{}", None),
        (r"\boxed{2} \boxed{\frac{1}{2}", None),
        (r"\boxed{42} \boxed{胡言乱语}", None),
        ("I am unsure whether 5 is correct", None),
        ("x" * 65_537, None),
    ],
)
def test_extract_answer(text: str, expected: str | None) -> None:
    assert extract_answer(text) == expected


@pytest.mark.parametrize(
    "candidate, reference",
    [
        (r"\boxed{\frac{1}{2}}", "0.5"),
        (r"\boxed{-\dfrac{2}{4}}", "−0.5"),
        (r"\tfrac12", "1/2"),
        ("Answer: 50 %", "0.5"),
        (r"\boxed{12.5\%}", "1/8"),
        (r"25\%", "0.25"),
        ("0.1 + 0.2", "0.3"),
        (r"\boxed{1,234,567.50\text{ cm}}", "1234567.5"),
        (r"30^{\circ}", "30"),
        ("25 cm²", r"25\mathrm{cm}^{2}"),
        (r"\text{12 meters}", "12"),
        (r"5\text{ meters}", "5 m"),
        ("90 degrees", "90°"),
        ("3,000 千克", "3000"),
        ("x = -3.5", "-7/2"),
        (r"\sqrt{8}", r"2\sqrt{2}"),
        (r"\sqrt8", r"2\sqrt2"),
        (r"\frac{\sqrt{8}}{2}", "sqrt(2)"),
        (r"\boxed{2\pi}", r"\pi+\pi"),
        ("(x+1)^2", "x^2 + 2x + 1"),
        ("(x + 1)(x - 1)", "x^2-1"),
        ("-2^2", "-4"),
        ("{1, 2}", "{2, 1}"),
        (r"\left\{\frac{1}{2},2,-3\right\}", r"{-3,2,.5}"),
        (r"2x \leq 4", "x ≤ 2"),
        ("x > -2", "-2 < x"),
        ("0 < x <= 1", "1 >= x > 0"),
    ],
)
def test_equivalence(candidate: str, reference: str) -> None:
    assert verify_math(candidate, reference)


@pytest.mark.parametrize(
    "candidate, reference",
    [
        ("", ""),
        ("no idea", "no idea"),
        ("胡言乱语", "胡言乱语"),
        (r"\boxed{42} \boxed{nonsense}", "42"),
        ("garbage 42", "42"),
        ("NaN", "NaN"),
        ("50%", "50"),
        ("1,23", "123"),
        ("1 2", "12"),
        ("0.3333333333333333", "1/3"),
        ("2 km", "2 m"),
        ("2+3m", "5"),
        ("2x", "2"),
        ("2+3m", "2+3"),
        ("x=2", "y=2"),
        ("x^2", "x"),
        ("1/0", "1/0"),
        (r"\frac{0}{0}", r"\frac{0}{0}"),
        (r"\sqrt{0}/\sqrt{0}", r"\sqrt{0}/\sqrt{0}"),
        (r"\sqrt{-1}", r"\sqrt{-1}"),
        ("{}", "{}"),
        ("{1, 2}", "{1, 2, 3}"),
        ("x < 2", "x <= 2"),
        ("x < 2", "y < 2"),
        ("x < 0", "x > 0"),
        ("x < 2m", "x < 2"),
        ("2^1000000000", "0"),
        ("9^9^9^9", "0"),
        ("(" * 200 + "1" + ")" * 200, "1"),
    ],
)
def test_reject_wrong_or_undefined(candidate: str, reference: str) -> None:
    assert not verify_math(candidate, reference)


def test_untrusted_expression_is_never_evaluated(tmp_path: Path) -> None:
    marker = tmp_path / "unexpected.txt"
    text = f"__import__('pathlib').Path({str(marker)!r}).touch() or 1"
    assert not verify_math(text, "1")
    assert not marker.exists()


def test_symbolic_deadline_reports_timeout_and_next_call_works() -> None:
    # One millisecond is below interpreter startup time. No long-running fixture needed.
    with pytest.raises(TimeoutError, match="timed out"):
        verify_math("(x+1)^200", "1", timeout=0.001)
    assert verify_math("x+x", "2x")


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf")])
def test_invalid_deadline(timeout: float) -> None:
    with pytest.raises(ValueError, match="timeout"):
        verify_math("1", "1", timeout=timeout)


@settings(derandomize=True, max_examples=60)
@given(n=st.integers(-100_000, 100_000), d=st.integers(1, 10_000), k=st.integers(1, 100))
def test_scaled_fractions(n: int, d: int, k: int) -> None:
    original = rf"\boxed{{\frac{{{n}}}{{{d}}}}}"
    assert verify_math(original, f"{n * k}/{d * k}")
    assert not verify_math(original, f"{n * k + 1}/{d * k}")


@settings(derandomize=True, max_examples=60)
@given(n=st.integers(-(10**10), 10**10))
def test_grouped_integers_and_percentages(n: int) -> None:
    assert verify_math(f"{n:,}", str(n))
    assert verify_math(f"{n:,}%", f"{n}/100")


@pytest.mark.parametrize(
    "left,right",
    [
        (r"\frac3{8}", ".375"),
        (r"\frac{3}8", "3/8"),
        (r"\$1,\!029", "1029"),
        (r"(1,\frac{2}{4})", r"\left(1,0.5\right)"),
        (r"(-\infty,2]\cup(5,\infty)", r"(-\infty, 2] \cup (5,\infty)"),
        (r"\begin{pmatrix}1 & 2 \\ 3 & 4\end{pmatrix}", r"\begin{bmatrix}1&2\\3&4\end{bmatrix}"),
        ("101_{2}", "5"),
        (r"4\pm\sqrt{9}", r"4\pm3"),
        (r"2x+y=3", r"y+2x=3"),
        (r"\text{odd}", r"\text{Odd}"),
    ],
)
def test_structured_finite_grammar(left, right):
    assert verify_math(left, right)


@pytest.mark.parametrize(
    "left,right",
    [
        ("(1,2)", "(2,1)"),
        ("1,2", "12"),
        ("[1,2)", "[1,2]"),
        ("101_2", "101"),
        ("29_2", "29_2"),
        (r"\begin{pmatrix}1 & 2 \\ 3\end{pmatrix}", r"\begin{pmatrix}1 & 2 \\ 3\end{pmatrix}"),
        (r"\text{odd}", r"\text{even}"),
        (r"\text{bad()}", r"\text{bad()}"),
        (r"1,1/0", r"1,1/0"),
    ],
)
def test_structured_rejection(left, right):
    assert not verify_math(left, right)


def test_token_budget_also_covers_whole_matrix():
    matrix = r"\begin{pmatrix}" + "&".join(["1"] * 70) + r"\end{pmatrix}"
    assert not verify_math(matrix, matrix)
