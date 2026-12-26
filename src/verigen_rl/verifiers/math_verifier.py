"""Deterministic final-answer checking over a bounded real arithmetic grammar.

Exact numbers use Fraction. A fresh interpreter handles everything symbolic,
including parsing, simplification and inequality solving, under one deadline.
"""

from __future__ import annotations

import json
import math
import operator
import re
import subprocess
import sys
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING or __name__ == "__main__":
    import sympy as sp

type _Answer = sp.Expr | sp.Set | tuple[sp.Symbol, sp.Set]

_MAX_RESPONSE = 65_536
_MAX_ANSWER = 512
_BOX = re.compile(r"\\boxed\s*\{")
_PREFIX = re.compile(
    r"^(?:(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\b|(?:最终)?答案(?:是|为)?|答)"
    r"\s*[:：=]?\s*",
    re.IGNORECASE,
)
_NUMBER = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
_RATIONAL = re.compile(rf"([+-]?{_NUMBER})(?:\s*/\s*([+-]?{_NUMBER}))?(%)?")
_FRAC = re.compile(rf"([+-]?)\\frac\s*\{{([+-]?{_NUMBER})\}}\s*\{{([+-]?{_NUMBER})\}}(%)?")
_GROUPED = re.compile(r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?%?")
_UNIT_NAMES = {
    "m": "m meter meters 米",
    "cm": "cm centimeter centimeters 厘米",
    "mm": "mm 毫米",
    "km": "km 千米",
    "ft": "ft foot feet",
    "in": "inch inches",
    "mi": "mile miles",
    "kg": "kg 千克",
    "g": "g 克",
    "mg": "mg",
    "lb": "lb",
    "h": "hour hours 小时",
    "min": "minute minutes 分钟",
    "s": "s second seconds 秒",
    "km/h": "km/h",
    "m/s": "m/s",
    "USD": "dollar dollars",
    "元": "元",
    "°": "° degree degrees 度",
}
_UNITS = {name: key for key, names in _UNIT_NAMES.items() for name in names.split()}
_UNIT = re.compile(
    r"(?<=[0-9})])\s*(" + "|".join(map(re.escape, _UNITS)) + r")(?:\^?([23])|\^\{([23])\})?$",
    re.IGNORECASE | re.ASCII,
)
_TOKENS = re.compile(rf"{_NUMBER}|\\?[a-zA-Z]+|<=|>=|\*\*|\S")
_FUNCS = {"sqrt", "sin", "cos", "tan", "log", "abs"}
_WORDS = _FUNCS | {"pi", "frac"}
_RELATIONS = {"<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge}
_BINARY = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
_PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 4}


class _Candidate(NamedTuple):
    raw: str
    text: str
    unit: str
    name: str


def extract_answer(text: str) -> str | None:
    """Extract the answer text, preserving the surface notation for audit."""
    candidate = _extract(text)
    return candidate.raw if candidate else None


def _extract(text: str) -> _Candidate | None:
    """Read the last balanced box, or a whole final line, never an arbitrary number."""
    if not isinstance(text, str) or len(text) > _MAX_RESPONSE or not text.strip():
        return None
    start = text.rfind(r"\boxed")
    if start >= 0:
        match = _BOX.match(text, start)
        if not match:
            return None
        depth = 1
        for i in range(match.end(), len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if not depth:
                answer = text[match.end() : i].strip()
                break
        else:
            return None
    else:
        answer = _PREFIX.sub("", text.strip().splitlines()[-1].strip()).removesuffix("。")
        answer = answer.removesuffix(".").strip()
    if len(answer) > _MAX_ANSWER:
        return None
    for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if answer.startswith(left) and answer.endswith(right):
            answer = answer[len(left) : -len(right)].strip()
            break
    normalized, unit, name = _normalize(answer)
    if not re.fullmatch(r"[0-9a-zA-Zπ+*/(){}^,.%<>=\\\s-]+", normalized):
        return None
    if any(word not in _WORDS for word in re.findall("[a-zA-Z]{2,}", normalized)):
        return None
    return _Candidate(answer, normalized, unit, name)


def _normalize(answer: str) -> tuple[str, str, str]:
    """Preserve mathematical structure. Recognize units, without converting scales."""
    answer = answer.translate(
        str.maketrans(
            {"−": "-", "×": "*", "÷": "/", "≤": "<=", "≥": ">=", "²": "^2", "³": "^3", "√": "sqrt"}
        )
    )
    answer = re.sub(r"\\(?:left|right)\b|\\[,;! ]", "", answer)
    if wrapped := re.fullmatch(r"\\(?:mathrm|text)\s*\{([^{}]+)\}", answer):
        answer = wrapped[1].strip()
    answer = re.sub(r"\\(?:mathrm|text)\s*\{([a-zA-Z°\u4e00-\u9fff /]+)\}", r" \1", answer)
    answer = re.sub(r"\\[td]frac", r"\\frac", answer)
    answer = re.sub(r"\\frac\s*([0-9])\s*([0-9])(?![0-9.])", r"\\frac{\1}{\2}", answer)
    answer = re.sub(r"\\leq?(?![a-zA-Z])", "<=", answer)
    answer = re.sub(r"\\geq?(?![a-zA-Z])", ">=", answer)
    answer = re.sub(r"\^\{?\\circ\}?", "°", answer)
    for old, new in (
        (r"\%", "%"),
        (r"\cdot", "*"),
        (r"\times", "*"),
        (r"\div", "/"),
        (r"\{", "{"),
        (r"\}", "}"),
        ("**", "^"),
    ):
        answer = answer.replace(old, new)
    answer = answer.strip()
    assignment = re.match(r"([a-zA-Z])\s*=\s*(?!=)", answer)
    if assignment:
        answer = answer[assignment.end() :].strip()
    unit = ""
    if suffix := _UNIT.search(answer):
        # Never delete the final variable in e.g. 2+3m or x<2m.
        number = answer[: suffix.start()].strip()
        if any(pattern.fullmatch(number) for pattern in (_RATIONAL, _FRAC, _GROUPED)):
            unit = _UNITS[suffix[1].lower()] + (suffix[2] or suffix[3] or "")
            answer = number
    answer = re.sub(r"\s+%$", "%", answer)
    if _GROUPED.fullmatch(answer):
        answer = answer.replace(",", "")
    return answer, unit, assignment[1] if assignment else ""


def _rational(text: str) -> Fraction | None:
    """Fast path for signed decimals and fractions, including LaTeX and percentages."""
    sign = 1
    if frac := _FRAC.fullmatch(text):
        sign = -1 if frac[1] == "-" else 1
        numerator, denominator, percent = frac.groups()[1:]
    elif number := _RATIONAL.fullmatch(text):
        numerator, denominator, percent = number.groups()
    else:
        return None
    return sign * Fraction(numerator) / Fraction(denominator or "1") / (100 if percent else 1)


class _Parser:
    """Construct SymPy objects from explicit tokens. Never evaluate source strings."""

    def __init__(self, text: str) -> None:
        self.tokens = _TOKENS.findall(text)
        if len(self.tokens) > 128:
            raise ValueError("too many tokens")
        self.tokens.append("")
        self.index = 0

    @property
    def token(self) -> str:
        return self.tokens[self.index]

    def take(self, expected: str | None = None) -> str:
        token = self.token
        if not token or (expected is not None and token != expected):
            raise ValueError("missing operand or delimiter")
        self.index += 1
        return token

    def group(self) -> sp.Expr:
        opening = self.take()
        if opening not in {"(", "{"}:
            raise ValueError("expected group")
        value = self.expr()
        self.take(")" if opening == "(" else "}")
        return value

    def atom(self) -> sp.Expr:
        if self.token in {"(", "{"}:
            return self.group()
        token = self.take()
        if token in {"+", "-"}:
            return self.expr(3) * (-1 if token == "-" else 1)
        if re.fullmatch(_NUMBER, token):
            return sp.Rational(Fraction(token))
        if token == r"\frac":
            return self.group() / self.group()
        if token in {"pi", r"\pi", "π"}:
            return sp.pi
        if token.removeprefix("\\") in _FUNCS:
            name = token.removeprefix("\\")
            argument = self.group() if self.token in {"(", "{"} else self.atom()
            function = sp.Abs if name == "abs" else getattr(sp, name)
            return function(argument)
        if re.fullmatch(r"[a-zA-Z]", token):
            return sp.Symbol(token, real=True)
        raise ValueError("unsupported token")

    def expr(self, minimum: int = 1) -> sp.Expr:
        left = self.atom()
        while self.token:
            # Adjacent factors such as 2x, 2\sqrt{2} and (x+1)(x-1).
            implicit = self.token[0].isalpha() or self.token[0] in "\\("
            op = "*" if implicit else self.token
            rank = _PRECEDENCE.get(op, 0)
            if rank < minimum:
                break
            if not implicit:
                self.take()
            right = self.expr(rank if op == "^" else rank + 1)
            if op == "^":
                if not right.is_Integer or abs(right) > 256 or (left == 0 and right == 0):
                    raise ValueError("unsafe exponent")
                left = left**right
            else:
                left = _BINARY[op](left, right)
            if left.is_Rational and max(int(left.p).bit_length(), int(left.q).bit_length()) > 4096:
                raise ValueError("rational too large")
        if (
            left.has(sp.nan, sp.zoo, sp.oo, -sp.oo)
            or left.is_finite is False
            or left.is_real is False
        ):
            raise ValueError("undefined or nonreal expression")
        return left

    def parse(self) -> _Answer:
        """Parse a scalar, unordered finite set or chained univariate inequality."""
        if self.token == "{" and self.tokens[-2] == "}":
            self.take()
            items = [self.expr()]
            while self.token == ",":
                self.take()
                items.append(self.expr())
            self.take("}")
            result = sp.FiniteSet(*(sp.simplify(item) for item in items))
        else:
            result = self.expr()
            conditions = []
            while self.token in _RELATIONS:
                relation = _RELATIONS[self.take()]
                other = self.expr()
                conditions.append(relation(result, other))
                result = other
            if conditions:
                constraint = sp.And(*conditions)
                if len(constraint.free_symbols) != 1:
                    raise ValueError("expected a univariate inequality")
                symbol = next(iter(constraint.free_symbols))
                result = (symbol, constraint.as_set())
        if self.token:
            raise ValueError("trailing tokens")
        return result


def _symbolic(left: str, right: str) -> bool:
    def parse(text: str) -> _Answer:
        if text.endswith("%"):
            text = f"({text[:-1]})/100"
        return _Parser(text).parse()

    # Identical normalized text still needs one parse. Two malformed answers
    # (e.g. an empty set or an undefined radical) cannot validate each other.
    a = parse(left)
    if left == right:
        return True
    b = parse(right)
    if a == b:
        return True
    if isinstance(a, sp.Expr) and isinstance(b, sp.Expr):
        return sp.simplify(a - b) == 0
    return False


def verify_math(solution: str, reference: str, *, timeout: float = 3.0) -> bool:
    """Compare exact real answers. Raise TimeoutError on a symbolic deadline overrun."""
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    left, right = _extract(solution), _extract(reference)
    if not left or not right:
        return False
    if left.unit and right.unit and left.unit != right.unit:
        return False
    if left.name and right.name and left.name != right.name:
        return False
    a, b = left.text, right.text
    try:
        x, y = _rational(a), _rational(b)
    except (ValueError, ZeroDivisionError):
        return False
    if x is not None and y is not None:
        return x == y
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-B", __file__],
            input=json.dumps([a, b]).encode(),
            capture_output=True,
            timeout=timeout,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("symbolic verification timed out") from exc
    return completed.stdout == b"1"


if __name__ == "__main__":
    try:
        equal = _symbolic(*json.load(sys.stdin))
    except (ArithmeticError, ValueError, TypeError, NotImplementedError, RecursionError):
        equal = False
    sys.stdout.write("1" if equal else "0")
