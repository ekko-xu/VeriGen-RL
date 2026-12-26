"""Validate bounded GenRM XML without accepting prefixes or repairing malformed answers."""

import re
from decimal import Decimal
from xml.etree import ElementTree

from pydantic import ValidationError

from verigen_rl.schemas import GenRMOutput

MAX_XML_CHARS = 16_384
# Match the entire wire grammar before decoding any entities. Only critique may
# contain escapes. No attributes, declarations, DTD, comments or nested elements.
_WIRE = re.compile(
    r"""
    \s*+ <verification>
    \s*+ <critique> [^<]*+ </critique>
    \s*+ <verdict> (?:PASS|FAIL) </verdict>
    \s*+ <confidence> (?:0(?:\.[0-9]+)?|1(?:\.0+)?) </confidence>
    (?: \s*+ <first_error_step> (?:NONE|0|[1-9][0-9]*) </first_error_step> )?
    \s*+ </verification> \s*+
    """,
    re.ASCII | re.VERBOSE,
)


class InvalidGenRMOutput(ValueError):
    """The judge response is ineligible for a positive reward."""


def parse_genrm_output(text: str) -> GenRMOutput:
    """Parse exactly one verification with an optional zero-based step or NONE."""
    if not isinstance(text, str) or len(text) > MAX_XML_CHARS or not _WIRE.fullmatch(text):
        raise InvalidGenRMOutput("missing, oversized or malformed verification")
    try:
        root = ElementTree.fromstring(text)
    except (ElementTree.ParseError, UnicodeError) as exc:
        raise InvalidGenRMOutput("invalid XML text or escape") from exc
    critique = (root[0].text or "").strip()
    verdict = root[1].text
    exact = Decimal(root[2].text)
    # A long decimal just below 1/2 can round to 1/2. Neither verdict should
    # allow that report to cross the threshold while being serialized.
    if (exact >= Decimal("0.5")) != (verdict == "PASS"):
        raise InvalidGenRMOutput("verdict conflicts with decimal probability")
    step = root[3].text if len(root) == 4 else None
    try:
        return GenRMOutput(
            critique=critique,
            verdict=verdict,
            confidence=float(exact),
            first_error_step=int(step) if step not in (None, "NONE") else step,
        )
    except ValidationError as exc:
        raise InvalidGenRMOutput(exc.errors(include_input=False)[0]["msg"]) from exc
    except ValueError as exc:
        raise InvalidGenRMOutput("invalid step index") from exc


def validate_output(output: str | GenRMOutput) -> GenRMOutput:
    """Apply the same reward gate to raw XML and previously parsed records."""
    if isinstance(output, str):
        return parse_genrm_output(output)
    if not isinstance(output, GenRMOutput):
        raise InvalidGenRMOutput("expected XML or a GenRMOutput")
    try:
        return GenRMOutput.model_validate(output)
    except ValidationError as exc:
        raise InvalidGenRMOutput("invalid GenRMOutput") from exc
