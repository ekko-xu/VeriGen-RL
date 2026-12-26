"""Version 0.3 wire contracts. Only ProblemRecord.prompt and CandidateSolution.solution
belong in a judge prompt. Labels, evidence and model outputs are separate facts.
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, ValidationInfo, model_validator

Identifier = Annotated[str, Field(pattern=r"^\S+$")]
Text = Annotated[str, Field(pattern=r"\S")]  # Preserve indentation in code.
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Seed = Annotated[int, Field(ge=0, lt=2**32)]
ErrorStep = Annotated[int, Field(ge=0)] | Literal["NONE"]

_TEST_DOMAINS = {"MATH-500": "math", "HumanEval+": "code", "MBPP+": "code", "ProcessBench": "math"}


class _Record(BaseModel):
    """Reject coercion, unknown fields and unvalidated changes at data boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False, revalidate_instances="always")


class ProblemRecord(_Record):
    """A public question. The family is the minimum unit of split assignment."""

    model_config = ConfigDict(
        json_schema_extra={
            "allOf": [
                {
                    "if": {"properties": {"dataset": {"const": dataset}}},
                    "then": {"properties": {"split": {"const": "test"}, "domain": {"const": domain}}},
                }
                for dataset, domain in _TEST_DOMAINS.items()
            ]
        }
    )

    problem_id: Identifier
    family_id: Identifier
    dataset: Identifier
    revision: Identifier
    domain: Literal["math", "code"]
    split: Literal["train", "validation", "test"]
    prompt: Text

    @model_validator(mode="after")
    def check_benchmark(self) -> Self:
        """Protect canonical benchmark names even before the cross-pool audit."""
        domain = _TEST_DOMAINS.get(self.dataset)
        if domain is not None and (self.split != "test" or self.domain != domain):
            raise ValueError(f"{self.dataset} requires split=test and domain={domain}")
        return self


class CandidateSolution(_Record):
    """One generator sample, without any verifier verdict or answer key."""

    candidate_id: Identifier
    problem_id: Identifier
    generator_id: Identifier
    generator_revision: Identifier
    seed: Seed
    sample_index: int = Field(ge=0)
    solution: Text
    temperature: float | None = Field(default=None, ge=0, le=2)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_usage(self) -> Self:
        """Legacy hand-written examples have no usage. Generated samples require all fields."""
        missing = (self.temperature, self.prompt_tokens, self.completion_tokens).count(None)
        if missing not in (0, 3):
            raise ValueError("incomplete generation metadata")
        return self


_INJECTION = re.compile(
    r"<\s*/?\s*(?:verification|critique|verdict|confidence|first_error_step)\b"
    r"|&(?:lt|#0*60|#x0*3c);"
)


def _check_critique(critique: str) -> str:
    """Reject hidden control tags, padding, periodic text and low-diversity loops."""
    normalized = unicodedata.normalize("NFKC", critique)
    visible = "".join(c for c in normalized if not c.isspace() and unicodedata.category(c)[0] not in "CM")
    if len(visible) < 15:
        raise ValueError("critique needs at least 15 visible characters")
    if _INJECTION.search(normalized.casefold()) or _INJECTION.search(visible.casefold()):
        raise ValueError("control tag inside critique")
    compact = "".join(c for c in visible.casefold() if c.isalnum())
    # Ignore punctuation and case when comparing repetitions. Four-grams also
    # catch long loops with a short prefix or a truncated last repetition.
    if len(compact) * 2 < len(visible) or len(set(compact)) < 3:
        raise ValueError("critique lacks substantive text")
    if compact in (compact + compact)[1:-1]:
        raise ValueError("empty or repetitive critique")
    count = len(compact) - 3
    if count > 0 and 2 * len({compact[i : i + 4] for i in range(count)}) < count:
        raise ValueError("repetitive critique")
    return critique


class GenRMOutput(_Record):
    """A parsed critique with P(PASS | question, solution), even on FAIL."""

    model_config = ConfigDict(
        json_schema_extra={
            "if": {"properties": {"verdict": {"const": "PASS"}}},
            "then": {"properties": {"confidence": {"minimum": 0.5}, "first_error_step": {"enum": [None, "NONE"]}}},
            "else": {"properties": {"confidence": {"exclusiveMaximum": 0.5}, "first_error_step": {"type": ["integer", "null"]}}},
        }
    )

    critique: Annotated[Text, Field(min_length=15, max_length=16_384), AfterValidator(_check_critique)]
    verdict: Literal["PASS", "FAIL"]
    confidence: float = Field(ge=0, le=1)
    first_error_step: ErrorStep | None = None

    @model_validator(mode="after")
    def check_direction(self) -> Self:
        """A probability of exactly one half breaks in favor of PASS."""
        if (self.verdict == "PASS") != (self.confidence >= 0.5):
            raise ValueError("PASS requires confidence >= 0.5, FAIL requires confidence < 0.5")
        if self.first_error_step is not None and ((self.first_error_step == "NONE") != (self.verdict == "PASS")):
            raise ValueError("first_error_step must be NONE for PASS or a zero-based index for FAIL")
        return self


class VerifiedTrace(_Record):
    """An independently verified candidate, optionally paired with one judge attempt."""

    model_config = ConfigDict(
        json_schema_extra={
            "allOf": [
                {
                    "if": {"required": ["hard_negative"], "properties": {"hard_negative": {"const": True}}},
                    "then": {"properties": {"label": {"const": 0}}},
                },
                {
                    "if": {"required": ["output"], "properties": {"output": {"type": "object"}}},
                    "then": {"properties": {"format_error": {"type": "null"}}},
                },
            ]
        }
    )

    trace_id: Identifier
    run_id: Identifier
    problem: ProblemRecord
    candidate: CandidateSolution
    verifier_id: Identifier
    verifier_revision: Identifier
    evidence_sha256: Digest
    label: int = Field(ge=0, le=1)
    hard_negative: bool = False
    output: GenRMOutput | None = None
    format_error: Text | None = None

    @model_validator(mode="after")
    def check_trace(self) -> Self:
        """Keep ground truth independent of judge mistakes and format failures."""
        if self.problem.problem_id != self.candidate.problem_id:
            raise ValueError("candidate belongs to another problem")
        if self.hard_negative and self.label != 0:
            raise ValueError("a hard negative must have label 0")
        if self.output is not None and self.format_error is not None:
            raise ValueError("a judge attempt cannot be both parsed and malformed")
        return self


class RunManifest(_Record):
    """Provenance for local checks. This schema cannot represent a formal result."""

    # The exported wire schema requires mode even though the constructor supplies it.
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    schema_version: Literal["0.3"] = "0.3"
    mode: Literal["synthetic_smoke"] = "synthetic_smoke"
    run_id: Identifier
    created_at: AwareDatetime
    arm: int = Field(ge=0, le=4)
    device: Literal["cpu", "cuda"]
    model_id: Identifier
    model_revision: Identifier
    seed: Seed
    config_sha256: Digest
    data_sha256: Digest
    git_commit: str | None = Field(default=None, pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")

    @model_validator(mode="after")
    def require_complete_json(self, info: ValidationInfo) -> Self:
        """Only a new Python instance can use the constructor defaults."""
        if info.mode == "json":
            missing = type(self).model_fields.keys() - self.model_fields_set
            if missing:
                raise ValueError(f"missing manifest fields: {sorted(missing)}")
        return self


class BenchmarkManifest(RunManifest):
    """Separate wire type for pinned source snapshots and downstream real models."""

    mode: Literal["benchmark"]


def read_manifest(path: Path) -> RunManifest:
    """Load explicitly tagged receipts. Never infer an upgrade from a filename or device."""
    raw = path.read_bytes()
    cls = BenchmarkManifest if json.loads(raw).get("mode") == "benchmark" else RunManifest
    return cls.model_validate_json(raw)
