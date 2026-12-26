"""Print the record schema without touching any experiment data."""

import json

from pydantic import TypeAdapter

from verigen_rl.schemas import (
    CandidateSolution,
    GenRMOutput,
    ProblemRecord,
    RunManifest,
    VerifiedTrace,
)

if __name__ == "__main__":
    records = TypeAdapter(
        ProblemRecord | CandidateSolution | GenRMOutput | VerifiedTrace | RunManifest
    )
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"VeriGen-RL records v{RunManifest.model_fields['schema_version'].default}",
        **records.json_schema(mode="serialization"),
    }
    print(json.dumps(schema, indent=2, ensure_ascii=False))
