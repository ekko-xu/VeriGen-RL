"""Public callable contract shared by the OOD solver, frozen judges and interventions."""

import keyword

from verigen_rl.schemas import ProblemRecord


def with_interface(p: ProblemRecord, entry: str | None) -> ProblemRecord:
    """Only the name is public. Never copy test arguments, solutions or outcomes."""
    if p.dataset != "MBPP+":
        return p
    if not entry or not entry.isidentifier() or keyword.iskeyword(entry):
        raise ValueError("missing public MBPP+ entry point")
    prompt = p.prompt + f"\nRequired Python entry point: define a top-level function named exactly {entry}."
    return ProblemRecord.model_validate(p.model_dump() | {"prompt": prompt})
