"""Score executed tools independently from router recommendations and answer quality."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class ToolExecution:
    name: str
    error: str | None = None
    hits: int | None = None


@dataclass(frozen=True)
class ExecutionScore:
    required_groups: tuple[tuple[str, ...], ...]
    missing_groups: tuple[tuple[str, ...], ...]
    unexpected_calls: tuple[str, ...]
    failed_calls: tuple[str, ...]
    precision: float
    coverage: float
    f1: float
    complete: bool


def audit_call(
    call: ToolExecution, *, unexpected: bool, repeated: bool, new_evidence: int | None,
) -> dict[str, object]:
    """Describe observed yield without changing strict coverage or guessing usefulness."""
    if call.error:
        outcome = "error"
    elif new_evidence is not None and new_evidence > 0:
        outcome = "new_evidence"
    elif call.hits == 0:
        outcome = "zero_hits"
    elif new_evidence == 0:
        outcome = "no_new_evidence"
    else:
        outcome = "unknown"
    return {
        "name": call.name, "unexpected": unexpected, "repeated_arguments": repeated,
        "outcome": outcome, "new_evidence": new_evidence,
    }


def score_execution(
    calls: Sequence[ToolExecution],
    groups: tuple[tuple[str, ...], ...],
    *,
    optional: tuple[str, ...] = (),
) -> ExecutionScore:
    """AND across groups, OR within a group. Empty groups tuple requires silence."""
    allowed = set(optional)
    for group in groups:
        if not group or not all(group) or allowed.intersection(group):
            raise ValueError("required tool groups must be nonempty and disjoint")
        allowed.update(group)
    if not groups and optional:
        raise ValueError("no-tool cases cannot have optional calls")
    success = {c.name for c in calls if not c.error}
    missing = tuple(group for group in groups if not success.intersection(group))
    unexpected = tuple(c.name for c in calls if c.name not in allowed)
    failed = tuple(c.name for c in calls if c.error)
    precision = (
        sum(c.name in allowed and not c.error for c in calls) / len(calls)
        if calls
        else float(not groups)
    )
    coverage = 1 - len(missing) / len(groups) if groups else float(not calls)
    f1 = 2 * precision * coverage / (precision + coverage) if precision + coverage else 0.0
    return ExecutionScore(
        groups,
        missing,
        unexpected,
        failed,
        precision,
        coverage,
        f1,
        not (missing or unexpected or failed),
    )


def summarize_execution(scores: Sequence[ExecutionScore]) -> dict[str, float]:
    if not scores:
        raise ValueError("cannot score an empty run")
    return {
        "cases": len(scores),
        "complete_rate": mean(float(s.complete) for s in scores),
        "mean_call_precision": mean(s.precision for s in scores),
        "mean_step_coverage": mean(s.coverage for s in scores),
        "mean_f1": mean(s.f1 for s in scores),
    }
