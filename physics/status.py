"""Multi-axis property status taxonomy separating execution, integration, operator quality, and reference validation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

STATUS_VALUES: tuple[str, ...] = (
    "unsupported",
    "missing_operators",
    "approximate",
    "computed",
    "not_converged",
    "converged",
    "reference_validated",
    "failed",
)

EXECUTION_VALUES = frozenset({"computed", "failed", "unsupported"})
INTEGRATION_VALUES = frozenset({"converged", "not_converged", "approximate", "unsupported", "failed"})
OPERATOR_QUALITY_VALUES = frozenset({"computed", "approximate", "missing_operators", "unsupported"})
REFERENCE_VALIDATION_VALUES = frozenset({"reference_validated", "unsupported", "failed", "not_converged", "approximate"})


@dataclass(frozen=True)
class PropertyStatus:
    """Four-axis status descriptor attached to every property result block."""

    execution: str = "computed"
    integration: str = "unsupported"
    operator_quality: str = "computed"
    reference_validation: str = "unsupported"
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.execution not in EXECUTION_VALUES:
            raise ValueError(f"Invalid execution status {self.execution!r}; expected one of {sorted(EXECUTION_VALUES)}")
        if self.integration not in INTEGRATION_VALUES:
            raise ValueError(f"Invalid integration status {self.integration!r}; expected one of {sorted(INTEGRATION_VALUES)}")
        if self.operator_quality not in OPERATOR_QUALITY_VALUES:
            raise ValueError(
                f"Invalid operator_quality status {self.operator_quality!r}; expected one of {sorted(OPERATOR_QUALITY_VALUES)}"
            )
        if self.reference_validation not in REFERENCE_VALIDATION_VALUES:
            raise ValueError(
                f"Invalid reference_validation status {self.reference_validation!r}; expected one of {sorted(REFERENCE_VALIDATION_VALUES)}"
            )
        for v in (self.execution, self.integration, self.operator_quality, self.reference_validation):
            if v not in STATUS_VALUES:
                raise ValueError(f"Status value {v!r} not in STATUS_VALUES")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def is_strict_ok(self) -> bool:
        """Return True iff the status passes --strict mode (no failures, missing operators, or non-convergence)."""
        if self.execution == "failed":
            return False
        if self.operator_quality == "missing_operators":
            return False
        if self.integration == "not_converged":
            return False
        if self.reference_validation == "failed":
            return False
        return True


def _pick_worst(values: list[str], priority: tuple[str, ...], default: str) -> str:
    for cand in priority:
        if cand in values:
            return cand
    return default


def aggregate_status(statuses: Iterable[PropertyStatus]) -> PropertyStatus:
    """Aggregate multiple PropertyStatus objects conservatively across all 4 axes."""
    items = list(statuses)
    if not items:
        return PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["no property sections evaluated"],
        )

    exec_s = _pick_worst([s.execution for s in items], ("failed", "computed", "unsupported"), "unsupported")
    int_s = _pick_worst(
        [s.integration for s in items],
        ("failed", "not_converged", "approximate", "converged", "unsupported"),
        "unsupported",
    )
    op_s = _pick_worst(
        [s.operator_quality for s in items],
        ("missing_operators", "approximate", "computed", "unsupported"),
        "unsupported",
    )
    ref_s = _pick_worst(
        [s.reference_validation for s in items],
        ("failed", "not_converged", "approximate", "reference_validated", "unsupported"),
        "unsupported",
    )
    notes: list[str] = []
    for s in items:
        for note in s.notes:
            if note not in notes:
                notes.append(note)
    return PropertyStatus(
        execution=exec_s,
        integration=int_s,
        operator_quality=op_s,
        reference_validation=ref_s,
        notes=notes,
    )
