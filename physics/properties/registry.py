"""Declarative property registry with automatic operator, Fermi-energy, and dimension pre-checks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..constants import CONVENTIONS
from ..ir import AWError, ERR_INPUT_INVALID
from ..model import WannierModel
from ..status import PropertyStatus

CANONICAL_PAYLOAD_KEYS = ("property", "category", "status", "data", "units", "conventions", "assumptions")


@dataclass(frozen=True)
class PropertySpec:
    """Declarative specification for a physical property calculator."""

    name: str
    category: str
    calculator: Callable[..., dict[str, Any]]
    required_operators: tuple[str, ...] = ()
    optional_operators: tuple[str, ...] = ()
    requires_fermi: bool = False
    supported_dimensions: tuple[int, ...] = (0, 1, 2, 3)
    assumptions: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise AWError(ERR_INPUT_INVALID, "PropertySpec.name must be a non-empty string")
        if not self.category or not isinstance(self.category, str):
            raise AWError(ERR_INPUT_INVALID, f"PropertySpec {self.name!r}: category must be a non-empty string")
        object.__setattr__(self, "required_operators", tuple(str(x) for x in self.required_operators))
        object.__setattr__(self, "optional_operators", tuple(str(x) for x in self.optional_operators))
        object.__setattr__(self, "supported_dimensions", tuple(int(d) for d in self.supported_dimensions))
        object.__setattr__(self, "assumptions", tuple(str(a) for a in self.assumptions))


def json_sanitize(obj: Any) -> Any:
    """Recursively convert numpy types and PropertyStatus into JSON-serializable Python objects."""
    if isinstance(obj, PropertyStatus):
        return obj.to_dict()
    if isinstance(obj, np.ndarray):
        if np.iscomplexobj(obj):
            return {
                "real": np.asarray(obj.real, dtype=np.float64).tolist(),
                "imag": np.asarray(obj.imag, dtype=np.float64).tolist(),
            }
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, (complex, np.complexfloating)):
        return {"real": float(obj.real), "im": float(obj.imag)}
    if isinstance(obj, dict):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(v) for v in obj]
    return obj


def check_model_operator(model: WannierModel, op_name: str) -> tuple[bool, str, Optional[str]]:
    """Check availability and quality of a named operator on `WannierModel`.

    Returns `(present, quality, note)` where `quality` is `'computed'`, `'approximate'`, or `'missing_operators'`.
    """
    if op_name == "r_R":
        if model.r_R is None or model.position_operator_mode == "missing":
            return False, "missing_operators", "r_R (position operator) is missing"
        if model.position_operator_mode == "finite_diff_fallback":
            return True, "approximate", "r_R uses finite_diff_fallback"
        return True, "computed", None
    if op_name == "spin_R":
        if model.spin_R is None or model.spin_operator_mode == "missing":
            return False, "missing_operators", "spin_R (spin operator) is missing"
        if model.spin_operator_mode in ("collinear_diagonal", "approx_spin_channel"):
            return True, "approximate", f"spin_operator_mode={model.spin_operator_mode}"
        return True, "computed", None
    if op_name == "S_R":
        if model.S_R is None:
            return False, "missing_operators", "S_R (overlap matrix) is missing (orthogonal model)"
        return True, "computed", None
    if op_name == "orbital_moment_R":
        if model.orbital_moment_R is None:
            return False, "missing_operators", "orbital_moment_R is missing"
        return True, "approximate", "intra-atomic orbital_moment_R omits itinerant Berry contribution"
    if op_name == "extra_operators_R":
        if not model.extra_operators_R:
            return False, "missing_operators", "extra_operators_R is empty"
        quals = {rec.operator_quality for rec in model.extra_operators_R.values()}
        q = "approximate" if "approximate" in quals else "computed"
        return True, q, None
    if op_name.startswith("extra:"):
        prefix = op_name[6:]
        matches = [rec for k, rec in model.extra_operators_R.items() if k == prefix or k.startswith(prefix)]
        if not matches:
            return False, "missing_operators", f"extra_operators_R has no match for {prefix!r}"
        q = "approximate" if any(m.operator_quality == "approximate" for m in matches) else "computed"
        return True, q, None
    if op_name in model.extra_operators_R:
        rec = model.extra_operators_R[op_name]
        return rec.operator_quality != "missing_operators", rec.operator_quality, None
    return False, "missing_operators", f"unknown operator requirement {op_name!r}"


def build_property_payload(
    *,
    property_name: str,
    category: str,
    status: PropertyStatus | dict[str, Any],
    data: Optional[dict[str, Any]],
    units: Optional[dict[str, str]] = None,
    conventions: Optional[dict[str, Any]] = None,
    assumptions: Sequence[str] = (),
) -> dict[str, Any]:
    """Construct a canonical JSON-serializable property payload."""
    status_dict = status.to_dict() if isinstance(status, PropertyStatus) else dict(status)
    conv = dict(CONVENTIONS)
    if conventions:
        conv.update(conventions)
    return json_sanitize(
        {
            "property": property_name,
            "category": category,
            "status": status_dict,
            "data": data,
            "units": dict(units or {}),
            "conventions": conv,
            "assumptions": list(assumptions),
        }
    )


class PropertyRegistry:
    """Central declarative registry for property specifications and pre-checked execution."""

    def __init__(self) -> None:
        self._specs: dict[str, PropertySpec] = {}

    def register(self, spec: PropertySpec, *, overwrite: bool = False) -> None:
        if spec.name in self._specs and not overwrite:
            raise AWError(ERR_INPUT_INVALID, f"Property {spec.name!r} is already registered")
        self._specs[spec.name] = spec

    def list_properties(self, category: Optional[str] = None) -> list[str]:
        if category is None:
            return sorted(self._specs.keys())
        return sorted(k for k, v in self._specs.items() if v.category == category)

    def list_specs(self, category: Optional[str] = None) -> list[PropertySpec]:
        names = self.list_properties(category=category)
        return [self._specs[n] for n in names]

    def get(self, name: str) -> PropertySpec:
        if name not in self._specs:
            raise KeyError(f"Unknown property {name!r}; available: {sorted(self._specs.keys())}")
        return self._specs[name]

    def run(self, name: str, model: WannierModel, **kwargs: Any) -> dict[str, Any]:
        """Run a registered property calculator with automatic dimension, Fermi, and operator pre-checks."""
        spec = self.get(name)

        # 1. Dimension compatibility pre-check
        if model.dimension not in spec.supported_dimensions:
            st = PropertyStatus(
                execution="unsupported",
                integration="unsupported",
                operator_quality="unsupported",
                reference_validation="unsupported",
                notes=[
                    f"model dimension {model.dimension} is not in supported_dimensions {list(spec.supported_dimensions)}"
                ],
            )
            return build_property_payload(
                property_name=spec.name,
                category=spec.category,
                status=st,
                data=None,
                assumptions=spec.assumptions,
            )

        # 2. Fermi energy pre-check (never silently default to 0.0)
        if spec.requires_fermi:
            ef_arg = kwargs.get("fermi_energy_eV")
            if ef_arg is None and model.fermi_energy_eV is None:
                st = PropertyStatus(
                    execution="failed",
                    integration="unsupported",
                    operator_quality="unsupported",
                    reference_validation="unsupported",
                    notes=[
                        f"property {spec.name!r} requires fermi_energy_eV (not present on model or kwargs; never silently defaulted to 0.0)"
                    ],
                )
                return build_property_payload(
                    property_name=spec.name,
                    category=spec.category,
                    status=st,
                    data=None,
                    assumptions=spec.assumptions,
                )

        # 3. Required operators pre-check
        missing_ops: list[str] = []
        op_notes: list[str] = []
        for op_name in spec.required_operators:
            present, _, note = check_model_operator(model, op_name)
            if not present:
                missing_ops.append(op_name)
            elif note:
                op_notes.append(note)

        if missing_ops:
            st = PropertyStatus(
                execution="unsupported",
                integration="unsupported",
                operator_quality="missing_operators",
                reference_validation="unsupported",
                notes=[f"missing required operator(s): {', '.join(missing_ops)}"],
            )
            return build_property_payload(
                property_name=spec.name,
                category=spec.category,
                status=st,
                data=None,
                assumptions=spec.assumptions,
            )

        # 4. Execute calculator
        raw = spec.calculator(model, **kwargs)
        if not isinstance(raw, dict):
            raise AWError(ERR_INPUT_INVALID, f"Calculator for {spec.name!r} must return a dict, got {type(raw)}")

        # Normalize into canonical payload if calculator returned partial structure
        if all(k in raw for k in CANONICAL_PAYLOAD_KEYS):
            payload = json_sanitize(raw)
            if op_notes:
                notes_list = payload["status"].setdefault("notes", [])
                for n in op_notes:
                    if n not in notes_list:
                        notes_list.append(n)
            return payload

        raw_status = raw.get("status")
        if raw_status is None:
            raw_status = PropertyStatus(
                execution="computed",
                integration="unsupported",
                operator_quality="computed",
                reference_validation="unsupported",
                notes=op_notes,
            )
        elif isinstance(raw_status, dict):
            raw_status = PropertyStatus(**raw_status)
        if op_notes:
            merged_notes = list(raw_status.notes)
            for n in op_notes:
                if n not in merged_notes:
                    merged_notes.append(n)
            raw_status = PropertyStatus(
                execution=raw_status.execution,
                integration=raw_status.integration,
                operator_quality=raw_status.operator_quality,
                reference_validation=raw_status.reference_validation,
                notes=merged_notes,
            )

        data = raw.get("data")
        if data is None:
            data = {k: v for k, v in raw.items() if k not in ("status", "units", "conventions", "assumptions", "property", "category")}

        return build_property_payload(
            property_name=spec.name,
            category=spec.category,
            status=raw_status,
            data=data,
            units=raw.get("units"),
            conventions=raw.get("conventions"),
            assumptions=raw.get("assumptions", spec.assumptions),
        )
