"""External physics backend adapters (Wannier90/postw90, WannierBerri, WannierTools, HopTB.jl, Z2Pack)."""
from __future__ import annotations

from .external import (
    PROPERTY_BACKEND_PREFERENCE,
    check_backend_prerequisites,
    cross_validate_ao_vs_wannier,
    detect_external_backends,
    export_model_centres_xyz,
    export_model_hr,
    export_model_tb,
    find_postw90_checkpoint,
    plan_property_backend_dispatch,
    run_external_backend,
)

__all__ = [
    "PROPERTY_BACKEND_PREFERENCE",
    "check_backend_prerequisites",
    "cross_validate_ao_vs_wannier",
    "detect_external_backends",
    "export_model_centres_xyz",
    "export_model_hr",
    "export_model_tb",
    "find_postw90_checkpoint",
    "plan_property_backend_dispatch",
    "run_external_backend",
]
