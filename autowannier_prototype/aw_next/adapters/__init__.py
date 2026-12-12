"""Input adapters for TightBindingIR."""

from .deeph import (
    HAS_H5PY,
    DeepHAdapter,
    channel_inputs,
    detect_dimensionality,
    detect_spin_mode,
    dock_convert_to_deeph,
    load_ir_npz,
    resolve_dock_exe,
    save_ir_npz,
    spin_indices,
    trs_breaking_norm,
    validate_ir,
)

__all__ = [
    "HAS_H5PY",
    "DeepHAdapter",
    "channel_inputs",
    "detect_dimensionality",
    "detect_spin_mode",
    "dock_convert_to_deeph",
    "load_ir_npz",
    "resolve_dock_exe",
    "save_ir_npz",
    "spin_indices",
    "trs_breaking_norm",
    "validate_ir",
]
