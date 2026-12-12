"""aw_next — Next-generation AutoWannier software prototype."""

from .ir import (
    AWError,
    BuildConfig,
    EvaluationConfig,
    EXIT_FAILED,
    EXIT_FILES_INCOMPLETE,
    EXIT_PASSED,
    EXIT_QUALITY_FAILED,
    EXIT_USAGE,
    OrbitalShell,
    QualityReport,
    REQUIRED_FILES,
    SpinMode,
    TargetSpec,
    TightBindingIR,
)

__version__ = "0.1.0"

__all__ = [
    "AWError",
    "BuildConfig",
    "EvaluationConfig",
    "EXIT_FAILED",
    "EXIT_FILES_INCOMPLETE",
    "EXIT_PASSED",
    "EXIT_QUALITY_FAILED",
    "EXIT_USAGE",
    "OrbitalShell",
    "QualityReport",
    "REQUIRED_FILES",
    "SpinMode",
    "TargetSpec",
    "TightBindingIR",
    "__version__",
]
