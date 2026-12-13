"""Canonical Intermediate Representation (IR), configuration dataclasses, and structured errors."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

EXIT_PASSED = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_QUALITY_FAILED = 3
EXIT_FILES_INCOMPLETE = 4

REQUIRED_FILES = (
    "wannier90_hr.dat",
    "wannier90_tb.dat",
    "wannier90_centres.xyz",
    "reference.json",
    "metrics.json",
)

ERR_INPUT_FORMAT = "ERR_INPUT_FORMAT"
ERR_INPUT_INVALID = "ERR_INPUT_INVALID"
ERR_NON_HERMITIAN = "ERR_NON_HERMITIAN"
ERR_S_NOT_PD = "ERR_S_NOT_PD"
ERR_INERTIA_UNAVAILABLE = "ERR_INERTIA_UNAVAILABLE"
ERR_CONFIG_INVALID = "ERR_CONFIG_INVALID"
ERR_CONFIG_MISSING = "ERR_CONFIG_MISSING"
ERR_BACKEND_UNAVAILABLE = "ERR_BACKEND_UNAVAILABLE"
ERR_DOCK_UNAVAILABLE = "ERR_DOCK_UNAVAILABLE"
ERR_EMPTY_WINDOW = "ERR_EMPTY_WINDOW"
ERR_USAGE = "ERR_USAGE"
ERR_QUALITY_FAILED = "ERR_QUALITY_FAILED"
ERR_FILES_INCOMPLETE = "ERR_FILES_INCOMPLETE"
ERR_RUNTIME = "ERR_RUNTIME"


class AWError(RuntimeError):
    """Structured error carrying an explicit machine-readable error code."""

    def __init__(self, code: str, message: str, hint: Optional[str] = None) -> None:
        self.code = code
        self.message = message
        self.hint = hint
        full = f"[{code}] {message}"
        if hint:
            full += f" ({hint})"
        super().__init__(full)


class SpinMode(str, Enum):
    SPINLESS = "spinless"
    COLLINEAR = "collinear"
    NONCOLLINEAR = "noncollinear"
    NONCOLLINEAR_MAGNETIC = "noncollinear_magnetic"


@dataclass(frozen=True)
class OrbitalShell:
    """An atomic angular-momentum shell (1-based atom index, 0-based AO slice [start, stop))."""

    atom: int
    species: str
    l: int
    shell_in_atom: int
    start: int
    stop: int
    spin: Optional[str] = None

    @property
    def dim(self) -> int:
        return self.stop - self.start

    @property
    def indices(self) -> np.ndarray:
        return np.arange(self.start, self.stop, dtype=int)


@dataclass
class TightBindingIR:
    """Canonical real-space tight-binding intermediate representation.

    Conventions:
      - `lattice`: shape (3, 3), columns are direct lattice vectors a_1, a_2, a_3 in Angstrom.
      - `rlat`: shape (3, 3), columns are reciprocal vectors b_1, b_2, b_3 in 1/Angstrom,
        satisfying `rlat.T @ lattice == 2 * pi * I`.
      - `orbital_positions`: shape (3, n_ao) in Angstrom.
      - `site_positions`: shape (3, n_atoms) in Angstrom.
      - `H_R`, `S_R`: dict mapping integer lattice shift (R1, R2, R3) -> (n_ao, n_ao) complex128 CSC matrix.
      - `R_pos`: optional 3-tuple of dicts for Cartesian AO position operator <phi_mu,0|r_a|phi_nu,R>.
    """

    n_ao: int
    counts: list[int]
    lattice: np.ndarray
    rlat: np.ndarray
    orbital_positions: np.ndarray
    site_positions: np.ndarray
    H_R: dict[tuple[int, int, int], sp.csc_matrix]
    S_R: dict[tuple[int, int, int], sp.csc_matrix]
    R_pos: Optional[tuple[dict[tuple[int, int, int], sp.csc_matrix], ...]] = None
    spin_R: Optional[tuple[dict[tuple[int, int, int], sp.csc_matrix], ...]] = None
    extra_operators_R: dict[str, Any] = field(default_factory=dict)
    spinful: bool = False
    orthogonal_basis: bool = False
    fermi_energy_eV: Optional[float] = None
    n_valence: Optional[int] = None
    shells: list[OrbitalShell] = field(default_factory=list)
    source_format: str = "unknown"
    source_dir: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.n_ao <= 0:
            raise AWError(ERR_INPUT_INVALID, f"n_ao must be positive, got {self.n_ao}")
        if sum(self.counts) != self.n_ao:
            raise AWError(
                ERR_INPUT_INVALID,
                f"Sum of per-atom orbital counts ({sum(self.counts)}) != n_ao ({self.n_ao})",
            )
        self.lattice = np.asarray(self.lattice, dtype=np.float64).reshape(3, 3)
        self.rlat = np.asarray(self.rlat, dtype=np.float64).reshape(3, 3)
        self.orbital_positions = np.asarray(self.orbital_positions, dtype=np.float64).reshape(3, self.n_ao)
        self.site_positions = np.asarray(self.site_positions, dtype=np.float64).reshape(3, len(self.counts))
        if abs(np.linalg.det(self.lattice)) <= 1e-12:
            raise AWError(ERR_INPUT_INVALID, "Direct lattice matrix is singular")
        if not self.H_R:
            raise AWError(ERR_INPUT_INVALID, "Hamiltonian H(R) is empty")
        if not self.S_R:
            raise AWError(ERR_INPUT_INVALID, "Overlap S(R) is empty")

    @property
    def lattice_rows(self) -> np.ndarray:
        return self.lattice.T

    @property
    def rlat_rows(self) -> np.ndarray:
        return self.rlat.T

    @property
    def cell_volume(self) -> float:
        return float(abs(np.linalg.det(self.lattice)))

    def bloch_matrix(
        self,
        blocks: dict[tuple[int, int, int], sp.csc_matrix],
        k_frac: np.ndarray,
        *,
        hermitize: bool = True,
        dense: bool = True,
    ) -> np.ndarray | sp.csc_matrix:
        k = np.asarray(k_frac, dtype=np.float64).reshape(3)
        acc = sp.csc_matrix((self.n_ao, self.n_ao), dtype=np.complex128)
        for r_vec, mat in blocks.items():
            phase = np.exp(2j * np.pi * (k[0] * r_vec[0] + k[1] * r_vec[1] + k[2] * r_vec[2]))
            acc = acc + phase * mat
        if hermitize:
            acc = 0.5 * (acc + acc.getH())
        return acc.toarray() if dense else acc.tocsc()

    def bloch_H(self, k_frac: np.ndarray, *, hermitize: bool = True, dense: bool = True) -> np.ndarray | sp.csc_matrix:
        return self.bloch_matrix(self.H_R, k_frac, hermitize=hermitize, dense=dense)

    def bloch_S(self, k_frac: np.ndarray, *, hermitize: bool = True, dense: bool = True) -> np.ndarray | sp.csc_matrix:
        return self.bloch_matrix(self.S_R, k_frac, hermitize=hermitize, dense=dense)


@dataclass
class TargetSpec:
    mode: str  # "window" | "abs_window" | "halfwidth" | "count" | "auto"
    auto_mode: str = "smart"  # "smart" | "fermi" | "valence"
    window: Optional[tuple[float, float]] = None
    rel_window: Optional[tuple[float, float]] = None
    halfwidth: Optional[float] = None
    count: Optional[int] = None
    raw_spec: str = ""

    def validate(self) -> None:
        if self.mode not in ("window", "abs_window", "halfwidth", "count", "auto"):
            raise AWError(ERR_CONFIG_INVALID, f"Unsupported target mode: {self.mode}")
        if self.auto_mode not in ("smart", "fermi", "valence"):
            raise AWError(ERR_CONFIG_INVALID, f"auto_target_mode must be smart, fermi, or valence, got {self.auto_mode}")
        if self.window is not None and not (self.window[0] < self.window[1]):
            raise AWError(ERR_CONFIG_INVALID, "target_window_eV requires emin < emax")
        if self.rel_window is not None and not (self.rel_window[0] < self.rel_window[1]):
            raise AWError(ERR_CONFIG_INVALID, "target_window_relative_eV requires emin_rel < emax_rel")
        if self.halfwidth is not None and not (np.isfinite(self.halfwidth) and self.halfwidth > 0):
            raise AWError(ERR_CONFIG_INVALID, "target_halfwidth_eV must be positive")
        if self.count is not None and (not isinstance(self.count, int) or self.count <= 0 or self.count % 2 != 0):
            raise AWError(ERR_CONFIG_INVALID, "target_count must be a positive even integer")


@dataclass
class EvaluationConfig:
    weighting: str = "uniform"  # "uniform" | "windows" | "gaussian"
    energy_weights: list[list[float]] = field(default_factory=list)
    sigma_eV: float = 1.0
    nu_eV: float = 2.0
    tau_eV: float = 0.1
    eta_reference: str = "fermi"  # "fermi" | "cbm"
    cbm_eV: Optional[float] = None
    max_match_delta_meV: Optional[float] = None
    sensitivity_meV: list[float] = field(default_factory=lambda: [50.0, 100.0, 200.0])

    def validate(self) -> None:
        if self.weighting not in ("uniform", "windows", "gaussian"):
            raise AWError(ERR_CONFIG_INVALID, f"evaluation.weighting must be uniform, windows, or gaussian, got {self.weighting}")
        if self.eta_reference not in ("fermi", "cbm"):
            raise AWError(ERR_CONFIG_INVALID, f"evaluation.eta_reference must be fermi or cbm, got {self.eta_reference}")
        if self.eta_reference == "cbm" and self.cbm_eV is None:
            raise AWError(ERR_CONFIG_INVALID, "evaluation.cbm_eV is required when eta_reference = 'cbm'")
        if not (np.isfinite(self.sigma_eV) and self.sigma_eV > 0):
            raise AWError(ERR_CONFIG_INVALID, "evaluation.sigma_eV must be positive")
        if not (np.isfinite(self.nu_eV)):
            raise AWError(ERR_CONFIG_INVALID, "evaluation.nu_eV must be finite")
        if not (np.isfinite(self.tau_eV) and self.tau_eV > 0):
            raise AWError(ERR_CONFIG_INVALID, "evaluation.tau_eV must be positive")
        if self.max_match_delta_meV is not None:
            if not (np.isfinite(self.max_match_delta_meV) and self.max_match_delta_meV >= 0):
                raise AWError(ERR_CONFIG_INVALID, "max_match_delta_meV must be finite and nonnegative")
        # Check non-overlapping energy_weights intervals
        intervals = []
        for row in self.energy_weights:
            if len(row) != 3:
                raise AWError(ERR_CONFIG_INVALID, f"Each energy_weights entry must be [lo, hi, weight], got {row}")
            lo, hi, w = float(row[0]), float(row[1]), float(row[2])
            if not (lo < hi and np.isfinite(w) and w >= 0):
                raise AWError(ERR_CONFIG_INVALID, f"Invalid energy_weights interval {row}")
            intervals.append((lo, hi))
        intervals.sort()
        for idx in range(len(intervals) - 1):
            if intervals[idx][1] > intervals[idx + 1][0]:
                raise AWError(ERR_CONFIG_INVALID, "evaluation.energy_weights intervals must not overlap")


@dataclass
class BuildConfig:
    params: dict[str, Any]
    sources: dict[str, str]
    target_spec: TargetSpec
    evaluation: EvaluationConfig
    manual_parameters: list[str]
    manual_target_parameters: list[str]
    manual_solver_parameters: list[str]
    manual_input_overrides: list[str]
    config_path: Optional[str] = None
    config_source: str = "none"


@dataclass
class QualityReport:
    status: str  # "passed" | "quality_failed" | "files_incomplete" | "failed"
    exit_code: int
    error_code: str
    tolerance_meV: float
    target_rms_meV: Optional[float]
    metrics: dict[str, Any]
    files: dict[str, Any]
    quality: dict[str, Any]
    payload: dict[str, Any] = field(default_factory=dict)
