"""Unified WannierModel, ProjectedOperatorRecord, strict Wannier90/IR loaders, and dimensionality detection."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from .constants import CONVENTIONS
from .ir import (
    AWError,
    ERR_FILES_INCOMPLETE,
    ERR_INPUT_FORMAT,
    ERR_INPUT_INVALID,
    ERR_NON_HERMITIAN,
    ERR_S_NOT_PD,
    OrbitalShell,
    SpinMode,
    TightBindingIR,
)

POSITION_MODES = frozenset(
    {"missing", "finite_diff_fallback", "tight_binding_diagonal_or_tb_only", "exact_continuum_ao"}
)
SPIN_OPERATOR_MODES = frozenset(
    {"missing", "collinear_diagonal", "exact_ao_projected", "approx_spin_channel"}
)


@dataclass(frozen=True)
class ProjectedOperatorRecord:
    """Real-space projected operator with provenance, quality, and truncation/projection diagnostics."""

    name: str
    kind: str  # "atom" | "orbital" | "layer" | "sublattice" | "symmetry" | "energy_weighted" | "covariant" | "orbital_moment" | "custom"
    R: np.ndarray  # (nr_op, 3) int64
    deg: np.ndarray  # (nr_op,) float64
    blocks_R: np.ndarray  # (nr_op, ..., nw, nw) complex128
    operator_quality: str  # "computed" | "approximate" | "missing_operators"
    r_truncation_edge_ratio: Optional[float] = None
    projection_train_err: Optional[float] = None
    projection_offgrid_err: Optional[float] = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        r_arr = np.asarray(self.R, dtype=np.int64)
        deg_arr = np.asarray(self.deg, dtype=np.float64)
        blk_arr = np.asarray(self.blocks_R, dtype=np.complex128)
        if r_arr.ndim != 2 or r_arr.shape[1] != 3:
            raise AWError(ERR_INPUT_INVALID, f"ProjectedOperatorRecord {self.name}: invalid R shape {r_arr.shape}")
        if deg_arr.shape != (r_arr.shape[0],) or not np.all(np.isfinite(deg_arr)) or np.any(deg_arr <= 0):
            raise AWError(ERR_INPUT_INVALID, f"ProjectedOperatorRecord {self.name}: deg must be positive and match R")
        if blk_arr.shape[0] != r_arr.shape[0] or blk_arr.ndim < 3 or blk_arr.shape[-1] != blk_arr.shape[-2]:
            raise AWError(ERR_INPUT_INVALID, f"ProjectedOperatorRecord {self.name}: invalid blocks_R shape {blk_arr.shape}")
        object.__setattr__(self, "R", r_arr)
        object.__setattr__(self, "deg", deg_arr)
        object.__setattr__(self, "blocks_R", blk_arr)


def check_realspace_hermiticity(
    R: np.ndarray,
    blocks_R: np.ndarray,
    *,
    tol: float = 1e-4,
    name: str = "H(R)",
) -> tuple[float, bool]:
    """Verify O(-R) == O(R)^H across real-space blocks."""
    idx_map = {(int(r[0]), int(r[1]), int(r[2])): idx for idx, r in enumerate(R)}
    max_res = 0.0
    missing_pair = False
    for idx, r in enumerate(R):
        nr = (-int(r[0]), -int(r[1]), -int(r[2]))
        mat = blocks_R[idx]
        if nr not in idx_map:
            val = float(np.max(np.abs(mat))) if mat.size else 0.0
            if val > 1e-10:
                missing_pair = True
            max_res = max(max_res, val)
            continue
        j = idx_map[nr]
        if mat.ndim == 2:
            diff = mat - blocks_R[j].conj().T
        else:
            diff = mat - np.swapaxes(blocks_R[j].conj(), -1, -2)
        if diff.size:
            max_res = max(max_res, float(np.max(np.abs(diff))))
    if max_res > tol:
        raise AWError(
            ERR_NON_HERMITIAN,
            f"{name} violates O(-R) == O(R)^H (max residual {max_res:.4g}, missing_pair={missing_pair})",
        )
    return max_res, missing_pair


def detect_dimensionality(
    R: np.ndarray,
    deg: np.ndarray,
    H_R: np.ndarray,
    *,
    S_R: Optional[np.ndarray] = None,
    tol: float = 1e-4,
) -> tuple[int, tuple[bool, bool, bool]]:
    """Detect periodicity dimension (0..3) from real-space H(R) hopping and Bloch dispersion."""
    periodic = [False, False, False]
    for idx, r in enumerate(R):
        rx, ry, rz = int(r[0]), int(r[1]), int(r[2])
        if rx == 0 and ry == 0 and rz == 0:
            continue
        mat = H_R[idx]
        if mat.size == 0 or float(np.max(np.abs(mat))) <= tol:
            continue
        if rx != 0:
            periodic[0] = True
        if ry != 0:
            periodic[1] = True
        if rz != 0:
            periodic[2] = True

    nw = H_R.shape[1]
    if 0 < nw <= 512 and any(periodic):
        def _eval_k(kf: np.ndarray) -> np.ndarray:
            ph = np.exp(2j * np.pi * (R @ kf)) / deg
            hk = np.tensordot(ph, H_R, axes=(0, 0))
            hk = 0.5 * (hk + hk.conj().T)
            if S_R is None:
                return np.linalg.eigvalsh(hk)
            sk = np.tensordot(ph, S_R, axes=(0, 0))
            sk = 0.5 * (sk + sk.conj().T)
            return la.eigvalsh(hk, sk)

        bases = (
            np.zeros(3, dtype=np.float64),
            np.array([0.13, 0.17, 0.11], dtype=np.float64),
        )
        probes = (0.17, 0.25, 0.37, 0.5)
        for ax in range(3):
            if not periodic[ax]:
                continue
            max_disp = 0.0
            for base in bases:
                kb = base.copy()
                kb[ax] = 0.0
                eb = _eval_k(kb)
                for kp in probes:
                    kh = kb.copy()
                    kh[ax] = kp
                    eh = _eval_k(kh)
                    max_disp = max(max_disp, float(np.max(np.abs(eh - eb))))
                    if max_disp > tol:
                        break
                if max_disp > tol:
                    break
            if max_disp <= tol:
                periodic[ax] = False

    axes_t = (bool(periodic[0]), bool(periodic[1]), bool(periodic[2]))
    return int(sum(periodic)), axes_t


@dataclass
class WannierModel:
    """Unified Wannier or AO tight-binding model with explicit operators, units, conventions, and provenance."""

    num_wann: int
    lattice: np.ndarray  # (3, 3) A_col in Angstrom (columns = a1, a2, a3)
    rlat: np.ndarray  # (3, 3) B_col in 1/Angstrom (rlat.T @ lattice == 2*pi*I)
    R: np.ndarray  # (nr, 3) int64
    deg: np.ndarray  # (nr,) float64 (> 0)
    H_R: np.ndarray  # (nr, nw, nw) complex128 [eV]
    S_R: Optional[np.ndarray] = None  # None for orthonormal Wannier model; (nr, nw, nw) for non-orthogonal AO model
    r_R: Optional[np.ndarray] = None  # None if missing (NEVER zero-filled); (nr, 3, nw, nw) [Angstrom]
    quadrupole_R: Optional[np.ndarray] = None  # None if missing; (nr, 6, nw, nw) [Angstrom^2] (xx,xy,xz,yy,yz,zz)
    spin_R: Optional[np.ndarray] = None  # None if missing; (nr, 3, nw, nw) [hbar/2]
    orbital_moment_R: Optional[np.ndarray] = None  # None if missing; (nr, 3, nw, nw)
    centres_cart: Optional[np.ndarray] = None  # (3, nw) [Angstrom] or None
    orbital_shells: list[OrbitalShell] = field(default_factory=list)
    extra_operators_R: dict[str, ProjectedOperatorRecord] = field(default_factory=dict)
    fermi_energy_eV: Optional[float] = None  # NEVER defaulted to 0.0
    n_valence: Optional[int] = None
    semicore_excluded_bands: Optional[int] = None
    spin_mode: SpinMode = SpinMode.SPINLESS
    dimension: int = 3
    periodic_axes: tuple[bool, bool, bool] = (True, True, True)
    position_operator_mode: str = "missing"
    spin_operator_mode: str = "missing"
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.num_wann = int(self.num_wann)
        if self.num_wann <= 0:
            raise AWError(ERR_INPUT_INVALID, f"num_wann must be positive, got {self.num_wann}")

        self.lattice = np.asarray(self.lattice, dtype=np.float64).reshape(3, 3)
        if abs(np.linalg.det(self.lattice)) <= 1e-12:
            raise AWError(ERR_INPUT_INVALID, "Direct lattice matrix is singular")
        if self.rlat is None:
            self.rlat = 2.0 * np.pi * np.linalg.inv(self.lattice).T
        else:
            self.rlat = np.asarray(self.rlat, dtype=np.float64).reshape(3, 3)
            if not np.allclose(self.rlat.T @ self.lattice, 2.0 * np.pi * np.eye(3), atol=1e-4):
                raise AWError(ERR_INPUT_INVALID, "rlat.T @ lattice != 2*pi*I")

        self.R = np.asarray(self.R, dtype=np.int64)
        if self.R.ndim != 2 or self.R.shape[1] != 3 or self.R.shape[0] == 0:
            raise AWError(ERR_INPUT_INVALID, f"Invalid R array shape {self.R.shape}")
        nr = self.R.shape[0]
        nw = self.num_wann

        self.deg = np.asarray(self.deg, dtype=np.float64).ravel()
        if self.deg.shape != (nr,) or not np.all(np.isfinite(self.deg)) or np.any(self.deg <= 0):
            raise AWError(ERR_INPUT_INVALID, "All Wigner-Seitz degeneracies deg(R) must be finite and > 0")

        self.H_R = np.asarray(self.H_R, dtype=np.complex128)
        if self.H_R.shape != (nr, nw, nw):
            raise AWError(ERR_INPUT_INVALID, f"H_R shape {self.H_R.shape} != {(nr, nw, nw)}")

        if self.S_R is not None:
            self.S_R = np.asarray(self.S_R, dtype=np.complex128)
            if self.S_R.shape != (nr, nw, nw):
                raise AWError(ERR_INPUT_INVALID, f"S_R shape {self.S_R.shape} != {(nr, nw, nw)}")

        if self.r_R is not None:
            self.r_R = np.asarray(self.r_R, dtype=np.complex128)
            if self.r_R.shape != (nr, 3, nw, nw):
                raise AWError(ERR_INPUT_INVALID, f"r_R shape {self.r_R.shape} != {(nr, 3, nw, nw)}")

        if self.quadrupole_R is not None:
            self.quadrupole_R = np.asarray(self.quadrupole_R, dtype=np.complex128)
            if self.quadrupole_R.shape != (nr, 6, nw, nw):
                raise AWError(ERR_INPUT_INVALID, f"quadrupole_R shape {self.quadrupole_R.shape} != {(nr, 6, nw, nw)}")

        if self.spin_R is not None:
            self.spin_R = np.asarray(self.spin_R, dtype=np.complex128)
            if self.spin_R.shape != (nr, 3, nw, nw):
                raise AWError(ERR_INPUT_INVALID, f"spin_R shape {self.spin_R.shape} != {(nr, 3, nw, nw)}")

        if self.orbital_moment_R is not None:
            self.orbital_moment_R = np.asarray(self.orbital_moment_R, dtype=np.complex128)
            if self.orbital_moment_R.shape != (nr, 3, nw, nw):
                raise AWError(ERR_INPUT_INVALID, f"orbital_moment_R shape {self.orbital_moment_R.shape} != {(nr, 3, nw, nw)}")

        if self.centres_cart is not None:
            c = np.asarray(self.centres_cart, dtype=np.float64)
            if c.shape == (nw, 3) and nw != 3:
                c = c.T
            if c.shape != (3, nw):
                raise AWError(ERR_INPUT_INVALID, f"centres_cart shape {c.shape} != {(3, nw)}")
            self.centres_cart = c

        if not isinstance(self.spin_mode, SpinMode):
            self.spin_mode = SpinMode(str(self.spin_mode))

        if self.position_operator_mode not in POSITION_MODES:
            raise AWError(
                ERR_INPUT_INVALID,
                f"position_operator_mode {self.position_operator_mode!r} must be in {sorted(POSITION_MODES)}",
            )
        if self.spin_operator_mode not in SPIN_OPERATOR_MODES:
            raise AWError(
                ERR_INPUT_INVALID,
                f"spin_operator_mode {self.spin_operator_mode!r} must be in {sorted(SPIN_OPERATOR_MODES)}",
            )

        if self.fermi_energy_eV is not None:
            self.fermi_energy_eV = float(self.fermi_energy_eV)
            if not np.isfinite(self.fermi_energy_eV):
                raise AWError(ERR_INPUT_INVALID, "fermi_energy_eV must be finite")

        self.periodic_axes = tuple(bool(x) for x in self.periodic_axes)  # type: ignore[assignment]
        self.dimension = int(self.dimension)

    @property
    def lattice_rows(self) -> np.ndarray:
        return self.lattice.T

    @property
    def rlat_rows(self) -> np.ndarray:
        return self.rlat.T

    @property
    def periodic_axis_indices(self) -> tuple[int, ...]:
        return tuple(i for i, p in enumerate(self.periodic_axes) if p)

    @property
    def cell_volume(self) -> float:
        return float(abs(np.linalg.det(self.lattice)))

    @property
    def cell_measure(self) -> float:
        """Periodic measure: length [A] in 1D, area [A^2] in 2D, volume [A^3] in 3D."""
        axes = self.periodic_axis_indices
        if len(axes) == 0:
            return 1.0
        if len(axes) == 1:
            return float(np.linalg.norm(self.lattice[:, axes[0]]))
        if len(axes) == 2:
            a1 = self.lattice[:, axes[0]]
            a2 = self.lattice[:, axes[1]]
            return float(np.linalg.norm(np.cross(a1, a2)))
        return self.cell_volume

    @property
    def is_orthogonal(self) -> bool:
        return self.S_R is None

    def validate(self, *, hermitian_tol: float = 1e-4, check_s_pd: bool = True) -> dict[str, Any]:
        h_res, h_miss = check_realspace_hermiticity(self.R, self.H_R, tol=hermitian_tol, name="H(R)")
        s_res = 0.0
        s_min: Optional[float] = None
        if self.S_R is not None:
            s_res, _ = check_realspace_hermiticity(self.R, self.S_R, tol=hermitian_tol, name="S(R)")
            if check_s_pd:
                s0 = np.sum(self.S_R / self.deg[:, None, None], axis=0)
                s0 = 0.5 * (s0 + s0.conj().T)
                s_min = float(np.min(np.linalg.eigvalsh(s0)))
                if s_min <= 1e-10:
                    raise AWError(ERR_S_NOT_PD, f"S(Gamma) is not positive definite (min eigenvalue {s_min:.4g})")
        self.provenance["hermitian_residual_eV"] = h_res
        self.provenance["hermitian_missing_pair"] = h_miss
        self.provenance["s_hermitian_residual"] = s_res
        if s_min is not None:
            self.provenance["s_gamma_min_eig"] = s_min
        return {
            "hermitian_residual_eV": h_res,
            "s_hermitian_residual": s_res,
            "s_gamma_min_eig": s_min,
            "dimension": self.dimension,
            "periodic_axes": list(self.periodic_axes),
        }

    def audit_hr_decay(self) -> dict[str, Any]:
        R_cart = self.R @ self.lattice_rows
        r_norms = np.linalg.norm(R_cart, axis=1)
        h_norms = np.max(np.abs(self.H_R), axis=(1, 2))
        idx0 = np.where((self.R[:, 0] == 0) & (self.R[:, 1] == 0) & (self.R[:, 2] == 0))[0]
        h0 = float(h_norms[idx0[0]]) if len(idx0) else float(np.max(h_norms))
        max_r = float(np.max(r_norms)) if len(r_norms) else 0.0
        edge = h_norms[(r_norms >= 0.75 * max_r) & (r_norms > 1e-6)]
        h_edge = float(np.max(edge)) if len(edge) else 0.0
        return {
            "num_R": int(len(self.R)),
            "max_R_angstrom": round(max_r, 3),
            "max_H0_eV": round(h0, 6),
            "max_H_edge_eV": round(h_edge, 6),
            "edge_to_origin_ratio": round(h_edge / max(h0, 1e-12), 6),
        }

    @classmethod
    def from_hr_dat(
        cls,
        hr_path: str | Path,
        *,
        lattice: np.ndarray,
        fermi_energy_eV: Optional[float] = None,
        spin_mode: SpinMode | str = SpinMode.SPINLESS,
        hermitian_tol: float = 1e-4,
        provenance: Optional[dict[str, Any]] = None,
    ) -> "WannierModel":
        """Load `wannier90_hr.dat` with strict line, degeneracy, block consistency, and Hermiticity checks."""
        p = Path(hr_path)
        if not p.is_file():
            raise FileNotFoundError(f"Missing wannier90_hr.dat: {p}")
        raw_lines = p.read_text(encoding="utf-8").splitlines()
        if len(raw_lines) < 4:
            raise AWError(ERR_INPUT_FORMAT, f"Truncated wannier90_hr.dat in {p}")
        header = raw_lines[0].strip()
        nonempty = [ln.strip() for ln in raw_lines[1:] if ln.strip()]
        if len(nonempty) < 3:
            raise AWError(ERR_INPUT_FORMAT, f"Invalid wannier90_hr.dat header in {p}")
        try:
            nw = int(nonempty[0])
            nr = int(nonempty[1])
        except ValueError as exc:
            raise AWError(ERR_INPUT_FORMAT, f"Invalid nw/nr in {p}: {exc}") from exc
        if nw <= 0 or nr <= 0:
            raise AWError(ERR_INPUT_FORMAT, f"nw and nr must be positive in {p}, got nw={nw}, nr={nr}")

        deg: list[float] = []
        idx = 2
        while len(deg) < nr:
            if idx >= len(nonempty):
                raise AWError(ERR_INPUT_FORMAT, f"Truncated degeneracy list in {p}: got {len(deg)}/{nr}")
            try:
                deg.extend(float(x) for x in nonempty[idx].split())
            except ValueError as exc:
                raise AWError(ERR_INPUT_FORMAT, f"Invalid degeneracy entry in {p}: {exc}") from exc
            idx += 1
        if len(deg) != nr:
            raise AWError(ERR_INPUT_FORMAT, f"Expected {nr} degeneracies in {p}, got {len(deg)}")
        deg_arr = np.asarray(deg, dtype=np.float64)
        if not np.all(np.isfinite(deg_arr)) or np.any(deg_arr <= 0):
            raise AWError(ERR_INPUT_FORMAT, f"Invalid non-positive degeneracy in {p}")

        R = np.zeros((nr, 3), dtype=np.int64)
        H = np.zeros((nr, nw, nw), dtype=np.complex128)
        for ir in range(nr):
            r_block: Optional[tuple[int, int, int]] = None
            seen_mn: set[tuple[int, int]] = set()
            for _ in range(nw * nw):
                if idx >= len(nonempty):
                    raise AWError(ERR_INPUT_FORMAT, f"Truncated H(R) block {ir + 1}/{nr} in {p}")
                parts = nonempty[idx].split()
                idx += 1
                if len(parts) < 7:
                    raise AWError(ERR_INPUT_FORMAT, f"Malformed H(R) line in {p}: {parts}")
                rx, ry, rz = int(parts[0]), int(parts[1]), int(parts[2])
                m, n = int(parts[3]), int(parts[4])
                if not (1 <= m <= nw and 1 <= n <= nw):
                    raise AWError(ERR_INPUT_FORMAT, f"Orbital index ({m}, {n}) out of range 1..{nw} in {p}")
                cur_r = (rx, ry, rz)
                if r_block is None:
                    r_block = cur_r
                elif cur_r != r_block:
                    raise AWError(ERR_INPUT_FORMAT, f"Inconsistent R vector {cur_r} inside block {r_block} in {p}")
                if (m, n) in seen_mn:
                    raise AWError(ERR_INPUT_FORMAT, f"Duplicate (m,n)=({m},{n}) in block {r_block} in {p}")
                seen_mn.add((m, n))
                R[ir] = cur_r
                H[ir, m - 1, n - 1] = float(parts[5]) + 1j * float(parts[6])

        A_col = np.asarray(lattice, dtype=np.float64).reshape(3, 3)
        B_col = 2.0 * np.pi * np.linalg.inv(A_col).T
        dim, per_axes = detect_dimensionality(R, deg_arr, H)
        prov = {
            "source_format": "wannier90_hr",
            "source_path": str(p.resolve()),
            "header": header,
            "conventions": CONVENTIONS,
            "r_truncation": None,
        }
        if provenance:
            prov.update(provenance)
        model = cls(
            num_wann=nw,
            lattice=A_col,
            rlat=B_col,
            R=R,
            deg=deg_arr,
            H_R=H,
            S_R=None,
            r_R=None,
            fermi_energy_eV=fermi_energy_eV,
            spin_mode=SpinMode(spin_mode),
            dimension=dim,
            periodic_axes=per_axes,
            position_operator_mode="missing",
            spin_operator_mode="missing",
            provenance=prov,
        )
        model.validate(hermitian_tol=hermitian_tol)
        model.provenance["r_truncation"] = model.audit_hr_decay()
        return model

    @classmethod
    def from_tb_dat(
        cls,
        tb_path: str | Path,
        *,
        fermi_energy_eV: Optional[float] = None,
        spin_mode: SpinMode | str = SpinMode.SPINLESS,
        position_operator_hint: Optional[str] = None,
        hermitian_tol: float = 1e-4,
        provenance: Optional[dict[str, Any]] = None,
    ) -> "WannierModel":
        """Load `wannier90_tb.dat` without silently zero-filling missing or all-zero position blocks."""
        p = Path(tb_path)
        if not p.is_file():
            raise FileNotFoundError(f"Missing wannier90_tb.dat: {p}")
        raw_lines = p.read_text(encoding="utf-8").splitlines()
        if len(raw_lines) < 7:
            raise AWError(ERR_INPUT_FORMAT, f"Truncated wannier90_tb.dat in {p}")
        header = raw_lines[0].strip()
        nonempty = [ln.strip() for ln in raw_lines[1:] if ln.strip()]
        if len(nonempty) < 6:
            raise AWError(ERR_INPUT_FORMAT, f"Truncated wannier90_tb.dat header in {p}")
        try:
            A_rows = np.array([[float(x) for x in nonempty[i].split()[:3]] for i in (0, 1, 2)], dtype=np.float64)
            nw = int(nonempty[3])
            nr = int(nonempty[4])
        except (ValueError, IndexError) as exc:
            raise AWError(ERR_INPUT_FORMAT, f"Malformed lattice/nw/nr header in {p}: {exc}") from exc
        if nw <= 0 or nr <= 0:
            raise AWError(ERR_INPUT_FORMAT, f"nw and nr must be positive in {p}, got nw={nw}, nr={nr}")

        deg: list[float] = []
        idx = 5
        while len(deg) < nr:
            if idx >= len(nonempty):
                raise AWError(ERR_INPUT_FORMAT, f"Truncated degeneracy list in {p}: got {len(deg)}/{nr}")
            try:
                deg.extend(float(x) for x in nonempty[idx].split())
            except ValueError as exc:
                raise AWError(ERR_INPUT_FORMAT, f"Invalid degeneracy entry in {p}: {exc}") from exc
            idx += 1
        if len(deg) != nr:
            raise AWError(ERR_INPUT_FORMAT, f"Expected {nr} degeneracies in {p}, got {len(deg)}")
        deg_arr = np.asarray(deg, dtype=np.float64)
        if not np.all(np.isfinite(deg_arr)) or np.any(deg_arr <= 0):
            raise AWError(ERR_INPUT_FORMAT, f"Invalid non-positive degeneracy in {p}")

        R = np.zeros((nr, 3), dtype=np.int64)
        H = np.zeros((nr, nw, nw), dtype=np.complex128)
        for ir in range(nr):
            if idx >= len(nonempty):
                raise AWError(ERR_INPUT_FORMAT, f"Truncated H(R) header {ir + 1}/{nr} in {p}")
            r_parts = nonempty[idx].split()
            idx += 1
            if len(r_parts) < 3:
                raise AWError(ERR_INPUT_FORMAT, f"Malformed R header in {p}: {r_parts}")
            R[ir] = [int(r_parts[0]), int(r_parts[1]), int(r_parts[2])]
            seen_mn: set[tuple[int, int]] = set()
            for _ in range(nw * nw):
                if idx >= len(nonempty):
                    raise AWError(ERR_INPUT_FORMAT, f"Truncated H(R) block {ir + 1}/{nr} in {p}")
                parts = nonempty[idx].split()
                idx += 1
                if len(parts) < 4:
                    raise AWError(ERR_INPUT_FORMAT, f"Malformed H(R) matrix line in {p}: {parts}")
                m, n = int(parts[0]), int(parts[1])
                if not (1 <= m <= nw and 1 <= n <= nw):
                    raise AWError(ERR_INPUT_FORMAT, f"Orbital index ({m}, {n}) out of range 1..{nw} in {p}")
                if (m, n) in seen_mn:
                    raise AWError(ERR_INPUT_FORMAT, f"Duplicate (m,n)=({m},{n}) in H(R) block {tuple(R[ir])} in {p}")
                seen_mn.add((m, n))
                H[ir, m - 1, n - 1] = float(parts[2]) + 1j * float(parts[3])

        # Parse position block ONLY if present; never zero-fill missing or truncated blocks!
        r_R: Optional[np.ndarray] = None
        pos_block_present = idx < len(nonempty)
        if pos_block_present:
            pos_raw = np.zeros((nr, 3, nw, nw), dtype=np.complex128)
            r_map = {(int(r[0]), int(r[1]), int(r[2])): ir for ir, r in enumerate(R)}
            for ir_read in range(nr):
                if idx >= len(nonempty):
                    raise AWError(
                        ERR_INPUT_FORMAT,
                        f"Truncated position r(R) block {ir_read + 1}/{nr} in {p}",
                    )
                rp = nonempty[idx].split()
                idx += 1
                if len(rp) < 3:
                    raise AWError(ERR_INPUT_FORMAT, f"Malformed r(R) header in {p}: {rp}")
                r_key = (int(rp[0]), int(rp[1]), int(rp[2]))
                ir_target = r_map.get(r_key, ir_read)
                for _ in range(nw * nw):
                    if idx >= len(nonempty):
                        raise AWError(
                            ERR_INPUT_FORMAT,
                            f"Truncated position r(R) matrix entry in block {r_key} in {p}",
                        )
                    parts = nonempty[idx].split()
                    idx += 1
                    if len(parts) < 8:
                        raise AWError(ERR_INPUT_FORMAT, f"Malformed r(R) line in {p}: {parts}")
                    m, n = int(parts[0]), int(parts[1])
                    if not (1 <= m <= nw and 1 <= n <= nw):
                        raise AWError(ERR_INPUT_FORMAT, f"Position orbital index ({m},{n}) out of range 1..{nw} in {p}")
                    pos_raw[ir_target, 0, m - 1, n - 1] = float(parts[2]) + 1j * float(parts[3])
                    pos_raw[ir_target, 1, m - 1, n - 1] = float(parts[4]) + 1j * float(parts[5])
                    pos_raw[ir_target, 2, m - 1, n - 1] = float(parts[6]) + 1j * float(parts[7])
            r_R = pos_raw

        # Classify position_operator_mode without silent zero-filling
        pos_mode = "missing"
        hint_l = (position_operator_hint or "").lower()
        header_l = header.lower()
        if r_R is None:
            pos_mode = "missing"
        else:
            max_pos = float(np.max(np.abs(r_R)))
            if hint_l in POSITION_MODES:
                pos_mode = hint_l
                if pos_mode == "missing":
                    r_R = None
            elif max_pos <= 1e-14:
                # All-zero position block without explicit TB diagonal declaration -> treat as missing!
                r_R = None
                pos_mode = "missing"
            elif "finite_diff" in hint_l or "finite-difference" in header_l or "finite_diff" in header_l:
                pos_mode = "finite_diff_fallback"
            elif "exact" in hint_l or "exact ao position_matrix" in header_l or "exact pao" in header_l or "covariant polar-logm" in header_l:
                pos_mode = "exact_continuum_ao"
            else:
                # Check if strictly diagonal at R=(0,0,0) and zero elsewhere
                non0_nonzero = False
                offdiag_zero = False
                for ir, rv in enumerate(R):
                    blk = r_R[ir]
                    if rv[0] == 0 and rv[1] == 0 and rv[2] == 0:
                        for ax in range(3):
                            off = blk[ax] - np.diag(np.diag(blk[ax]))
                            if np.max(np.abs(off)) > 1e-12:
                                offdiag_zero = True
                    else:
                        if np.max(np.abs(blk)) > 1e-12:
                            non0_nonzero = True
                if not non0_nonzero and not offdiag_zero:
                    pos_mode = "tight_binding_diagonal_or_tb_only"
                else:
                    pos_mode = "exact_continuum_ao"

        A_col = A_rows.T
        B_col = 2.0 * np.pi * np.linalg.inv(A_col).T
        dim, per_axes = detect_dimensionality(R, deg_arr, H)
        prov = {
            "source_format": "wannier90_tb",
            "source_path": str(p.resolve()),
            "header": header,
            "pos_block_present_in_file": pos_block_present,
            "conventions": CONVENTIONS,
        }
        if provenance:
            prov.update(provenance)
        model = cls(
            num_wann=nw,
            lattice=A_col,
            rlat=B_col,
            R=R,
            deg=deg_arr,
            H_R=H,
            S_R=None,
            r_R=r_R,
            fermi_energy_eV=fermi_energy_eV,
            spin_mode=SpinMode(spin_mode),
            dimension=dim,
            periodic_axes=per_axes,
            position_operator_mode=pos_mode,
            spin_operator_mode="missing",
            provenance=prov,
        )
        model.validate(hermitian_tol=hermitian_tol)
        model.provenance["r_truncation"] = model.audit_hr_decay()
        return model

    @classmethod
    def from_wannier_dir(
        cls,
        out_dir: str | Path,
        *,
        fermi_energy_eV: Optional[float] = None,
        lattice: Optional[np.ndarray] = None,
        hermitian_tol: float = 1e-4,
    ) -> "WannierModel":
        """Load a Wannier90 / AutoWannier directory (`wannier90_tb.dat` or `wannier90_hr.dat` + metadata)."""
        d = Path(out_dir)
        rep_p = d / "report.json"
        ref_p = d / "reference.json"
        tb_p = d / "wannier90_tb.dat"
        hr_p = d / "wannier90_hr.dat"
        if not tb_p.is_file() and not hr_p.is_file():
            raise AWError(
                ERR_FILES_INCOMPLETE,
                f"Neither wannier90_tb.dat nor wannier90_hr.dat exists in {d}",
            )

        rep = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.is_file() else {}
        ref = json.loads(ref_p.read_text(encoding="utf-8")) if ref_p.is_file() else {}

        ef: Optional[float] = fermi_energy_eV
        if ef is None:
            for key in ("fermi_energy_eV", "fermi_level"):
                if rep.get(key) is not None:
                    ef = float(rep[key])
                    break
        if ef is None:
            for key in ("true_ef", "ef", "fermi_energy_eV"):
                if ref.get(key) is not None:
                    ef = float(ref[key])
                    break

        spin_mode = rep.get("spin_mode", "spinless")
        pos_hint = rep.get("position_operator_mode") or rep.get("position_operator_quality") or rep.get("position_operator")

        if tb_p.is_file():
            model = cls.from_tb_dat(
                tb_p,
                fermi_energy_eV=ef,
                spin_mode=spin_mode,
                position_operator_hint=pos_hint,
                hermitian_tol=hermitian_tol,
            )
        else:
            lat_use = lattice
            if lat_use is None:
                lat_use = _resolve_lattice_for_hr(d, rep)
            model = cls.from_hr_dat(
                hr_p,
                lattice=lat_use,
                fermi_energy_eV=ef,
                spin_mode=spin_mode,
                hermitian_tol=hermitian_tol,
            )

        if rep.get("semicore_excluded_bands") is not None:
            model.semicore_excluded_bands = int(rep["semicore_excluded_bands"])
        if rep.get("n_valence") is not None:
            model.n_valence = int(rep["n_valence"])

        # Optional wannier90_centres.xyz
        cen_p = d / "wannier90_centres.xyz"
        if cen_p.is_file():
            centres = _read_centres_xyz(cen_p, model.num_wann)
            if centres is not None:
                model.centres_cart = centres

        # Optional real-space spin bundle (`spin_R.h5`, `wannier90_spin.npz`, or `spin_R.npz`)
        sp_h5 = d / "spin_R.h5"
        if sp_h5.is_file():
            try:
                import h5py
                with h5py.File(sp_h5, "r") as hf:
                    if "S_re" in hf and "S_im" in hf:
                        raw_s = np.asarray(hf["S_re"][:], dtype=np.float64) + 1j * np.asarray(hf["S_im"][:], dtype=np.float64)
                    elif "spin_R_re" in hf and "spin_R_im" in hf:
                        raw_s = np.asarray(hf["spin_R_re"][:], dtype=np.float64) + 1j * np.asarray(hf["spin_R_im"][:], dtype=np.float64)
                    elif "spin_R" in hf:
                        raw_s = np.asarray(hf["spin_R"], dtype=np.complex128)
                    else:
                        raw_s = None
                    if raw_s is not None and raw_s.shape == (len(model.R), 3, model.num_wann, model.num_wann):
                        if hf.attrs.get("julia_column_major", False) or ("S_re" in hf and "layout" in hf.attrs and "julia" in str(hf.attrs["layout"]).lower()):
                            spin_r = np.swapaxes(raw_s, -1, -2).copy()
                        else:
                            spin_r = raw_s
                        if "R" in hf:
                            r_h5 = np.asarray(hf["R"][:], dtype=np.int64)
                            if r_h5.shape == (3, len(model.R)) and len(model.R) != 3:
                                r_h5 = r_h5.T
                            if r_h5.shape == (len(model.R), 3):
                                rmap = {(int(rv[0]), int(rv[1]), int(rv[2])): idx for idx, rv in enumerate(r_h5)}
                                if all((int(rv[0]), int(rv[1]), int(rv[2])) in rmap for rv in model.R):
                                    perm = [rmap[(int(rv[0]), int(rv[1]), int(rv[2]))] for rv in model.R]
                                    spin_r = spin_r[perm]
                        model.spin_R = spin_r
                        s_mode = hf.attrs.get("spin_operator_mode", "exact_ao_projected")
                        if isinstance(s_mode, bytes):
                            s_mode = s_mode.decode("utf-8")
                        model.spin_operator_mode = str(s_mode)
            except Exception:
                pass
        if model.spin_R is None:
            for sp_name in ("wannier90_spin.npz", "spin_R.npz"):
                sp_p = d / sp_name
                if sp_p.is_file():
                    with np.load(sp_p) as sf:
                        spin_r = np.asarray(sf["spin_R"], dtype=np.complex128)
                        if spin_r.shape == (len(model.R), 3, model.num_wann, model.num_wann):
                            model.spin_R = spin_r
                            model.spin_operator_mode = str(sf["spin_operator_mode"].item()) if "spin_operator_mode" in sf.files else "exact_ao_projected"
                    break

        # Optional real-space quadrupole bundle (`quadrupole_R.npz` or `wannier90_quadrupole.npz`)
        for q_name in ("quadrupole_R.npz", "wannier90_quadrupole.npz"):
            q_p = d / q_name
            if q_p.is_file():
                with np.load(q_p) as qf:
                    q_r = np.asarray(qf["quadrupole_R"], dtype=np.complex128)
                    if q_r.shape == (len(model.R), 6, model.num_wann, model.num_wann):
                        model.quadrupole_R = q_r
                break

        # Record report kmesh only as provenance metadata (NEVER as dimension source!)
        if "kmesh" in rep:
            model.provenance["report_kmesh"] = rep["kmesh"]
        if "spin_moment_vector_muB" in rep:
            model.provenance["report_spin_moment_vector_muB"] = rep["spin_moment_vector_muB"]
        if "trs_optimization_constrained" in rep:
            model.provenance["trs_optimization_constrained"] = rep["trs_optimization_constrained"]
        if "trs_subspace_defect" in rep:
            model.provenance["trs_subspace_defect"] = rep["trs_subspace_defect"]
        if "spin_channel" in rep:
            model.provenance["spin_channel"] = rep["spin_channel"]
        model.provenance["source_dir"] = str(d.resolve())
        if "report" not in model.provenance and rep:
            model.provenance["report_present"] = True
        return model

    @classmethod
    def from_tight_binding_ir(
        cls,
        ir: TightBindingIR,
        *,
        spin_mode: Optional[SpinMode] = None,
        hermitian_tol: float = 1e-4,
        max_dense_ao: int = 2048,
        max_dense_bytes: int = 2 * 1024**3,
        allow_large_dense: bool = False,
    ) -> "WannierModel":
        """Build a non-orthogonal (or orthogonal) AO `WannierModel` directly from `TightBindingIR`.

        Guards against accidental dense allocation on large AO supercells (e.g. moiré TBG1084/3676/11164
        where a single 145,132 x 145,132 complex128 matrix would require ~337 GiB). For large AO systems,
        use the sparse Julia shift-invert eigensolver (`workflow/fewband.jl` or `tools/verify_large_ao_kpath.jl`).
        """
        cells = sorted(set(ir.H_R.keys()) | set(ir.S_R.keys()))
        nr = len(cells)
        nw = ir.n_ao
        n_dense_blocks = 2 + (3 if ir.R_pos is not None else 0) + (3 if ir.spin_R is not None else 0)
        est_bytes = int(n_dense_blocks) * int(nr) * int(nw) * int(nw) * 16
        if (not allow_large_dense) and (nw > int(max_dense_ao) or est_bytes > int(max_dense_bytes)):
            est_gib = est_bytes / float(1024**3)
            single_gib = (int(nw) * int(nw) * 16) / float(1024**3)
            raise AWError(
                ERR_INPUT_INVALID,
                f"Refusing dense AO conversion for n_ao={nw}, nr={nr} "
                f"(~{est_gib:.1f} GiB total, ~{single_gib:.1f} GiB per complex128 block; "
                f"limits: max_dense_ao={max_dense_ao}, max_dense_bytes={max_dense_bytes / 1024**3:.1f} GiB). "
                "For large AO supercells, compute exact sparse reference bands via Julia "
                "(workflow/fewband.jl or tools/verify_large_ao_kpath.jl); pass allow_large_dense=True "
                "only if sufficient memory is available.",
            )
        R = np.asarray(cells, dtype=np.int64)
        deg = np.ones(nr, dtype=np.float64)
        H_R = np.zeros((nr, nw, nw), dtype=np.complex128)
        S_R = np.zeros((nr, nw, nw), dtype=np.complex128)
        for idx, r in enumerate(cells):
            if r in ir.H_R:
                H_R[idx] = ir.H_R[r].toarray()
            if r in ir.S_R:
                S_R[idx] = ir.S_R[r].toarray()

        r_R: Optional[np.ndarray] = None
        pos_mode = "missing"
        if ir.R_pos is not None:
            r_R = np.zeros((nr, 3, nw, nw), dtype=np.complex128)
            for ax in range(3):
                for idx, r in enumerate(cells):
                    if r in ir.R_pos[ax]:
                        r_R[idx, ax] = ir.R_pos[ax][r].toarray()
            pos_mode = "exact_continuum_ao"

        quadrupole_R: Optional[np.ndarray] = None
        q_pos = getattr(ir, "Q_pos", None)
        if q_pos is not None and len(q_pos) == 6:
            quadrupole_R = np.zeros((nr, 6, nw, nw), dtype=np.complex128)
            for q_idx in range(6):
                for idx, r in enumerate(cells):
                    if r in q_pos[q_idx]:
                        quadrupole_R[idx, q_idx] = q_pos[q_idx][r].toarray()

        spin_R: Optional[np.ndarray] = None
        spin_op_mode = "missing"
        if ir.spin_R is not None:
            spin_R = np.zeros((nr, 3, nw, nw), dtype=np.complex128)
            for ax in range(3):
                for idx, r in enumerate(cells):
                    if r in ir.spin_R[ax]:
                        spin_R[idx, ax] = ir.spin_R[ax][r].toarray()
            spin_op_mode = "exact_ao_projected"

        if spin_mode is None:
            from .adapters.deeph import detect_spin_mode

            spin_mode, _, _ = detect_spin_mode(ir)

        s_use = None if ir.orthogonal_basis and _is_identity_s(R, S_R) else S_R
        dim, per_axes = detect_dimensionality(R, deg, H_R, S_R=s_use)
        model = cls(
            num_wann=nw,
            lattice=ir.lattice.copy(),
            rlat=ir.rlat.copy(),
            R=R,
            deg=deg,
            H_R=H_R,
            S_R=s_use,
            r_R=r_R,
            quadrupole_R=quadrupole_R,
            spin_R=spin_R,
            centres_cart=ir.orbital_positions.copy(),
            orbital_shells=list(ir.shells),
            extra_operators_R=dict(ir.extra_operators_R),
            fermi_energy_eV=ir.fermi_energy_eV,
            n_valence=ir.n_valence,
            spin_mode=spin_mode,
            dimension=dim,
            periodic_axes=per_axes,
            position_operator_mode=pos_mode,
            spin_operator_mode=spin_op_mode,
            provenance={
                "source_format": f"tight_binding_ir:{ir.source_format}",
                "source_dir": ir.source_dir,
                "conventions": CONVENTIONS,
            },
        )
        model.validate(hermitian_tol=hermitian_tol)
        model.provenance["r_truncation"] = model.audit_hr_decay()
        return model

    @classmethod
    def from_analytical(
        cls,
        *,
        name: str,
        lattice_cols: np.ndarray,
        R: np.ndarray,
        H_R: np.ndarray,
        S_R: Optional[np.ndarray] = None,
        r_R: Optional[np.ndarray] = None,
        spin_R: Optional[np.ndarray] = None,
        centres_cart: Optional[np.ndarray] = None,
        fermi_energy_eV: Optional[float] = None,
        n_valence: Optional[int] = None,
        spin_mode: SpinMode = SpinMode.SPINLESS,
        position_operator_mode: str = "tight_binding_diagonal_or_tb_only",
        spin_operator_mode: str = "missing",
        deg: Optional[np.ndarray] = None,
        metadata: Optional[dict[str, Any]] = None,
        hermitian_tol: float = 1e-8,
    ) -> "WannierModel":
        """Construct a validated analytical tight-binding `WannierModel`."""
        lat = np.asarray(lattice_cols, dtype=np.float64).reshape(3, 3)
        rlat = 2.0 * np.pi * np.linalg.inv(lat).T
        r_arr = np.asarray(R, dtype=np.int64)
        deg_arr = np.ones(len(r_arr), dtype=np.float64) if deg is None else np.asarray(deg, dtype=np.float64)
        h_arr = np.asarray(H_R, dtype=np.complex128)
        nw = h_arr.shape[1]
        dim, per_axes = detect_dimensionality(r_arr, deg_arr, h_arr, S_R=S_R)
        prov: dict[str, Any] = {
            "source_format": "analytical",
            "model_name": name,
            "conventions": CONVENTIONS,
        }
        if metadata:
            prov.update(metadata)
        model = cls(
            num_wann=nw,
            lattice=lat,
            rlat=rlat,
            R=r_arr,
            deg=deg_arr,
            H_R=h_arr,
            S_R=S_R,
            r_R=r_R,
            spin_R=spin_R,
            centres_cart=centres_cart,
            fermi_energy_eV=fermi_energy_eV,
            n_valence=n_valence,
            spin_mode=spin_mode,
            dimension=dim,
            periodic_axes=per_axes,
            position_operator_mode=position_operator_mode if r_R is not None else "missing",
            spin_operator_mode=spin_operator_mode if spin_R is not None else "missing",
            provenance=prov,
        )
        model.validate(hermitian_tol=hermitian_tol)
        model.provenance["r_truncation"] = model.audit_hr_decay()
        return model


def _is_identity_s(R: np.ndarray, S_R: np.ndarray) -> bool:
    nw = S_R.shape[1]
    eye = np.eye(nw, dtype=np.complex128)
    for idx, r in enumerate(R):
        if r[0] == 0 and r[1] == 0 and r[2] == 0:
            if not np.allclose(S_R[idx], eye, atol=1e-12):
                return False
        else:
            if np.max(np.abs(S_R[idx])) > 1e-12:
                return False
    return True


def _read_centres_xyz(path: Path, nw: int) -> Optional[np.ndarray]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < 3:
        return None
    pts: list[list[float]] = []
    for ln in lines[2:]:
        parts = ln.split()
        if len(parts) >= 4 and parts[0].upper() == "X":
            try:
                pts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            except ValueError:
                continue
        if len(pts) == nw:
            break
    if len(pts) != nw:
        return None
    return np.asarray(pts, dtype=np.float64).T


def _resolve_lattice_for_hr(d: Path, rep: Mapping[str, Any]) -> np.ndarray:
    for key in ("lattice", "lattice_cols"):
        if key in rep and rep[key] is not None:
            return np.asarray(rep[key], dtype=np.float64).reshape(3, 3)
    if "lattice_rows" in rep and rep["lattice_rows"] is not None:
        return np.asarray(rep["lattice_rows"], dtype=np.float64).reshape(3, 3).T
    for cand in (d / "wannier90.win", d / "wannier90" / "aw.win"):
        if cand.is_file():
            txt = cand.read_text(encoding="utf-8")
            m = re.search(r"begin\s+unit_cell_cart(.*?)end\s+unit_cell_cart", txt, re.S | re.I)
            if m:
                rows: list[list[float]] = []
                for ln in m.group(1).strip().splitlines():
                    parts = ln.split()
                    if len(parts) >= 3:
                        try:
                            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
                        except ValueError:
                            continue
                if len(rows) == 3:
                    return np.asarray(rows, dtype=np.float64).T
    lat_p = d / "lat.dat"
    if lat_p.is_file():
        return np.loadtxt(lat_p, dtype=np.float64).reshape(3, 3)
    raise AWError(
        ERR_INPUT_FORMAT,
        f"Cannot determine lattice vectors for wannier90_hr.dat in {d} (no report.json lattice, .win, or lat.dat)",
    )
