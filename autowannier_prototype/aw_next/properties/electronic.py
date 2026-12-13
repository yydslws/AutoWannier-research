"""Electronic structure property calculators (bands, DOS/IDOS, PDOS/fat bands, Fermi/carriers, gaps, effective mass, Fermi surface, VHS/Lifshitz, unfolding, IPR)."""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq, minimize

from ..constants import HBAR_EV_S, KB_EV_PER_K
from ..interpolation import WannierInterpolator, generate_high_symmetry_kpath
from ..ir import AWError, ERR_INPUT_INVALID, SpinMode
from ..model import ProjectedOperatorRecord, WannierModel
from ..status import PropertyStatus
from .registry import PropertyRegistry, PropertySpec, build_property_payload

_L_NAMES = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g"}


def _validate_kmesh(
    model: WannierModel,
    kmesh: Optional[Sequence[int]],
    *,
    base_1d: int = 120,
    base_2d: int = 24,
    base_3d: int = 12,
) -> tuple[int, int, int]:
    if kmesh is None:
        defaults = {0: 1, 1: base_1d, 2: base_2d, 3: base_3d}
        d_val = defaults.get(model.dimension, base_3d)
        return tuple(d_val if p else 1 for p in model.periodic_axes)  # type: ignore[return-value]
    if len(kmesh) != 3:
        raise AWError(ERR_INPUT_INVALID, f"kmesh must have length 3, got {kmesh}")
    out = []
    for ax, m in enumerate(kmesh):
        mi = int(m)
        if mi <= 0:
            raise AWError(ERR_INPUT_INVALID, f"kmesh entries must be positive integers, got {kmesh}")
        out.append(mi if model.periodic_axes[ax] else 1)
    return tuple(out)  # type: ignore[return-value]


def _refine_kmesh(model: WannierModel, mesh: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(
        max(m + 4, int(math.ceil(1.5 * m))) if p else 1
        for m, p in zip(mesh, model.periodic_axes)
    )  # type: ignore[return-value]


def _build_kgrid(mesh: tuple[int, int, int]) -> np.ndarray:
    g0 = np.arange(mesh[0], dtype=np.float64) / mesh[0]
    g1 = np.arange(mesh[1], dtype=np.float64) / mesh[1]
    g2 = np.arange(mesh[2], dtype=np.float64) / mesh[2]
    k0, k1, k2 = np.meshgrid(g0, g1, g2, indexing="ij")
    return np.column_stack([k0.ravel(), k1.ravel(), k2.ravel()])


def _infer_spin_factor(model: WannierModel, spin_factor: Optional[float]) -> tuple[float, list[str]]:
    notes: list[str] = []
    if spin_factor is not None:
        sf = float(spin_factor)
        if not np.isfinite(sf) or sf <= 0:
            raise AWError(ERR_INPUT_INVALID, f"spin_factor must be positive, got {spin_factor}")
        return sf, notes
    if model.spin_mode == SpinMode.SPINLESS:
        if model.provenance.get("source_format") == "wannier90_tb" and not model.provenance.get("report_present"):
            notes.append("spinless_spin_degeneracy_2_assumed_without_report")
        return 2.0, notes
    if model.spin_mode == SpinMode.COLLINEAR:
        notes.append("single_collinear_spin_channel_factor_1")
        return 1.0, notes
    return 1.0, notes


def _norm_unit_for_dim(dim: int, prefix: str = "states") -> tuple[str, str]:
    if dim == 0:
        return f"{prefix}/eV", "0D_point"
    if dim == 1:
        return f"{prefix}/(eV*A)", "1D_line"
    if dim == 2:
        return f"{prefix}/(eV*A^2)", "2D_sheet"
    return f"{prefix}/(eV*A^3)", "3D_bulk"


def _fermi_dirac(E: np.ndarray, mu: float, temperature_K: float) -> np.ndarray:
    if temperature_K < 0:
        raise AWError(ERR_INPUT_INVALID, f"temperature_K must be non-negative, got {temperature_K}")
    if temperature_K == 0.0:
        return (E <= mu).astype(np.float64)
    kbt = KB_EV_PER_K * float(temperature_K)
    x = np.clip((E - mu) / kbt, -500.0, 500.0)
    ex = np.exp(-np.abs(x))
    return np.where(x >= 0.0, ex / (1.0 + ex), 1.0 / (1.0 + ex))


def _broadening_kernel(diff: np.ndarray, sigma: float, method: str) -> np.ndarray:
    if method == "gaussian":
        return np.exp(-0.5 * (diff / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))
    if method == "lorentzian":
        return (sigma / math.pi) / (diff * diff + sigma * sigma)
    raise AWError(ERR_INPUT_INVALID, f"Unsupported broadening method {method!r}; expected 'gaussian' or 'lorentzian'")


def _resolve_fermi(model: WannierModel, fermi_energy_eV: Optional[float]) -> Optional[float]:
    if fermi_energy_eV is not None:
        ef = float(fermi_energy_eV)
        if not np.isfinite(ef):
            raise AWError(ERR_INPUT_INVALID, "fermi_energy_eV must be finite")
        return ef
    return model.fermi_energy_eV


def _merge_operator_quality(q1: str, q2: str) -> str:
    rank = {"computed": 0, "approximate": 1, "missing_operators": 2, "unsupported": 3}
    return q1 if rank.get(q1, 0) >= rank.get(q2, 0) else q2


def _project_weights(
    model: WannierModel,
    interp: WannierInterpolator,
    kfs: np.ndarray,
    C_k: np.ndarray,
    groups: Optional[Mapping[str, Sequence[int] | ProjectedOperatorRecord]],
    convention: str,
    basis_fallback: str = "atom",
) -> tuple[dict[str, np.ndarray], str, list[str], str]:
    """Compute band- and k-resolved projection weights p[group](nk, nw) with explicit S-metric convention."""
    if convention not in ("mulliken", "lowdin"):
        raise AWError(
            ERR_INPUT_INVALID,
            f"Unsupported projection convention {convention!r}; expected 'mulliken' or 'lowdin'",
        )

    nw = model.num_wann
    nk = len(kfs)
    notes: list[str] = []

    index_groups: dict[str, np.ndarray] = {}
    op_groups: dict[str, ProjectedOperatorRecord] = {}

    if groups is not None:
        if not groups:
            raise AWError(ERR_INPUT_INVALID, "groups mapping must not be empty")
        for gname, gval in groups.items():
            if isinstance(gval, ProjectedOperatorRecord):
                op_groups[str(gname)] = gval
            else:
                idx_arr = np.asarray(list(gval), dtype=int)
                if idx_arr.size == 0 or np.any(idx_arr < 0) or np.any(idx_arr >= nw):
                    raise AWError(ERR_INPUT_INVALID, f"Invalid orbital indices in group {gname!r} for nw={nw}")
                index_groups[str(gname)] = np.unique(idx_arr)
    else:
        # Auto-discover groups from orbital_shells or extra_operators_R
        if basis_fallback == "atom" and model.orbital_shells:
            by_atom: dict[str, list[int]] = {}
            for sh in model.orbital_shells:
                key = f"atom:{sh.atom}:{sh.species}"
                by_atom.setdefault(key, []).extend(range(sh.start, sh.stop))
            for k_name, idxs in by_atom.items():
                valid = [i for i in sorted(set(idxs)) if 0 <= i < nw]
                if valid:
                    index_groups[k_name] = np.asarray(valid, dtype=int)
        elif basis_fallback == "atom" and any(k.startswith("atom:") for k in model.extra_operators_R):
            for k_name, rec in sorted(model.extra_operators_R.items()):
                if k_name.startswith("atom:"):
                    op_groups[k_name] = rec
        elif basis_fallback in ("orbital_shell", "l") and model.orbital_shells:
            by_l: dict[str, list[int]] = {}
            for sh in model.orbital_shells:
                key = f"orbital:{_L_NAMES.get(sh.l, f'l{sh.l}')}"
                by_l.setdefault(key, []).extend(range(sh.start, sh.stop))
            for k_name, idxs in by_l.items():
                valid = [i for i in sorted(set(idxs)) if 0 <= i < nw]
                if valid:
                    index_groups[k_name] = np.asarray(valid, dtype=int)

        if not index_groups and not op_groups:
            for i in range(nw):
                index_groups[f"orb:{i}"] = np.array([i], dtype=int)
            if basis_fallback == "atom" and not model.orbital_shells:
                notes.append("no_orbital_shells_falling_back_to_orbital_basis")

    weights: dict[str, np.ndarray] = {}

    if index_groups:
        if model.S_R is None:
            abs2 = np.abs(C_k) ** 2  # (nk, nw, nw)
            for gname, idx_arr in index_groups.items():
                weights[gname] = np.sum(abs2[:, idx_arr, :], axis=1)
        else:
            Sk = interp.bloch_S(kfs)  # (nk, nw, nw)
            if convention == "mulliken":
                SC = np.einsum("kij,kjn->kin", Sk, C_k)
                prod = np.real(C_k.conj() * SC)
                for gname, idx_arr in index_groups.items():
                    weights[gname] = np.sum(prod[:, idx_arr, :], axis=1)
            else:  # lowdin: |(S^{1/2} C)_{g,:}|^2
                C_tilde = np.empty_like(C_k)
                for ik in range(nk):
                    s_mat = 0.5 * (Sk[ik] + Sk[ik].conj().T)
                    ev, vec = np.linalg.eigh(s_mat)
                    ev = np.maximum(ev, 1e-14)
                    s_half = (vec * np.sqrt(ev)[None, :]) @ vec.conj().T
                    C_tilde[ik] = s_half @ C_k[ik]
                abs2 = np.abs(C_tilde) ** 2
                for gname, idx_arr in index_groups.items():
                    weights[gname] = np.sum(abs2[:, idx_arr, :], axis=1)

    op_qual = "computed"
    if op_groups:
        if model.S_R is not None and convention == "lowdin":
            notes.append("preprojected_extra_operators_use_mulliken_s_metric")
        for gname, rec in op_groups.items():
            op_qual = _merge_operator_quality(op_qual, rec.operator_quality)
            if rec.operator_quality != "computed":
                notes.append(f"operator {gname!r} has operator_quality={rec.operator_quality!r}")
            ok = interp.bloch_eval(rec.blocks_R, kfs, R=rec.R, deg=rec.deg, hermitize=True)
            weights[gname] = np.real(np.einsum("kin,kij,kjn->kn", C_k.conj(), ok, C_k))

    return weights, convention, notes, op_qual


def compute_bands(
    model: WannierModel,
    *,
    k_fracs: Optional[np.ndarray] = None,
    n_per_segment: int = 40,
) -> dict[str, Any]:
    """Compute band dispersion along an automatic high-symmetry k-path or user fractional k-points."""
    interp = WannierInterpolator(model)
    if k_fracs is None:
        if int(n_per_segment) <= 1:
            raise AWError(ERR_INPUT_INVALID, f"n_per_segment must be > 1, got {n_per_segment}")
        path = generate_high_symmetry_kpath(model, points_per_segment=int(n_per_segment))
        kfs = path["k_fracs"]
        s_dist = path["s_dist"]
        labels = path["labels"]
        tick_pos = path["tick_positions"]
    else:
        kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        if kfs.ndim != 2 or kfs.shape[1] != 3 or len(kfs) == 0:
            raise AWError(ERR_INPUT_INVALID, f"k_fracs must have shape (nk, 3) with nk > 0, got {kfs.shape}")
        k_cart = kfs @ model.rlat_rows
        diffs = np.linalg.norm(np.diff(k_cart, axis=0), axis=1) if len(kfs) > 1 else np.array([], dtype=np.float64)
        s_dist = np.concatenate([[0.0], np.cumsum(diffs)])
        labels = []
        tick_pos = []

    E = interp.solve_k(kfs, return_vectors=False)
    e_rel = (E - model.fermi_energy_eV) if model.fermi_energy_eV is not None else None
    st = PropertyStatus(
        execution="computed",
        integration="unsupported",
        operator_quality="computed",
        reference_validation="unsupported",
        notes=["pointwise_kpath_evaluation"],
    )
    return build_property_payload(
        property_name="bands",
        category="electronic",
        status=st,
        data={
            "k_fracs": kfs,
            "s_dist_invA": s_dist,
            "energies_eV": E,
            "energies_minus_ef_eV": e_rel,
            "fermi_energy_eV": model.fermi_energy_eV,
            "labels": labels,
            "tick_positions": tick_pos,
            "num_wann": model.num_wann,
            "num_kpoints": len(kfs),
        },
        units={"energies_eV": "eV", "s_dist_invA": "1/Angstrom", "fermi_energy_eV": "eV"},
        assumptions=("independent_particle_bloch_bands",),
    )


def compute_dos(
    model: WannierModel,
    *,
    kmesh: Optional[Sequence[int]] = None,
    energies: Optional[np.ndarray] = None,
    sigma: float = 0.05,
    method: str = "gaussian",
    n_energies: int = 401,
    spin_factor: Optional[float] = None,
) -> dict[str, Any]:
    """Compute DOS and integrated DOS with explicit 1D/2D/3D normalization and multi-mesh convergence."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise AWError(ERR_INPUT_INVALID, f"sigma must be positive, got {sigma}")
    if method not in ("gaussian", "lorentzian"):
        raise AWError(ERR_INPUT_INVALID, f"method must be 'gaussian' or 'lorentzian', got {method!r}")

    spin_fac, notes = _infer_spin_factor(model, spin_factor)
    mesh1 = _validate_kmesh(model, kmesh, base_1d=240, base_2d=36, base_3d=14)
    mesh2 = _refine_kmesh(model, mesh1) if model.dimension > 0 else mesh1

    interp = WannierInterpolator(model)
    E1 = interp.solve_k(_build_kgrid(mesh1), return_vectors=False).ravel()
    E2 = interp.solve_k(_build_kgrid(mesh2), return_vectors=False).ravel() if mesh2 != mesh1 else E1

    if energies is None:
        if int(n_energies) < 2:
            raise AWError(ERR_INPUT_INVALID, f"n_energies must be >= 2, got {n_energies}")
        emin = float(min(np.min(E1), np.min(E2))) - 4.0 * float(sigma)
        emax = float(max(np.max(E1), np.max(E2))) + 4.0 * float(sigma)
        e_grid = np.linspace(emin, emax, int(n_energies), dtype=np.float64)
    else:
        e_grid = np.asarray(energies, dtype=np.float64).ravel()
        if len(e_grid) < 2 or not np.all(np.isfinite(e_grid)):
            raise AWError(ERR_INPUT_INVALID, "energies must be a finite 1D array with >= 2 points")

    def _eval_dos(e_vals: np.ndarray, nk_tot: int) -> np.ndarray:
        # Chunk energy grid to avoid large memory on dense meshes
        out = np.empty(len(e_grid), dtype=np.float64)
        for s in range(0, len(e_grid), 256):
            eg = e_grid[s : s + 256]
            ker = _broadening_kernel(eg[:, None] - e_vals[None, :], float(sigma), method)
            out[s : s + 256] = spin_fac * np.sum(ker, axis=1) / float(nk_tot)
        return out

    nk1 = int(np.prod(mesh1))
    nk2 = int(np.prod(mesh2))
    dos1 = _eval_dos(E1, nk1)
    dos2 = _eval_dos(E2, nk2) if mesh2 != mesh1 else dos1

    idos = cumulative_trapezoid(dos2, e_grid, initial=0.0)
    measure = model.cell_measure
    norm_unit, norm_scope = _norm_unit_for_dim(model.dimension)
    dos_norm = dos2 / measure

    denom = max(float(np.max(dos2)), 1e-12)
    l2_rel_diff = float(np.sqrt(np.mean((dos2 - dos1) ** 2)) / denom) if mesh2 != mesh1 else 0.0
    max_rel_diff = float(np.max(np.abs(dos2 - dos1)) / denom) if mesh2 != mesh1 else 0.0
    conv = (l2_rel_diff < 0.05) if model.dimension > 0 else True

    dos_ef_cell = None
    dos_ef_norm = None
    if model.fermi_energy_eV is not None:
        dos_ef_cell = float(np.interp(model.fermi_energy_eV, e_grid, dos2))
        dos_ef_norm = float(dos_ef_cell / measure)

    notes.append(f"normalization={norm_scope}")
    st = PropertyStatus(
        execution="computed",
        integration=("unsupported" if model.dimension == 0 else ("converged" if conv else "not_converged")),
        operator_quality="computed",
        reference_validation="unsupported",
        notes=notes,
    )
    return build_property_payload(
        property_name="dos",
        category="electronic",
        status=st,
        data={
            "energies_eV": e_grid,
            "dos_per_cell": dos2,
            "dos_normalized": dos_norm,
            "idos_per_cell": idos,
            "dos_at_ef_per_cell": dos_ef_cell,
            "dos_at_ef_normalized": dos_ef_norm,
            "spin_factor": spin_fac,
            "sigma_eV": float(sigma),
            "method": method,
            "cell_measure": measure,
            "normalization_scope": norm_scope,
            "kmesh_coarse": list(mesh1),
            "kmesh_fine": list(mesh2),
            "l2_rel_diff": l2_rel_diff,
            "max_rel_diff": max_rel_diff,
            "converged": conv,
        },
        units={
            "energies_eV": "eV",
            "dos_per_cell": "states/(eV*cell)",
            "dos_normalized": norm_unit,
            "idos_per_cell": "states/cell",
            "cell_measure": "A" if model.dimension == 1 else ("A^2" if model.dimension == 2 else ("A^3" if model.dimension == 3 else "1")),
        },
        assumptions=("smeared_brillouin_zone_dos", f"broadening={method}"),
    )


def compute_pdos_and_fat_bands(
    model: WannierModel,
    *,
    groups: Optional[Mapping[str, Sequence[int] | ProjectedOperatorRecord]] = None,
    kmesh: Optional[Sequence[int]] = None,
    k_fracs: Optional[np.ndarray] = None,
    convention: str = "mulliken",
    sigma: float = 0.05,
    energies: Optional[np.ndarray] = None,
    n_energies: int = 401,
    spin_factor: Optional[float] = None,
) -> dict[str, Any]:
    """Compute PDOS and fat-band weights with explicit non-orthogonal Mulliken vs Lowdin conventions."""
    if convention not in ("mulliken", "lowdin"):
        raise AWError(
            ERR_INPUT_INVALID,
            f"Unsupported PDOS convention {convention!r}; expected 'mulliken' or 'lowdin'",
        )
    if not np.isfinite(sigma) or sigma <= 0:
        raise AWError(ERR_INPUT_INVALID, f"sigma must be positive, got {sigma}")

    spin_fac, notes = _infer_spin_factor(model, spin_factor)
    interp = WannierInterpolator(model)

    # 1. PDOS on BZ mesh
    mesh = _validate_kmesh(model, kmesh, base_1d=160, base_2d=24, base_3d=10)
    kgrid = _build_kgrid(mesh)
    E_dos, C_dos = interp.solve_k(kgrid, return_vectors=True)
    w_dos, conv_used, w_notes, op_qual_dos = _project_weights(model, interp, kgrid, C_dos, groups, convention, basis_fallback="atom")
    notes.extend(w_notes)

    if energies is None:
        emin = float(np.min(E_dos)) - 4.0 * float(sigma)
        emax = float(np.max(E_dos)) + 4.0 * float(sigma)
        e_grid = np.linspace(emin, emax, int(n_energies), dtype=np.float64)
    else:
        e_grid = np.asarray(energies, dtype=np.float64).ravel()

    nk_dos = len(kgrid)
    e_flat = E_dos.ravel()
    pdos_per_cell: dict[str, np.ndarray] = {}
    total_dos = np.zeros(len(e_grid), dtype=np.float64)
    for s in range(0, len(e_grid), 256):
        eg = e_grid[s : s + 256]
        ker = _broadening_kernel(eg[:, None] - e_flat[None, :], float(sigma), "gaussian")  # (ne, nk*nw)
        total_dos[s : s + 256] = spin_fac * np.sum(ker, axis=1) / float(nk_dos)
        for gname, w_arr in w_dos.items():
            if gname not in pdos_per_cell:
                pdos_per_cell[gname] = np.zeros(len(e_grid), dtype=np.float64)
            pdos_per_cell[gname][s : s + 256] = spin_fac * (ker @ w_arr.ravel()) / float(nk_dos)

    # 2. Fat-band weights along path or user k_fracs
    if k_fracs is None:
        path = generate_high_symmetry_kpath(model, points_per_segment=30)
        k_path = path["k_fracs"]
        s_dist = path["s_dist"]
        labels = path["labels"]
        tick_pos = path["tick_positions"]
    else:
        k_path = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        k_cart = k_path @ model.rlat_rows
        diffs = np.linalg.norm(np.diff(k_cart, axis=0), axis=1) if len(k_path) > 1 else np.array([], dtype=np.float64)
        s_dist = np.concatenate([[0.0], np.cumsum(diffs)])
        labels = []
        tick_pos = []

    E_path, C_path = interp.solve_k(k_path, return_vectors=True)
    w_path, _, _, op_qual_path = _project_weights(model, interp, k_path, C_path, groups, convention, basis_fallback="atom")
    op_qual = _merge_operator_quality(op_qual_dos, op_qual_path)

    # Completeness sum check across groups
    sum_weights = sum(w_path.values()) if w_path else np.zeros_like(E_path)
    st = PropertyStatus(
        execution="computed",
        integration="approximate" if model.dimension > 0 else "unsupported",
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes + [f"pdos_convention={conv_used}"],
    )
    return build_property_payload(
        property_name="pdos_fat_bands",
        category="electronic",
        status=st,
        data={
            "convention": conv_used,
            "is_orthogonal_basis": model.is_orthogonal,
            "energies_eV": e_grid,
            "total_dos_per_cell": total_dos,
            "pdos_per_cell": pdos_per_cell,
            "k_fracs": k_path,
            "s_dist_invA": s_dist,
            "band_energies_eV": E_path,
            "fat_band_weights": w_path,
            "weight_sum_min": float(np.min(sum_weights)),
            "weight_sum_max": float(np.max(sum_weights)),
            "labels": labels,
            "tick_positions": tick_pos,
            "kmesh": list(mesh),
        },
        units={"energies_eV": "eV", "total_dos_per_cell": "states/(eV*cell)", "pdos_per_cell": "states/(eV*cell)"},
        conventions={"pdos_convention": conv_used},
        assumptions=(
            f"nonorthogonal_projection={conv_used}",
            "sum_rule_holds_for_complete_disjoint_orbital_partition",
        ),
    )


def solve_fermi_and_carriers(
    model: WannierModel,
    *,
    n_electrons: Optional[float] = None,
    mu_eV: Optional[float] = None,
    temperature_K: float = 300.0,
    kmesh: Optional[Sequence[int]] = None,
    spin_factor: Optional[float] = None,
) -> dict[str, Any]:
    """Solve Fermi energy from target electron count via bisection/Brent, and compute carrier densities n_e, n_h."""
    if not np.isfinite(temperature_K) or temperature_K < 0.0:
        raise AWError(ERR_INPUT_INVALID, f"temperature_K must be non-negative, got {temperature_K}")

    spin_fac, notes = _infer_spin_factor(model, spin_factor)
    mesh1 = _validate_kmesh(model, kmesh, base_1d=200, base_2d=36, base_3d=14)
    mesh2 = _refine_kmesh(model, mesh1) if model.dimension > 0 else mesh1

    interp = WannierInterpolator(model)
    E1 = interp.solve_k(_build_kgrid(mesh1), return_vectors=False)
    E2 = interp.solve_k(_build_kgrid(mesh2), return_vectors=False) if mesh2 != mesh1 else E1

    max_elec = spin_fac * float(model.num_wann)

    def _solve_mu(E_arr: np.ndarray, n_target: float) -> float:
        if n_target < -1e-12 or n_target > max_elec + 1e-12:
            raise AWError(
                ERR_INPUT_INVALID,
                f"n_electrons={n_target} out of valid range [0, {max_elec}] for nw={model.num_wann}, spin_factor={spin_fac}",
            )
        if n_target <= 1e-12:
            return float(np.min(E_arr) - 10.0 * max(KB_EV_PER_K * temperature_K, 0.05))
        if n_target >= max_elec - 1e-12:
            return float(np.max(E_arr) + 10.0 * max(KB_EV_PER_K * temperature_K, 0.05))
        if temperature_K == 0.0:
            sorted_e = np.sort(E_arr.ravel())
            idx_f = min(len(sorted_e) - 1, max(0, int(round((n_target / spin_fac) * len(E_arr))) - 1))
            return float(sorted_e[idx_f])
        pad = max(1.0, 25.0 * KB_EV_PER_K * temperature_K)
        lo = float(np.min(E_arr)) - pad
        hi = float(np.max(E_arr)) + pad

        def _residual(mu_val: float) -> float:
            return float(spin_fac * np.mean(np.sum(_fermi_dirac(E_arr, mu_val, temperature_K), axis=1)) - n_target)

        return float(brentq(_residual, lo, hi, xtol=1e-10, rtol=1e-10, maxiter=200))

    if n_electrons is not None:
        mu1 = _solve_mu(E1, float(n_electrons))
        mu2 = _solve_mu(E2, float(n_electrons)) if mesh2 != mesh1 else mu1
        mode = "solved_from_n_electrons"
        mu_used = mu2
        ef_diff = abs(mu2 - mu1)
    else:
        mu_ref = mu_eV if mu_eV is not None else model.fermi_energy_eV
        if mu_ref is None:
            raise AWError(
                ERR_INPUT_INVALID,
                "solve_fermi_and_carriers requires n_electrons, mu_eV, or model.fermi_energy_eV",
            )
        mu_used = float(mu_ref)
        if not np.isfinite(mu_used):
            raise AWError(ERR_INPUT_INVALID, "mu_eV must be finite")
        mode = "evaluated_at_mu"
        ef_diff = 0.0

    # Carrier partition: identify global band gap near mu_used if present
    def _carriers(E_arr: np.ndarray, mu_val: float) -> tuple[float, float, float, str, Optional[int]]:
        occ = _fermi_dirac(E_arr, mu_val, temperature_K)
        n_total = float(spin_fac * np.mean(np.sum(occ, axis=1)))
        nw = E_arr.shape[1]
        best_split: Optional[int] = None
        best_dist = float("inf")
        for b in range(1, nw):
            v_max = float(np.max(E_arr[:, b - 1]))
            c_min = float(np.min(E_arr[:, b]))
            if c_min > v_max + 1e-6:
                mid = 0.5 * (v_max + c_min)
                dist = abs(mu_val - mid)
                if dist < best_dist:
                    best_dist = dist
                    best_split = b
        if best_split is not None and best_dist <= max(2.0, 0.5 * (float(np.max(E_arr)) - float(np.min(E_arr)))):
            n_e_cell = float(spin_fac * np.mean(np.sum(occ[:, best_split:], axis=1)))
            n_h_cell = float(spin_fac * np.mean(np.sum(1.0 - occ[:, :best_split], axis=1)))
            part_mode = "gapped_vb_cb"
        else:
            above = E_arr > mu_val
            n_e_cell = float(spin_fac * np.mean(np.sum(np.where(above, occ, 0.0), axis=1)))
            n_h_cell = float(spin_fac * np.mean(np.sum(np.where(~above, 1.0 - occ, 0.0), axis=1)))
            part_mode = "chemical_potential_split"
        return n_total, n_e_cell, n_h_cell, part_mode, best_split

    n_tot1, ne1, nh1, part_mode, split_band = _carriers(E1, mu_used)
    n_tot2, ne2, nh2, _, _ = _carriers(E2, mu_used) if mesh2 != mesh1 else (n_tot1, ne1, nh1, part_mode, split_band)

    measure = model.cell_measure
    dim = model.dimension
    cm_scale = 10.0 ** (8 * dim)  # 1/A^d -> 1/cm^d (1e8 for 1D, 1e16 for 2D, 1e24 for 3D)
    ne_norm = (ne2 / measure) * cm_scale if dim > 0 else ne2
    nh_norm = (nh2 / measure) * cm_scale if dim > 0 else nh2

    rel_ne = abs(ne2 - ne1) / max(abs(ne2), 1e-18)
    rel_nh = abs(nh2 - nh1) / max(abs(nh2), 1e-18)
    conv = (ef_diff < 1e-3) and (max(rel_ne, rel_nh) < 0.05 if max(ne2, nh2) > 1e-15 else True)
    if dim == 0:
        conv = True

    carrier_unit = {0: "carriers/cell", 1: "cm^-1", 2: "cm^-2", 3: "cm^-3"}[dim]
    st = PropertyStatus(
        execution="computed",
        integration=("unsupported" if dim == 0 else ("converged" if conv else "not_converged")),
        operator_quality="computed",
        reference_validation="unsupported",
        notes=notes + [f"mode={mode}", f"band_partition={part_mode}"],
    )
    return build_property_payload(
        property_name="fermi_and_carriers",
        category="electronic",
        status=st,
        data={
            "mode": mode,
            "fermi_energy_eV": mu_used,
            "temperature_K": float(temperature_K),
            "n_electrons_total": n_tot2,
            "n_e_per_cell": ne2,
            "n_h_per_cell": nh2,
            "n_e": ne_norm,
            "n_h": nh_norm,
            "carrier_unit": carrier_unit,
            "band_partition_mode": part_mode,
            "valence_band_count": split_band,
            "spin_factor": spin_fac,
            "ef_mesh_diff_eV": ef_diff,
            "kmesh_coarse": list(mesh1),
            "kmesh_fine": list(mesh2),
            "converged": conv,
        },
        units={"fermi_energy_eV": "eV", "n_e": carrier_unit, "n_h": carrier_unit, "temperature_K": "K"},
        assumptions=("fermi_dirac_equilibrium", "rigid_band_chemical_potential"),
    )


def compute_band_edges_and_gaps(
    model: WannierModel,
    *,
    fermi_energy_eV: Optional[float] = None,
    kmesh: Optional[Sequence[int]] = None,
    refine: bool = True,
) -> dict[str, Any]:
    """Compute direct/indirect band gaps and continuous-refined VBM/CBM coordinates."""
    ef = _resolve_fermi(model, fermi_energy_eV)
    if ef is None:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["missing fermi_energy_eV (never silently defaulted to 0.0)"],
        )
        return build_property_payload(property_name="band_edges_and_gaps", category="electronic", status=st, data=None)

    mesh = _validate_kmesh(model, kmesh, base_1d=120, base_2d=24, base_3d=12)
    kfs = _build_kgrid(mesh)
    interp = WannierInterpolator(model)
    E = interp.solve_k(kfs, return_vectors=False)
    nw = model.num_wann
    per_axes = model.periodic_axis_indices

    occ_k = np.sum(E <= ef, axis=1)
    n_occ_min, n_occ_max = int(np.min(occ_k)), int(np.max(occ_k))

    if n_occ_min != n_occ_max:
        st = PropertyStatus(
            execution="computed",
            integration="converged" if model.dimension > 0 else "unsupported",
            operator_quality="computed",
            reference_validation="unsupported",
            notes=["metallic_phase_no_global_gap"],
        )
        return build_property_payload(
            property_name="band_edges_and_gaps",
            category="electronic",
            status=st,
            data={
                "electronic_phase": "metal",
                "is_gapped": False,
                "fermi_energy_eV": ef,
                "indirect_gap_eV": 0.0,
                "direct_gap_eV": 0.0,
                "n_occ_min": n_occ_min,
                "n_occ_max": n_occ_max,
                "vbm_eV": None,
                "cbm_eV": None,
                "vbm_kfrac": None,
                "cbm_kfrac": None,
            },
            units={"indirect_gap_eV": "eV", "direct_gap_eV": "eV", "fermi_energy_eV": "eV"},
        )

    n_occ = n_occ_min

    def _refine_extremum(k_init: np.ndarray, band_idx: int, maximize: bool) -> tuple[np.ndarray, float]:
        if not refine or not per_axes:
            e0 = float(interp.solve_k(k_init[None, :], return_vectors=False)[0, band_idx])
            return np.mod(k_init, 1.0), e0

        def _obj(x_sub: np.ndarray) -> float:
            kf = np.zeros(3, dtype=np.float64)
            for idx_p, ax in enumerate(per_axes):
                kf[ax] = x_sub[idx_p]
            val = float(interp.solve_k(kf[None, :], return_vectors=False)[0, band_idx])
            return -val if maximize else val

        x0 = np.array([k_init[ax] for ax in per_axes], dtype=np.float64)
        res = minimize(_obj, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 250})
        kf_out = np.zeros(3, dtype=np.float64)
        for idx_p, ax in enumerate(per_axes):
            kf_out[ax] = float(res.x[idx_p]) % 1.0
        val_out = float(-res.fun if maximize else res.fun)
        return kf_out, val_out

    def _pick_top_candidates(vals: np.ndarray, maximize: bool, n_cand: int = 3) -> list[np.ndarray]:
        order = np.argsort(-vals if maximize else vals)
        chosen: list[np.ndarray] = []
        for idx in order:
            kc = kfs[idx]
            if all(np.linalg.norm(((kc - prev + 0.5) % 1.0) - 0.5) > 0.05 for prev in chosen):
                chosen.append(kc)
            if len(chosen) >= n_cand:
                break
        return chosen or [kfs[order[0]]]

    if n_occ == 0:
        cands_c = _pick_top_candidates(E[:, 0], maximize=False)
        best_kc, cbm = min((_refine_extremum(kc, 0, False) for kc in cands_c), key=lambda t: t[1])
        st = PropertyStatus(execution="computed", integration="converged" if refine else "approximate", operator_quality="computed", reference_validation="unsupported")
        return build_property_payload(
            property_name="band_edges_and_gaps",
            category="electronic",
            status=st,
            data={
                "electronic_phase": "conduction_only",
                "is_gapped": False,
                "n_occ": 0,
                "fermi_energy_eV": ef,
                "vbm_eV": None,
                "cbm_eV": cbm,
                "vbm_kfrac": None,
                "cbm_kfrac": best_kc,
                "indirect_gap_eV": None,
                "direct_gap_eV": None,
            },
            units={"cbm_eV": "eV", "fermi_energy_eV": "eV"},
        )

    if n_occ == nw:
        cands_v = _pick_top_candidates(E[:, nw - 1], maximize=True)
        best_kv, vbm = max((_refine_extremum(kv, nw - 1, True) for kv in cands_v), key=lambda t: t[1])
        st = PropertyStatus(execution="computed", integration="converged" if refine else "approximate", operator_quality="computed", reference_validation="unsupported")
        return build_property_payload(
            property_name="band_edges_and_gaps",
            category="electronic",
            status=st,
            data={
                "electronic_phase": "valence_only",
                "is_gapped": False,
                "n_occ": nw,
                "fermi_energy_eV": ef,
                "vbm_eV": vbm,
                "cbm_eV": None,
                "vbm_kfrac": best_kv,
                "cbm_kfrac": None,
                "indirect_gap_eV": None,
                "direct_gap_eV": None,
            },
            units={"vbm_eV": "eV", "fermi_energy_eV": "eV"},
        )

    # Gapped insulator / semiconductor
    cands_v = _pick_top_candidates(E[:, n_occ - 1], maximize=True)
    cands_c = _pick_top_candidates(E[:, n_occ], maximize=False)
    best_kv, vbm = max((_refine_extremum(kv, n_occ - 1, True) for kv in cands_v), key=lambda t: t[1])
    best_kc, cbm = min((_refine_extremum(kc, n_occ, False) for kc in cands_c), key=lambda t: t[1])
    indirect_gap = max(0.0, float(cbm - vbm))

    # Direct gap refinement
    dg_coarse = E[:, n_occ] - E[:, n_occ - 1]
    cands_d = _pick_top_candidates(dg_coarse, maximize=False)
    best_kd = np.mod(cands_d[0], 1.0)
    direct_gap = float(np.min(dg_coarse))
    if refine and per_axes:
        def _obj_direct(x_sub: np.ndarray) -> float:
            kf = np.zeros(3, dtype=np.float64)
            for idx_p, ax in enumerate(per_axes):
                kf[ax] = x_sub[idx_p]
            ek = interp.solve_k(kf[None, :], return_vectors=False)[0]
            return float(ek[n_occ] - ek[n_occ - 1])

        best_res_val = float("inf")
        for kd_seed in cands_d:
            x0 = np.array([kd_seed[ax] for ax in per_axes], dtype=np.float64)
            res = minimize(_obj_direct, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 250})
            if float(res.fun) < best_res_val:
                best_res_val = float(res.fun)
                kf_d = np.zeros(3, dtype=np.float64)
                for idx_p, ax in enumerate(per_axes):
                    kf_d[ax] = float(res.x[idx_p]) % 1.0
                best_kd = kf_d
                direct_gap = max(0.0, best_res_val)

    k_diff = float(np.linalg.norm(((best_kc - best_kv + 0.5) % 1.0) - 0.5))
    is_direct = bool(k_diff < 1e-3 or abs(direct_gap - indirect_gap) < 1e-4)

    st = PropertyStatus(
        execution="computed",
        integration="converged" if (refine or model.dimension == 0) else "approximate",
        operator_quality="computed",
        reference_validation="unsupported",
    )
    return build_property_payload(
        property_name="band_edges_and_gaps",
        category="electronic",
        status=st,
        data={
            "electronic_phase": "insulator_or_semiconductor",
            "is_gapped": True,
            "n_occ": n_occ,
            "fermi_energy_eV": ef,
            "vbm_eV": vbm,
            "cbm_eV": cbm,
            "vbm_kfrac": best_kv,
            "cbm_kfrac": best_kc,
            "direct_gap_kfrac": best_kd,
            "indirect_gap_eV": indirect_gap,
            "direct_gap_eV": direct_gap,
            "is_direct": is_direct,
            "refined": bool(refine and len(per_axes) > 0),
        },
        units={"vbm_eV": "eV", "cbm_eV": "eV", "indirect_gap_eV": "eV", "direct_gap_eV": "eV"},
    )


def compute_effective_mass(
    model: WannierModel,
    *,
    fermi_energy_eV: Optional[float] = None,
    kmesh: Optional[Sequence[int]] = None,
    dk_cart: float = 0.01,
    refine: bool = True,
) -> dict[str, Any]:
    """Compute signed anisotropic effective mass tensors at refined VBM (m_h < 0) and CBM (m_e > 0)."""
    if not np.isfinite(dk_cart) or dk_cart <= 0:
        raise AWError(ERR_INPUT_INVALID, f"dk_cart must be positive, got {dk_cart}")

    edges = compute_band_edges_and_gaps(model, fermi_energy_eV=fermi_energy_eV, kmesh=kmesh, refine=refine)
    if edges["status"]["execution"] == "failed":
        return build_property_payload(
            property_name="effective_mass",
            category="electronic",
            status=PropertyStatus(**edges["status"]),
            data=None,
        )

    edata = edges["data"]
    phase = edata["electronic_phase"]
    if phase == "metal":
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="computed",
            reference_validation="unsupported",
            notes=["metallic_system_has_no_band_edge_effective_mass"],
        )
        return build_property_payload(property_name="effective_mass", category="electronic", status=st, data=None)

    interp = WannierInterpolator(model)
    per_axes = model.periodic_axis_indices
    n_occ = edata["n_occ"]

    me_tensor = None
    mh_tensor = None
    if edata["cbm_kfrac"] is not None:
        me_tensor = interp.effective_mass_tensor(
            np.asarray(edata["cbm_kfrac"], dtype=np.float64),
            int(n_occ),
            dims=per_axes,
            dk_cart=float(dk_cart),
            check_convergence=True,
        )
    if edata["vbm_kfrac"] is not None:
        mh_tensor = interp.effective_mass_tensor(
            np.asarray(edata["vbm_kfrac"], dtype=np.float64),
            int(n_occ) - 1,
            dims=per_axes,
            dk_cart=float(dk_cart),
            check_convergence=True,
        )

    conv_ok = all(t["converged"] for t in (me_tensor, mh_tensor) if t is not None)
    st = PropertyStatus(
        execution="computed",
        integration="converged" if conv_ok else "not_converged",
        operator_quality="computed",
        reference_validation="unsupported",
        notes=["signed_effective_mass_convention: m_e > 0 (conduction), m_h < 0 (valence)"],
    )
    return build_property_payload(
        property_name="effective_mass",
        category="electronic",
        status=st,
        data={
            "electronic_phase": phase,
            "vbm_kfrac": edata["vbm_kfrac"],
            "cbm_kfrac": edata["cbm_kfrac"],
            "m_e_over_m0": me_tensor["m_over_m0"] if me_tensor is not None else None,
            "m_h_over_m0": mh_tensor["m_over_m0"] if mh_tensor is not None else None,
            "electron_tensor": me_tensor,
            "hole_tensor": mh_tensor,
            "converged": conv_ok,
        },
        units={"m_e_over_m0": "m0", "m_h_over_m0": "m0", "hessian_eV_A2": "eV*A^2"},
    )


def compute_fermi_surface_and_velocity(
    model: WannierModel,
    *,
    fermi_energy_eV: Optional[float] = None,
    kmesh: Optional[Sequence[int]] = None,
    window_eV: float = 0.1,
    spin_factor: Optional[float] = None,
) -> dict[str, Any]:
    """Compute Fermi-surface k-points, weights, Fermi velocity statistics, and DOS(E_F)."""
    ef = _resolve_fermi(model, fermi_energy_eV)
    if ef is None:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["missing fermi_energy_eV (never silently defaulted to 0.0)"],
        )
        return build_property_payload(property_name="fermi_surface", category="electronic", status=st, data=None)
    if not np.isfinite(window_eV) or window_eV <= 0:
        raise AWError(ERR_INPUT_INVALID, f"window_eV must be positive, got {window_eV}")

    spin_fac, notes = _infer_spin_factor(model, spin_factor)
    mesh1 = _validate_kmesh(model, kmesh, base_1d=200, base_2d=36, base_3d=14)
    mesh2 = _refine_kmesh(model, mesh1)

    interp = WannierInterpolator(model)
    k1 = _build_kgrid(mesh1)
    k2 = _build_kgrid(mesh2)
    E1, vel1 = interp.eval_E_vel_batch(k1)
    E2, vel2 = interp.eval_E_vel_batch(k2)

    sigma = max(0.5 * float(window_eV), 0.02)

    def _stats(E_arr: np.ndarray, vel_arr: np.ndarray) -> tuple[float, float, float, float]:
        w = np.exp(-0.5 * ((E_arr - ef) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))
        dos_cell = float(spin_fac * np.mean(np.sum(w, axis=1)))
        v_speed = np.linalg.norm(vel_arr, axis=2)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-18:
            return dos_cell, 0.0, 0.0, 0.0
        v_mean = float(np.sum(w * v_speed) / w_sum)
        v_rms = float(np.sqrt(np.sum(w * (v_speed ** 2)) / w_sum))
        v_max = float(np.max(v_speed[np.abs(E_arr - ef) <= window_eV])) if np.any(np.abs(E_arr - ef) <= window_eV) else v_mean
        return dos_cell, v_mean, v_rms, v_max

    dos1, _, vrms1, _ = _stats(E1, vel1)
    dos2, vmean2, vrms2, vmax2 = _stats(E2, vel2)

    # Identify Fermi-crossing bands and points within window_eV
    crossing_bands = [int(b) for b in range(model.num_wann) if float(np.min(E2[:, b])) <= ef <= float(np.max(E2[:, b]))]
    mask = np.abs(E2 - ef) <= window_eV
    ik_idx, ib_idx = np.where(mask)
    w_pts = np.exp(-0.5 * ((E2[ik_idx, ib_idx] - ef) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))
    fs_points = [
        {
            "k_frac": k2[ik].tolist(),
            "band": int(ib),
            "energy_eV": float(E2[ik, ib]),
            "velocity_eV_A": vel2[ik, ib].tolist(),
            "speed_eV_A": float(np.linalg.norm(vel2[ik, ib])),
            "weight": float(wt),
        }
        for ik, ib, wt in zip(ik_idx[:2000], ib_idx[:2000], w_pts[:2000])
    ]

    v_si_factor = 1e-10 / HBAR_EV_S
    rel_dos = abs(dos2 - dos1) / max(abs(dos2), 1e-12) if dos2 > 1e-12 else 0.0
    rel_v = abs(vrms2 - vrms1) / max(abs(vrms2), 1e-12) if vrms2 > 1e-12 else 0.0
    conv = (rel_dos < 0.05) and (rel_v < 0.05)

    measure = model.cell_measure
    norm_unit, norm_scope = _norm_unit_for_dim(model.dimension)
    st = PropertyStatus(
        execution="computed",
        integration="converged" if conv else "not_converged",
        operator_quality="computed",
        reference_validation="unsupported",
        notes=notes + [f"normalization={norm_scope}"],
    )
    return build_property_payload(
        property_name="fermi_surface",
        category="electronic",
        status=st,
        data={
            "fermi_energy_eV": ef,
            "window_eV": float(window_eV),
            "is_metallic": len(crossing_bands) > 0,
            "fermi_crossing_bands": crossing_bands,
            "dos_at_ef_per_cell": dos2,
            "dos_at_ef_normalized": dos2 / measure,
            "v_F_mean_eV_A": vmean2,
            "v_F_rms_eV_A": vrms2,
            "v_F_max_eV_A": vmax2,
            "v_F_mean_m_s": vmean2 * v_si_factor,
            "v_F_rms_m_s": vrms2 * v_si_factor,
            "num_points_in_window": int(len(ik_idx)),
            "fermi_surface_points": fs_points,
            "kmesh_coarse": list(mesh1),
            "kmesh_fine": list(mesh2),
            "mesh_rel_diff_dos": rel_dos,
            "mesh_rel_diff_vrms": rel_v,
            "converged": conv,
        },
        units={
            "dos_at_ef_per_cell": "states/(eV*cell)",
            "dos_at_ef_normalized": norm_unit,
            "v_F_mean_eV_A": "eV*A",
            "v_F_rms_eV_A": "eV*A",
            "v_F_mean_m_s": "m/s",
            "v_F_rms_m_s": "m/s",
        },
    )


def _count_periodic_pockets(mask_flat: np.ndarray, grid_shape: tuple[int, ...]) -> int:
    """Count connected components on a periodic 1D/2D/3D boolean grid."""
    arr = mask_flat.reshape(grid_shape)
    if not np.any(arr):
        return 0
    if np.all(arr):
        return 1
    visited = np.zeros_like(arr, dtype=bool)
    nd = len(grid_shape)
    offsets = []
    for ax in range(nd):
        for s in (-1, 1):
            step = [0] * nd
            step[ax] = s
            offsets.append(tuple(step))

    count = 0
    it = np.ndindex(*grid_shape)
    for start in it:
        if arr[start] and not visited[start]:
            count += 1
            q: deque[tuple[int, ...]] = deque([start])
            visited[start] = True
            while q:
                cur = q.popleft()
                for off in offsets:
                    nxt = tuple((cur[a] + off[a]) % grid_shape[a] for a in range(nd))
                    if arr[nxt] and not visited[nxt]:
                        visited[nxt] = True
                        q.append(nxt)
    return count


def compute_vhs_and_lifshitz(
    model: WannierModel,
    *,
    kmesh: Optional[Sequence[int]] = None,
    mu_grid: Optional[np.ndarray] = None,
    grad_tol: float = 0.05,
    temperature_K: float = 50.0,
    spin_factor: Optional[float] = None,
) -> dict[str, Any]:
    """Locate Van Hove singularities (saddle points / band extrema + DOS peaks) and Lifshitz transitions across mu."""
    if not np.isfinite(grad_tol) or grad_tol <= 0:
        raise AWError(ERR_INPUT_INVALID, f"grad_tol must be positive, got {grad_tol}")
    if not np.isfinite(temperature_K) or temperature_K <= 0:
        raise AWError(ERR_INPUT_INVALID, f"temperature_K must be positive, got {temperature_K}")

    spin_fac, notes = _infer_spin_factor(model, spin_factor)
    mesh = _validate_kmesh(model, kmesh, base_1d=120, base_2d=28, base_3d=12)
    per_axes = model.periodic_axis_indices
    per_shape = tuple(mesh[ax] for ax in per_axes)

    interp = WannierInterpolator(model)
    kgrid = _build_kgrid(mesh)
    E, vel = interp.eval_E_vel_batch(kgrid)
    v_per = vel[:, :, per_axes]
    speed = np.linalg.norm(v_per, axis=2)  # (nk, nw)

    B_inv = np.linalg.inv(model.rlat_rows)

    def _band_hessian(k0: np.ndarray, b: int, h: float = 0.005) -> np.ndarray:
        nd = len(per_axes)
        hess = np.zeros((nd, nd), dtype=np.float64)
        for i, ax_i in enumerate(per_axes):
            dc = np.zeros(3, dtype=np.float64)
            dc[ax_i] = h
            kp = k0 + dc @ B_inv
            km = k0 - dc @ B_inv
            _, vp = interp.eval_E_vel_batch(np.stack([kp, km]))
            for j, ax_j in enumerate(per_axes):
                hess[i, j] = (vp[0, b, ax_j] - vp[1, b, ax_j]) / (2.0 * h)
        return 0.5 * (hess + hess.T)

    # Seed critical points from lowest-speed points on mesh (plus TRIMs)
    critical_points: list[dict[str, Any]] = []
    for b in range(model.num_wann):
        sp_b = speed[:, b].reshape(per_shape)
        # Local minima on periodic grid
        is_loc_min = np.ones(per_shape, dtype=bool)
        for ax in range(len(per_axes)):
            is_loc_min &= (sp_b <= np.roll(sp_b, 1, axis=ax) + 1e-12) & (sp_b <= np.roll(sp_b, -1, axis=ax) + 1e-12)
        cand_flat = np.where(is_loc_min.ravel())[0]
        # Keep up to 16 best candidates per band
        cand_flat = cand_flat[np.argsort(speed[cand_flat, b])[:16]]

        found_ks: list[np.ndarray] = []
        for idx_c in cand_flat:
            k_seed = kgrid[idx_c]
            x0 = np.array([k_seed[ax] for ax in per_axes], dtype=np.float64)

            def _grad2(x_sub: np.ndarray) -> float:
                kf = np.zeros(3, dtype=np.float64)
                for ii, ax in enumerate(per_axes):
                    kf[ax] = x_sub[ii]
                _, vk = interp.eval_E_vel_batch(kf[None, :])
                return float(np.sum(vk[0, b, per_axes] ** 2))

            res = minimize(_grad2, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-12, "maxiter": 250})
            k_ref = np.zeros(3, dtype=np.float64)
            for ii, ax in enumerate(per_axes):
                k_ref[ax] = float(res.x[ii]) % 1.0
            e_ref_arr, v_ref_arr = interp.eval_E_vel_batch(k_ref[None, :])
            v_norm = float(np.linalg.norm(v_ref_arr[0, b, per_axes]))
            if v_norm > grad_tol:
                continue
            if any(np.linalg.norm(((k_ref - prev + 0.5) % 1.0) - 0.5) < 1e-2 for prev in found_ks):
                continue
            found_ks.append(k_ref)

            hess = _band_hessian(k_ref, b)
            heigs = np.linalg.eigvalsh(hess)
            n_pos = int(np.sum(heigs > 1e-4))
            n_neg = int(np.sum(heigs < -1e-4))
            if n_pos > 0 and n_neg > 0:
                cp_type = "saddle_point"
            elif n_pos > 0 and n_neg == 0:
                cp_type = "local_minimum"
            elif n_neg > 0 and n_pos == 0:
                cp_type = "local_maximum"
            else:
                cp_type = "degenerate_or_flat"

            critical_points.append(
                {
                    "band": int(b),
                    "k_frac": k_ref.tolist(),
                    "energy_eV": float(e_ref_arr[0, b]),
                    "grad_norm_eV_A": v_norm,
                    "hessian_eigenvalues_eV_A2": heigs.tolist(),
                    "kind": cp_type,
                }
            )

    saddle_energies = [cp["energy_eV"] for cp in critical_points if cp["kind"] == "saddle_point"]

    # Lifshitz transition scan across mu_grid
    if mu_grid is None:
        mu_arr = np.linspace(float(np.min(E)) - 0.1, float(np.max(E)) + 0.1, 81, dtype=np.float64)
    else:
        mu_arr = np.asarray(mu_grid, dtype=np.float64).ravel()
        if len(mu_arr) < 2:
            raise AWError(ERR_INPUT_INVALID, "mu_grid must have >= 2 points")

    sigma_dos = max(0.02, 2.0 * KB_EV_PER_K * float(temperature_K))
    dos_mu = np.array(
        [
            float(spin_fac * np.mean(np.sum(_broadening_kernel(mu - E, sigma_dos, "gaussian"), axis=1)))
            for mu in mu_arr
        ],
        dtype=np.float64,
    )

    pocket_series: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    prev_counts: Optional[list[tuple[int, int]]] = None
    for idx_m, mu in enumerate(mu_arr):
        band_counts: list[tuple[int, int]] = []
        for b in range(model.num_wann):
            occ_m = E[:, b] <= mu
            n_occ_p = _count_periodic_pockets(occ_m, per_shape)
            n_unocc_p = _count_periodic_pockets(~occ_m, per_shape)
            band_counts.append((n_occ_p, n_unocc_p))
        total_pockets = sum(n_o + n_u for n_o, n_u in band_counts)
        pocket_series.append({"mu_eV": float(mu), "dos_per_cell": float(dos_mu[idx_m]), "band_pockets": band_counts, "total_topological_components": total_pockets})
        if prev_counts is not None:
            for b, (c_prev, c_cur) in enumerate(zip(prev_counts, band_counts)):
                if c_prev != c_cur:
                    transitions.append(
                        {
                            "mu_eV": float(0.5 * (mu_arr[idx_m - 1] + mu)),
                            "band": int(b),
                            "pockets_before": list(c_prev),
                            "pockets_after": list(c_cur),
                        }
                    )
        prev_counts = band_counts

    st = PropertyStatus(
        execution="computed",
        integration="approximate",
        operator_quality="computed",
        reference_validation="unsupported",
        notes=notes + [f"vhs_critical_points={len(critical_points)}", f"saddle_points={len(saddle_energies)}"],
    )
    return build_property_payload(
        property_name="vhs_lifshitz",
        category="electronic",
        status=st,
        data={
            "critical_points": critical_points,
            "saddle_energies_eV": sorted(saddle_energies),
            "mu_grid_eV": mu_arr,
            "dos_on_mu_grid": dos_mu,
            "pocket_scan": pocket_series,
            "lifshitz_transitions": transitions,
            "kmesh": list(mesh),
        },
        units={"energy_eV": "eV", "mu_grid_eV": "eV", "dos_on_mu_grid": "states/(eV*cell)"},
    )


def compute_band_unfolding(
    model: WannierModel,
    *,
    supercell_matrix: np.ndarray,
    k_prim_fracs: np.ndarray,
    orbital_prim_map: Optional[Sequence[int]] = None,
    atom_prim_positions: Optional[np.ndarray] = None,
    cell_shifts_prim: Optional[np.ndarray] = None,
    energies: Optional[np.ndarray] = None,
    sigma: float = 0.05,
    n_energies: int = 401,
) -> dict[str, Any]:
    """Rigorous supercell-to-primitive band unfolding using exact Bloch phases and S-metric projection."""
    M = np.asarray(supercell_matrix, dtype=np.float64).reshape(3, 3)
    M_int = np.rint(M).astype(np.int64)
    if not np.allclose(M, M_int, atol=1e-8):
        raise AWError(ERR_INPUT_INVALID, "supercell_matrix must be an integer 3x3 matrix")
    det_m = int(round(abs(float(np.linalg.det(M_int)))))
    if det_m < 1:
        raise AWError(ERR_INPUT_INVALID, f"supercell_matrix is singular (det={det_m})")

    k_prim = np.atleast_2d(np.asarray(k_prim_fracs, dtype=np.float64))
    if k_prim.ndim != 2 or k_prim.shape[1] != 3 or len(k_prim) == 0:
        raise AWError(ERR_INPUT_INVALID, f"k_prim_fracs must have shape (nk, 3), got {k_prim.shape}")
    if not np.isfinite(sigma) or sigma <= 0:
        raise AWError(ERR_INPUT_INVALID, f"sigma must be positive, got {sigma}")

    nw = model.num_wann
    A_sc = model.lattice
    A_prim = A_sc @ np.linalg.inv(M_int.astype(np.float64))
    B_prim = 2.0 * np.pi * np.linalg.inv(A_prim).T

    # Determine orbital primitive mapping and primitive fractional coordinates
    pos_cart: Optional[np.ndarray] = None
    if atom_prim_positions is not None:
        pos = np.asarray(atom_prim_positions, dtype=np.float64)
        if pos.shape == (nw, 3) and nw != 3:
            pos = pos.T
        if pos.shape != (3, nw):
            raise AWError(ERR_INPUT_INVALID, f"atom_prim_positions shape {pos.shape} != (3, {nw})")
        pos_cart = pos
    elif model.centres_cart is not None:
        pos_cart = model.centres_cart

    if cell_shifts_prim is not None:
        r_prim_coords = np.asarray(cell_shifts_prim, dtype=np.float64)
        if r_prim_coords.shape != (nw, 3):
            raise AWError(ERR_INPUT_INVALID, f"cell_shifts_prim shape {r_prim_coords.shape} != ({nw}, 3)")
    elif pos_cart is not None:
        r_prim_coords = np.linalg.solve(A_prim, pos_cart).T  # (nw, 3) fractional in primitive cell
    else:
        raise AWError(
            ERR_INPUT_INVALID,
            "Band unfolding requires orbital positions (`atom_prim_positions` or `model.centres_cart`) or `cell_shifts_prim`",
        )

    if orbital_prim_map is not None:
        orb_map = np.asarray(list(orbital_prim_map), dtype=np.int64)
        if orb_map.shape != (nw,):
            raise AWError(ERR_INPUT_INVALID, f"orbital_prim_map length {len(orb_map)} != {nw}")
        n_prim = int(np.max(orb_map)) + 1
        if np.min(orb_map) < 0:
            raise AWError(ERR_INPUT_INVALID, "orbital_prim_map indices must be non-negative")
    else:
        # Infer orbital_prim_map by clustering primitive fractional coordinates mod 1
        if nw % det_m != 0:
            raise AWError(
                ERR_INPUT_INVALID,
                f"Cannot infer orbital_prim_map when nw={nw} is not divisible by det(M)={det_m}; pass orbital_prim_map explicitly",
            )
        f_mod = np.mod(r_prim_coords, 1.0)
        reps: list[np.ndarray] = []
        orb_map = np.empty(nw, dtype=np.int64)
        for i in range(nw):
            matched = -1
            for r_id, rep in enumerate(reps):
                diff = ((f_mod[i] - rep + 0.5) % 1.0) - 0.5
                if np.linalg.norm(diff) < 1e-3:
                    matched = r_id
                    break
            if matched < 0:
                matched = len(reps)
                reps.append(f_mod[i])
            orb_map[i] = matched
        n_prim = len(reps)

    # Folded supercell fractional k-points: K_SC = (M^T @ k_prim) mod 1
    K_sc = np.mod(k_prim @ M_int.astype(np.float64), 1.0)
    interp = WannierInterpolator(model)
    E_sc, C_sc = interp.solve_k(K_sc, return_vectors=True)
    S_sc = interp.bloch_S(K_sc) if model.S_R is not None else None

    nk = len(k_prim)
    weights = np.zeros((nk, nw), dtype=np.float64)
    inv_sqrt_nc = 1.0 / math.sqrt(float(det_m))

    for ik in range(nk):
        kp = k_prim[ik]
        P = np.zeros((nw, n_prim), dtype=np.complex128)
        phases = np.exp(2j * np.pi * (r_prim_coords @ kp)) * inv_sqrt_nc
        for i_orb in range(nw):
            P[i_orb, orb_map[i_orb]] = phases[i_orb]

        Ck = C_sc[ik]
        if S_sc is None:
            S_prim = P.conj().T @ P
            ov = P.conj().T @ Ck  # (n_prim, nw)
            # If orbitals are uniformly distributed (S_prim == I), this is sum_alpha |<phi_alpha|psi_n>|^2
            if np.allclose(S_prim, np.eye(n_prim), atol=1e-10):
                weights[ik] = np.sum(np.abs(ov) ** 2, axis=0)
            else:
                sol = np.linalg.solve(0.5 * (S_prim + S_prim.conj().T), ov)
                weights[ik] = np.real(np.sum(ov.conj() * sol, axis=0))
        else:
            Sk = S_sc[ik]
            SC = Sk @ Ck
            SP = Sk @ P
            S_prim = 0.5 * (P.conj().T @ SP + (P.conj().T @ SP).conj().T)
            ov = P.conj().T @ SC  # (n_prim, nw)
            sol = np.linalg.solve(S_prim, ov)
            weights[ik] = np.real(np.sum(ov.conj() * sol, axis=0))

    # Spectral function A(k_prim, E)
    if energies is None:
        emin = float(np.min(E_sc)) - 4.0 * float(sigma)
        emax = float(np.max(E_sc)) + 4.0 * float(sigma)
        e_grid = np.linspace(emin, emax, int(n_energies), dtype=np.float64)
    else:
        e_grid = np.asarray(energies, dtype=np.float64).ravel()

    spectral = np.zeros((nk, len(e_grid)), dtype=np.float64)
    for ik in range(nk):
        ker = _broadening_kernel(e_grid[:, None] - E_sc[ik][None, :], float(sigma), "gaussian")
        spectral[ik] = ker @ weights[ik]

    # Primitive k-path Cartesian distance
    k_cart = k_prim @ B_prim.T
    diffs = np.linalg.norm(np.diff(k_cart, axis=0), axis=1) if nk > 1 else np.array([], dtype=np.float64)
    s_dist = np.concatenate([[0.0], np.cumsum(diffs)])

    st = PropertyStatus(
        execution="computed",
        integration="unsupported",
        operator_quality="computed",
        reference_validation="unsupported",
        notes=[f"supercell_det={det_m}", f"n_prim_orbitals={n_prim}", f"s_metric={model.S_R is not None}"],
    )
    return build_property_payload(
        property_name="band_unfolding",
        category="electronic",
        status=st,
        data={
            "k_prim_fracs": k_prim,
            "k_sc_fracs": K_sc,
            "s_dist_invA": s_dist,
            "supercell_energies_eV": E_sc,
            "unfolding_weights": weights,
            "energies_eV": e_grid,
            "spectral_function": spectral,
            "n_prim_orbitals": n_prim,
            "supercell_volume_ratio": det_m,
            "weight_sum_per_k": np.sum(weights, axis=1),
        },
        units={"supercell_energies_eV": "eV", "energies_eV": "eV", "spectral_function": "1/eV", "s_dist_invA": "1/Angstrom"},
    )


def compute_ipr(
    model: WannierModel,
    *,
    k_fracs: Optional[np.ndarray] = None,
    basis: str = "atom",
    groups: Optional[Mapping[str, Sequence[int] | ProjectedOperatorRecord]] = None,
    convention: str = "mulliken",
) -> dict[str, Any]:
    """Compute Inverse Participation Ratio IPR = sum_g p_{nk,g}^2 and participation number 1/IPR."""
    if basis not in ("atom", "orbital", "orbital_shell", "custom"):
        raise AWError(ERR_INPUT_INVALID, f"Unsupported IPR basis {basis!r}; expected 'atom', 'orbital', 'orbital_shell', or 'custom'")

    interp = WannierInterpolator(model)
    if k_fracs is None:
        path = generate_high_symmetry_kpath(model, points_per_segment=20)
        kfs = path["k_fracs"]
    else:
        kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        if kfs.ndim != 2 or kfs.shape[1] != 3 or len(kfs) == 0:
            raise AWError(ERR_INPUT_INVALID, f"k_fracs must have shape (nk, 3), got {kfs.shape}")

    E, C = interp.solve_k(kfs, return_vectors=True)
    if basis == "orbital" and groups is None:
        groups_use: Optional[Mapping[str, Sequence[int] | ProjectedOperatorRecord]] = {
            f"orb:{i}": [i] for i in range(model.num_wann)
        }
    else:
        groups_use = groups

    weights, conv_used, notes, op_qual = _project_weights(
        model,
        interp,
        kfs,
        C,
        groups_use,
        convention,
        basis_fallback=("orbital_shell" if basis == "orbital_shell" else "atom"),
    )
    w_stack = np.stack([weights[k] for k in weights], axis=-1)  # (nk, nw, ng)
    ipr = np.sum(w_stack ** 2, axis=-1)
    pr = 1.0 / np.maximum(ipr, 1e-15)

    st = PropertyStatus(
        execution="computed",
        integration="unsupported",
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes + [f"basis={basis}", f"convention={conv_used}"],
    )
    return build_property_payload(
        property_name="ipr",
        category="electronic",
        status=st,
        data={
            "k_fracs": kfs,
            "energies_eV": E,
            "ipr": ipr,
            "participation_number": pr,
            "mean_ipr": float(np.mean(ipr)),
            "max_ipr": float(np.max(ipr)),
            "min_ipr": float(np.min(ipr)),
            "n_groups": len(weights),
            "group_names": list(weights.keys()),
            "basis": basis,
            "convention": conv_used,
        },
        units={"energies_eV": "eV", "ipr": "dimensionless", "participation_number": "groups"},
    )


def register_properties(registry: PropertyRegistry) -> None:
    """Register all P1 electronic structure calculators."""
    specs = [
        PropertySpec(
            name="bands",
            category="electronic",
            calculator=compute_bands,
            supported_dimensions=(0, 1, 2, 3),
            assumptions=("independent_particle_bloch_bands",),
            description="Electronic band dispersion along auto high-symmetry k-path or custom k-points.",
        ),
        PropertySpec(
            name="dos",
            category="electronic",
            calculator=compute_dos,
            supported_dimensions=(0, 1, 2, 3),
            assumptions=("smeared_brillouin_zone_dos",),
            description="Density of states (DOS) and integrated DOS (IDOS) with 2D/3D normalization and mesh convergence.",
        ),
        PropertySpec(
            name="pdos_fat_bands",
            category="electronic",
            calculator=compute_pdos_and_fat_bands,
            optional_operators=("S_R", "extra_operators_R"),
            supported_dimensions=(0, 1, 2, 3),
            assumptions=("explicit_mulliken_or_lowdin_nonorthogonal_projection",),
            description="Projected DOS and fat-band weights supporting Mulliken and Lowdin conventions.",
        ),
        PropertySpec(
            name="fermi_and_carriers",
            category="electronic",
            calculator=solve_fermi_and_carriers,
            supported_dimensions=(0, 1, 2, 3),
            assumptions=("fermi_dirac_equilibrium", "rigid_band_chemical_potential"),
            description="Solve Fermi energy from electron count or compute electron/hole carrier concentrations.",
        ),
        PropertySpec(
            name="band_edges_and_gaps",
            category="electronic",
            calculator=compute_band_edges_and_gaps,
            requires_fermi=True,
            supported_dimensions=(0, 1, 2, 3),
            assumptions=("continuous_local_extremum_refinement",),
            description="Direct/indirect band gaps and refined VBM/CBM coordinates.",
        ),
        PropertySpec(
            name="effective_mass",
            category="electronic",
            calculator=compute_effective_mass,
            requires_fermi=True,
            supported_dimensions=(1, 2, 3),
            assumptions=("parabolic_band_edge_curvature",),
            description="Signed anisotropic effective mass tensors at VBM and CBM with step convergence.",
        ),
        PropertySpec(
            name="fermi_surface",
            category="electronic",
            calculator=compute_fermi_surface_and_velocity,
            requires_fermi=True,
            supported_dimensions=(1, 2, 3),
            assumptions=("gaussian_smeared_fermi_surface",),
            description="Fermi-surface k-points, Fermi velocity statistics, and DOS(E_F).",
        ),
        PropertySpec(
            name="vhs_lifshitz",
            category="electronic",
            calculator=compute_vhs_and_lifshitz,
            supported_dimensions=(1, 2, 3),
            assumptions=("hessian_critical_point_classification", "periodic_grid_pocket_topology"),
            description="Van Hove singularity search and Lifshitz transition scan across chemical potential.",
        ),
        PropertySpec(
            name="band_unfolding",
            category="electronic",
            calculator=compute_band_unfolding,
            optional_operators=("S_R",),
            supported_dimensions=(1, 2, 3),
            assumptions=("bloch_phase_primitive_projection",),
            description="Supercell-to-primitive band unfolding weights and spectral function A(k, E).",
        ),
        PropertySpec(
            name="ipr",
            category="electronic",
            calculator=compute_ipr,
            optional_operators=("S_R", "extra_operators_R"),
            supported_dimensions=(0, 1, 2, 3),
            assumptions=("basis_partition_localization_measure",),
            description="Inverse Participation Ratio (IPR) and participation number per band and k-point.",
        ),
    ]
    for spec in specs:
        registry.register(spec)
