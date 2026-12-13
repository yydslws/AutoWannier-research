"""Spin and orbital magnetism property calculators (spin bands/DOS/texture/moments, SHC, orbital magnetization)."""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from ..constants import (
    AHC_3D_PREFACTOR,
    CONVENTIONS,
    E2_OVER_H_SI,
    HBAR2_OVER_M0,
    KB_EV_PER_K,
    MU_B_EV_PER_TESLA,
)
from ..interpolation import WannierInterpolator, generate_high_symmetry_kpath
from ..ir import AWError, ERR_INPUT_INVALID
from ..model import WannierModel
from ..status import PropertyStatus
from .registry import build_property_payload

# 1 mu_B / Angstrom^3 in SI A/m: mu_B [J/T = A*m^2] / 1e-30 [m^3/A^3]
# Exact CODATA 2018 mu_B = 9.2740100783e-24 J/T -> 9.2740100783e6 A/m
_MU_B_SI_J_PER_T = 9.2740100783e-24
_MUB_PER_A3_TO_A_PER_M = _MU_B_SI_J_PER_T * 1e30


def _default_kmesh(model: WannierModel, target_2d: int = 24, target_3d: int = 12, target_1d: int = 48) -> tuple[int, int, int]:
    dim = model.dimension
    t = target_1d if dim <= 1 else (target_2d if dim == 2 else target_3d)
    return tuple(t if p else 1 for p in model.periodic_axes)  # type: ignore[return-value]


def _normalize_kmesh(model: WannierModel, kmesh: Optional[Sequence[int]], *, default_2d: int = 24, default_3d: int = 12, default_1d: int = 48) -> tuple[int, int, int]:
    if kmesh is None:
        return _default_kmesh(model, target_2d=default_2d, target_3d=default_3d, target_1d=default_1d)
    km = [max(1, int(x)) for x in kmesh]
    if len(km) != 3:
        raise AWError(ERR_INPUT_INVALID, f"kmesh must have length 3, got {kmesh}")
    return (km[0], km[1], km[2])


def _build_kgrid(kmesh: tuple[int, int, int]) -> np.ndarray:
    gx = np.arange(kmesh[0], dtype=np.float64) / kmesh[0]
    gy = np.arange(kmesh[1], dtype=np.float64) / kmesh[1]
    gz = np.arange(kmesh[2], dtype=np.float64) / kmesh[2]
    mx, my, mz = np.meshgrid(gx, gy, gz, indexing="ij")
    return np.column_stack([mx.ravel(), my.ravel(), mz.ravel()])


def _refined_kmesh(model: WannierModel, kmesh: tuple[int, int, int], factor: float = 1.5) -> tuple[int, int, int]:
    out = []
    for ax in range(3):
        if model.periodic_axes[ax] and kmesh[ax] > 1:
            out.append(max(kmesh[ax] + 4, int(math.ceil(factor * kmesh[ax]))))
        else:
            out.append(kmesh[ax])
    return (out[0], out[1], out[2])


def _fermi_dirac(E: np.ndarray, ef: float, temperature_K: float) -> np.ndarray:
    if temperature_K <= 0.0:
        return (E < ef).astype(np.float64) + 0.5 * (np.abs(E - ef) <= 1e-12).astype(np.float64)
    kT = KB_EV_PER_K * float(temperature_K)
    x = np.clip((E - ef) / kT, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(x))


def _spin_operator_quality(model: WannierModel) -> tuple[str, list[str]]:
    if model.spin_R is None or model.spin_operator_mode == "missing":
        return "missing_operators", ["spin operator spin_R is missing"]
    if model.spin_operator_mode in ("collinear_diagonal", "approx_spin_channel"):
        return "approximate", [f"spin_operator_mode={model.spin_operator_mode!r} is approximate"]
    return "computed", []


def _eval_spin_expectation(interp: WannierInterpolator, k_fracs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (E_nk, S_exp_nk3) in hbar/2 units."""
    E_all, C_all = interp.solve_k(k_fracs, return_vectors=True)
    S_k = interp.bloch_spin(k_fracs)  # (nk, 3, nw, nw)
    # <psi_nk | S_alpha | psi_nk> = Re sum_{ij} C^*_{i,n} S_{alpha,ij} C_{j,n}
    tmp = np.einsum("kaij,kjn->kain", S_k, C_all)
    s_exp = np.real(np.einsum("kin,kain->kna", C_all.conj(), tmp))
    return E_all, s_exp


def compute_spin_bands_and_dos(
    model: WannierModel,
    *,
    k_fracs: Optional[Sequence[Sequence[float]]] = None,
    kmesh: Optional[Sequence[int]] = None,
    energies: Optional[Sequence[float]] = None,
    sigma: float = 0.05,
) -> dict[str, Any]:
    """Compute spin-projected band structure <S_x>, <S_y>, <S_z> and spin-resolved DOS."""
    op_qual, notes = _spin_operator_quality(model)
    if op_qual == "missing_operators":
        st = PropertyStatus(
            execution="computed",
            integration="unsupported",
            operator_quality="missing_operators",
            reference_validation="unsupported",
            notes=notes,
        )
        return build_property_payload(
            property_name="spin_bands_and_dos",
            category="magnetism",
            status=st,
            data={"spin_operator_mode": model.spin_operator_mode},
        )

    interp = WannierInterpolator(model)
    if k_fracs is not None:
        k_path = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        path_meta: dict[str, Any] = {"labels": None, "tick_positions": None, "s_dist": None}
    else:
        kp = generate_high_symmetry_kpath(model)
        k_path = kp["k_fracs"]
        path_meta = {"labels": kp["labels"], "tick_positions": kp["tick_positions"], "s_dist": kp["s_dist"]}

    E_path, S_path = _eval_spin_expectation(interp, k_path)

    # Spin-resolved DOS on uniform BZ k-grid
    km = _normalize_kmesh(model, kmesh, default_2d=24, default_3d=12, default_1d=64)
    k_grid = _build_kgrid(km)
    E_grid, S_grid = _eval_spin_expectation(interp, k_grid)

    sig = max(1e-4, float(sigma))
    if energies is None:
        emin = float(np.min(E_grid)) - 4.0 * sig
        emax = float(np.max(E_grid)) + 4.0 * sig
        e_axis = np.linspace(emin, emax, 201)
    else:
        e_axis = np.asarray(energies, dtype=np.float64).ravel()

    nk_g = len(k_grid)
    # Gaussian smearing: shape (ne, nk, nw)
    diff = e_axis[:, None, None] - E_grid[None, :, :]
    gauss = np.exp(-0.5 * (diff / sig) ** 2) / (math.sqrt(2.0 * math.pi) * sig * float(nk_g))
    dos_total = np.sum(gauss, axis=(1, 2))
    # Pauli spin polarization: 2 * <S_alpha> in [-1, 1] -> DOS_up = 0.5*(D + D_z), DOS_dn = 0.5*(D - D_z)
    dos_spin = np.empty((3, len(e_axis)), dtype=np.float64)
    for ax in range(3):
        dos_spin[ax] = np.sum(gauss * (2.0 * S_grid[None, :, :, ax]), axis=(1, 2))
    dos_up = 0.5 * (dos_total + dos_spin[2])
    dos_dn = 0.5 * (dos_total - dos_spin[2])

    st = PropertyStatus(
        execution="computed",
        integration="approximate",
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "spin_operator_mode": model.spin_operator_mode,
        "k_path_frac": k_path,
        "path_s_dist": path_meta["s_dist"],
        "path_labels": path_meta["labels"],
        "path_tick_positions": path_meta["tick_positions"],
        "band_energies_eV": E_path,
        "band_spin_hbar_half": S_path,
        "band_pauli_expectation": 2.0 * S_path,
        "kmesh": list(km),
        "sigma_eV": sig,
        "energies_eV": e_axis,
        "dos_total_states_per_eV_cell": dos_total,
        "dos_sx_states_per_eV_cell": dos_spin[0],
        "dos_sy_states_per_eV_cell": dos_spin[1],
        "dos_sz_states_per_eV_cell": dos_spin[2],
        "dos_up_z_states_per_eV_cell": dos_up,
        "dos_dn_z_states_per_eV_cell": dos_dn,
    }
    return build_property_payload(
        property_name="spin_bands_and_dos",
        category="magnetism",
        status=st,
        data=data,
        units={
            "band_energies_eV": "eV",
            "band_spin_hbar_half": "hbar/2",
            "band_pauli_expectation": "dimensionless (Pauli sigma)",
            "dos_total_states_per_eV_cell": "states / (eV * cell)",
        },
        conventions={"spin_unit": CONVENTIONS["spin_operator_unit"]},
        assumptions=["Gaussian-broadened single-grid DOS", "Independent-particle spin expectation values"],
    )


def compute_spin_texture(
    model: WannierModel,
    *,
    k_fracs: Optional[Sequence[Sequence[float]]] = None,
    kmesh: Optional[Sequence[int]] = None,
    band_indices: Optional[Sequence[int]] = None,
    fermi_energy_eV: Optional[float] = None,
    window_eV: float = 0.1,
) -> dict[str, Any]:
    """Compute <S_{nk}> spin texture vector field on k-path/k-points or Fermi-surface window."""
    op_qual, notes = _spin_operator_quality(model)
    if op_qual == "missing_operators":
        st = PropertyStatus(
            execution="computed",
            integration="unsupported",
            operator_quality="missing_operators",
            reference_validation="unsupported",
            notes=notes,
        )
        return build_property_payload(
            property_name="spin_texture",
            category="magnetism",
            status=st,
            data={"spin_operator_mode": model.spin_operator_mode},
        )

    interp = WannierInterpolator(model)
    fermi_filtered = False
    ef_use = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV

    if k_fracs is not None:
        k_pts = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
    else:
        km = _normalize_kmesh(model, kmesh, default_2d=20, default_3d=10, default_1d=40)
        k_pts = _build_kgrid(km)
        if ef_use is not None and fermi_energy_eV is not None:
            fermi_filtered = True

    E_all, S_all = _eval_spin_expectation(interp, k_pts)
    if band_indices is not None:
        b_idx = [int(b) for b in band_indices]
        for b in b_idx:
            if not (0 <= b < model.num_wann):
                raise AWError(ERR_INPUT_INVALID, f"band index {b} out of range 0..{model.num_wann - 1}")
    else:
        b_idx = list(range(model.num_wann))

    E_sub = E_all[:, b_idx]
    S_sub = S_all[:, b_idx, :]
    k_cart = k_pts @ model.rlat_rows

    fs_points: Optional[list[dict[str, Any]]] = None
    if fermi_filtered or (k_fracs is None and ef_use is not None):
        assert ef_use is not None
        win = max(1e-5, float(window_eV))
        mask = np.abs(E_sub - float(ef_use)) <= win
        fs_points = []
        ii, jj = np.where(mask)
        for ik, ib in zip(ii, jj):
            fs_points.append(
                {
                    "k_frac": k_pts[ik],
                    "k_cart_Ainv": k_cart[ik],
                    "band_index": b_idx[ib],
                    "energy_eV": float(E_sub[ik, ib]),
                    "spin_hbar_half": S_sub[ik, ib],
                    "pauli_vector": 2.0 * S_sub[ik, ib],
                }
            )

    st = PropertyStatus(
        execution="computed",
        integration="unsupported",
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "spin_operator_mode": model.spin_operator_mode,
        "band_indices": b_idx,
        "k_fracs": k_pts,
        "k_cart_Ainv": k_cart,
        "energies_eV": E_sub,
        "spin_vectors_hbar_half": S_sub,
        "pauli_vectors": 2.0 * S_sub,
        "fermi_energy_eV": float(ef_use) if ef_use is not None else None,
        "window_eV": float(window_eV),
        "fermi_surface_points": fs_points,
    }
    return build_property_payload(
        property_name="spin_texture",
        category="magnetism",
        status=st,
        data=data,
        units={"spin_vectors_hbar_half": "hbar/2", "pauli_vectors": "dimensionless", "energies_eV": "eV"},
        conventions={"spin_unit": CONVENTIONS["spin_operator_unit"]},
        assumptions=["Independent-particle Bloch eigenstates"],
    )


def compute_spin_magnetic_moment(
    model: WannierModel,
    *,
    fermi_energy_eV: Optional[float] = None,
    kmesh: Optional[Sequence[int]] = None,
    temperature_K: float = 0.0,
    g_factor: float = 2.0,
) -> dict[str, Any]:
    """Compute total and atom-resolved spin magnetic moments in mu_B/cell and mu_B/atom."""
    op_qual, notes = _spin_operator_quality(model)
    if op_qual == "missing_operators":
        st = PropertyStatus(
            execution="computed",
            integration="unsupported",
            operator_quality="missing_operators",
            reference_validation="unsupported",
            notes=notes,
        )
        return build_property_payload(
            property_name="spin_magnetic_moment",
            category="magnetism",
            status=st,
            data={"spin_operator_mode": model.spin_operator_mode},
        )

    ef_use = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
    if ef_use is None:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality=op_qual,
            reference_validation="unsupported",
            notes=["spin_magnetic_moment requires fermi_energy_eV (never silently defaulted to 0.0 eV)"],
        )
        return build_property_payload(property_name="spin_magnetic_moment", category="magnetism", status=st, data=None)

    interp = WannierInterpolator(model)
    km1 = _normalize_kmesh(model, kmesh, default_2d=24, default_3d=12, default_1d=48)
    atom_recs = {k: v for k, v in model.extra_operators_R.items() if v.kind == "atom" or k.startswith("atom:")}

    def _eval_moment(km: tuple[int, int, int]) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
        kfs = _build_kgrid(km)
        E_g, C_g = interp.solve_k(kfs, return_vectors=True)
        occ = _fermi_dirac(E_g, float(ef_use), temperature_K)
        S_k = interp.bloch_spin(kfs)  # (nk, 3, nw, nw)
        S_eig = np.einsum("kin,kaij,kjn->kna", C_g.conj(), S_k, C_g)
        s_vec = np.real(np.einsum("kn,kna->a", occ, S_eig)) / float(len(kfs))
        n_elec = float(np.sum(occ)) / float(len(kfs))

        atom_vecs: dict[str, np.ndarray] = {}
        if atom_recs:
            Sk_all = interp.bloch_S(kfs) if model.S_R is not None else None
            # For each atom projector P_a(k): <P_a S> = 0.5 * (P_a S^-1 S_op + S_op S^-1 P_a)
            for aname, rec in sorted(atom_recs.items()):
                Pa_k = interp.bloch_eval(rec.blocks_R, kfs, R=rec.R, deg=rec.deg, hermitize=True)
                av = np.zeros(3, dtype=np.float64)
                for ik in range(len(kfs)):
                    Ck = C_g[ik]
                    fk = occ[ik]
                    if Sk_all is None:
                        # Orthonormal Wannier basis: P_a(k) and S_alpha(k) already in Wannier space
                        Pa_eig = Ck.conj().T @ Pa_k[ik] @ Ck
                        Sk_eig = np.einsum("ni,aij,jm->anm", Ck.conj(), S_k[ik], Ck)
                        for ax in range(3):
                            prod = 0.5 * (Pa_eig @ Sk_eig[ax] + Sk_eig[ax] @ Pa_eig)
                            av[ax] += float(np.real(np.sum(fk * np.diag(prod))))
                    else:
                        # Non-orthogonal AO basis: P_a and S_alpha share S-metric -> S^-1 links them
                        S_inv = np.linalg.inv(Sk_all[ik])
                        for ax in range(3):
                            op_ao = 0.5 * (Pa_k[ik] @ S_inv @ S_k[ik, ax] + S_k[ik, ax] @ S_inv @ Pa_k[ik])
                            op_eig = Ck.conj().T @ op_ao @ Ck
                            av[ax] += float(np.real(np.sum(fk * np.diag(op_eig))))
                atom_vecs[aname] = av / float(len(kfs))
        return s_vec, atom_vecs, n_elec

    s1, _, _ = _eval_moment(km1)
    km2 = _refined_kmesh(model, km1, factor=1.5)
    s2, atoms2, n_elec2 = _eval_moment(km2)

    m1 = float(g_factor) * s1
    m2 = float(g_factor) * s2
    diff = float(np.linalg.norm(m2 - m1))
    conv = diff <= max(1e-3, 0.02 * float(np.linalg.norm(m2)))
    if not conv:
        notes.append(f"Spin moment mesh refinement diff={diff:.3e} mu_B")

    atom_moments = {
        k: {
            "spin_hbar_half": v,
            "moment_muB": float(g_factor) * v,
            "moment_magnitude_muB": float(np.linalg.norm(float(g_factor) * v)),
        }
        for k, v in atoms2.items()
    }

    st = PropertyStatus(
        execution="computed",
        integration="converged" if conv else "not_converged",
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "spin_operator_mode": model.spin_operator_mode,
        "g_factor": float(g_factor),
        "fermi_energy_eV": float(ef_use),
        "temperature_K": float(temperature_K),
        "n_occupied_electrons_cell": n_elec2,
        "spin_expectation_cell_hbar_half": s2,
        "magnetic_moment_muB_per_cell": m2,
        "magnetic_moment_magnitude_muB": float(np.linalg.norm(m2)),
        "atom_resolved_moments": atom_moments,
        "kmesh_coarse": list(km1),
        "kmesh_fine": list(km2),
        "mesh_diff_muB": diff,
    }
    return build_property_payload(
        property_name="spin_magnetic_moment",
        category="magnetism",
        status=st,
        data=data,
        units={"magnetic_moment_muB_per_cell": "mu_B/cell", "spin_expectation_cell_hbar_half": "hbar/2"},
        conventions={"spin_moment_sign": "M_spin = g_factor * <S> [mu_B/cell] (spin-up = +g/2 = +1 mu_B)"},
        assumptions=[
            "Spin-only magnetic moment (orbital moment computed separately by orbital_magnetization)",
            f"g_factor={g_factor}",
        ],
    )


def compute_spin_berry_and_shc(
    model: WannierModel,
    *,
    fermi_energy_eV: Optional[float] = None,
    kmesh: Optional[Sequence[int]] = None,
    spin_dir: int = 2,
    alpha: int = 0,
    beta: int = 1,
    temperature_K: float = 0.0,
    deg_tol: float = 1e-5,
    eta: float = 1e-4,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Compute Spin Berry curvature Omega^gamma_{alpha,beta}(k) and Spin Hall conductivity sigma^gamma_{alpha,beta}."""
    if model.dimension not in (2, 3):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"SHC requires 2D or 3D model (got dimension={model.dimension})"],
        )
        return build_property_payload(property_name="spin_berry_and_shc", category="magnetism", status=st, data=None)

    for idx_val, nm in ((spin_dir, "spin_dir"), (alpha, "alpha"), (beta, "beta")):
        if int(idx_val) not in (0, 1, 2):
            raise AWError(ERR_INPUT_INVALID, f"{nm} must be 0, 1, or 2, got {idx_val}")

    op_qual, notes = _spin_operator_quality(model)
    if op_qual == "missing_operators":
        st = PropertyStatus(
            execution="computed",
            integration="unsupported",
            operator_quality="missing_operators",
            reference_validation="unsupported",
            notes=notes,
        )
        return build_property_payload(
            property_name="spin_berry_and_shc",
            category="magnetism",
            status=st,
            data={"spin_operator_mode": model.spin_operator_mode},
        )

    ef_use = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
    if ef_use is None:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality=op_qual,
            reference_validation="unsupported",
            notes=["spin_berry_and_shc requires fermi_energy_eV (never silently defaulted to 0.0 eV)"],
        )
        return build_property_payload(property_name="spin_berry_and_shc", category="magnetism", status=st, data=None)

    interp = WannierInterpolator(model)
    km1 = _normalize_kmesh(model, kmesh, default_2d=24, default_3d=12)
    sd = int(spin_dir)
    ax_a, ax_b = int(alpha), int(beta)

    def _eval_shc(km: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, float]:
        kfs = _build_kgrid(km)
        nk = len(kfs)
        E_all, C_all = interp.solve_k(kfs, return_vectors=True)
        occ = _fermi_dirac(E_all, float(ef_use), temperature_K)
        dHa = interp.bloch_dH(kfs, ax_a)
        dHb = interp.bloch_dH(kfs, ax_b)
        dSa = interp.bloch_dS(kfs, ax_a) if model.S_R is not None else None
        dSb = interp.bloch_dS(kfs, ax_b) if model.S_R is not None else None
        S_k = interp.bloch_spin(kfs)[:, sd]  # (nk, nw, nw) in hbar/2 units

        omega_s = np.zeros(nk, dtype=np.float64)
        for ik in range(nk):
            E = E_all[ik]
            C = C_all[ik]
            va = C.conj().T @ dHa[ik] @ C
            vb = C.conj().T @ dHb[ik] @ C
            if dSa is not None and dSb is not None:
                E_avg = 0.5 * (E[:, None] + E[None, :])
                va = va - E_avg * (C.conj().T @ dSa[ik] @ C)
                vb = vb - E_avg * (C.conj().T @ dSb[ik] @ C)
            va = 0.5 * (va + va.conj().T)
            vb = 0.5 * (vb + vb.conj().T)
            sg = C.conj().T @ S_k[ik] @ C
            sg = 0.5 * (sg + sg.conj().T)
            J_a = 0.5 * (sg @ va + va @ sg)

            clusters = interp.cluster_degenerate_bands(E, deg_tol=deg_tol)
            diff_cl = clusters[:, None] != clusters[None, :]
            dE = E[:, None] - E[None, :]
            denom = dE * dE + eta * eta
            inv_denom = np.where(diff_cl & (denom > 0.0), 1.0 / denom, 0.0)
            # Band-resolved Omega^gamma_{n,ab} = -2 Im sum_{m != n} J_{nm} v_{mn} / ((E_n - E_m)^2 + eta^2)
            om_band = -2.0 * np.imag(np.sum(J_a * vb.T * inv_denom, axis=1))
            omega_s[ik] = float(np.sum(occ[ik] * om_band))

        om_mean = float(np.mean(omega_s))
        if model.dimension == 2:
            shc_val = -(2.0 * math.pi / model.cell_measure) * om_mean
        else:
            shc_val = -(AHC_3D_PREFACTOR / model.cell_volume) * om_mean
        return kfs, omega_s, shc_val

    kfs1, om_grid1, shc1 = _eval_shc(km1)
    if check_convergence:
        km2 = _refined_kmesh(model, km1, factor=1.5)
        kfs2, om_grid2, shc2 = _eval_shc(km2)
        diff = abs(shc2 - shc1)
        abs_tol = 1e-3 if model.dimension == 2 else 1.0
        tol = max(abs_tol, 0.05 * abs(shc2))
        conv = diff <= tol
        int_status = "converged" if conv else "not_converged"
        if not conv:
            notes.append(f"SHC mesh refinement diff={diff:.3e} > tol={tol:.3e}")
        shc_use, om_use, kfs_use = shc2, om_grid2, kfs2
    else:
        km2 = None
        diff = None
        int_status = "approximate"
        shc_use, om_use, kfs_use = shc1, om_grid1, kfs1

    unit_primary = "(hbar/e) e^2/h" if model.dimension == 2 else "(hbar/e) S/cm"
    st = PropertyStatus(
        execution="computed",
        integration=int_status,
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data: dict[str, Any] = {
        "dimension": model.dimension,
        "spin_dir": sd,
        "alpha": ax_a,
        "beta": ax_b,
        "spin_operator_mode": model.spin_operator_mode,
        "fermi_energy_eV": float(ef_use),
        "temperature_K": float(temperature_K),
        "shc": float(shc_use),
        "unit": unit_primary,
        "bz_mean_spin_berry_A2": float(np.mean(om_use)),
        "spin_berry_k_fracs": kfs_use,
        "spin_berry_curvature_A2": om_use,
        "kmesh_coarse": list(km1),
        "kmesh_fine": list(km2) if km2 is not None else None,
        "mesh_diff": diff,
    }
    if model.dimension == 2:
        data["shc_e_over_4pi"] = float(2.0 * shc_use)
        data["shc_hbar_over_e_S"] = float(shc_use * E2_OVER_H_SI)
    else:
        data["shc_hbar_over_e_S_per_m"] = float(shc_use * 100.0)

    return build_property_payload(
        property_name="spin_berry_and_shc",
        category="magnetism",
        status=st,
        data=data,
        units={
            "shc": unit_primary,
            "spin_berry_curvature_A2": "Angstrom^2 (spin in hbar/2 units)",
            "shc_e_over_4pi": "e/(4*pi) (2D)",
            "shc_hbar_over_e_S": "(hbar/e) S (2D)",
        },
        conventions={
            "spin_current_operator": "J^gamma_alpha = 0.5 * {S_gamma, v_alpha} with S_gamma = (hbar/2) * sigma_gamma",
            "kubo_spin_berry": "Omega^gamma_{n,ab} = -2 Im sum_{m!=n} J^gamma_{a,nm} v_{b,mn} / ((E_n - E_m)^2 + eta^2)",
            "shc_sign": "sigma^gamma_{ab} = -(e^2/hbar) * int d^dk/(2pi)^d sum_n f_n Omega^gamma_{n,ab} * (hbar/e)",
        },
        assumptions=["Intrinsic Kubo spin Hall conductivity with constant broadening eta"],
    )


def compute_orbital_magnetization(
    model: WannierModel,
    *,
    fermi_energy_eV: Optional[float] = None,
    n_occ: Optional[int] = None,
    kmesh: Optional[Sequence[int]] = None,
    temperature_K: float = 0.0,
    deg_tol: float = 1e-5,
    include_intra_atomic: bool = True,
) -> dict[str, Any]:
    """Compute modern-theory orbital magnetization M_orb via Ceresoli-Thonhauser-Vanderbilt-Resta formula."""
    if model.dimension not in (2, 3):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Orbital magnetization requires 2D or 3D model (got dimension={model.dimension})"],
        )
        return build_property_payload(property_name="orbital_magnetization", category="magnetism", status=st, data=None)

    interp = WannierInterpolator(model)
    ef_use = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
    mu_source = "explicit_or_model"

    km1 = _normalize_kmesh(model, kmesh, default_2d=24, default_3d=12)
    if ef_use is None:
        if n_occ is not None:
            n_val = int(n_occ)
            if not (0 < n_val < model.num_wann):
                st = PropertyStatus(
                    execution="failed",
                    integration="unsupported",
                    operator_quality="unsupported",
                    reference_validation="unsupported",
                    notes=["Cannot infer chemical potential mu when n_occ is 0 or num_wann and fermi_energy_eV is None"],
                )
                return build_property_payload(property_name="orbital_magnetization", category="magnetism", status=st, data=None)
            E_tmp = interp.solve_k(_build_kgrid(km1), return_vectors=False)
            vbm = float(np.max(E_tmp[:, n_val - 1]))
            cbm = float(np.min(E_tmp[:, n_val]))
            if cbm <= vbm:
                st = PropertyStatus(
                    execution="failed",
                    integration="unsupported",
                    operator_quality="unsupported",
                    reference_validation="unsupported",
                    notes=["fermi_energy_eV is required for metallic model (no gap at n_occ)"],
                )
                return build_property_payload(property_name="orbital_magnetization", category="magnetism", status=st, data=None)
            ef_use = 0.5 * (vbm + cbm)
            mu_source = "midgap_from_n_occ"
        else:
            st = PropertyStatus(
                execution="failed",
                integration="unsupported",
                operator_quality="unsupported",
                reference_validation="unsupported",
                notes=["orbital_magnetization requires fermi_energy_eV (never silently defaulted to 0.0 eV)"],
            )
            return build_property_payload(property_name="orbital_magnetization", category="magnetism", status=st, data=None)

    mu = float(ef_use)
    pos_mode = model.position_operator_mode
    has_pos = (model.r_R is not None) and (pos_mode != "missing")
    has_intra = bool(include_intra_atomic and model.orbital_moment_R is not None)

    notes: list[str] = []
    if not has_pos:
        op_qual = "missing_operators"
        notes.append("r_R is missing: orbital magnetization uses DD covariant derivatives only (TB-without-centers approximation)")
    elif pos_mode == "finite_diff_fallback":
        op_qual = "approximate"
        notes.append("position_operator_mode='finite_diff_fallback' is approximate")
    else:
        op_qual = "computed"

    if not has_intra:
        notes.append("TB/Wannier multi-band formula without explicit intra-atomic orbital_moment_R continuum term")

    pairs = ((1, 2), (2, 0), (0, 1))

    def _eval_morb(km: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        kfs = _build_kgrid(km)
        nk = len(kfs)
        E_all, C_all = interp.solve_k(kfs, return_vectors=True)
        if n_occ is not None and fermi_energy_eV is None and mu_source == "midgap_from_n_occ":
            occ = np.zeros_like(E_all)
            occ[:, : int(n_occ)] = 1.0
        else:
            occ = _fermi_dirac(E_all, mu, temperature_K)

        dH_all = [interp.bloch_dH(kfs, a) for a in range(3)]
        dS_all = [interp.bloch_dS(kfs, a) for a in range(3)] if model.S_R is not None else None
        AW_all = [interp.bloch_AW(kfs, a) for a in range(3)] if has_pos else []
        dAW_all = (
            {(a, b): interp.bloch_dAW(kfs, a, b) for (a, b) in ((1, 2), (2, 1), (2, 0), (0, 2), (0, 1), (1, 0))}
            if has_pos
            else {}
        )
        L_intra_all = (
            interp.bloch_eval(model.orbital_moment_R, kfs, hermitize=True)
            if has_intra and model.orbital_moment_R is not None
            else None
        )

        m_lc_acc = np.zeros(3, dtype=np.float64)
        m_ic_acc = np.zeros(3, dtype=np.float64)
        m_intra_acc = np.zeros(3, dtype=np.float64) if has_intra else None

        for ik in range(nk):
            E = E_all[ik]
            C = C_all[ik]
            f = occ[ik]
            D_list = [
                interp.compute_D_tilde(
                    E,
                    C,
                    dH_all[a][ik],
                    dS_all[a][ik] if dS_all is not None else None,
                    deg_tol=deg_tol,
                    eta=0.0,
                )
                for a in range(3)
            ]
            if has_pos:
                Abar_list = []
                for a in range(3):
                    m = C.conj().T @ AW_all[a][ik] @ C
                    Abar_list.append(0.5 * (m + m.conj().T))
                # A_tilde = Abar + i * D_tilde
                Atilde = [Abar_list[a] + 1j * D_list[a] for a in range(3)]
            else:
                Atilde = [1j * D_list[a] for a in range(3)]

            E_sum = E[:, None] + E[None, :]
            E_diff = E[None, :] - E[:, None]  # E_m - E_n
            # Exclude same-band diagonal m == n
            off_mask = ~np.eye(model.num_wann, dtype=bool)

            for comp, (a, b) in enumerate(pairs):
                Aa = Atilde[a]
                Ab = Atilde[b]
                if has_pos and pos_mode != "tight_binding_diagonal_or_tb_only":
                    # Omit AA term in exact_continuum_ao / finite_diff_fallback (included in Ombar)
                    prod_im = np.imag(
                        1j * (Abar_list[a] * D_list[b].T + D_list[a] * Abar_list[b].T) - D_list[a] * D_list[b].T
                    )
                else:
                    prod_im = np.imag(Aa * Ab.T)

                # Local circulation: (E_m - E_n) term -> 2 Im sum_{m!=n} (E_m - E_n) A_a,nm A_b,mn
                lc_k = 2.0 * np.sum(f[:, None] * off_mask * E_diff * prod_im)
                # Itinerant part of (E_m + E_n - 2*mu) = 2*(E_n - mu)
                en_mu = 2.0 * (E[:, None] - mu)
                ic_k = 2.0 * np.sum(f[:, None] * off_mask * en_mu * prod_im)

                # Add Ombar contribution: -2*(E_n - mu)*Ombar_nn for exact_continuum_ao / finite_diff_fallback
                if has_pos:
                    OmW = dAW_all[(a, b)][ik] - dAW_all[(b, a)][ik]
                    OmW = 0.5 * (OmW + OmW.conj().T)
                    Ombar_diag = np.real(np.diag(C.conj().T @ OmW @ C))
                    if pos_mode != "tight_binding_diagonal_or_tb_only":
                        ic_k += -2.0 * float(np.sum(f * (E - mu) * Ombar_diag))
                    else:
                        ic_k += 2.0 * mu * float(np.sum(f * Ombar_diag))

                m_lc_acc[comp] += float(lc_k)
                m_ic_acc[comp] += float(ic_k)

            if has_intra and L_intra_all is not None and m_intra_acc is not None:
                for comp in range(3):
                    L_eig = C.conj().T @ L_intra_all[ik, comp] @ C
                    m_intra_acc[comp] += float(np.real(np.sum(f * np.diag(L_eig))))

        inv_pref = 1.0 / (float(nk) * HBAR2_OVER_M0)
        m_lc = m_lc_acc * inv_pref
        m_ic = m_ic_acc * inv_pref
        m_intra = (m_intra_acc / float(nk)) if m_intra_acc is not None else None
        m_tot = m_lc + m_ic + (m_intra if m_intra is not None else 0.0)
        return m_tot, m_lc, m_ic, m_intra

    m1, _, _, _ = _eval_morb(km1)
    km2 = _refined_kmesh(model, km1, factor=1.5)
    m2, lc2, ic2, intra2 = _eval_morb(km2)

    diff = float(np.linalg.norm(m2 - m1))
    conv = diff <= max(1e-4, 0.05 * float(np.linalg.norm(m2)))
    if not conv:
        notes.append(f"Orbital magnetization mesh refinement diff={diff:.3e} mu_B/cell")

    int_status = "converged" if conv else "not_converged"
    st = PropertyStatus(
        execution="computed",
        integration=int_status,
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data: dict[str, Any] = {
        "dimension": model.dimension,
        "fermi_energy_eV": mu,
        "mu_source": mu_source,
        "temperature_K": float(temperature_K),
        "position_operator_mode": pos_mode,
        "intra_atomic_included": has_intra,
        "M_orb_muB_per_cell": m2,
        "M_orb_local_circulation_muB_per_cell": lc2,
        "M_orb_itinerant_muB_per_cell": ic2,
        "M_orb_intra_atomic_muB_per_cell": intra2,
        "M_orb_magnitude_muB_per_cell": float(np.linalg.norm(m2)),
        "kmesh_coarse": list(km1),
        "kmesh_fine": list(km2),
        "mesh_diff_muB_per_cell": diff,
    }
    if model.dimension == 2:
        data["M_orb_muB_per_A2"] = m2 / model.cell_measure
    else:
        m_per_a3 = m2 / model.cell_volume
        data["M_orb_muB_per_A3"] = m_per_a3
        data["M_orb_A_per_m"] = m_per_a3 * _MUB_PER_A3_TO_A_PER_M

    return build_property_payload(
        property_name="orbital_magnetization",
        category="magnetism",
        status=st,
        data=data,
        units={
            "M_orb_muB_per_cell": "mu_B/cell",
            "M_orb_muB_per_A2": "mu_B/Angstrom^2 (2D)",
            "M_orb_muB_per_A3": "mu_B/Angstrom^3 (3D)",
            "M_orb_A_per_m": "A/m (3D)",
        },
        conventions={
            "ctvr_formula": "M_orb = (e/2hbar) Im int d^dk/(2pi)^d sum_n f_n <d_k u_n| x (H + E_n - 2mu) |d_k u_n>",
            "streda_consistency": "dM_z/dmu = +(e/h)*C matching sigma_xy = -(e^2/h)*C",
        },
        assumptions=[
            "Gauge-covariant multi-band Ceresoli-Thonhauser-Vanderbilt-Resta formula",
            "Intra-atomic continuum contribution included only when orbital_moment_R is provided and include_intra_atomic=True",
        ],
    )


def register_properties(registry: Any) -> None:
    """Register all magnetism and spin property calculators with `PropertyRegistry`."""
    from .registry import PropertySpec

    specs = (
        PropertySpec(
            name="spin_bands_and_dos",
            category="magnetism",
            calculator=compute_spin_bands_and_dos,
            required_operators=("spin_R",),
            optional_operators=("S_R",),
            requires_fermi=False,
            supported_dimensions=(0, 1, 2, 3),
            assumptions=("Spin operator in hbar/2 units",),
            description="Spin-projected band structure and spin-resolved DOS",
        ),
        PropertySpec(
            name="spin_texture",
            category="magnetism",
            calculator=compute_spin_texture,
            required_operators=("spin_R",),
            optional_operators=("S_R",),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=("Independent-particle Bloch eigenstates",),
            description="k-resolved and Fermi-surface spin expectation vector field <S_{nk}>",
        ),
        PropertySpec(
            name="spin_magnetic_moment",
            category="magnetism",
            calculator=compute_spin_magnetic_moment,
            required_operators=("spin_R",),
            optional_operators=("extra_operators_R", "S_R"),
            requires_fermi=True,
            supported_dimensions=(0, 1, 2, 3),
            assumptions=("Spin-only moment M = g_factor * <S> [mu_B/cell]",),
            description="Total and atom-resolved spin magnetic moments in mu_B/cell and mu_B/atom",
        ),
        PropertySpec(
            name="spin_berry_and_shc",
            category="magnetism",
            calculator=compute_spin_berry_and_shc,
            required_operators=("spin_R",),
            optional_operators=("S_R",),
            requires_fermi=True,
            supported_dimensions=(2, 3),
            assumptions=("Explicit spin-current J^gamma_alpha = 0.5 * {S_gamma, v_alpha}",),
            description="Spin Berry curvature and Kubo Spin Hall conductivity",
        ),
        PropertySpec(
            name="orbital_magnetization",
            category="magnetism",
            calculator=compute_orbital_magnetization,
            required_operators=(),
            optional_operators=("r_R", "orbital_moment_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(2, 3),
            assumptions=("Modern-theory CTVR orbital magnetization",),
            description="Gauge-covariant modern-theory orbital magnetization M_orb",
        ),
    )
    for sp in specs:
        registry.register(sp)


__all__ = [
    "compute_orbital_magnetization",
    "compute_spin_bands_and_dos",
    "compute_spin_berry_and_shc",
    "compute_spin_magnetic_moment",
    "compute_spin_texture",
    "register_properties",
]
