"""Topological and Berry-phase property calculators with full 4-term DD/DA+AD/bar/AA decomposition."""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize

from ..constants import AHC_3D_PREFACTOR, CONVENTIONS, E2_OVER_H_SI, KB_EV_PER_K
from ..interpolation import WannierInterpolator, generate_trims
from ..ir import AWError, ERR_INPUT_INVALID
from ..model import ProjectedOperatorRecord, WannierModel
from ..status import PropertyStatus
from .registry import build_property_payload, json_sanitize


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


def _fermi_deriv(E: np.ndarray, ef: float, temperature_K: float, *, fallback_sigma_eV: float = 0.02) -> tuple[np.ndarray, bool]:
    """Return (-df_0/dE) [1/eV] and whether exact thermal Fermi derivative was used."""
    if temperature_K > 0.0:
        kT = KB_EV_PER_K * float(temperature_K)
        x = np.clip((E - ef) / (2.0 * kT), -40.0, 40.0)
        return 1.0 / (4.0 * kT * np.cosh(x) ** 2), True
    sig = max(1e-4, float(fallback_sigma_eV))
    z = (E - ef) / sig
    return np.exp(-0.5 * z * z) / (math.sqrt(2.0 * math.pi) * sig), False


def _infer_n_occ(model: WannierModel, n_occ: Optional[int], interp: WannierInterpolator) -> Optional[int]:
    if n_occ is not None:
        val = int(n_occ)
        if not (0 <= val <= model.num_wann):
            raise AWError(ERR_INPUT_INVALID, f"n_occ={val} out of range 0..{model.num_wann}")
        return val
    if model.n_valence is not None:
        val = int(model.n_valence) - int(model.semicore_excluded_bands or 0)
        if 0 < val <= model.num_wann:
            return val
    if model.fermi_energy_eV is not None:
        e_g = interp.solve_k(np.zeros((1, 3), dtype=np.float64), return_vectors=False)[0]
        return int(np.sum(e_g < model.fermi_energy_eV))
    return None


def _position_operator_quality(model: WannierModel) -> tuple[str, list[str]]:
    if model.r_R is None or model.position_operator_mode == "missing":
        return "missing_operators", ["position operator r_R is missing; only DD term is computed (AA/DA+AD/bar omitted)"]
    if model.position_operator_mode == "finite_diff_fallback":
        return "approximate", ["position_operator_mode='finite_diff_fallback' is approximate"]
    return "computed", []


def _berry_all_terms_batch(
    interp: WannierInterpolator,
    k_fracs: np.ndarray,
    occ_matrix: np.ndarray,
    *,
    deg_tol: float = 1e-5,
    eta: float = 0.0,
) -> dict[str, Any]:
    """Compute 4-term WYSV06 Berry curvature vector on a batch of k-points for general occupations."""
    model = interp.model
    nk = len(k_fracs)
    E_all, C_all = interp.solve_k(k_fracs, return_vectors=True)
    dH_all = [interp.bloch_dH(k_fracs, a) for a in range(3)]
    dS_all = [interp.bloch_dS(k_fracs, a) for a in range(3)] if model.S_R is not None else None

    pos_mode = model.position_operator_mode
    has_pos = (model.r_R is not None) and (pos_mode != "missing")
    if has_pos:
        AW_all = [interp.bloch_AW(k_fracs, a) for a in range(3)]
        dAW_all = {
            (a, b): interp.bloch_dAW(k_fracs, a, b)
            for (a, b) in ((1, 2), (2, 1), (2, 0), (0, 2), (0, 1), (1, 0))
        }
    else:
        AW_all = []
        dAW_all = {}

    # Pseudovector components: 0 -> (1, 2), 1 -> (2, 0), 2 -> (0, 1)
    pairs = ((1, 2), (2, 0), (0, 1))
    om_total = np.zeros((nk, 3), dtype=np.float64)
    om_dd = np.zeros((nk, 3), dtype=np.float64)
    om_bar = np.zeros((nk, 3), dtype=np.float64) if has_pos else None
    om_da_ad = np.zeros((nk, 3), dtype=np.float64) if has_pos else None
    om_aa = np.zeros((nk, 3), dtype=np.float64) if has_pos else None

    for ik in range(nk):
        E = E_all[ik]
        C = C_all[ik]
        f_occ = occ_matrix[ik]
        f_diff = f_occ[:, None] * (1.0 - f_occ[None, :])
        D_list = [
            interp.compute_D_tilde(
                E,
                C,
                dH_all[a][ik],
                dS_all[a][ik] if dS_all is not None else None,
                deg_tol=deg_tol,
                eta=eta,
            )
            for a in range(3)
        ]

        if has_pos:
            Abar_list = []
            for a in range(3):
                m = C.conj().T @ AW_all[a][ik] @ C
                Abar_list.append(0.5 * (m + m.conj().T))
        else:
            Abar_list = []

        for comp, (a, b) in enumerate(pairs):
            Da = D_list[a]
            Db = D_list[b]
            dd_val = float(2.0 * np.imag(np.sum(f_diff * (Da * Db.T))))
            om_dd[ik, comp] = dd_val
            if not has_pos:
                om_total[ik, comp] = dd_val
            else:
                assert om_bar is not None and om_da_ad is not None and om_aa is not None
                Abar_a = Abar_list[a]
                Abar_b = Abar_list[b]
                OmW = dAW_all[(a, b)][ik] - dAW_all[(b, a)][ik]
                OmW = 0.5 * (OmW + OmW.conj().T)
                Ombar = C.conj().T @ OmW @ C
                bar_val = float(np.real(np.sum(f_occ * np.diag(Ombar))))
                da_val = float(-2.0 * np.real(np.sum(f_diff * (Abar_a * Db.T + Da * Abar_b.T))))
                aa_val = float(-2.0 * np.imag(np.sum(f_diff * (Abar_a * Abar_b.T))))
                om_bar[ik, comp] = bar_val
                om_da_ad[ik, comp] = da_val
                om_aa[ik, comp] = aa_val
                if pos_mode == "tight_binding_diagonal_or_tb_only":
                    om_total[ik, comp] = bar_val + da_val + dd_val + aa_val
                else:
                    om_total[ik, comp] = bar_val + da_val + dd_val

    return {
        "E": E_all,
        "C": C_all,
        "omega_total": om_total,
        "omega_dd": om_dd,
        "omega_bar": om_bar,
        "omega_da_ad": om_da_ad,
        "omega_aa": om_aa,
        "has_pos": has_pos,
        "pos_mode": pos_mode,
    }


def _berry_band_resolved_batch(
    interp: WannierInterpolator,
    k_fracs: np.ndarray,
    *,
    deg_tol: float = 1e-5,
    eta: float = 0.0,
) -> dict[str, Any]:
    """Compute per-band Berry curvature Omega_{n, gamma}(k) [A^2] and band velocities v_{n, alpha}(k) [eV*A]."""
    model = interp.model
    nk = len(k_fracs)
    nw = model.num_wann
    E_all, C_all = interp.solve_k(k_fracs, return_vectors=True)
    dH_all = [interp.bloch_dH(k_fracs, a) for a in range(3)]
    dS_all = [interp.bloch_dS(k_fracs, a) for a in range(3)] if model.S_R is not None else None

    pos_mode = model.position_operator_mode
    has_pos = (model.r_R is not None) and (pos_mode != "missing")
    if has_pos:
        AW_all = [interp.bloch_AW(k_fracs, a) for a in range(3)]
        dAW_all = {
            (a, b): interp.bloch_dAW(k_fracs, a, b)
            for (a, b) in ((1, 2), (2, 1), (2, 0), (0, 2), (0, 1), (1, 0))
        }
    else:
        AW_all = []
        dAW_all = {}

    vel_all = np.zeros((nk, nw, 3), dtype=np.float64)
    omega_band = np.zeros((nk, nw, 3), dtype=np.float64)
    pairs = ((1, 2), (2, 0), (0, 1))

    for ik in range(nk):
        E = E_all[ik]
        C = C_all[ik]
        for a in range(3):
            Hbar_a = C.conj().T @ dH_all[a][ik] @ C
            if dS_all is not None:
                Sbar_a = C.conj().T @ dS_all[a][ik] @ C
                vel_all[ik, :, a] = np.real(np.diag(Hbar_a)) - E * np.real(np.diag(Sbar_a))
            else:
                vel_all[ik, :, a] = np.real(np.diag(Hbar_a))

        D_list = [
            interp.compute_D_tilde(
                E,
                C,
                dH_all[a][ik],
                dS_all[a][ik] if dS_all is not None else None,
                deg_tol=deg_tol,
                eta=eta,
            )
            for a in range(3)
        ]

        if has_pos:
            Abar_list = []
            for a in range(3):
                m = C.conj().T @ AW_all[a][ik] @ C
                Abar_list.append(0.5 * (m + m.conj().T))
        else:
            Abar_list = []

        for comp, (a, b) in enumerate(pairs):
            Da = D_list[a]
            Db = D_list[b]
            # Band n: 2 Im sum_{m != n} Da[n,m] Db[m,n] = 2 Im diag(Da @ Db) (diag term m=n is 0 since Da[n,n]=0)
            dd_band = 2.0 * np.imag(np.sum(Da * Db.T, axis=1))
            if not has_pos:
                omega_band[ik, :, comp] = dd_band
            else:
                Abar_a = Abar_list[a]
                Abar_b = Abar_list[b]
                OmW = dAW_all[(a, b)][ik] - dAW_all[(b, a)][ik]
                OmW = 0.5 * (OmW + OmW.conj().T)
                Ombar = C.conj().T @ OmW @ C
                bar_band = np.real(np.diag(Ombar))
                da_band = -2.0 * np.real(np.sum(Abar_a * Db.T + Da * Abar_b.T, axis=1))
                if pos_mode == "tight_binding_diagonal_or_tb_only":
                    aa_band = -2.0 * np.imag(np.sum(Abar_a * Abar_b.T, axis=1))
                    omega_band[ik, :, comp] = bar_band + da_band + dd_band + aa_band
                else:
                    omega_band[ik, :, comp] = bar_band + da_band + dd_band

    return {
        "E": E_all,
        "vel": vel_all,
        "omega_band": omega_band,
        "has_pos": has_pos,
        "pos_mode": pos_mode,
    }


def compute_berry_curvature_grid(
    model: WannierModel,
    *,
    kmesh: Optional[Sequence[int]] = None,
    n_occ: Optional[int] = None,
    fermi_energy_eV: Optional[float] = None,
    temperature_K: float = 0.0,
    deg_tol: float = 1e-5,
    eta: float = 0.0,
) -> dict[str, Any]:
    """Compute 4-term DD/DA+AD/bar/AA Berry curvature vector across a BZ k-grid."""
    if model.dimension == 0:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["0D model has no reciprocal-space Berry curvature"],
        )
        return build_property_payload(property_name="berry_curvature_grid", category="topology", status=st, data=None)

    interp = WannierInterpolator(model)
    km = _normalize_kmesh(model, kmesh, default_2d=16, default_3d=10, default_1d=32)
    k_fracs = _build_kgrid(km)
    nk = len(k_fracs)

    ef_use = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
    occ_mode: str
    if n_occ is not None and fermi_energy_eV is None:
        n_val = int(n_occ)
        if not (0 <= n_val <= model.num_wann):
            raise AWError(ERR_INPUT_INVALID, f"n_occ={n_val} out of range 0..{model.num_wann}")
        occ_mat = np.zeros((nk, model.num_wann), dtype=np.float64)
        occ_mat[:, :n_val] = 1.0
        occ_mode = "fixed_n_occ"
    elif ef_use is not None:
        E_grid = interp.solve_k(k_fracs, return_vectors=False)
        occ_mat = _fermi_dirac(E_grid, float(ef_use), temperature_K)
        occ_mode = "fermi_dirac"
        n_val = None
    else:
        n_inferred = _infer_n_occ(model, None, interp)
        if n_inferred is None:
            st = PropertyStatus(
                execution="failed",
                integration="unsupported",
                operator_quality="unsupported",
                reference_validation="unsupported",
                notes=["Neither fermi_energy_eV nor n_occ/n_valence is available for occupation weighting"],
            )
            return build_property_payload(property_name="berry_curvature_grid", category="topology", status=st, data=None)
        occ_mat = np.zeros((nk, model.num_wann), dtype=np.float64)
        occ_mat[:, :n_inferred] = 1.0
        occ_mode = "inferred_n_valence"
        n_val = n_inferred

    res = _berry_all_terms_batch(interp, k_fracs, occ_mat, deg_tol=deg_tol, eta=eta)
    op_qual, notes = _position_operator_quality(model)
    om_tot = res["omega_total"]
    om_dd = res["omega_dd"]

    st = PropertyStatus(
        execution="computed",
        integration="unsupported",
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "kmesh": list(km),
        "n_k": nk,
        "occupation_mode": occ_mode,
        "n_occ": n_val,
        "fermi_energy_eV": float(ef_use) if ef_use is not None else None,
        "temperature_K": float(temperature_K),
        "position_operator_mode": res["pos_mode"],
        "k_fracs": k_fracs,
        "omega_vec_A2": om_tot,
        "omega_dd_vec_A2": om_dd,
        "omega_bar_vec_A2": res["omega_bar"],
        "omega_da_ad_vec_A2": res["omega_da_ad"],
        "omega_aa_vec_A2": res["omega_aa"],
        "bz_mean_omega_vec_A2": np.mean(om_tot, axis=0),
        "bz_mean_omega_dd_vec_A2": np.mean(om_dd, axis=0),
        "max_abs_omega_A2": float(np.max(np.linalg.norm(om_tot, axis=1))) if nk else 0.0,
    }
    return build_property_payload(
        property_name="berry_curvature_grid",
        category="topology",
        status=st,
        data=data,
        units={"omega": "Angstrom^2", "k_fracs": "fractional", "fermi_energy_eV": "eV"},
        conventions={"berry_pseudovector": "Omega = (Omega_yz, Omega_zx, Omega_xy)", "wyson06_mode": res["pos_mode"]},
        assumptions=[
            "Independent-particle Bloch states",
            "Degenerate clusters |E_m - E_n| <= deg_tol zeroed in covariant D_tilde",
        ],
    )


def compute_zak_phase(
    model: WannierModel,
    *,
    axis: int = 0,
    k_perp: Optional[Sequence[float]] = None,
    n_occ: Optional[int] = None,
    n_k: int = 64,
    include_orbital_centres: bool = True,
) -> dict[str, Any]:
    """Compute non-Abelian Wilson loop Zak/Berry phase gamma in (-pi, pi] along a periodic axis."""
    ax = int(axis)
    if ax not in (0, 1, 2):
        raise AWError(ERR_INPUT_INVALID, f"axis must be 0, 1, or 2, got {axis}")
    if not model.periodic_axes[ax]:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Axis {ax} is not periodic in model.periodic_axes={list(model.periodic_axes)}"],
        )
        return build_property_payload(property_name="zak_phase", category="topology", status=st, data=None)

    interp = WannierInterpolator(model)
    n_val = _infer_n_occ(model, n_occ, interp)
    if n_val is None or n_val == 0:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["Cannot determine occupied band count n_occ (provide n_occ or fermi_energy_eV/n_valence)"],
        )
        return build_property_payload(property_name="zak_phase", category="topology", status=st, data=None)

    perp_vec = np.zeros(3, dtype=np.float64)
    if k_perp is not None:
        kp = np.asarray(k_perp, dtype=np.float64).ravel()
        if len(kp) == 3:
            perp_vec = kp.copy()
        elif len(kp) == 2:
            other = [i for i in range(3) if i != ax]
            perp_vec[other[0]] = kp[0]
            perp_vec[other[1]] = kp[1]
        else:
            raise AWError(ERR_INPUT_INVALID, f"k_perp must have length 2 or 3, got {k_perp}")
    perp_vec[ax] = 0.0

    def _run_loop(n_pts: int) -> tuple[float, float, np.ndarray, float]:
        kfs = np.repeat(perp_vec[None, :], n_pts, axis=0)
        kfs[:, ax] = np.arange(n_pts, dtype=np.float64) / float(n_pts)
        E_line, V_line = interp.solve_k(kfs, return_vectors=True)
        U_occ = V_line[:, :, :n_val]
        min_gap = float(np.min(E_line[:, n_val] - E_line[:, n_val - 1])) if n_val < model.num_wann else float("inf")

        W = np.eye(n_val, dtype=np.complex128)
        G_vec = model.rlat[:, ax]
        for i in range(n_pts):
            k_i = kfs[i]
            k_next = k_i.copy()
            k_next[ax] += 1.0 / float(n_pts)
            j = (i + 1) % n_pts
            U_j = U_occ[j]
            if model.S_R is None and include_orbital_centres and model.centres_cart is not None and i == n_pts - 1:
                # Apply periodic-gauge Bloch boundary factor exp(-i G . tau) for S=I;
                # when S_R is not None, _link_overlap already integrates exp(-i b . tau) on every link.
                tau_phase = np.exp(-1j * (model.centres_cart.T @ G_vec))
                M = U_occ[i].conj().T @ (tau_phase[:, None] * U_j)
            else:
                M = interp._link_overlap(U_occ[i], U_j, k_i, k_next)
            u, _, vh = np.linalg.svd(M)
            W = W @ (u @ vh)

        eigs = np.linalg.eigvals(W)
        wcc = np.sort(((np.angle(eigs) / (2.0 * np.pi) + 0.5) % 1.0) - 0.5)
        # Map angle to (-pi, pi]
        raw_ang = float(np.angle(np.linalg.det(W)))
        if raw_ang <= -math.pi + 1e-12:
            raw_ang += 2.0 * math.pi
        return raw_ang, raw_ang / math.pi, wcc, min_gap

    n1 = max(8, int(n_k))
    n2 = max(n1 + 16, int(math.ceil(1.5 * n1)))
    gamma1, g_pi1, wcc1, gap1 = _run_loop(n1)
    gamma2, g_pi2, wcc2, gap2 = _run_loop(n2)

    # Periodic difference mod 2*pi
    d_gamma = abs(((gamma2 - gamma1 + math.pi) % (2.0 * math.pi)) - math.pi)
    min_gap = min(gap1, gap2)
    conv = (d_gamma < 1e-3) and (min_gap > 1e-4 or n_val == model.num_wann)

    notes: list[str] = []
    if min_gap <= 1e-4 and n_val < model.num_wann:
        notes.append(f"Direct gap along loop is very small ({min_gap:.3e} eV)")
    if not conv:
        notes.append(f"Zak phase loop difference {d_gamma:.3e} rad or small gap")
    if model.S_R is not None:
        notes.append("Non-orthogonal AO Zak phase uses S-metric midpoint overlap approximation")

    st = PropertyStatus(
        execution="computed",
        integration="converged" if conv else "not_converged",
        operator_quality="approximate" if model.S_R is not None else "computed",
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "axis": ax,
        "k_perp": perp_vec,
        "n_occ": n_val,
        "n_k_coarse": n1,
        "n_k_fine": n2,
        "zak_phase_rad": gamma2,
        "zak_phase_over_pi": g_pi2,
        "zak_phase_coarse_rad": gamma1,
        "mesh_diff_rad": float(d_gamma),
        "wcc_frac": wcc2,
        "min_direct_gap_eV": min_gap if math.isfinite(min_gap) else None,
        "converged": bool(conv),
    }
    return build_property_payload(
        property_name="zak_phase",
        category="topology",
        status=st,
        data=data,
        units={"zak_phase_rad": "rad", "zak_phase_over_pi": "dimensionless (units of pi)", "wcc_frac": "fractional"},
        conventions={"zak_branch": "(-pi, pi]", "s_metric_link": model.S_R is not None},
        assumptions=["Parallel-transport singular-value polar Wilson loop across 1D BZ cycle"],
    )


def compute_chern(
    model: WannierModel,
    *,
    n_occ: Optional[int] = None,
    axes: tuple[int, int] = (0, 1),
    k_fixed: float = 0.0,
    n_grid: int = 24,
    refine_factor: float = 1.5,
) -> dict[str, Any]:
    """Compute 2D FHS discrete Chern number with Berry curvature integral cross-check and convergence."""
    ax1, ax2 = int(axes[0]), int(axes[1])
    if ax1 == ax2 or ax1 not in (0, 1, 2) or ax2 not in (0, 1, 2):
        raise AWError(ERR_INPUT_INVALID, f"Invalid plane axes {axes}")
    if not (model.periodic_axes[ax1] and model.periodic_axes[ax2]):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Axes {axes} are not both periodic in model.periodic_axes={list(model.periodic_axes)}"],
        )
        return build_property_payload(property_name="chern", category="topology", status=st, data=None)

    interp = WannierInterpolator(model)
    n_val = _infer_n_occ(model, n_occ, interp)
    if n_val is None or n_val <= 0 or n_val >= model.num_wann:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Chern number requires 0 < n_occ < num_wann (got n_occ={n_val}, num_wann={model.num_wann})"],
        )
        return build_property_payload(property_name="chern", category="topology", status=st, data=None)

    n_coarse = max(8, int(n_grid))
    n_fine = max(n_coarse + 4, int(math.ceil(float(refine_factor) * n_coarse)))

    # Coarse and fine FHS
    fhs_c = interp.fhs_chern_2d(n_coarse, n_val, plane_axes=(ax1, ax2), k_perp_frac=k_fixed, check_convergence=False)
    fhs_f = interp.fhs_chern_2d(n_fine, n_val, plane_axes=(ax1, ax2), k_perp_frac=k_fixed, check_convergence=False)

    min_gap = min(fhs_c["min_direct_gap_eV"], fhs_f["min_direct_gap_eV"])
    quant_err = abs(round(fhs_f["chern"]) - fhs_f["chern"])
    mesh_diff = abs(fhs_f["chern"] - fhs_c["chern"])
    conv = (min_gap > 1e-4) and (mesh_diff < 1e-3) and (quant_err < 1e-3)

    # Berry curvature integral cross-check on n_coarse x n_coarse mesh
    ax_perp = ({0, 1, 2} - {ax1, ax2}).pop()
    u1 = np.arange(n_coarse, dtype=np.float64) / n_coarse
    u2 = np.arange(n_coarse, dtype=np.float64) / n_coarse
    g1, g2 = np.meshgrid(u1, u2, indexing="ij")
    k_plane = np.zeros((n_coarse * n_coarse, 3), dtype=np.float64)
    k_plane[:, ax1] = g1.ravel()
    k_plane[:, ax2] = g2.ravel()
    k_plane[:, ax_perp] = float(k_fixed)
    occ_mat = np.zeros((len(k_plane), model.num_wann), dtype=np.float64)
    occ_mat[:, :n_val] = 1.0
    berry_res = _berry_all_terms_batch(interp, k_plane, occ_mat)
    b_cross = np.cross(model.rlat[:, ax1], model.rlat[:, ax2])
    om_mean = np.mean(berry_res["omega_total"], axis=0)
    chern_berry = float(np.dot(om_mean, b_cross) / (2.0 * math.pi))
    berry_parity_diff = abs(chern_berry - fhs_f["chern"])

    notes: list[str] = []
    if min_gap <= 1e-4:
        notes.append(f"Insulating direct gap too small or closed: min_direct_gap_eV={min_gap:.3e}")
    if not conv:
        notes.append(f"FHS convergence check failed (mesh_diff={mesh_diff:.3e}, quant_err={quant_err:.3e})")
    if model.r_R is None or model.position_operator_mode == "missing":
        notes.append("Berry integral cross-check uses DD term only because r_R is missing")
    if model.S_R is not None:
        notes.append("Non-orthogonal AO FHS Chern uses S-metric midpoint overlap approximation")

    st = PropertyStatus(
        execution="computed",
        integration="converged" if conv else "not_converged",
        operator_quality="approximate" if model.S_R is not None else "computed",
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "chern": int(round(fhs_f["chern"])),
        "chern_fhs_raw": float(fhs_f["chern"]),
        "chern_fhs_coarse": float(fhs_c["chern"]),
        "chern_berry_integral": chern_berry,
        "fhs_vs_berry_diff": float(berry_parity_diff),
        "n_occ": n_val,
        "plane_axes": [ax1, ax2],
        "k_fixed": float(k_fixed),
        "n_grid_coarse": n_coarse,
        "n_grid_fine": n_fine,
        "min_direct_gap_eV": float(min_gap),
        "quantization_error": float(quant_err),
        "mesh_diff": float(mesh_diff),
        "converged": bool(conv),
        "berry_cross_check_mode": berry_res["pos_mode"],
    }
    return build_property_payload(
        property_name="chern",
        category="topology",
        status=st,
        data=data,
        units={"chern": "dimensionless (integer)", "min_direct_gap_eV": "eV"},
        conventions={"fhs_sign": "C = (1/2pi) int Omega . (b_1 x b_2) = -sum angle(U1 U2 U3 U4) / 2pi"},
        assumptions=["Occupied subspace isolated by direct gap across the 2D BZ plane"],
    )


def compute_z2(
    model: WannierModel,
    *,
    n_occ: Optional[int] = None,
    axes: Optional[tuple[int, int]] = None,
    n_k_loop: int = 24,
    n_k_half: int = 25,
    k_fixed: float = 0.0,
    trs_tol_eV: float = 1e-4,
) -> dict[str, Any]:
    """Compute 2D Wilson-loop Z2 invariant or 3D Z2 (nu0; nu1 nu2 nu3) invariants."""
    if model.dimension < 2:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Z2 invariant requires dimension >= 2 (got {model.dimension})"],
        )
        return build_property_payload(property_name="z2", category="topology", status=st, data=None)

    interp = WannierInterpolator(model)
    n_val = _infer_n_occ(model, n_occ, interp)
    if n_val is None or n_val <= 0 or n_val >= model.num_wann:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Z2 requires 0 < n_occ < num_wann (got n_occ={n_val})"],
        )
        return build_property_payload(property_name="z2", category="topology", status=st, data=None)

    op_qual = "approximate" if model.S_R is not None else "computed"
    if axes is not None or model.dimension == 2:
        plane = tuple(int(a) for a in (axes if axes is not None else model.periodic_axis_indices))
        if len(plane) != 2 or plane[0] == plane[1] or not (model.periodic_axes[plane[0]] and model.periodic_axes[plane[1]]):
            raise AWError(ERR_INPUT_INVALID, f"Invalid 2D Z2 plane axes {plane} for periodic_axes={model.periodic_axes}")
        res = interp.wilson_loop_z2_2d(
            int(n_k_loop),
            int(n_k_half),
            n_val,
            plane_axes=(plane[0], plane[1]),
            k_perp_frac=float(k_fixed),
            require_trs=True,
            trs_tol_eV=trs_tol_eV,
            check_convergence=True,
        )
        if not res["trs_ok"] or res["z2"] is None:
            st = PropertyStatus(
                execution="computed",
                integration="failed",
                operator_quality=op_qual,
                reference_validation="unsupported",
                notes=[res.get("reason", "TRS broken; Z2 undefined")],
            )
            return build_property_payload(property_name="z2", category="topology", status=st, data=res)

        conv = bool(res["converged"])
        notes = [] if conv else [f"Z2 convergence check failed (min_gap={res['min_direct_gap_eV']:.3e}, wcc_gap={res['wcc_min_gap']:.3e})"]
        if model.S_R is not None:
            notes.append("Non-orthogonal AO Z2 uses S-metric midpoint overlap approximation")
        st = PropertyStatus(
            execution="computed",
            integration="converged" if conv else "not_converged",
            operator_quality=op_qual,
            reference_validation="unsupported",
            notes=notes,
        )
        data = {
            "dimension_mode": "2D",
            "plane_axes": list(plane),
            "k_fixed": float(k_fixed),
            "n_occ": n_val,
            "z2": int(res["z2"]),
            "z2_coarse": int(res["z2_coarse"]),
            "trs_ok": bool(res["trs_ok"]),
            "trs_max_diff_eV": float(res["trs_max_diff_eV"]),
            "min_direct_gap_eV": float(res["min_direct_gap_eV"]),
            "wcc_min_gap": float(res["wcc_min_gap"]),
            "converged": conv,
            "wcc": res["wcc"],
        }
        return build_property_payload(
            property_name="z2",
            category="topology",
            status=st,
            data=data,
            units={"z2": "Z_2 in {0, 1}", "min_direct_gap_eV": "eV", "wcc_min_gap": "fractional"},
            conventions={"method": "Yu-Qi-Bernevig-Dai-Fang WCC largest-gap tracking"},
            assumptions=["Time-reversal symmetry preserved", "Direct insulating gap on plane"],
        )

    # 3D Z2 invariants (nu0; nu1, nu2, nu3)
    trs_info = interp.check_trs(tol_eV=trs_tol_eV)
    if not trs_info["trs_ok"]:
        st = PropertyStatus(
            execution="computed",
            integration="failed",
            operator_quality=op_qual,
            reference_validation="unsupported",
            notes=[f"TRS broken (max |E(k)-E(-k)| = {trs_info['trs_max_diff_eV']:.3e} eV)"],
        )
        return build_property_payload(
            property_name="z2",
            category="topology",
            status=st,
            data={"dimension_mode": "3D", "nu": None, "trs_ok": False, "trs_max_diff_eV": trs_info["trs_max_diff_eV"]},
        )
    res3d = interp.z2_3d_invariants(int(n_k_loop), int(n_k_half), n_val, trs_tol_eV=trs_tol_eV)
    if res3d["nu"] is None:
        st = PropertyStatus(
            execution="computed",
            integration="failed",
            operator_quality=op_qual,
            reference_validation="unsupported",
            notes=["3D Z2 plane evaluation failed"],
        )
        return build_property_payload(property_name="z2", category="topology", status=st, data=res3d)
    conv = bool(res3d["converged"])
    notes3d = [] if conv else ["One or more TRIM planes did not satisfy convergence/gap criteria"]
    if model.S_R is not None:
        notes3d.append("Non-orthogonal AO Z2 uses S-metric midpoint overlap approximation")
    st = PropertyStatus(
        execution="computed",
        integration="converged" if conv else "not_converged",
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes3d,
    )
    data = {
        "dimension_mode": "3D",
        "n_occ": n_val,
        "nu": res3d["nu"],
        "strong_z2": res3d["strong_z2"],
        "weak_z2": res3d["weak_z2"],
        "trs_ok": True,
        "trs_max_diff_eV": float(trs_info["trs_max_diff_eV"]),
        "min_direct_gap_eV": float(res3d["min_direct_gap_eV"]),
        "converged": conv,
        "planes": res3d["planes"],
    }
    return build_property_payload(
        property_name="z2",
        category="topology",
        status=st,
        data=data,
        units={"nu": "Z_2^4 in {0, 1}^4", "min_direct_gap_eV": "eV"},
        conventions={"3d_indices": "(nu0; nu1, nu2, nu3) from 6 TRIM planes"},
        assumptions=["Time-reversal symmetry preserved", "Direct insulating gap on all 6 TRIM planes"],
    )


def compute_ahc(
    model: WannierModel,
    *,
    fermi_energy_eV: Optional[float] = None,
    n_occ: Optional[int] = None,
    kmesh: Optional[Sequence[int]] = None,
    temperature_K: float = 0.0,
    deg_tol: float = 1e-5,
    eta: float = 1e-4,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Compute Anomalous Hall Conductivity tensor sigma_{alpha,beta} in e^2/h (2D) or S/cm (3D)."""
    if model.dimension not in (2, 3):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"AHC requires 2D or 3D model (got dimension={model.dimension})"],
        )
        return build_property_payload(property_name="ahc", category="topology", status=st, data=None)

    ef_use = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
    if ef_use is None and n_occ is None:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["AHC requires fermi_energy_eV or explicit n_occ (never silently defaulted to 0.0 eV)"],
        )
        return build_property_payload(property_name="ahc", category="topology", status=st, data=None)

    if n_occ is not None and fermi_energy_eV is None:
        n_val_check = int(n_occ)
        if not (0 <= n_val_check <= model.num_wann):
            raise AWError(ERR_INPUT_INVALID, f"n_occ={n_val_check} out of range 0..{model.num_wann}")

    interp = WannierInterpolator(model)
    km1 = _normalize_kmesh(model, kmesh, default_2d=24, default_3d=12)

    def _eval_sigma(km: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, str]:
        kfs = _build_kgrid(km)
        if n_occ is not None and fermi_energy_eV is None:
            n_val = int(n_occ)
            occ = np.zeros((len(kfs), model.num_wann), dtype=np.float64)
            occ[:, :n_val] = 1.0
        else:
            assert ef_use is not None
            E_g = interp.solve_k(kfs, return_vectors=False)
            occ = _fermi_dirac(E_g, float(ef_use), temperature_K)
        bres = _berry_all_terms_batch(interp, kfs, occ, deg_tol=deg_tol, eta=eta)
        om_mean = np.mean(bres["omega_total"], axis=0)  # (ox=O_yz, oy=O_zx, oz=O_xy)
        # Antisymmetric tensor Omega_{alpha, beta}
        om_tensor = np.array(
            [
                [0.0, om_mean[2], -om_mean[1]],
                [-om_mean[2], 0.0, om_mean[0]],
                [om_mean[1], -om_mean[0], 0.0],
            ],
            dtype=np.float64,
        )
        if model.dimension == 2:
            # Units: e^2 / h
            area = model.cell_measure
            sigma = -(2.0 * math.pi / area) * om_tensor
        else:
            # Units: S / cm
            vol = model.cell_volume
            sigma = -(AHC_3D_PREFACTOR / vol) * om_tensor
        return sigma, om_mean, bres["pos_mode"]

    sigma1, om1, pos_mode = _eval_sigma(km1)
    op_qual, notes = _position_operator_quality(model)

    if check_convergence:
        km2 = _refined_kmesh(model, km1, factor=1.5)
        sigma2, om2, _ = _eval_sigma(km2)
        diff = float(np.max(np.abs(sigma2 - sigma1)))
        scale = float(np.max(np.abs(sigma2)))
        abs_tol = 1e-3 if model.dimension == 2 else 1.0
        tol = max(abs_tol, 0.05 * scale)
        conv = diff <= tol
        int_status = "converged" if conv else "not_converged"
        if not conv:
            notes.append(f"AHC mesh refinement diff={diff:.3e} > tol={tol:.3e}")
        sigma_use, om_use = sigma2, om2
    else:
        km2 = None
        sigma2 = None
        diff = None
        int_status = "approximate"
        sigma_use, om_use = sigma1, om1

    unit_str = "e^2/h" if model.dimension == 2 else "S/cm"
    st = PropertyStatus(
        execution="computed",
        integration=int_status,
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "dimension": model.dimension,
        "sigma_tensor": sigma_use,
        "sigma_xy": float(sigma_use[0, 1]),
        "sigma_yz": float(sigma_use[1, 2]),
        "sigma_zx": float(sigma_use[2, 0]),
        "sigma_SI": sigma_use * E2_OVER_H_SI if model.dimension == 2 else sigma_use * 100.0,
        "bz_mean_omega_vec_A2": om_use,
        "unit": unit_str,
        "position_operator_mode": pos_mode,
        "kmesh_coarse": list(km1),
        "kmesh_fine": list(km2) if km2 is not None else None,
        "mesh_max_diff": diff,
        "fermi_energy_eV": float(ef_use) if ef_use is not None else None,
        "n_occ": int(n_occ) if (n_occ is not None and fermi_energy_eV is None) else None,
        "temperature_K": float(temperature_K),
    }
    return build_property_payload(
        property_name="ahc",
        category="topology",
        status=st,
        data=data,
        units={"sigma_tensor": unit_str, "sigma_SI": "S (2D) or S/m (3D)", "bz_mean_omega_vec_A2": "Angstrom^2"},
        conventions={"ahc_sign": CONVENTIONS["ahc_sign"]},
        assumptions=["Intrinsic Berry-curvature AHC (excludes skew-scattering / side-jump extrinsic terms)"],
    )


def compute_berry_curvature_dipole(
    model: WannierModel,
    *,
    fermi_energy_eV: Optional[float] = None,
    kmesh: Optional[Sequence[int]] = None,
    temperature_K: float = 50.0,
    dk_cart: float = 0.01,
    deg_tol: float = 1e-5,
    eta: float = 1e-4,
) -> dict[str, Any]:
    """Compute Berry curvature dipole D_{alpha,beta} = int d^dk/(2pi)^d (-df0/dE) v_alpha Omega_beta."""
    if model.dimension not in (2, 3):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Berry curvature dipole requires 2D or 3D model (got dimension={model.dimension})"],
        )
        return build_property_payload(property_name="berry_curvature_dipole", category="topology", status=st, data=None)

    ef_use = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
    if ef_use is None:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["Berry curvature dipole requires fermi_energy_eV (never silently defaulted to 0.0 eV)"],
        )
        return build_property_payload(property_name="berry_curvature_dipole", category="topology", status=st, data=None)

    interp = WannierInterpolator(model)
    km1 = _normalize_kmesh(model, kmesh, default_2d=30, default_3d=14)

    def _eval_bcd(km: tuple[int, int, int]) -> tuple[np.ndarray, bool, str]:
        kfs = _build_kgrid(km)
        bres = _berry_band_resolved_batch(interp, kfs, deg_tol=deg_tol, eta=eta)
        E = bres["E"]
        vel = bres["vel"]
        om = bres["omega_band"]
        df, exact_t = _fermi_deriv(E, float(ef_use), temperature_K, fallback_sigma_eV=max(0.01, 0.5 * dk_cart))
        # D_{alpha, beta} = (1 / measure) * mean_k sum_n (-df/dE) v_{n, alpha} Omega_{n, beta}
        weighted = np.einsum("kn,kna,knb->ab", df, vel, om) / float(len(kfs))
        measure = model.cell_measure
        return weighted / measure, exact_t, bres["pos_mode"]

    D1, exact_thermal, pos_mode = _eval_bcd(km1)
    km2 = _refined_kmesh(model, km1, factor=1.5)
    D2, _, _ = _eval_bcd(km2)

    diff = float(np.max(np.abs(D2 - D1)))
    scale = float(np.max(np.abs(D2)))
    tol = max(1e-4, 0.1 * scale)
    conv = diff <= tol

    op_qual, notes = _position_operator_quality(model)
    if not exact_thermal:
        notes.append("temperature_K <= 0: used Gaussian smearing for (-df0/dE)")
    if not conv:
        notes.append(f"BCD mesh refinement diff={diff:.3e} > tol={tol:.3e}")

    int_status = ("converged" if conv else "not_converged") if exact_thermal else "approximate"
    unit_str = "Angstrom" if model.dimension == 2 else "dimensionless"
    st = PropertyStatus(
        execution="computed",
        integration=int_status,
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "dimension": model.dimension,
        "D_tensor": D2,
        "D_tensor_coarse": D1,
        "D_per_cell": D2 * model.cell_measure,
        "unit": unit_str,
        "fermi_energy_eV": float(ef_use),
        "temperature_K": float(temperature_K),
        "position_operator_mode": pos_mode,
        "kmesh_coarse": list(km1),
        "kmesh_fine": list(km2),
        "mesh_max_diff": diff,
    }
    return build_property_payload(
        property_name="berry_curvature_dipole",
        category="topology",
        status=st,
        data=data,
        units={"D_tensor": unit_str, "D_per_cell": "Angstrom^3 (2D) or Angstrom^3 (3D)"},
        conventions={"bcd_formula": "D_{a,b} = int d^dk/(2pi)^d (-df0/dE) v_a Omega_b"},
        assumptions=["Fermi-surface Berry curvature dipole in independent-particle approximation"],
    )


def _enclosing_loop_berry_phase(
    interp: WannierInterpolator,
    k0_frac: np.ndarray,
    n_occ: int,
    ax1: int,
    ax2: int,
    *,
    radius_frac: float = 0.02,
    n_pts: int = 32,
) -> float:
    """Compute Berry phase in (-pi, pi] around a small circle in the (ax1, ax2) plane centered at k0_frac."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    kfs = np.repeat(k0_frac[None, :], n_pts, axis=0)
    kfs[:, ax1] += radius_frac * np.cos(thetas)
    kfs[:, ax2] += radius_frac * np.sin(thetas)
    _, V_loop = interp.solve_k(kfs, return_vectors=True)
    U_occ = V_loop[:, :, :n_occ]
    W = np.eye(n_occ, dtype=np.complex128)
    for i in range(n_pts):
        j = (i + 1) % n_pts
        M = interp._link_overlap(U_occ[i], U_occ[j], kfs[i], kfs[j])
        u, _, vh = np.linalg.svd(M)
        W = W @ (u @ vh)
    ang = float(np.angle(np.linalg.det(W)))
    if ang <= -math.pi + 1e-12:
        ang += 2.0 * math.pi
    return ang


def _enclosing_sphere_monopole_chern(
    interp: WannierInterpolator,
    k0_frac: np.ndarray,
    n_occ: int,
    *,
    radius_cart: float,
    n_theta: int = 12,
    n_phi: int = 16,
) -> tuple[float, float]:
    """Compute FHS monopole Chern charge on a closed sphere around a 3D k-point."""
    B_inv = np.linalg.inv(interp.model.rlat)
    thetas = np.linspace(0.0, math.pi, n_theta + 1)
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)

    u_grid = np.empty((n_theta + 1, n_phi, interp.nw, n_occ), dtype=np.complex128)
    k_grid = np.empty((n_theta + 1, n_phi, 3), dtype=np.float64)
    min_gap = float("inf")

    for it, th in enumerate(thetas):
        k_row = np.empty((n_phi, 3), dtype=np.float64)
        for ip, ph in enumerate(phis):
            dk_cart = radius_cart * np.array(
                [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)],
                dtype=np.float64,
            )
            k_row[ip] = k0_frac + B_inv @ dk_cart
        k_grid[it] = k_row
        E_row, V_row = interp.solve_k(k_row, return_vectors=True)
        u_grid[it] = V_row[:, :, :n_occ]
        if n_occ < interp.nw:
            min_gap = min(min_gap, float(np.min(E_row[:, n_occ] - E_row[:, n_occ - 1])))

    tot = 0.0
    for it in range(n_theta):
        for ip in range(n_phi):
            ip1 = (ip + 1) % n_phi
            U1 = np.linalg.det(interp._link_overlap(u_grid[it, ip], u_grid[it + 1, ip], k_grid[it, ip], k_grid[it + 1, ip]))
            U2 = np.linalg.det(interp._link_overlap(u_grid[it + 1, ip], u_grid[it + 1, ip1], k_grid[it + 1, ip], k_grid[it + 1, ip1]))
            U3 = np.linalg.det(interp._link_overlap(u_grid[it + 1, ip1], u_grid[it, ip1], k_grid[it + 1, ip1], k_grid[it, ip1]))
            U4 = np.linalg.det(interp._link_overlap(u_grid[it, ip1], u_grid[it, ip], k_grid[it, ip1], k_grid[it, ip]))
            tot += float(-np.angle(U1 * U2 * U3 * U4))
    return float(tot / (2.0 * math.pi)), float(min_gap)


def find_topological_nodes(
    model: WannierModel,
    *,
    n_occ: Optional[int] = None,
    kmesh: Optional[Sequence[int]] = None,
    gap_tol: float = 0.05,
) -> dict[str, Any]:
    """Search for Weyl, Dirac, and nodal-line candidates with local optimization and topological charge verification."""
    if model.dimension < 2:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Topological node search requires dimension >= 2 (got {model.dimension})"],
        )
        return build_property_payload(property_name="topological_nodes", category="topology", status=st, data=None)

    interp = WannierInterpolator(model)
    n_val = _infer_n_occ(model, n_occ, interp)
    if n_val is None or n_val <= 0 or n_val >= model.num_wann:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Node search requires 0 < n_occ < num_wann (got n_occ={n_val})"],
        )
        return build_property_payload(property_name="topological_nodes", category="topology", status=st, data=None)

    km = _normalize_kmesh(model, kmesh, default_2d=16, default_3d=10)
    kfs = _build_kgrid(km)
    E_grid = interp.solve_k(kfs, return_vectors=False)
    gaps = (E_grid[:, n_val] - E_grid[:, n_val - 1]).reshape(km)
    min_grid_gap = float(np.min(gaps))

    # Candidate local minima on periodic grid
    per = model.periodic_axis_indices
    cand_coords: list[tuple[float, np.ndarray]] = []
    it = np.ndindex(km)
    for idx in it:
        g0 = float(gaps[idx])
        if g0 > max(10.0 * gap_tol, 0.5):
            continue
        is_min = True
        for d0 in ((-1, 0, 1) if model.periodic_axes[0] else (0,)):
            for d1 in ((-1, 0, 1) if model.periodic_axes[1] else (0,)):
                for d2 in ((-1, 0, 1) if model.periodic_axes[2] else (0,)):
                    if d0 == 0 and d1 == 0 and d2 == 0:
                        continue
                    nb = ((idx[0] + d0) % km[0], (idx[1] + d1) % km[1], (idx[2] + d2) % km[2])
                    if float(gaps[nb]) < g0 - 1e-12:
                        is_min = False
                        break
                if not is_min:
                    break
            if not is_min:
                break
        if is_min:
            kf = np.array([idx[0] / km[0], idx[1] / km[1], idx[2] / km[2]], dtype=np.float64)
            cand_coords.append((g0, kf))

    # Ensure global minimum is always included
    g_min_idx = np.unravel_index(int(np.argmin(gaps)), km)
    cand_coords.append((min_grid_gap, np.array([g_min_idx[0] / km[0], g_min_idx[1] / km[1], g_min_idx[2] / km[2]], dtype=np.float64)))
    cand_coords.sort(key=lambda x: x[0])
    cand_coords = cand_coords[:24]

    def _gap_at_sub(x_sub: np.ndarray) -> float:
        kf = np.zeros(3, dtype=np.float64)
        for j, ax in enumerate(per):
            kf[ax] = x_sub[j]
        ev = interp.solve_k(kf[None, :], return_vectors=False)[0]
        return float(ev[n_val] - ev[n_val - 1])

    refined: list[tuple[np.ndarray, float, float]] = []
    for _, k_init in cand_coords:
        x0 = np.array([k_init[ax] for ax in per], dtype=np.float64)
        opt = minimize(_gap_at_sub, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 250})
        k_opt = np.zeros(3, dtype=np.float64)
        for j, ax in enumerate(per):
            k_opt[ax] = float(opt.x[j]) % 1.0
        g_opt = float(opt.fun)
        if g_opt > gap_tol:
            continue
        # Deduplicate modulo 1 on periodic axes
        dup = False
        for k_prev, _, _ in refined:
            dk = ((k_opt - k_prev + 0.5) % 1.0) - 0.5
            if float(np.linalg.norm(dk)) < 0.03:
                dup = True
                break
        if not dup:
            ev_opt = interp.solve_k(k_opt[None, :], return_vectors=False)[0]
            e_mid = 0.5 * float(ev_opt[n_val - 1] + ev_opt[n_val])
            refined.append((k_opt, g_opt, e_mid))

    b_norms = [float(np.linalg.norm(model.rlat[:, ax])) for ax in per]
    r_cart_sphere = 0.03 * min(b_norms)
    nodes_out: list[dict[str, Any]] = []

    for k_opt, g_opt, e_mid in refined:
        k_cart = model.rlat @ k_opt
        if model.dimension == 2:
            berry = _enclosing_loop_berry_phase(interp, k_opt, n_val, per[0], per[1], radius_frac=0.02, n_pts=32)
            is_pi = abs(abs(berry) - math.pi) < 0.35
            node_type = "dirac" if is_pi else "gap_minimum"
            nodes_out.append(
                {
                    "k_frac": k_opt,
                    "k_cart_Ainv": k_cart,
                    "gap_eV": g_opt,
                    "node_energy_eV": e_mid,
                    "node_type": node_type,
                    "berry_phase_rad": berry,
                    "chirality": None,
                }
            )
        else:
            chi, sphere_gap = _enclosing_sphere_monopole_chern(interp, k_opt, n_val, radius_cart=r_cart_sphere)
            chi_int = int(round(chi))
            if sphere_gap < 5e-4:
                # Sphere pierced a nodal line -> evaluate loop around candidate in (0, 2) or transverse plane
                loop_bp = _enclosing_loop_berry_phase(interp, k_opt, n_val, 0, 2, radius_frac=0.03, n_pts=32)
                nodes_out.append(
                    {
                        "k_frac": k_opt,
                        "k_cart_Ainv": k_cart,
                        "gap_eV": g_opt,
                        "node_energy_eV": e_mid,
                        "node_type": "nodal_line_candidate",
                        "berry_phase_rad": loop_bp,
                        "chirality": None,
                        "sphere_min_gap_eV": sphere_gap,
                    }
                )
            elif abs(chi - chi_int) < 0.1 and chi_int != 0:
                nodes_out.append(
                    {
                        "k_frac": k_opt,
                        "k_cart_Ainv": k_cart,
                        "gap_eV": g_opt,
                        "node_energy_eV": e_mid,
                        "node_type": "weyl",
                        "chirality": chi_int,
                        "monopole_chern_raw": chi,
                        "sphere_min_gap_eV": sphere_gap,
                    }
                )
            else:
                loop_bp = _enclosing_loop_berry_phase(interp, k_opt, n_val, 0, 1, radius_frac=0.03, n_pts=32)
                nodes_out.append(
                    {
                        "k_frac": k_opt,
                        "k_cart_Ainv": k_cart,
                        "gap_eV": g_opt,
                        "node_energy_eV": e_mid,
                        "node_type": "dirac_or_trivial_crossing" if abs(abs(loop_bp) - math.pi) < 0.35 else "gap_minimum",
                        "chirality": 0,
                        "monopole_chern_raw": chi,
                        "berry_phase_rad": loop_bp,
                        "sphere_min_gap_eV": sphere_gap,
                    }
                )

    st = PropertyStatus(
        execution="computed",
        integration="approximate",
        operator_quality="computed",
        reference_validation="unsupported",
    )
    data = {
        "n_occ": n_val,
        "kmesh": list(km),
        "gap_tol_eV": float(gap_tol),
        "min_grid_gap_eV": min_grid_gap,
        "n_nodes": len(nodes_out),
        "nodes": nodes_out,
    }
    return build_property_payload(
        property_name="topological_nodes",
        category="topology",
        status=st,
        data=data,
        units={"gap_eV": "eV", "k_cart_Ainv": "1/Angstrom", "berry_phase_rad": "rad"},
        conventions={"chirality": "FHS monopole Chern number on enclosing sphere"},
        assumptions=["Coarse grid local-minima search + Nelder-Mead continuous refinement"],
    )


def compute_slab_surface_spectrum(
    model: WannierModel,
    *,
    open_axis: int = 2,
    n_layers: int = 12,
    k_parallel: Optional[Sequence[Sequence[float]]] = None,
    fermi_energy_eV: Optional[float] = None,
    eta: float = 0.05,
    n_k_default: int = 41,
) -> dict[str, Any]:
    """Build open-boundary slab/ribbon Hamiltonian along open_axis and compute surface/edge weights & Fermi-arc intensity."""
    ax_open = int(open_axis)
    if ax_open not in (0, 1, 2):
        raise AWError(ERR_INPUT_INVALID, f"open_axis must be 0, 1, or 2, got {open_axis}")
    if not model.periodic_axes[ax_open]:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"open_axis={ax_open} is not periodic in model.periodic_axes={list(model.periodic_axes)}"],
        )
        return build_property_payload(property_name="slab_surface_spectrum", category="topology", status=st, data=None)

    n_lay = max(2, int(n_layers))
    par_axes = [a for a in range(3) if a != ax_open]
    per_par = [a for a in par_axes if model.periodic_axes[a]]

    if k_parallel is not None:
        kp_arr = np.atleast_2d(np.asarray(k_parallel, dtype=np.float64))
        if kp_arr.shape[1] == 3:
            k_full = kp_arr.copy()
            k_full[:, ax_open] = 0.0
        elif kp_arr.shape[1] == 2:
            k_full = np.zeros((len(kp_arr), 3), dtype=np.float64)
            k_full[:, par_axes[0]] = kp_arr[:, 0]
            k_full[:, par_axes[1]] = kp_arr[:, 1]
        elif kp_arr.shape[1] == 1 and len(per_par) == 1:
            k_full = np.zeros((len(kp_arr), 3), dtype=np.float64)
            k_full[:, per_par[0]] = kp_arr[:, 0]
        else:
            raise AWError(ERR_INPUT_INVALID, f"Invalid k_parallel shape {kp_arr.shape}")
    else:
        if len(per_par) == 1:
            t = np.linspace(-0.5, 0.5, n_k_default)
            k_full = np.zeros((n_k_default, 3), dtype=np.float64)
            k_full[:, per_par[0]] = t
        elif len(per_par) == 2:
            # Surface BZ high-symmetry loop G -> X -> M -> Y -> G
            n_seg = max(8, n_k_default // 4)
            corners = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5), (0.0, 0.0)]
            pts = []
            for iseg in range(len(corners) - 1):
                u0, v0 = corners[iseg]
                u1, v1 = corners[iseg + 1]
                ts = np.linspace(0.0, 1.0, n_seg, endpoint=(iseg == len(corners) - 2))
                for t in ts:
                    q = np.zeros(3, dtype=np.float64)
                    q[par_axes[0]] = u0 + t * (u1 - u0)
                    q[par_axes[1]] = v0 + t * (v1 - v0)
                    pts.append(q)
            k_full = np.asarray(pts, dtype=np.float64)
        else:
            k_full = np.zeros((1, 3), dtype=np.float64)

    nw = model.num_wann
    n_slab = n_lay * nw
    nk = len(k_full)
    R_par = model.R.copy()
    R_par[:, ax_open] = 0
    dL_arr = model.R[:, ax_open]

    evals_out = np.empty((nk, n_slab), dtype=np.float64)
    w_top = np.empty((nk, n_slab), dtype=np.float64)
    w_bot = np.empty((nk, n_slab), dtype=np.float64)
    surf_layers = max(1, min(2, n_lay // 4))

    for ik in range(nk):
        kf = k_full[ik]
        ph = np.exp(2j * np.pi * (R_par @ kf)) / model.deg
        H_slab = np.zeros((n_slab, n_slab), dtype=np.complex128)
        S_slab = np.zeros((n_slab, n_slab), dtype=np.complex128) if model.S_R is not None else None
        for ir, dL in enumerate(dL_arr):
            if abs(int(dL)) >= n_lay:
                continue
            h_blk = ph[ir] * model.H_R[ir]
            s_blk = ph[ir] * model.S_R[ir] if model.S_R is not None else None
            l_start = max(0, -int(dL))
            l_end = min(n_lay, n_lay - int(dL))
            for l in range(l_start, l_end):
                lp = l + int(dL)
                r0, r1 = l * nw, (l + 1) * nw
                c0, c1 = lp * nw, (lp + 1) * nw
                H_slab[r0:r1, c0:c1] += h_blk
                if S_slab is not None and s_blk is not None:
                    S_slab[r0:r1, c0:c1] += s_blk

        H_slab = 0.5 * (H_slab + H_slab.conj().T)
        if S_slab is None:
            e, c = np.linalg.eigh(H_slab)
            evals_out[ik] = e
            probs = np.abs(c) ** 2
            w_bot[ik] = np.sum(probs[: surf_layers * nw, :], axis=0)
            w_top[ik] = np.sum(probs[(n_lay - surf_layers) * nw :, :], axis=0)
        else:
            S_slab = 0.5 * (S_slab + S_slab.conj().T)
            e, c = la.eigh(H_slab, S_slab)
            evals_out[ik] = e
            sc = S_slab @ c
            lw_mat = np.real(c.conj() * sc)
            w_bot[ik] = np.sum(lw_mat[: surf_layers * nw, :], axis=0)
            w_top[ik] = np.sum(lw_mat[(n_lay - surf_layers) * nw :, :], axis=0)

    ef_use = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
    spec_top = None
    spec_bot = None
    fermi_arc_grid = None
    if ef_use is not None:
        eta_val = max(1e-4, float(eta))
        lorentz = (eta_val / math.pi) / ((float(ef_use) - evals_out) ** 2 + eta_val ** 2)
        spec_top = np.sum(w_top * lorentz, axis=1)
        spec_bot = np.sum(w_bot * lorentz, axis=1)

    st = PropertyStatus(
        execution="computed",
        integration="approximate",
        operator_quality="computed",
        reference_validation="unsupported",
    )
    data = {
        "open_axis": ax_open,
        "parallel_axes": par_axes,
        "n_layers": n_lay,
        "surface_layer_count": surf_layers,
        "k_parallel_frac": k_full,
        "eigenvalues_eV": evals_out,
        "top_surface_weight": w_top,
        "bottom_surface_weight": w_bot,
        "fermi_energy_eV": float(ef_use) if ef_use is not None else None,
        "eta_eV": float(eta),
        "surface_spectral_top": spec_top,
        "surface_spectral_bottom": spec_bot,
        "fermi_arc_grid": fermi_arc_grid,
    }
    return build_property_payload(
        property_name="slab_surface_spectrum",
        category="topology",
        status=st,
        data=data,
        units={"eigenvalues_eV": "eV", "surface_spectral_top": "states/eV", "k_parallel_frac": "fractional"},
        conventions={"boundary": "open_slab_no_reconstruction"},
        assumptions=["Ideal unrelaxed slab truncation along open_axis"],
    )


def _resolve_mirror_blocks(
    model: WannierModel,
    mirror_operator_R: Any,
    mirror_name: str,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, str]]:
    """Resolve mirror operator into (R, deg, blocks_R, source_label)."""
    if mirror_operator_R is not None:
        if isinstance(mirror_operator_R, ProjectedOperatorRecord):
            return mirror_operator_R.R, mirror_operator_R.deg, mirror_operator_R.blocks_R, f"record:{mirror_operator_R.name}"
        arr = np.asarray(mirror_operator_R, dtype=np.complex128)
        if arr.shape == (model.num_wann, model.num_wann):
            blocks = np.zeros_like(model.H_R)
            idx0 = np.where((model.R[:, 0] == 0) & (model.R[:, 1] == 0) & (model.R[:, 2] == 0))[0]
            if len(idx0):
                blocks[idx0[0]] = arr
            else:
                return np.array([[0, 0, 0]], dtype=np.int64), np.array([1.0]), arr[None, :, :], "explicit_onsite"
            return model.R, model.deg, blocks, "explicit_onsite"
        if arr.shape == model.H_R.shape:
            return model.R, model.deg, arr, "explicit_R"
        raise AWError(ERR_INPUT_INVALID, f"Invalid mirror_operator_R shape {arr.shape}")

    if mirror_name in model.extra_operators_R:
        rec = model.extra_operators_R[mirror_name]
        return rec.R, rec.deg, rec.blocks_R, f"extra_operators_R:{mirror_name}"
    for key, rec in model.extra_operators_R.items():
        if rec.kind == "symmetry" and (mirror_name in key or key.endswith(mirror_name)):
            return rec.R, rec.deg, rec.blocks_R, f"extra_operators_R:{key}"
    return None


def compute_mirror_chern(
    model: WannierModel,
    *,
    mirror_operator_R: Any = None,
    mirror_name: str = "mirror_z",
    n_occ: Optional[int] = None,
    axis_perp: int = 2,
    k_perp: float = 0.0,
    n_grid: int = 24,
) -> dict[str, Any]:
    """Compute Mirror Chern number C_M = (C_+ - C_-)/2 on a mirror-invariant 2D plane."""
    ax_p = int(axis_perp)
    if ax_p not in (0, 1, 2):
        raise AWError(ERR_INPUT_INVALID, f"axis_perp must be 0, 1, or 2, got {axis_perp}")
    plane = tuple(a for a in range(3) if a != ax_p)
    if not (model.periodic_axes[plane[0]] and model.periodic_axes[plane[1]]):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Mirror plane {plane} is not periodic in model.periodic_axes={list(model.periodic_axes)}"],
        )
        return build_property_payload(property_name="mirror_chern", category="topology", status=st, data=None)

    resolved = _resolve_mirror_blocks(model, mirror_operator_R, mirror_name)
    if resolved is None:
        st = PropertyStatus(
            execution="computed",
            integration="unsupported",
            operator_quality="missing_operators",
            reference_validation="unsupported",
            notes=[f"Mirror symmetry operator {mirror_name!r} not provided in mirror_operator_R or model.extra_operators_R"],
        )
        return build_property_payload(
            property_name="mirror_chern",
            category="topology",
            status=st,
            data={"mirror_chern": None, "c_plus": None, "c_minus": None, "mirror_name": mirror_name},
        )

    m_R, m_deg, m_blocks, m_src = resolved
    interp = WannierInterpolator(model)
    n_val = _infer_n_occ(model, n_occ, interp)
    if n_val is None or n_val <= 0 or n_val >= model.num_wann:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Mirror Chern requires 0 < n_occ < num_wann (got n_occ={n_val})"],
        )
        return build_property_payload(property_name="mirror_chern", category="topology", status=st, data=None)

    def _run_mirror_fhs(n: int) -> dict[str, Any]:
        ax1, ax2 = plane
        k_grid = np.zeros((n, n, 3), dtype=np.float64)
        for ix in range(n):
            k_grid[ix, :, ax1] = ix / n
            k_grid[ix, :, ax2] = np.arange(n) / n
            k_grid[ix, :, ax_p] = float(k_perp)
        k_flat = k_grid.reshape(-1, 3)
        E_all, C_all = interp.solve_k(k_flat, return_vectors=True)
        M_all = interp.bloch_eval(m_blocks, k_flat, R=m_R, deg=m_deg, hermitize=False)
        H_all = interp.bloch_H(k_flat)
        S_all = interp.bloch_S(k_flat) if model.S_R is not None else None

        min_gap = float(np.min(E_all[:, n_val] - E_all[:, n_val - 1]))
        max_comm = 0.0
        min_m_split = float("inf")
        n_plus_ref: Optional[int] = None
        sector_mismatch = False

        u_plus_list = []
        u_minus_list = []
        for ik in range(len(k_flat)):
            Mk = M_all[ik]
            Hk = H_all[ik]
            # Detect Hermitian (M^2=+I) vs anti-Hermitian (M^2=-I, spinful)
            anti_norm = float(np.max(np.abs(Mk + Mk.conj().T)))
            herm_norm = float(np.max(np.abs(Mk - Mk.conj().T)))
            if herm_norm > anti_norm:
                Mk_h = 0.5 * (-1j * Mk + (-1j * Mk).conj().T)
            else:
                Mk_h = 0.5 * (Mk + Mk.conj().T)

            if S_all is None:
                comm = float(np.max(np.abs(Hk @ Mk_h - Mk_h @ Hk)))
            else:
                Sinv = np.linalg.inv(S_all[ik])
                comm = float(np.max(np.abs((Sinv @ Hk) @ (Sinv @ Mk_h) - (Sinv @ Mk_h) @ (Sinv @ Hk))))
            max_comm = max(max_comm, comm)

            U_occ = C_all[ik, :, :n_val]
            M_occ = U_occ.conj().T @ Mk_h @ U_occ
            M_occ = 0.5 * (M_occ + M_occ.conj().T)
            m_vals, m_vecs = np.linalg.eigh(M_occ)
            min_m_split = min(min_m_split, float(np.min(np.abs(m_vals))))
            idx_p = np.where(m_vals >= 0.0)[0]
            idx_m = np.where(m_vals < 0.0)[0]
            if n_plus_ref is None:
                n_plus_ref = len(idx_p)
            elif len(idx_p) != n_plus_ref:
                sector_mismatch = True
            u_plus_list.append(U_occ @ m_vecs[:, idx_p])
            u_minus_list.append(U_occ @ m_vecs[:, idx_m])

        if sector_mismatch or n_plus_ref in (0, n_val):
            # If one sector is empty, its Chern is 0
            pass

        def _fhs_sector(u_list: list[np.ndarray], n_sec: int) -> float:
            if n_sec == 0:
                return 0.0
            ug = [[u_list[ix * n + iy] for iy in range(n)] for ix in range(n)]
            tot = 0.0
            for ix in range(n):
                ix1 = (ix + 1) % n
                for iy in range(n):
                    iy1 = (iy + 1) % n
                    k00 = k_grid[ix, iy]
                    k10 = k00.copy(); k10[ax1] += 1.0 / n
                    k11 = k10.copy(); k11[ax2] += 1.0 / n
                    k01 = k00.copy(); k01[ax2] += 1.0 / n
                    U1 = np.linalg.det(interp._link_overlap(ug[ix][iy], ug[ix1][iy], k00, k10))
                    U2 = np.linalg.det(interp._link_overlap(ug[ix1][iy], ug[ix1][iy1], k10, k11))
                    U3 = np.linalg.det(interp._link_overlap(ug[ix1][iy1], ug[ix][iy1], k11, k01))
                    U4 = np.linalg.det(interp._link_overlap(ug[ix][iy1], ug[ix][iy], k01, k00))
                    tot += float(-np.angle(U1 * U2 * U3 * U4))
            return float(tot / (2.0 * math.pi))

        assert n_plus_ref is not None
        c_p = _fhs_sector(u_plus_list, n_plus_ref) if not sector_mismatch else float("nan")
        c_m = _fhs_sector(u_minus_list, n_val - n_plus_ref) if not sector_mismatch else float("nan")
        return {
            "c_plus": c_p,
            "c_minus": c_m,
            "mirror_chern": 0.5 * (c_p - c_m) if not sector_mismatch else None,
            "min_gap_eV": min_gap,
            "max_comm_eV": max_comm,
            "min_mirror_eig_abs": min_m_split,
            "sector_mismatch": sector_mismatch,
        }

    n1 = max(8, int(n_grid))
    n2 = max(n1 + 4, int(math.ceil(1.5 * n1)))
    r1 = _run_mirror_fhs(n1)
    r2 = _run_mirror_fhs(n2)

    op_qual = "approximate" if model.S_R is not None else "computed"
    if r2["sector_mismatch"] or r2["mirror_chern"] is None:
        st = PropertyStatus(
            execution="computed",
            integration="failed",
            operator_quality=op_qual,
            reference_validation="unsupported",
            notes=["Mirror sector occupation count varies across k-plane (mirror symmetry broken or gap closed)"],
        )
        return build_property_payload(property_name="mirror_chern", category="topology", status=st, data=r2)

    cm = float(r2["mirror_chern"])
    cm1 = float(r1["mirror_chern"])
    comm_ok = r2["max_comm_eV"] <= 1e-3
    gap_ok = min(r1["min_gap_eV"], r2["min_gap_eV"]) > 1e-4
    conv = comm_ok and gap_ok and (abs(cm - cm1) < 1e-3) and (abs(round(cm) - cm) < 1e-3)

    notes: list[str] = []
    if not comm_ok:
        notes.append(f"[H, M] commutation residual {r2['max_comm_eV']:.3e} eV > 1e-3 eV on plane")
    if not gap_ok:
        notes.append(f"Direct gap on mirror plane too small: {r2['min_gap_eV']:.3e} eV")
    if model.S_R is not None:
        notes.append("Non-orthogonal AO mirror Chern uses S-metric midpoint overlap approximation")

    st = PropertyStatus(
        execution="computed",
        integration="converged" if conv else "not_converged",
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "mirror_name": mirror_name,
        "mirror_source": m_src,
        "axis_perp": ax_p,
        "k_perp": float(k_perp),
        "n_occ": n_val,
        "c_plus": int(round(r2["c_plus"])),
        "c_minus": int(round(r2["c_minus"])),
        "mirror_chern": int(round(cm)) if abs(round(cm) - cm) < 1e-3 else cm,
        "mirror_chern_raw": cm,
        "mirror_chern_coarse": cm1,
        "max_commutator_eV": r2["max_comm_eV"],
        "min_direct_gap_eV": min(r1["min_gap_eV"], r2["min_gap_eV"]),
        "converged": bool(conv),
    }
    return build_property_payload(
        property_name="mirror_chern",
        category="topology",
        status=st,
        data=data,
        units={"mirror_chern": "dimensionless", "max_commutator_eV": "eV"},
        conventions={"mirror_chern_def": "C_M = (C_+ - C_-) / 2"},
        assumptions=["[H(k), M(k)] = 0 on mirror-invariant plane"],
    )


def check_wannier_gauge_obstruction(
    model: WannierModel,
    *,
    n_occ: Optional[int] = None,
    kmesh: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    """Diagnose Wannier gauge obstructions: gap closure, Kramers splitting at TRIMs, H(R) decay, Berry spikes, Chern/Z2."""
    interp = WannierInterpolator(model)
    n_val = _infer_n_occ(model, n_occ, interp)
    km = _normalize_kmesh(model, kmesh, default_2d=16, default_3d=8, default_1d=32)
    kfs = _build_kgrid(km)
    E_grid = interp.solve_k(kfs, return_vectors=False)

    min_direct_gap: Optional[float] = None
    if n_val is not None and 0 < n_val < model.num_wann:
        min_direct_gap = float(np.min(E_grid[:, n_val] - E_grid[:, n_val - 1]))

    # TRS & TRIM Kramers splitting
    trs_info = interp.check_trs(tol_eV=1e-4)
    trims = generate_trims(model.periodic_axes)
    E_trims = interp.solve_k(trims, return_vectors=False)
    max_kramers_split: Optional[float] = None
    if model.num_wann >= 2 and model.num_wann % 2 == 0 and model.spin_mode.value != "spinless":
        diffs = np.abs(E_trims[:, 1::2] - E_trims[:, 0::2])
        max_kramers_split = float(np.max(diffs))

    # H(R) real-space decay
    hr_decay = model.audit_hr_decay()
    hr_edge_ratio = float(hr_decay["edge_to_origin_ratio"])

    # Berry curvature peak & smoothness check
    omega_max: Optional[float] = None
    omega_median: Optional[float] = None
    omega_spike_ratio: Optional[float] = None
    if model.dimension >= 2 and n_val is not None and 0 < n_val < model.num_wann:
        occ_mat = np.zeros((len(kfs), model.num_wann), dtype=np.float64)
        occ_mat[:, :n_val] = 1.0
        bres = _berry_all_terms_batch(interp, kfs, occ_mat)
        norms = np.linalg.norm(bres["omega_total"], axis=1)
        omega_max = float(np.max(norms))
        omega_median = float(np.median(norms))
        omega_spike_ratio = float(omega_max / max(omega_median, 1e-8))

    # Topological Chern / Z2 obstruction flags for occupied manifold
    chern_nonzero = False
    z2_nonzero = False
    topo_summary: dict[str, Any] = {}
    if model.dimension == 2 and n_val is not None and 0 < n_val < model.num_wann and min_direct_gap is not None and min_direct_gap > 1e-4:
        per = model.periodic_axis_indices
        c_res = interp.fhs_chern_2d(16, n_val, plane_axes=(per[0], per[1]), check_convergence=False)
        chern_int = int(round(c_res["chern"]))
        topo_summary["chern"] = chern_int
        chern_nonzero = chern_int != 0
        if trs_info["trs_ok"] and n_val % 2 == 0:
            z_res = interp.wilson_loop_z2_2d(16, 17, n_val, plane_axes=(per[0], per[1]), check_convergence=False)
            topo_summary["z2"] = z_res.get("z2")
            z2_nonzero = z_res.get("z2") == 1

    reasons: list[str] = []
    if min_direct_gap is not None and min_direct_gap <= 1e-3:
        reasons.append(f"small_or_closed_direct_gap ({min_direct_gap:.3e} eV)")
    if not trs_info["trs_ok"]:
        reasons.append(f"trs_broken ({trs_info['trs_max_diff_eV']:.3e} eV)")
    if max_kramers_split is not None and max_kramers_split > 1e-3:
        reasons.append(f"trim_kramers_splitting ({max_kramers_split:.3e} eV)")
    if hr_edge_ratio > 1e-2:
        reasons.append(f"slow_hr_decay (edge_to_origin_ratio={hr_edge_ratio:.3e})")
    if chern_nonzero:
        reasons.append(f"nonzero_chern (C={topo_summary['chern']}: topological obstruction to localized Wannier gauge)")
    if z2_nonzero:
        reasons.append("nonzero_z2 (Z2=1: TRS Wannier obstruction for occupied subspace)")
    if omega_spike_ratio is not None and omega_spike_ratio > 1e3 and omega_max is not None and omega_max > 10.0:
        reasons.append(f"berry_curvature_spike (max={omega_max:.2f} A^2, spike_ratio={omega_spike_ratio:.1f})")

    st = PropertyStatus(
        execution="computed",
        integration="approximate",
        operator_quality="computed",
        reference_validation="unsupported",
        notes=reasons,
    )
    data = {
        "n_occ": n_val,
        "min_direct_gap_eV": min_direct_gap,
        "trs_ok": bool(trs_info["trs_ok"]),
        "trs_max_diff_eV": float(trs_info["trs_max_diff_eV"]),
        "max_trim_kramers_splitting_eV": max_kramers_split,
        "hr_decay": hr_decay,
        "omega_max_A2": omega_max,
        "omega_median_A2": omega_median,
        "omega_spike_ratio": omega_spike_ratio,
        "topological_invariants": topo_summary,
        "obstruction_detected": len(reasons) > 0,
        "obstruction_reasons": reasons,
    }
    return build_property_payload(
        property_name="wannier_gauge_obstruction",
        category="topology",
        status=st,
        data=data,
        units={"min_direct_gap_eV": "eV", "omega_max_A2": "Angstrom^2"},
        conventions={"kramers_check": "spinful even-band adjacent splitting at TRIMs"},
        assumptions=["Diagnostic indicators on provided WannierModel"],
    )


def register_properties(registry: Any) -> None:
    """Register all topological and Berry-phase property calculators with `PropertyRegistry`."""
    from .registry import PropertySpec

    specs = (
        PropertySpec(
            name="berry_curvature_grid",
            category="topology",
            calculator=compute_berry_curvature_grid,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=("Independent-particle WYSV06 4-term Berry curvature",),
            description="4-term DD/DA+AD/bar/AA Berry curvature vector across BZ k-grid",
        ),
        PropertySpec(
            name="zak_phase",
            category="topology",
            calculator=compute_zak_phase,
            required_operators=(),
            optional_operators=("S_R",),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=("Non-Abelian Wilson loop across 1D periodic axis",),
            description="1D/multi-band Wilson-loop Zak/Berry phase gamma in (-pi, pi]",
        ),
        PropertySpec(
            name="chern",
            category="topology",
            calculator=compute_chern,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(2, 3),
            assumptions=("Direct insulating gap on 2D plane",),
            description="FHS discrete Chern number with Berry integral cross-check and convergence",
        ),
        PropertySpec(
            name="z2",
            category="topology",
            calculator=compute_z2,
            required_operators=(),
            optional_operators=("S_R",),
            requires_fermi=False,
            supported_dimensions=(2, 3),
            assumptions=("Time-reversal symmetry preserved", "Direct insulating gap"),
            description="2D WCC/Wilson-loop Z2 and 3D (nu0; nu1 nu2 nu3) topological invariants",
        ),
        PropertySpec(
            name="ahc",
            category="topology",
            calculator=compute_ahc,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(2, 3),
            assumptions=("Intrinsic Berry-curvature anomalous Hall conductivity",),
            description="Anomalous Hall conductivity tensor in e^2/h (2D) or S/cm (3D)",
        ),
        PropertySpec(
            name="berry_curvature_dipole",
            category="topology",
            calculator=compute_berry_curvature_dipole,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=True,
            supported_dimensions=(2, 3),
            assumptions=("Fermi-surface Berry curvature dipole",),
            description="Berry curvature dipole tensor D_{alpha,beta}",
        ),
        PropertySpec(
            name="topological_nodes",
            category="topology",
            calculator=find_topological_nodes,
            required_operators=(),
            optional_operators=("S_R",),
            requires_fermi=False,
            supported_dimensions=(2, 3),
            assumptions=("Grid local minima + Nelder-Mead refinement + enclosing manifold charge",),
            description="Weyl, Dirac, and nodal-line search with topological charge verification",
        ),
        PropertySpec(
            name="slab_surface_spectrum",
            category="topology",
            calculator=compute_slab_surface_spectrum,
            required_operators=(),
            optional_operators=("S_R",),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=("Ideal open-boundary slab truncation along open_axis",),
            description="Open-boundary slab/edge band structure, layer weights, and Fermi-arc intensity",
        ),
        PropertySpec(
            name="mirror_chern",
            category="topology",
            calculator=compute_mirror_chern,
            required_operators=(),
            optional_operators=("extra_operators_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(2, 3),
            assumptions=("[H(k), M(k)] = 0 on mirror-invariant plane",),
            description="Mirror Chern number C_M = (C_+ - C_-)/2 on mirror-invariant plane",
        ),
        PropertySpec(
            name="wannier_gauge_obstruction",
            category="topology",
            calculator=check_wannier_gauge_obstruction,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(0, 1, 2, 3),
            assumptions=("Heuristic and topological obstruction checks on WannierModel",),
            description="Wannier gauge obstruction diagnostics (gap, TRIM Kramers, H(R) decay, Berry spikes, Chern/Z2)",
        ),
    )
    for sp in specs:
        registry.register(sp)


__all__ = [
    "check_wannier_gauge_obstruction",
    "compute_ahc",
    "compute_berry_curvature_dipole",
    "compute_berry_curvature_grid",
    "compute_chern",
    "compute_mirror_chern",
    "compute_slab_surface_spectrum",
    "compute_z2",
    "compute_zak_phase",
    "find_topological_nodes",
    "register_properties",
]
