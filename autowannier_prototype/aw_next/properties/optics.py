"""Linear and nonlinear optical response calculators (JDOS, linear optics, shift/injection, CPGE, SHG, NLH, magneto-optics)."""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from ..constants import (
    CONVENTIONS,
    E2_OVER_EPS0,
    E2_OVER_H_SI,
    E_CHARGE_SI,
    HBAR_EV_S,
    H_PLANCK_SI,
    KB_EV_PER_K,
)
from ..interpolation import WannierInterpolator
from ..ir import AWError, ERR_INPUT_INVALID
from ..model import WannierModel
from ..status import PropertyStatus
from .electronic import (
    _broadening_kernel,
    _build_kgrid,
    _fermi_dirac,
    _infer_spin_factor,
    _refine_kmesh,
    _validate_kmesh,
)
from .registry import PropertyRegistry, PropertySpec, build_property_payload
from .topology import _berry_band_resolved_batch, _fermi_deriv

_HBAR_SI: float = H_PLANCK_SI / (2.0 * math.pi)
_E2_OVER_HBAR_SI: float = 2.0 * math.pi * E2_OVER_H_SI
_G0_GRAPHENE_SI: float = 0.25 * _E2_OVER_HBAR_SI
_C_LIGHT_SI: float = 299792458.0
_EPS0_SI: float = E_CHARGE_SI / (E2_OVER_EPS0 * 1e-10)
_Z0_SI: float = 1.0 / (_EPS0_SI * _C_LIGHT_SI)

_IPA_CAVEATS: tuple[str, ...] = (
    "Independent-particle approximation (IPA): excitonic / electron-hole interaction effects omitted",
    "Local-field effects (LFE) and electron-phonon / impurity renormalization omitted unless broadened phenomenologically",
)


def _resolve_omega_grid(omega_eV: Optional[Sequence[float]], *, default_max: float = 5.0, n_pts: int = 200) -> np.ndarray:
    if omega_eV is None:
        return np.linspace(0.05, default_max, n_pts, dtype=np.float64)
    arr = np.asarray(omega_eV, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise AWError(ERR_INPUT_INVALID, "omega_eV must be a non-empty sequence of positive finite energies [eV]")
    return arr


def _resolve_occupations(
    model: WannierModel,
    interp: WannierInterpolator,
    k_fracs: np.ndarray,
    *,
    fermi_energy_eV: Optional[float],
    n_occ: Optional[int],
    temperature_K: float,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[float], Optional[int], str]:
    """Solve H(k) and resolve occupations without silently defaulting missing Ef to 0.0."""
    E_all, C_all = interp.solve_k(k_fracs, return_vectors=True)
    ef_use = float(fermi_energy_eV) if fermi_energy_eV is not None else model.fermi_energy_eV

    if n_occ is not None and fermi_energy_eV is None:
        nv = int(n_occ)
        if not (0 <= nv <= model.num_wann):
            raise AWError(ERR_INPUT_INVALID, f"n_occ={nv} out of range 0..{model.num_wann}")
        occ = np.zeros_like(E_all)
        occ[:, :nv] = 1.0
        return E_all, C_all, occ, ef_use, nv, "fixed_n_occ"

    if ef_use is not None:
        occ = _fermi_dirac(E_all, float(ef_use), temperature_K)
        return E_all, C_all, occ, float(ef_use), None, "fermi_dirac"

    if model.n_valence is not None:
        nv = int(model.n_valence) - int(model.semicore_excluded_bands or 0)
        if 0 < nv <= model.num_wann:
            occ = np.zeros_like(E_all)
            occ[:, :nv] = 1.0
            return E_all, C_all, occ, None, nv, "inferred_n_valence"

    return E_all, C_all, None, None, None, "missing_fermi"


def _position_op_status(model: WannierModel, *, allow_velocity_gauge: bool = False) -> tuple[str, list[str]]:
    if model.r_R is None or model.position_operator_mode == "missing":
        note = "position operator r_R is missing"
        if allow_velocity_gauge:
            note += "; using velocity-gauge interband dipole r_nm = i*v_nm/(E_m - E_n) (omits intra-unit-cell A_W)"
        return "missing_operators", [note]
    if model.position_operator_mode == "finite_diff_fallback":
        return "approximate", ["position_operator_mode='finite_diff_fallback' is approximate"]
    return "computed", []


def _bloch_d2S(
    interp: WannierInterpolator,
    k_fracs: np.ndarray,
    alpha: int,
    beta: int,
    *,
    chunk: int = 1024,
) -> np.ndarray:
    """Evaluate Cartesian second derivative d^2 S(k) / (dk_alpha dk_beta), Hermitianized."""
    fn = getattr(interp, "bloch_d2S", None)
    if callable(fn):
        return fn(k_fracs, alpha, beta, chunk=chunk)
    kfs = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
    nk = len(kfs)
    if interp.model.S_R is None:
        return np.zeros((nk, interp.nw, interp.nw), dtype=np.complex128)
    out = np.empty((nk, interp.nw, interp.nw), dtype=np.complex128)
    factor = (-interp.R_cart[:, alpha] * interp.R_cart[:, beta]) / interp.deg
    for s in range(0, nk, chunk):
        kf = kfs[s : s + chunk]
        ph = np.exp(2j * np.pi * (kf @ interp.R.T)) * factor[None, :]
        dk = np.tensordot(ph, interp.model.S_R, axes=([1], [0]))
        out[s : s + chunk] = 0.5 * (dk + np.swapaxes(dk.conj(), -1, -2))
    return out


def _extract_band_matrices(
    interp: WannierInterpolator,
    k_fracs: np.ndarray,
    *,
    E_all: np.ndarray,
    C_all: np.ndarray,
    need_gen_deriv: bool = False,
    deg_tol: float = 1e-5,
    eta_deg: float = 0.0,
    allow_velocity_gauge: bool = True,
) -> dict[str, Any]:
    """Compute band-basis velocity v^a, dipole r^a, and optionally covariant derivative r^b_{nm;a}."""
    model = interp.model
    nk = len(k_fracs)
    nw = model.num_wann

    dH_all = [interp.bloch_dH(k_fracs, a) for a in range(3)]
    dS_all = [interp.bloch_dS(k_fracs, a) for a in range(3)] if model.S_R is not None else None
    has_r = (model.r_R is not None) and (model.position_operator_mode != "missing")
    if has_r:
        AW_all = [interp.bloch_AW(k_fracs, a) for a in range(3)]
    else:
        AW_all = []

    if need_gen_deriv:
        d2H_all = {(a, b): interp.bloch_d2H(k_fracs, a, b) for a in range(3) for b in range(a, 3)}
        d2S_all = (
            {(a, b): _bloch_d2S(interp, k_fracs, a, b) for a in range(3) for b in range(a, 3)}
            if dS_all is not None
            else {}
        )
        if has_r:
            dAW_all = {(a, b): interp.bloch_dAW(k_fracs, a, b) for a in range(3) for b in range(3)}
        else:
            dAW_all = {}
    else:
        d2H_all = {}
        d2S_all = {}
        dAW_all = {}

    v_all = np.zeros((nk, 3, nw, nw), dtype=np.complex128)
    r_all = np.zeros((nk, 3, nw, nw), dtype=np.complex128)
    r_deriv_all = np.zeros((nk, 3, 3, nw, nw), dtype=np.complex128) if need_gen_deriv else None

    for ik in range(nk):
        E = E_all[ik]
        C = C_all[ik]
        clusters = interp.cluster_degenerate_bands(E, deg_tol=deg_tol)
        diff_cluster = clusters[:, None] != clusters[None, :]
        same_cluster = ~diff_cluster
        dE_mn = E[None, :] - E[:, None]  # E_n - E_m
        E_avg = 0.5 * (E[:, None] + E[None, :])

        D_list: list[np.ndarray] = []
        Abar_list: list[np.ndarray] = []
        v_list: list[np.ndarray] = []
        Hbar_list: list[np.ndarray] = []
        Sbar_list: list[np.ndarray] = []

        for a in range(3):
            Hbar = C.conj().T @ dH_all[a][ik] @ C
            Hbar = 0.5 * (Hbar + Hbar.conj().T)
            Hbar_list.append(Hbar)
            if dS_all is not None:
                Sbar = C.conj().T @ dS_all[a][ik] @ C
                Sbar = 0.5 * (Sbar + Sbar.conj().T)
                v_a = Hbar - E_avg * Sbar
                Sbar_list.append(Sbar)
            else:
                v_a = Hbar
            v_a = 0.5 * (v_a + v_a.conj().T)
            v_list.append(v_a)
            v_all[ik, a] = v_a

            Da = interp.compute_D_tilde(
                E,
                C,
                dH_all[a][ik],
                dS_all[a][ik] if dS_all is not None else None,
                deg_tol=deg_tol,
                eta=eta_deg,
            )
            D_list.append(Da)

            if has_r:
                Abar = C.conj().T @ AW_all[a][ik] @ C
                Abar = 0.5 * (Abar + Abar.conj().T)
                Abar_list.append(Abar)
                # Interband dipole r^a_{nm} = Abar^a_{nm} + i * D^a_{nm} between distinct clusters
                ra = np.where(diff_cluster, Abar + 1j * Da, 0.0 + 0.0j)
            elif allow_velocity_gauge:
                Abar_list.append(np.zeros((nw, nw), dtype=np.complex128))
                ra = np.where(diff_cluster, 1j * Da, 0.0 + 0.0j)
            else:
                Abar_list.append(np.zeros((nw, nw), dtype=np.complex128))
                ra = np.zeros((nw, nw), dtype=np.complex128)
            ra = 0.5 * (ra + ra.conj().T)
            r_all[ik, a] = ra

        if need_gen_deriv:
            assert r_deriv_all is not None
            for a in range(3):
                Da = D_list[a]
                Abar_a = Abar_list[a]
                A_intra_a = np.where(same_cluster, Abar_a, 0.0 + 0.0j)
                v_diag_a = np.real(np.diag(v_list[a]))
                Delta_a = v_diag_a[:, None] - v_diag_a[None, :]  # v^a_n - v^a_m = d_a (E_n - E_m)
                Sa = Sbar_list[a] if dS_all is not None else None

                for b in range(3):
                    lo, hi = (a, b) if a <= b else (b, a)
                    H_ab_bar = C.conj().T @ d2H_all[(lo, hi)][ik] @ C
                    H_ab_bar = 0.5 * (H_ab_bar + H_ab_bar.conj().T)

                    vb = v_list[b]
                    if Sa is not None:
                        Hbar_b = Hbar_list[b]
                        Sbar_b = Sbar_list[b]
                        S_ab_bar = C.conj().T @ d2S_all[(lo, hi)][ik] @ C
                        S_ab_bar = 0.5 * (S_ab_bar + S_ab_bar.conj().T)
                        dHb_da = H_ab_bar + (Hbar_b @ Da - Da @ Hbar_b) - 0.5 * (Sa @ Hbar_b + Hbar_b @ Sa)
                        dSb_da = S_ab_bar + (Sbar_b @ Da - Da @ Sbar_b) - 0.5 * (Sa @ Sbar_b + Sbar_b @ Sa)
                        dv_b_da = dHb_da - E_avg * dSb_da - 0.5 * (v_diag_a[:, None] + v_diag_a[None, :]) * Sbar_b
                    else:
                        dv_b_da = H_ab_bar + (vb @ Da - Da @ vb)

                    # d_a(D^b)_{nm} = (dv_b_da_{nm} + v^b_{nm} * Delta^a_{nm} / dE_{nm}) / dE_{nm}
                    # where dE_{nm} = E_m - E_n = dE_mn[n, m]
                    dDb_da = np.zeros((nw, nw), dtype=np.complex128)
                    if eta_deg > 0.0:
                        denom = dE_mn * dE_mn + eta_deg * eta_deg
                        inv_dE = np.where(diff_cluster, dE_mn / np.where(denom > 0.0, denom, 1.0), 0.0)
                    else:
                        inv_dE = np.where(diff_cluster & (np.abs(dE_mn) > 0.0), 1.0 / np.where(np.abs(dE_mn) > 0.0, dE_mn, 1.0), 0.0)

                    dDb_da = (dv_b_da + vb * Delta_a * inv_dE) * inv_dE
                    dDb_da = np.where(diff_cluster, dDb_da, 0.0 + 0.0j)

                    if has_r:
                        dAW_ab_bar = C.conj().T @ dAW_all[(a, b)][ik] @ C
                        dAW_ab_bar = 0.5 * (dAW_ab_bar + dAW_ab_bar.conj().T)
                        Ab = Abar_list[b]
                        dAb_da = dAW_ab_bar + (Ab @ Da - Da @ Ab)
                        if Sa is not None:
                            dAb_da = dAb_da - 0.5 * (Sa @ Ab + Ab @ Sa)
                        dr_b_da = np.where(diff_cluster, dAb_da + 1j * dDb_da, 0.0 + 0.0j)
                    elif allow_velocity_gauge:
                        dr_b_da = 1j * dDb_da
                    else:
                        dr_b_da = np.zeros((nw, nw), dtype=np.complex128)

                    # Covariant cluster-protected derivative:
                    # r^b_{nm;a} = dr^b_{nm}/dk_a - i [A_intra^a, r^b]_{nm}
                    rb = r_all[ik, b]
                    r_cov = dr_b_da - 1j * (A_intra_a @ rb - rb @ A_intra_a)
                    r_deriv_all[ik, a, b] = np.where(diff_cluster, r_cov, 0.0 + 0.0j)

    return {
        "v": v_all,
        "r": r_all,
        "r_deriv": r_deriv_all,
        "has_r": has_r,
    }


def compute_jdos(
    model: WannierModel,
    *,
    omega_eV: Optional[Sequence[float]] = None,
    fermi_energy_eV: Optional[float] = None,
    n_occ: Optional[int] = None,
    kmesh: Optional[Sequence[int]] = None,
    temperature_K: float = 0.0,
    sigma_eV: float = 0.05,
    broadening: str = "gaussian",
    spin_factor: Optional[float] = None,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Compute Joint Density of States JDOS(omega) [eV^-1 A^-d and eV^-1 cell^-1]."""
    if model.dimension == 0:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["0D model has no Brillouin-zone JDOS integration"],
        )
        return build_property_payload(property_name="jdos", category="optics", status=st, data=None)

    omega = _resolve_omega_grid(omega_eV)
    sig = float(sigma_eV)
    if sig <= 0.0 or not np.isfinite(sig):
        raise AWError(ERR_INPUT_INVALID, f"sigma_eV must be positive, got {sigma_eV}")

    spin_fac, notes = _infer_spin_factor(model, spin_factor)
    interp = WannierInterpolator(model)
    km1 = _validate_kmesh(model, kmesh, base_1d=120, base_2d=36, base_3d=14)

    def _eval_jdos(km: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, str, Optional[float], Optional[int]]:
        kfs = _build_kgrid(km)
        E_all, _, occ, ef_u, nv_u, occ_mode = _resolve_occupations(
            model,
            interp,
            kfs,
            fermi_energy_eV=fermi_energy_eV,
            n_occ=n_occ,
            temperature_K=temperature_K,
        )
        if occ is None:
            return np.zeros_like(omega), np.zeros_like(omega), occ_mode, ef_u, nv_u

        # Transition pairs with E_m > E_n
        dE = E_all[:, None, :] - E_all[:, :, None]  # (nk, n, m) = E_m - E_n
        f_nm = occ[:, :, None] - occ[:, None, :]  # (nk, n, m) = f_n - f_m
        mask = (dE > 1e-9) & (np.abs(f_nm) > 1e-12)
        trans_e = dE[mask]
        trans_w = f_nm[mask]

        jdos_cell = np.zeros_like(omega)
        if len(trans_e):
            # Chunk over transitions to bound memory
            chunk = 8192
            for s in range(0, len(trans_e), chunk):
                te = trans_e[s : s + chunk, None]
                tw = trans_w[s : s + chunk, None]
                kern = _broadening_kernel(omega[None, :] - te, sig, broadening)
                jdos_cell += np.sum(tw * kern, axis=0)
            jdos_cell *= spin_fac / float(len(kfs))
        jdos_dens = jdos_cell / model.cell_measure
        return jdos_dens, jdos_cell, occ_mode, ef_u, nv_u

    j_dens1, j_cell1, occ_mode, ef_use, nv_use = _eval_jdos(km1)
    if occ_mode == "missing_fermi":
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["jdos requires fermi_energy_eV or n_occ/n_valence (never silently defaulted to 0.0 eV)"],
        )
        return build_property_payload(property_name="jdos", category="optics", status=st, data=None)

    if check_convergence:
        km2 = _refine_kmesh(model, km1)
        j_dens2, j_cell2, _, _, _ = _eval_jdos(km2)
        diff = float(np.max(np.abs(j_dens2 - j_dens1)))
        scale = max(float(np.max(np.abs(j_dens2))), 1e-12)
        rel_diff = diff / scale
        conv = rel_diff <= 0.10 or diff <= 1e-5
        int_status = "converged" if conv else "not_converged"
        if not conv:
            notes.append(f"JDOS mesh refinement max rel diff {rel_diff:.3e} > 0.10")
        j_dens_out, j_cell_out = j_dens2, j_cell2
    else:
        km2 = None
        rel_diff = None
        int_status = "approximate"
        j_dens_out, j_cell_out = j_dens1, j_cell1

    dim_unit = {1: "1/(eV*A)", 2: "1/(eV*A^2)", 3: "1/(eV*A^3)"}[model.dimension]
    st = PropertyStatus(
        execution="computed",
        integration=int_status,
        operator_quality="computed",
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "dimension": model.dimension,
        "omega_eV": omega,
        "jdos_per_measure": j_dens_out,
        "jdos_per_cell": j_cell_out,
        "jdos_per_measure_coarse": j_dens1,
        "spin_factor": float(spin_fac),
        "sigma_eV": sig,
        "broadening": broadening,
        "occupation_mode": occ_mode,
        "fermi_energy_eV": ef_use,
        "n_occ": nv_use,
        "temperature_K": float(temperature_K),
        "kmesh_coarse": list(km1),
        "kmesh_fine": list(km2) if km2 is not None else None,
        "mesh_max_rel_diff": rel_diff,
    }
    return build_property_payload(
        property_name="jdos",
        category="optics",
        status=st,
        data=data,
        units={"omega_eV": "eV", "jdos_per_measure": dim_unit, "jdos_per_cell": "1/(eV*cell)"},
        conventions={"jdos": "JDOS(w) = (g_s / (N_k * measure)) sum_{k, E_m > E_n} (f_n - f_m) delta(w - (E_m - E_n))"},
        assumptions=_IPA_CAVEATS,
    )


def compute_linear_optics(
    model: WannierModel,
    *,
    omega_eV: Optional[Sequence[float]] = None,
    fermi_energy_eV: Optional[float] = None,
    n_occ: Optional[int] = None,
    kmesh: Optional[Sequence[int]] = None,
    temperature_K: float = 0.0,
    eta_eV: float = 0.05,
    tau_s: Optional[float] = None,
    gamma_drude_eV: Optional[float] = None,
    spin_factor: Optional[float] = None,
    use_velocity_gauge: bool = False,
    deg_tol: float = 1e-5,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Compute linear optical conductivity sigma_{ab}(omega), dielectric epsilon(omega), absorption, and dichroism."""
    if model.dimension not in (1, 2, 3):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Linear optics requires 1D, 2D, or 3D model (got dimension={model.dimension})"],
        )
        return build_property_payload(property_name="linear_optics", category="optics", status=st, data=None)

    omega = _resolve_omega_grid(omega_eV)
    eta = float(eta_eV)
    if eta <= 0.0 or not np.isfinite(eta):
        raise AWError(ERR_INPUT_INVALID, f"eta_eV must be positive, got {eta_eV}")

    spin_fac, notes = _infer_spin_factor(model, spin_factor)
    op_qual, op_notes = _position_op_status(model, allow_velocity_gauge=use_velocity_gauge or (model.r_R is None))
    notes.extend(op_notes)

    drude_gamma: Optional[float] = None
    if gamma_drude_eV is not None:
        drude_gamma = float(gamma_drude_eV)
    elif tau_s is not None:
        if float(tau_s) <= 0.0:
            raise AWError(ERR_INPUT_INVALID, f"tau_s must be positive, got {tau_s}")
        drude_gamma = HBAR_EV_S / float(tau_s)

    interp = WannierInterpolator(model)
    km1 = _validate_kmesh(model, kmesh, base_1d=120, base_2d=32, base_3d=12)

    def _eval_optics(km: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, str, Optional[float], Optional[int]]:
        kfs = _build_kgrid(km)
        nk = len(kfs)
        E_all, C_all, occ, ef_u, nv_u, occ_mode = _resolve_occupations(
            model,
            interp,
            kfs,
            fermi_energy_eV=fermi_energy_eV,
            n_occ=n_occ,
            temperature_K=temperature_K,
        )
        if occ is None:
            z = np.zeros((len(omega), 3, 3), dtype=np.complex128)
            return z, z, occ_mode, ef_u, nv_u

        allow_vg = use_velocity_gauge or (model.r_R is None)
        mats = _extract_band_matrices(
            interp,
            kfs,
            E_all=E_all,
            C_all=C_all,
            need_gen_deriv=False,
            deg_tol=deg_tol,
            allow_velocity_gauge=allow_vg,
        )
        r_mat = mats["r"]  # (nk, 3, nw, nw)
        v_mat = mats["v"]  # (nk, 3, nw, nw)

        # Interband Kubo-Greenwood in natural dimensionless / sheet units:
        # sigma_dimless[w, a, b] = i * (g_s / (nk * measure)) * sum_{k, n!=m} ((f_n - f_m)/dE_mn) * dE_mn^2 * r^a_{nm} r^b_{mn} / (w - dE_mn + i*eta)
        # Note for n!=m, dE_mn = E_m - E_n, ((f_n-f_m)/dE_mn)*dE_mn^2 = (f_n - f_m) * (E_m - E_n)
        dE = E_all[:, None, :] - E_all[:, :, None]  # (nk, n, m) = E_m - E_n
        f_diff = occ[:, :, None] - occ[:, None, :]  # f_n - f_m
        clusters_mask = np.abs(dE) > deg_tol
        pair_mask = clusters_mask & (np.abs(f_diff) > 1e-12)

        idx_k, idx_n, idx_m = np.where(pair_mask)
        sigma_inter_nat = np.zeros((len(omega), 3, 3), dtype=np.complex128)
        if len(idx_k):
            dE_p = dE[idx_k, idx_n, idx_m]  # E_m - E_n
            weight_p = f_diff[idx_k, idx_n, idx_m] * dE_p
            if use_velocity_gauge or model.r_R is None:
                # Use velocity matrix directly: dE * r^a_{nm} = -i * v^a_{nm}, so dE^2 r^a_{nm} r^b_{mn} = v^a_{nm} v^b_{mn}
                va = v_mat[idx_k, :, idx_n, idx_m]  # (npairs, 3)
                vb = v_mat[idx_k, :, idx_m, idx_n]  # (npairs, 3)
                prod = va[:, :, None] * vb[:, None, :]  # (npairs, 3, 3)
                pref_p = f_diff[idx_k, idx_n, idx_m] / dE_p
            else:
                ra = r_mat[idx_k, :, idx_n, idx_m]  # (npairs, 3)
                rb = r_mat[idx_k, :, idx_m, idx_n]  # (npairs, 3)
                prod = ra[:, :, None] * rb[:, None, :]  # (npairs, 3, 3)
                pref_p = weight_p

            chunk = 4096
            for s in range(0, len(idx_k), chunk):
                de_c = dE_p[s : s + chunk]
                pr_c = prod[s : s + chunk]
                pf_c = pref_p[s : s + chunk]
                denom = omega[:, None] - de_c[None, :] + 1j * eta  # (nw_grid, nc)
                kern = pf_c[None, :] / denom  # (nw_grid, nc)
                sigma_inter_nat += 1j * np.einsum("wc,cab->wab", kern, pr_c)

            sigma_inter_nat *= spin_fac / (float(nk) * model.cell_measure)

        sigma_drude_nat = np.zeros_like(sigma_inter_nat)
        if drude_gamma is not None and ef_u is not None:
            df_e, _ = _fermi_deriv(E_all, float(ef_u), temperature_K, fallback_sigma_eV=0.02)
            v_diag = np.real(np.diagonal(v_mat, axis1=2, axis2=3))  # (nk, 3, nw)
            # Drude weight K0_{ab} in eV*A^2/measure
            K0 = (spin_fac / (float(nk) * model.cell_measure)) * np.einsum("kn,kan,kbn->ab", df_e, v_diag, v_diag)
            # sigma_Drude = i / (w + i*gamma) * K0 (in e^2/hbar * A^(2-d) units)
            drude_freq = 1j / (omega + 1j * drude_gamma)
            sigma_drude_nat = drude_freq[:, None, None] * K0[None, :, :]

        return sigma_inter_nat, sigma_drude_nat, occ_mode, ef_u, nv_u

    s_inter1, s_drude1, occ_mode, ef_use, nv_use = _eval_optics(km1)
    if occ_mode == "missing_fermi":
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality=op_qual,
            reference_validation="unsupported",
            notes=["linear_optics requires fermi_energy_eV or n_occ/n_valence (never silently defaulted to 0.0 eV)"],
        )
        return build_property_payload(property_name="linear_optics", category="optics", status=st, data=None)

    if check_convergence:
        km2 = _refine_kmesh(model, km1)
        s_inter2, s_drude2, _, _, _ = _eval_optics(km2)
        s_tot1 = s_inter1 + s_drude1
        s_tot2 = s_inter2 + s_drude2
        diff = float(np.max(np.abs(s_tot2 - s_tot1)))
        scale = max(float(np.max(np.abs(s_tot2))), 1e-12)
        rel_diff = diff / scale
        conv = rel_diff <= 0.10 or diff <= 1e-6
        int_status = "converged" if conv else "not_converged"
        if not conv:
            notes.append(f"linear_optics mesh refinement max rel diff {rel_diff:.3e} > 0.10")
        s_inter_use, s_drude_use = s_inter2, s_drude2
    else:
        km2 = None
        rel_diff = None
        int_status = "approximate"
        s_inter_use, s_drude_use = s_inter1, s_drude1

    s_tot_nat = s_inter_use + s_drude_use
    # Convert natural units (e^2/hbar * A^(2-d)) to physical units:
    # 2D: sigma_2D [e^2/hbar] = s_tot_nat; [G0 = e^2/(4*hbar)] = 4 * s_tot_nat; [S] = _E2_OVER_HBAR_SI * s_tot_nat
    # 3D: sigma_3D [S/m] = _E2_OVER_HBAR_SI * 1e10 * s_tot_nat; [S/cm] = _E2_OVER_HBAR_SI * 1e8 * s_tot_nat
    # 1D: sigma_1D [S*m] = _E2_OVER_HBAR_SI * 1e-10 * s_tot_nat
    data: dict[str, Any] = {
        "dimension": model.dimension,
        "omega_eV": omega,
        "eta_eV": eta,
        "drude_gamma_eV": drude_gamma,
        "tau_s": float(tau_s) if tau_s is not None else None,
        "occupation_mode": occ_mode,
        "fermi_energy_eV": ef_use,
        "n_occ": nv_use,
        "temperature_K": float(temperature_K),
        "spin_factor": float(spin_fac),
        "position_operator_mode": model.position_operator_mode,
        "gauge_mode": "velocity" if (use_velocity_gauge or model.r_R is None) else "length_dipole",
        "sigma_inter_natural": s_inter_use,
        "sigma_drude_natural": s_drude_use,
        "kmesh_coarse": list(km1),
        "kmesh_fine": list(km2) if km2 is not None else None,
        "mesh_max_rel_diff": rel_diff,
    }
    units: dict[str, str] = {"omega_eV": "eV"}

    if model.dimension == 2:
        sigma_2d_e2_hbar = s_tot_nat
        sigma_2d_g0 = 4.0 * s_tot_nat
        sigma_2d_si = _E2_OVER_HBAR_SI * s_tot_nat
        # Suspended sheet absorbance A(w) ~ Re(sigma_2D_SI) / (eps0 * c) = Z0 * Re(sigma_2D_SI)
        absorbance_x = _Z0_SI * np.real(sigma_2d_si[:, 0, 0])
        absorbance_y = _Z0_SI * np.real(sigma_2d_si[:, 1, 1])
        dichroism = sigma_2d_e2_hbar[:, 0, 0] - sigma_2d_e2_hbar[:, 1, 1]
        data.update(
            {
                "sigma_2d_e2_hbar": sigma_2d_e2_hbar,
                "sigma_2d_G0": sigma_2d_g0,
                "sigma_2d_SI": sigma_2d_si,
                "sheet_absorbance_xx": absorbance_x,
                "sheet_absorbance_yy": absorbance_y,
                "linear_dichroism_xx_minus_yy": dichroism,
                "linear_dichroism_re_xx_minus_yy": np.real(dichroism),
            }
        )
        units.update(
            {
                "sigma_2d_e2_hbar": "e^2/hbar",
                "sigma_2d_G0": "G_0 = e^2/(4*hbar)",
                "sigma_2d_SI": "S (Ohm^-1)",
                "sheet_absorbance_xx": "dimensionless (fraction)",
                "linear_dichroism_xx_minus_yy": "e^2/hbar",
            }
        )
    elif model.dimension == 3:
        sigma_3d_si = _E2_OVER_HBAR_SI * 1e10 * s_tot_nat
        sigma_3d_scm = _E2_OVER_HBAR_SI * 1e8 * s_tot_nat
        # epsilon_{ab}(w) = delta_{ab} + i * sigma_SI / (eps0 * w_SI)
        eye3 = np.eye(3, dtype=np.complex128)[None, :, :]
        eps_tensor = eye3 + 1j * (E2_OVER_EPS0 / omega[:, None, None]) * s_tot_nat
        eps_iso = (eps_tensor[:, 0, 0] + eps_tensor[:, 1, 1] + eps_tensor[:, 2, 2]) / 3.0
        n_complex = np.sqrt(eps_iso)
        n_complex = np.where(np.imag(n_complex) < 0.0, -n_complex, n_complex)
        kappa_iso = np.imag(n_complex)
        w_si = omega / HBAR_EV_S
        alpha_m_inv = 2.0 * w_si * kappa_iso / _C_LIGHT_SI
        dichroism_scm = sigma_3d_scm[:, 0, 0] - sigma_3d_scm[:, 1, 1]
        data.update(
            {
                "sigma_3d_S_per_m": sigma_3d_si,
                "sigma_3d_S_per_cm": sigma_3d_scm,
                "dielectric_tensor": eps_tensor,
                "refractive_index_iso": np.real(n_complex),
                "extinction_coeff_iso": kappa_iso,
                "absorption_coeff_per_cm": alpha_m_inv * 1e-2,
                "absorption_coeff_per_m": alpha_m_inv,
                "linear_dichroism_xx_minus_yy": dichroism_scm,
                "linear_dichroism_re_xx_minus_yy": np.real(dichroism_scm),
            }
        )
        units.update(
            {
                "sigma_3d_S_per_m": "S/m",
                "sigma_3d_S_per_cm": "S/cm",
                "dielectric_tensor": "dimensionless (relative permittivity)",
                "absorption_coeff_per_cm": "1/cm",
                "linear_dichroism_xx_minus_yy": "S/cm",
            }
        )
    else:
        sigma_1d_si_m = _E2_OVER_HBAR_SI * 1e-10 * s_tot_nat
        data.update(
            {
                "sigma_1d_S_m": sigma_1d_si_m,
                "linear_dichroism_xx_minus_yy": s_tot_nat[:, 0, 0] - s_tot_nat[:, 1, 1],
            }
        )
        units["sigma_1d_S_m"] = "S*m"

    st = PropertyStatus(
        execution="computed",
        integration=int_status,
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    return build_property_payload(
        property_name="linear_optics",
        category="optics",
        status=st,
        data=data,
        units=units,
        conventions={
            "kubo_greenwood": "sigma_{ab}(w) = (i e^2/hbar) int d^dk/(2pi)^d sum_{n!=m} ((f_n-f_m)/dE_mn) (dE_mn^2 r^a_{nm} r^b_{mn}) / (w - dE_mn + i eta)",
            "dielectric": "epsilon_{ab}(w) = delta_{ab} + i * sigma_{ab}(w) / (eps_0 * w)",
        },
        assumptions=_IPA_CAVEATS,
    )


def compute_shift_current(
    model: WannierModel,
    *,
    omega_eV: Optional[Sequence[float]] = None,
    fermi_energy_eV: Optional[float] = None,
    n_occ: Optional[int] = None,
    kmesh: Optional[Sequence[int]] = None,
    temperature_K: float = 0.0,
    sigma_eV: float = 0.05,
    broadening: str = "gaussian",
    spin_factor: Optional[float] = None,
    allow_velocity_gauge: bool = False,
    deg_tol: float = 1e-5,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Compute second-order DC shift current conductivity tensor sigma^{shift, alpha}_{beta, gamma}(omega)."""
    if model.dimension not in (1, 2, 3):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Shift current requires 1D, 2D, or 3D model (got dimension={model.dimension})"],
        )
        return build_property_payload(property_name="shift_current", category="optics", status=st, data=None)

    op_qual, op_notes = _position_op_status(model, allow_velocity_gauge=allow_velocity_gauge)
    if op_qual == "missing_operators" and not allow_velocity_gauge:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="missing_operators",
            reference_validation="unsupported",
            notes=op_notes + ["pass allow_velocity_gauge=True to evaluate velocity-gauge generalized derivative"],
        )
        return build_property_payload(
            property_name="shift_current",
            category="optics",
            status=st,
            data={"position_operator_mode": model.position_operator_mode},
            assumptions=_IPA_CAVEATS,
        )

    omega = _resolve_omega_grid(omega_eV)
    sig = float(sigma_eV)
    if sig <= 0.0:
        raise AWError(ERR_INPUT_INVALID, f"sigma_eV must be positive, got {sigma_eV}")

    spin_fac, notes = _infer_spin_factor(model, spin_factor)
    notes.extend(op_notes)
    interp = WannierInterpolator(model)
    km1 = _validate_kmesh(model, kmesh, base_1d=80, base_2d=24, base_3d=10)

    # Prefactor: (pi * e^2 / (2 * hbar_SI)) * 1e6 -> uA / V^2 (3D) or * 1e-10 -> uA * m / V^2 (2D) -> uA*nm/V^2 = * 1e-1
    pref_3d_uA_V2 = 0.5 * math.pi * _E2_OVER_HBAR_SI * 1e6

    def _eval_shift(km: tuple[int, int, int]) -> tuple[np.ndarray, str, Optional[float], Optional[int]]:
        kfs = _build_kgrid(km)
        nk = len(kfs)
        E_all, C_all, occ, ef_u, nv_u, occ_mode = _resolve_occupations(
            model,
            interp,
            kfs,
            fermi_energy_eV=fermi_energy_eV,
            n_occ=n_occ,
            temperature_K=temperature_K,
        )
        if occ is None:
            return np.zeros((len(omega), 3, 3, 3), dtype=np.float64), occ_mode, ef_u, nv_u

        mats = _extract_band_matrices(
            interp,
            kfs,
            E_all=E_all,
            C_all=C_all,
            need_gen_deriv=True,
            deg_tol=deg_tol,
            allow_velocity_gauge=allow_velocity_gauge or (model.r_R is not None),
        )
        r_mat = mats["r"]  # (nk, 3, nw, nw)
        r_der = mats["r_deriv"]  # (nk, a, b, nw, nw) = r^b_{nm;a}

        dE = E_all[:, None, :] - E_all[:, :, None]  # E_m - E_n
        f_diff = occ[:, :, None] - occ[:, None, :]  # f_n - f_m
        mask = (dE > deg_tol) & (np.abs(f_diff) > 1e-12)
        idx_k, idx_n, idx_m = np.where(mask)

        shift_nat = np.zeros((len(omega), 3, 3, 3), dtype=np.float64)
        if len(idx_k):
            dE_p = dE[idx_k, idx_n, idx_m]
            f_p = f_diff[idx_k, idx_n, idx_m]
            # r^b_{mn} = r_mat[k, b, m, n], r^c_{nm;a} = r_der[k, a, c, n, m]
            r_mn = r_mat[idx_k, :, idx_m, idx_n]  # (npairs, 3)
            r_der_nm = r_der[idx_k, :, :, idx_n, idx_m]  # (npairs, a, c)
            # Im(r^b_{mn} r^c_{nm;a} + r^c_{mn} r^b_{nm;a})
            term = np.imag(
                r_mn[:, None, :, None] * r_der_nm[:, :, None, :]
                + r_mn[:, None, None, :] * r_der_nm[:, :, :, None]
            )  # (npairs, a, b, c)
            weighted = f_p[:, None, None, None] * term

            chunk = 4096
            for s in range(0, len(idx_k), chunk):
                de_c = dE_p[s : s + chunk, None]
                wc = weighted[s : s + chunk]
                kern = _broadening_kernel(omega[None, :] - de_c, sig, broadening)  # (nc, nw_grid)
                shift_nat += np.einsum("pw,pabc->wabc", kern, wc)

            shift_nat *= -(spin_fac / (float(nk) * model.cell_measure))

        return shift_nat, occ_mode, ef_u, nv_u

    sh1, occ_mode, ef_use, nv_use = _eval_shift(km1)
    if occ_mode == "missing_fermi":
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality=op_qual,
            reference_validation="unsupported",
            notes=["shift_current requires fermi_energy_eV or n_occ/n_valence (never silently defaulted to 0.0 eV)"],
        )
        return build_property_payload(property_name="shift_current", category="optics", status=st, data=None)

    if check_convergence:
        km2 = _refine_kmesh(model, km1)
        sh2, _, _, _ = _eval_shift(km2)
        diff = float(np.max(np.abs(sh2 - sh1)))
        scale = max(float(np.max(np.abs(sh2))), 1e-12)
        rel_diff = diff / scale
        conv = rel_diff <= 0.10 or diff <= 1e-5
        int_status = "converged" if conv else "not_converged"
        if not conv:
            notes.append(f"shift_current mesh refinement max rel diff {rel_diff:.3e} > 0.10")
        sh_use = sh2
    else:
        km2 = None
        rel_diff = None
        int_status = "approximate"
        sh_use = sh1

    if model.dimension == 3:
        sigma_shift = pref_3d_uA_V2 * sh_use
        unit_str = "uA/V^2"
    elif model.dimension == 2:
        # 2D sheet: [A * m / V^2] = pref_3d * 1e-10, report in uA*nm/V^2 (1 A = 0.1 nm -> 1e-1)
        sigma_shift = (pref_3d_uA_V2 * 0.1) * sh_use
        unit_str = "uA*nm/V^2"
    else:
        sigma_shift = (pref_3d_uA_V2 * 0.01) * sh_use
        unit_str = "uA*nm^2/V^2"

    st = PropertyStatus(
        execution="computed",
        integration=int_status,
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "dimension": model.dimension,
        "omega_eV": omega,
        "sigma_shift": sigma_shift,
        "sigma_shift_natural": sh_use,
        "unit": unit_str,
        "sigma_eV": sig,
        "broadening": broadening,
        "spin_factor": float(spin_fac),
        "occupation_mode": occ_mode,
        "fermi_energy_eV": ef_use,
        "n_occ": nv_use,
        "position_operator_mode": model.position_operator_mode,
        "kmesh_coarse": list(km1),
        "kmesh_fine": list(km2) if km2 is not None else None,
        "mesh_max_rel_diff": rel_diff,
    }
    return build_property_payload(
        property_name="shift_current",
        category="optics",
        status=st,
        data=data,
        units={"omega_eV": "eV", "sigma_shift": unit_str},
        conventions={
            "shift_current": "sigma^{a}_{bc}(w) = -(pi e^3 / 2 hbar^2) int d^dk/(2pi)^d sum_{n,m} f_nm Im(r^b_{mn} r^c_{nm;a} + r^c_{mn} r^b_{nm;a}) delta(w - w_mn)",
        },
        assumptions=_IPA_CAVEATS,
    )


def _compute_injection_core(
    model: WannierModel,
    *,
    omega_eV: Optional[Sequence[float]],
    fermi_energy_eV: Optional[float],
    n_occ: Optional[int],
    kmesh: Optional[Sequence[int]],
    temperature_K: float,
    sigma_eV: float,
    broadening: str,
    spin_factor: Optional[float],
    allow_velocity_gauge: bool,
    deg_tol: float,
    check_convergence: bool,
) -> dict[str, Any]:
    omega = _resolve_omega_grid(omega_eV)
    sig = float(sigma_eV)
    if sig <= 0.0:
        raise AWError(ERR_INPUT_INVALID, f"sigma_eV must be positive, got {sigma_eV}")

    spin_fac, notes = _infer_spin_factor(model, spin_factor)
    op_qual, op_notes = _position_op_status(model, allow_velocity_gauge=allow_velocity_gauge or (model.r_R is None))
    notes.extend(op_notes)

    interp = WannierInterpolator(model)
    km1 = _validate_kmesh(model, kmesh, base_1d=80, base_2d=24, base_3d=10)

    # Injection prefactor: (pi * e^3 / hbar^2) * [v_A / hbar_eVs] * r^2 / measure
    # With v_nat in eV*A (v_SI = v_nat * 1e-10 / HBAR_EV_S), r in A (1e-10 m):
    # In 3D (1/A^3 = 1e30 m^-3): (pi * e^2 / hbar_SI) * (1 / HBAR_EV_S) -> A / (V^2 * s)
    pref_3d_A_V2_s = math.pi * _E2_OVER_HBAR_SI / HBAR_EV_S

    def _eval_inj(km: tuple[int, int, int]) -> tuple[np.ndarray, str, Optional[float], Optional[int]]:
        kfs = _build_kgrid(km)
        nk = len(kfs)
        E_all, C_all, occ, ef_u, nv_u, occ_mode = _resolve_occupations(
            model,
            interp,
            kfs,
            fermi_energy_eV=fermi_energy_eV,
            n_occ=n_occ,
            temperature_K=temperature_K,
        )
        if occ is None:
            return np.zeros((len(omega), 3, 3, 3), dtype=np.complex128), occ_mode, ef_u, nv_u

        mats = _extract_band_matrices(
            interp,
            kfs,
            E_all=E_all,
            C_all=C_all,
            need_gen_deriv=False,
            deg_tol=deg_tol,
            allow_velocity_gauge=allow_velocity_gauge or (model.r_R is None),
        )
        r_mat = mats["r"]
        v_mat = mats["v"]
        v_diag = np.real(np.diagonal(v_mat, axis1=2, axis2=3))  # (nk, 3, nw)

        dE = E_all[:, None, :] - E_all[:, :, None]  # E_m - E_n
        f_diff = occ[:, :, None] - occ[:, None, :]  # f_n - f_m
        mask = (dE > deg_tol) & (np.abs(f_diff) > 1e-12)
        idx_k, idx_n, idx_m = np.where(mask)

        eta_nat = np.zeros((len(omega), 3, 3, 3), dtype=np.complex128)
        if len(idx_k):
            dE_p = dE[idx_k, idx_n, idx_m]
            f_p = f_diff[idx_k, idx_n, idx_m]
            # Delta^a_{mn} = v^a_m - v^a_n
            delta_mn = v_diag[idx_k, :, idx_m] - v_diag[idx_k, :, idx_n]  # (npairs, 3)
            r_nm = r_mat[idx_k, :, idx_n, idx_m]
            r_mn = r_mat[idx_k, :, idx_m, idx_n]
            rr = r_nm[:, :, None] * r_mn[:, None, :]  # (npairs, b, c)
            weighted = -(f_p[:, None, None, None] * delta_mn[:, :, None, None] * rr[:, None, :, :])

            chunk = 4096
            for s in range(0, len(idx_k), chunk):
                de_c = dE_p[s : s + chunk, None]
                wc = weighted[s : s + chunk]
                kern = _broadening_kernel(omega[None, :] - de_c, sig, broadening)
                eta_nat += np.einsum("pw,pabc->wabc", kern, wc)

            eta_nat *= spin_fac / (float(nk) * model.cell_measure)
        return eta_nat, occ_mode, ef_u, nv_u

    e1, occ_mode, ef_use, nv_use = _eval_inj(km1)
    if occ_mode == "missing_fermi":
        return {
            "missing_fermi": True,
            "op_qual": op_qual,
            "notes": notes,
        }

    if check_convergence:
        km2 = _refine_kmesh(model, km1)
        e2, _, _, _ = _eval_inj(km2)
        diff = float(np.max(np.abs(e2 - e1)))
        scale = max(float(np.max(np.abs(e2))), 1e-12)
        rel_diff = diff / scale
        conv = rel_diff <= 0.10 or diff <= 1e-5
        int_status = "converged" if conv else "not_converged"
        if not conv:
            notes.append(f"injection mesh refinement max rel diff {rel_diff:.3e} > 0.10")
        e_use = e2
    else:
        km2 = None
        rel_diff = None
        int_status = "approximate"
        e_use = e1

    if model.dimension == 3:
        scale_si = pref_3d_A_V2_s
        unit_str = "A/(V^2*s)"
    elif model.dimension == 2:
        scale_si = pref_3d_A_V2_s * 1e-10
        unit_str = "A*m/(V^2*s)"
    else:
        scale_si = pref_3d_A_V2_s * 1e-20
        unit_str = "A*m^2/(V^2*s)"

    return {
        "missing_fermi": False,
        "omega": omega,
        "eta_complex": scale_si * e_use,
        "eta_linear": scale_si * np.real(e_use),
        "eta_circular": scale_si * np.imag(e_use),
        "eta_natural": e_use,
        "unit": unit_str,
        "op_qual": op_qual,
        "int_status": int_status,
        "notes": notes,
        "spin_fac": spin_fac,
        "occ_mode": occ_mode,
        "ef_use": ef_use,
        "nv_use": nv_use,
        "km1": km1,
        "km2": km2,
        "rel_diff": rel_diff,
    }


def compute_injection_current(
    model: WannierModel,
    *,
    omega_eV: Optional[Sequence[float]] = None,
    fermi_energy_eV: Optional[float] = None,
    n_occ: Optional[int] = None,
    kmesh: Optional[Sequence[int]] = None,
    temperature_K: float = 0.0,
    sigma_eV: float = 0.05,
    broadening: str = "gaussian",
    spin_factor: Optional[float] = None,
    allow_velocity_gauge: bool = True,
    deg_tol: float = 1e-5,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Compute second-order injection current rate tensor eta^{alpha}_{beta, gamma}(omega)."""
    if model.dimension not in (1, 2, 3):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Injection current requires 1D, 2D, or 3D model (got dimension={model.dimension})"],
        )
        return build_property_payload(property_name="injection_current", category="optics", status=st, data=None)

    core = _compute_injection_core(
        model,
        omega_eV=omega_eV,
        fermi_energy_eV=fermi_energy_eV,
        n_occ=n_occ,
        kmesh=kmesh,
        temperature_K=temperature_K,
        sigma_eV=sigma_eV,
        broadening=broadening,
        spin_factor=spin_factor,
        allow_velocity_gauge=allow_velocity_gauge,
        deg_tol=deg_tol,
        check_convergence=check_convergence,
    )
    if core["missing_fermi"]:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality=core["op_qual"],
            reference_validation="unsupported",
            notes=["injection_current requires fermi_energy_eV or n_occ/n_valence (never silently defaulted to 0.0 eV)"],
        )
        return build_property_payload(property_name="injection_current", category="optics", status=st, data=None)

    st = PropertyStatus(
        execution="computed",
        integration=core["int_status"],
        operator_quality=core["op_qual"],
        reference_validation="unsupported",
        notes=core["notes"],
    )
    data = {
        "dimension": model.dimension,
        "omega_eV": core["omega"],
        "eta_linear": core["eta_linear"],
        "eta_circular": core["eta_circular"],
        "eta_complex": core["eta_complex"],
        "eta_natural": core["eta_natural"],
        "unit": core["unit"],
        "sigma_eV": float(sigma_eV),
        "broadening": broadening,
        "spin_factor": float(core["spin_fac"]),
        "occupation_mode": core["occ_mode"],
        "fermi_energy_eV": core["ef_use"],
        "n_occ": core["nv_use"],
        "position_operator_mode": model.position_operator_mode,
        "kmesh_coarse": list(core["km1"]),
        "kmesh_fine": list(core["km2"]) if core["km2"] is not None else None,
        "mesh_max_rel_diff": core["rel_diff"],
    }
    return build_property_payload(
        property_name="injection_current",
        category="optics",
        status=st,
        data=data,
        units={"omega_eV": "eV", "eta_linear": core["unit"], "eta_circular": core["unit"]},
        conventions={
            "injection_current": "eta^a_{bc}(w) = -(pi e^3 / hbar^2) int d^dk/(2pi)^d sum_{n,m} f_nm Delta^a_{mn} r^b_{nm} r^c_{mn} delta(w - w_mn)",
        },
        assumptions=_IPA_CAVEATS,
    )


def compute_cpge(
    model: WannierModel,
    *,
    omega_eV: Optional[Sequence[float]] = None,
    fermi_energy_eV: Optional[float] = None,
    n_occ: Optional[int] = None,
    kmesh: Optional[Sequence[int]] = None,
    temperature_K: float = 0.0,
    sigma_eV: float = 0.05,
    broadening: str = "gaussian",
    tau_s: Optional[float] = None,
    spin_factor: Optional[float] = None,
    allow_velocity_gauge: bool = True,
    deg_tol: float = 1e-5,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Compute Circular Photogalvanic Effect (CPGE) tensor beta_{alpha, lambda}(omega) from circular injection."""
    if model.dimension not in (2, 3):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"CPGE requires 2D or 3D model (got dimension={model.dimension})"],
        )
        return build_property_payload(property_name="cpge", category="optics", status=st, data=None)

    core = _compute_injection_core(
        model,
        omega_eV=omega_eV,
        fermi_energy_eV=fermi_energy_eV,
        n_occ=n_occ,
        kmesh=kmesh,
        temperature_K=temperature_K,
        sigma_eV=sigma_eV,
        broadening=broadening,
        spin_factor=spin_factor,
        allow_velocity_gauge=allow_velocity_gauge,
        deg_tol=deg_tol,
        check_convergence=check_convergence,
    )
    if core["missing_fermi"]:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality=core["op_qual"],
            reference_validation="unsupported",
            notes=["cpge requires fermi_energy_eV or n_occ/n_valence (never silently defaulted to 0.0 eV)"],
        )
        return build_property_payload(property_name="cpge", category="optics", status=st, data=None)

    # beta_{a, lam} = -eps_{lam, b, c} * Im(eta^a_{bc}) = 2 * Im(eta^a_{b<c})
    eta_circ = core["eta_circular"]  # (nw, a, b, c)
    beta_rate = np.zeros((len(core["omega"]), 3, 3), dtype=np.float64)
    beta_rate[:, :, 0] = -(eta_circ[:, :, 1, 2] - eta_circ[:, :, 2, 1])
    beta_rate[:, :, 1] = -(eta_circ[:, :, 2, 0] - eta_circ[:, :, 0, 2])
    beta_rate[:, :, 2] = -(eta_circ[:, :, 0, 1] - eta_circ[:, :, 1, 0])

    # Normalized dimensionless CPGE trace (2D/3D De Juan et al. quantization unit pi*e^3/h^2 = e^3/(4*pi*hbar^2))
    eta_nat_circ = np.imag(core["eta_natural"])
    beta_nat = np.zeros_like(beta_rate)
    beta_nat[:, :, 0] = -(eta_nat_circ[:, :, 1, 2] - eta_nat_circ[:, :, 2, 1])
    beta_nat[:, :, 1] = -(eta_nat_circ[:, :, 2, 0] - eta_nat_circ[:, :, 0, 2])
    beta_nat[:, :, 2] = -(eta_nat_circ[:, :, 0, 1] - eta_nat_circ[:, :, 1, 0])

    sigma_cpge = float(tau_s) * beta_rate if tau_s is not None else None
    st = PropertyStatus(
        execution="computed",
        integration=core["int_status"],
        operator_quality=core["op_qual"],
        reference_validation="unsupported",
        notes=core["notes"],
    )
    data = {
        "dimension": model.dimension,
        "omega_eV": core["omega"],
        "beta_cpge_rate": beta_rate,
        "beta_cpge_natural": beta_nat,
        "sigma_cpge_steady": sigma_cpge,
        "tau_s": float(tau_s) if tau_s is not None else None,
        "unit_rate": core["unit"],
        "sigma_eV": float(sigma_eV),
        "broadening": broadening,
        "spin_factor": float(core["spin_fac"]),
        "occupation_mode": core["occ_mode"],
        "fermi_energy_eV": core["ef_use"],
        "n_occ": core["nv_use"],
        "kmesh_coarse": list(core["km1"]),
        "kmesh_fine": list(core["km2"]) if core["km2"] is not None else None,
        "mesh_max_rel_diff": core["rel_diff"],
    }
    units = {"omega_eV": "eV", "beta_cpge_rate": core["unit"]}
    if sigma_cpge is not None:
        units["sigma_cpge_steady"] = "A/V^2" if model.dimension == 3 else "A*m/V^2"
    return build_property_payload(
        property_name="cpge",
        category="optics",
        status=st,
        data=data,
        units=units,
        conventions={
            "cpge_tensor": "beta_{a, lam}(w) = -eps_{lam, b, c} Im(eta^a_{bc}(w)) = 2 (pi e^3 / hbar^2) int d^dk/(2pi)^d sum f_nm Delta^a_{mn} Im(r^b_{nm} r^c_{mn}) delta(w-w_mn)",
        },
        assumptions=_IPA_CAVEATS,
    )


def compute_shg(
    model: WannierModel,
    *,
    omega_eV: Optional[Sequence[float]] = None,
    fermi_energy_eV: Optional[float] = None,
    n_occ: Optional[int] = None,
    kmesh: Optional[Sequence[int]] = None,
    temperature_K: float = 0.0,
    eta_eV: float = 0.05,
    spin_factor: Optional[float] = None,
    allow_velocity_gauge: bool = False,
    deg_tol: float = 1e-5,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Compute Second-Harmonic Generation susceptibility chi^(2)_{alpha, beta, gamma}(-2w; w, w)."""
    if model.dimension not in (1, 2, 3):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"SHG requires 1D, 2D, or 3D model (got dimension={model.dimension})"],
        )
        return build_property_payload(property_name="shg", category="optics", status=st, data=None)

    op_qual, op_notes = _position_op_status(model, allow_velocity_gauge=allow_velocity_gauge)
    if op_qual == "missing_operators" and not allow_velocity_gauge:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="missing_operators",
            reference_validation="unsupported",
            notes=op_notes + ["pass allow_velocity_gauge=True to evaluate velocity-gauge SHG"],
        )
        return build_property_payload(
            property_name="shg",
            category="optics",
            status=st,
            data={"position_operator_mode": model.position_operator_mode},
            assumptions=_IPA_CAVEATS,
        )

    omega = _resolve_omega_grid(omega_eV, default_max=4.0, n_pts=120)
    eta = float(eta_eV)
    if eta <= 0.0:
        raise AWError(ERR_INPUT_INVALID, f"eta_eV must be positive, got {eta_eV}")

    spin_fac, notes = _infer_spin_factor(model, spin_factor)
    notes.extend(op_notes)
    interp = WannierInterpolator(model)
    km1 = _validate_kmesh(model, kmesh, base_1d=80, base_2d=20, base_3d=8)

    # Units: chi^(2) = (e^3 / (eps0 * hbar^2)) * int d^3k/(2pi)^3 [r^3 / omega_eV^2]
    # Wait: E_eV = e * V, so chi^(2) [m/V] = (e^3 / (eps0 * (e)^2)) * (1e-30 / 1e-30) = (e / eps0) * (1 / 1 [V])?
    # Check: E2_OVER_EPS0 = e^2 / eps0 [eV * A] => e / eps0 = E2_OVER_EPS0 * 1e-10 [m^2 / V] / 1?
    # Explicitly: [chi^(2)_3D] = P / (eps0 E^2) -> m / V.
    # Formula: (e^3 / (eps0 * hbar^2)) * (r[m])^3 / (w[rad/s])^2 / V_cell[m^3]
    # Since w = E_eV / hbar_eVs and hbar_SI / hbar_eVs = e_SI:
    # (e^3 / (eps0 * hbar_SI^2)) * (hbar_SI^2 / e_SI^2) = e_SI / eps0_SI = (e^2 / eps0)[eV*A] * 1e-10 [m/V]?
    # Wait: (e^2 / eps0) in SI is E_CHARGE_SI / _EPS0_SI [V*m] = E2_OVER_EPS0 * 1e-10 [V*m], divided by (1 eV / e) = 1 V -> m!
    # Check units: r^3 / V_cell = (A^3 / A^3) = 1. Dividing by (E_eV)^2 gives (V*m) / V^2 = m / V!
    # So 1 unit of dimensionless (r^3_A / V_A3) / E_eV^2 = E2_OVER_EPS0 * 1e-10 [m/V] = E2_OVER_EPS0 * 1e2 [pm/V]!
    pref_3d_pm_V = E2_OVER_EPS0 * 1e2  # pm / V

    def _eval_shg(km: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, Optional[float], Optional[int]]:
        kfs = _build_kgrid(km)
        nk = len(kfs)
        E_all, C_all, occ, ef_u, nv_u, occ_mode = _resolve_occupations(
            model,
            interp,
            kfs,
            fermi_energy_eV=fermi_energy_eV,
            n_occ=n_occ,
            temperature_K=temperature_K,
        )
        if occ is None:
            z = np.zeros((len(omega), 3, 3, 3), dtype=np.complex128)
            return z, z, z, occ_mode, ef_u, nv_u

        mats = _extract_band_matrices(
            interp,
            kfs,
            E_all=E_all,
            C_all=C_all,
            need_gen_deriv=True,
            deg_tol=deg_tol,
            allow_velocity_gauge=allow_velocity_gauge or (model.r_R is not None),
        )
        r_mat = mats["r"]  # (nk, 3, nw, nw)
        r_der = mats["r_deriv"]  # (nk, a, b, nw, nw) = r^b_{nm;a}
        v_mat = mats["v"]
        v_diag = np.real(np.diagonal(v_mat, axis1=2, axis2=3))  # (nk, 3, nw)

        nw_b = model.num_wann
        chi_inter_nat = np.zeros((len(omega), 3, 3, 3), dtype=np.complex128)
        chi_intra_nat = np.zeros((len(omega), 3, 3, 3), dtype=np.complex128)

        # Sipe-Shkrebtii / Rashkeev-Lambrecht-Segall length-gauge chi^(2)(-2w; w, w)
        for ik in range(nk):
            E = E_all[ik]
            f = occ[ik]
            r = r_mat[ik]  # (3, nw, nw)
            rd = r_der[ik]  # (3, 3, nw, nw) -> rd[a, b, n, m] = r^b_{nm; a}
            vd = v_diag[ik]  # (3, nw)
            w_mn = E[None, :] - E[:, None]  # w_mn[n, m] = E_m - E_n
            f_nm = f[:, None] - f[None, :]  # f_n - f_m

            # 1. Pure interband 3-band term (n != m != l):
            # Sum over distinct-cluster triples (n, m, l)
            # Symmetric in (b, c): 0.5 * (r^b_{ml} r^c_{ln} + r^c_{ml} r^b_{ln})
            for n in range(nw_b):
                for m in range(nw_b):
                    wmn = w_mn[n, m]
                    if abs(wmn) <= deg_tol:
                        continue
                    fnm = f_nm[n, m]
                    # 2-band intraband / modulation contribution:
                    # (f_nm / w_mn^2) * [ -0.5*i * r^a_{nm} * (r^b_{mn} Delta^c_{mn} + r^c_{mn} Delta^b_{mn}) / (w - w_mn + i*eta)
                    #                    + 0.5 * (r^a_{nm;b} r^c_{mn} + r^a_{nm;c} r^b_{mn})? ]
                    # Exact Aversa-Sipe / Sipe-Shkrebtii 2-band term for w_2w and w_1w resonances:
                    # chi_intra_2w: 2*i * r^a_{nm} * (Delta^b_{mn} r^c_{mn} + Delta^c_{mn} r^b_{mn}) / (w_mn^2 * (2w - w_mn + i*eta)) * f_nm
                    # chi_mod_1w: 0.5 * (r^a_{nm;b} r^c_{mn} + r^a_{nm;c} r^b_{mn}) * f_nm / (w_mn * (w - w_mn + i*eta)) (note rd[b, a, n, m] = r^a_{nm;b})
                    if abs(fnm) > 1e-12:
                        delta_mn = vd[:, m] - vd[:, n]  # (3,)
                        ra_nm = r[:, n, m]  # (3,)
                        rb_mn = r[:, m, n]  # (3,)
                        # Symmetrized (b, c):
                        sym_bc = 0.5 * (delta_mn[None, :] * rb_mn[:, None] + delta_mn[:, None] * rb_mn[None, :])
                        c_2w = (2j * fnm / (wmn * wmn)) * ra_nm[:, None, None] * sym_bc[None, :, :]
                        d_2w = 2.0 * omega - wmn + 1j * eta
                        chi_intra_nat += c_2w[None, :, :, :] / d_2w[:, None, None, None]

                        # 1w modulation term: f_nm / (w_mn * (w - w_mn + i*eta)) * 0.5 * (r^b_{mn;c}? -> r^a_{nm;b} r^c_{mn} + r^a_{nm;c} r^b_{mn})
                        # rd[b, a, n, m] = r^a_{nm; b}
                        rd_ba_nm = rd[:, :, n, m]  # (b, a)
                        mod_abc = 0.5 * (
                            rd_ba_nm.T[:, :, None] * rb_mn[None, None, :]
                            + rd_ba_nm.T[:, None, :] * rb_mn[None, :, None]
                        )
                        c_1w = (fnm / wmn) * mod_abc
                        d_1w = omega - wmn + 1j * eta
                        chi_intra_nat += c_1w[None, :, :, :] / d_1w[:, None, None, None]

                    # 3-band interband term over l
                    for l_idx in range(nw_b):
                        wml = w_mn[l_idx, m]  # E_m - E_l
                        wln = w_mn[n, l_idx]  # E_l - E_n
                        if abs(wml) <= deg_tol or abs(wln) <= deg_tol:
                            continue
                        fln = f_nm[n, l_idx]  # f_n - f_l
                        fml = f_nm[l_idx, m]  # f_l - f_m
                        if abs(fln) <= 1e-12 and abs(fml) <= 1e-12:
                            continue
                        ra_nm = r[:, n, m]
                        r_ml = r[:, m, l_idx]
                        r_ln = r[:, l_idx, n]
                        bc_sym = 0.5 * (r_ml[:, None] * r_ln[None, :] + r_ln[:, None] * r_ml[None, :])
                        tensor_abc = ra_nm[:, None, None] * bc_sym[None, :, :]

                        # 2w resonance: (f_ml/w_ml - f_ln/w_ln) / (w_ml - w_ln) -> wait: standard (w_ln - w_ml):
                        # Aversa-Sipe Eq. 51 / Nastos-Sipe PRB 74, 035201 (2006) Eq. 11:
                        # Term 1 (2w): r^a_{nm} {r^b_{ml} r^c_{ln}} / (w_mn - 2w - i*eta) * (f_ml / (w_ml - w) - ...)?
                        # Equivalent partial-fraction form:
                        # 2w pole: [ (f_ml + f_ln) ... ] -> standard exact partial fraction:
                        # 1 / (w_mn - 2w) * [ f_ln / (w_ln - w_ml)? NO: f_nm / (w_ln - w) -> sum_l ... ]
                        # Exact Sipe-Shkrebtii Eq. 47:
                        # (1 / (w_mn - 2w - i*eta)) * [ f_ml / (2*w_ml - w_mn) ... -> since w_ml + w_ln = w_mn:
                        # f_ln / (w_ln - w_mn/2) + f_ml / (w_ml - w_mn/2) = 2 * (f_ln / (w_ln - w_ml) - f_ml / (w_ln - w_ml))? ]
                        # Let's write the exact, unambiguous 3-band formula (Nastos & Sipe Eq. 11):
                        # chi_inter = sum_{n,m,l} r^a_{nm} {r^b_{ml} r^c_{ln}} * [ f_ln / ((w_mn - 2w - i*eta)*(w_ln - w - i*eta)) + ... ]
                        # Wait: partial fraction of 1/[(w_mn - 2w)(w_ln - w)] - 1/[(w_mn - 2w)(w_ml - w)]:
                        # Since w_ln + w_ml = w_mn:
                        # (f_nl / (w_ln - w - i*eta) - f_lm / (w_ml - w - i*eta)) / (w_mn - 2*w - 2j*eta)!
                        # Wait: check limit w -> 0: f_nl = f_n - f_l = fln, f_lm = f_l - f_m = fml.
                        # Wait: check sign for (n=v, m=c, l=c'): f_nl = 1, f_lm = 0 -> 1 / [(w_cv - 2w)(w_c'v - w)]!
                        # And for (n=v, m=c, l=v'): f_nl = 0, f_lm = 1 -> -1 / [(w_cv - 2w)(w_cv' - w)]!
                        # Let's check exact Sipe-Shkrebtii Eq. 42:
                        # chi^(2) ~ sum_{n,m,l} r^a_{nm} {r^b_{ml} r^c_{ln}} / (w_mn - 2w) * [ f_nl/(w_ln - w) - f_lm/(w_ml - w) ]!
                        # Check 2-band symmetry when b<->c: already symmetrized in bc_sym!
                        # Check parity/inversion I: under r -> -r and k -> -k, r^a r^b r^c flips sign, while E(k)=E(-k) doesn't -> INTEGRAL IS ZERO!
                        w_2w = wmn - 2.0 * omega - 2j * eta
                        t_l = fln / (wln - omega - 1j * eta) - fml / (wml - omega - 1j * eta)
                        chi_inter_nat += tensor_abc[None, :, :, :] * (t_l / w_2w)[:, None, None, None]

        pref_nat = spin_fac / (float(nk) * model.cell_measure)
        chi_inter_nat *= pref_nat
        chi_intra_nat *= pref_nat
        return chi_inter_nat + chi_intra_nat, chi_inter_nat, chi_intra_nat, occ_mode, ef_u, nv_u

    c1, ci1, ca1, occ_mode, ef_use, nv_use = _eval_shg(km1)
    if occ_mode == "missing_fermi":
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality=op_qual,
            reference_validation="unsupported",
            notes=["shg requires fermi_energy_eV or n_occ/n_valence (never silently defaulted to 0.0 eV)"],
        )
        return build_property_payload(property_name="shg", category="optics", status=st, data=None)

    if check_convergence:
        km2 = _refine_kmesh(model, km1)
        c2, ci2, ca2, _, _, _ = _eval_shg(km2)
        diff = float(np.max(np.abs(c2 - c1)))
        scale = max(float(np.max(np.abs(c2))), 1e-12)
        rel_diff = diff / scale
        conv = rel_diff <= 0.12 or diff <= 1e-5
        int_status = "converged" if conv else "not_converged"
        if not conv:
            notes.append(f"SHG mesh refinement max rel diff {rel_diff:.3e} > 0.12")
        c_use, ci_use, ca_use = c2, ci2, ca2
    else:
        km2 = None
        rel_diff = None
        int_status = "approximate"
        c_use, ci_use, ca_use = c1, ci1, ca1

    if model.dimension == 3:
        scale_out = pref_3d_pm_V
        unit_str = "pm/V"
    elif model.dimension == 2:
        # Sheet chi^(2): pm * nm / V (multiply m/V by 1e-10 m/A * 1e21 = 1e11 pm*nm/V? No: 1 m * 1e-10 m = 1e-10 m^2 = 1e14 pm*pm -> 1e11 pm*nm/V)
        # Wait: E2_OVER_EPS0 * 1e-10 [m/V] * 1e-10 [m] = E2_OVER_EPS0 * 1e-20 [m^2/V] = E2_OVER_EPS0 * 1e-2 [nm^2/V] = E2_OVER_EPS0 * 10 [pm*nm/V]
        scale_out = E2_OVER_EPS0 * 10.0
        unit_str = "pm*nm/V"
    else:
        scale_out = E2_OVER_EPS0 * 1e-3
        unit_str = "nm^3/V"

    st = PropertyStatus(
        execution="computed",
        integration=int_status,
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "dimension": model.dimension,
        "omega_eV": omega,
        "chi2": scale_out * c_use,
        "chi2_inter": scale_out * ci_use,
        "chi2_intra": scale_out * ca_use,
        "chi2_natural": c_use,
        "unit": unit_str,
        "eta_eV": eta,
        "spin_factor": float(spin_fac),
        "occupation_mode": occ_mode,
        "fermi_energy_eV": ef_use,
        "n_occ": nv_use,
        "position_operator_mode": model.position_operator_mode,
        "kmesh_coarse": list(km1),
        "kmesh_fine": list(km2) if km2 is not None else None,
        "mesh_max_rel_diff": rel_diff,
    }
    return build_property_payload(
        property_name="shg",
        category="optics",
        status=st,
        data=data,
        units={"omega_eV": "eV", "chi2": unit_str},
        conventions={"shg": "chi^(2)_{abc}(-2w; w, w) in length-gauge Wannier interpolation (interband + intraband/modulation)"},
        assumptions=_IPA_CAVEATS,
    )


def compute_nonlinear_hall(
    model: WannierModel,
    *,
    fermi_energy_eV: Optional[float] = None,
    kmesh: Optional[Sequence[int]] = None,
    temperature_K: float = 50.0,
    omega_eV: float = 0.0,
    tau_s: Optional[float] = None,
    deg_tol: float = 1e-5,
    eta: float = 1e-4,
) -> dict[str, Any]:
    """Compute Nonlinear Hall susceptibility chi^{NLH}_{alpha, beta, gamma} from Berry curvature dipole."""
    if model.dimension not in (2, 3):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Nonlinear Hall requires 2D or 3D model (got dimension={model.dimension})"],
        )
        return build_property_payload(property_name="nonlinear_hall", category="optics", status=st, data=None)

    ef_use = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
    if ef_use is None:
        st = PropertyStatus(
            execution="failed",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["nonlinear_hall requires fermi_energy_eV (never silently defaulted to 0.0 eV)"],
        )
        return build_property_payload(property_name="nonlinear_hall", category="optics", status=st, data=None)

    interp = WannierInterpolator(model)
    km1 = _validate_kmesh(model, kmesh, base_1d=1, base_2d=30, base_3d=14)

    def _eval_bcd(km: tuple[int, int, int]) -> tuple[np.ndarray, bool]:
        kfs = _build_kgrid(km)
        bres = _berry_band_resolved_batch(interp, kfs, deg_tol=deg_tol, eta=eta)
        E = bres["E"]
        vel = bres["vel"]
        om = bres["omega_band"]
        df, exact_t = _fermi_deriv(E, float(ef_use), temperature_K, fallback_sigma_eV=0.01)
        weighted = np.einsum("kn,kna,knb->ab", df, vel, om) / float(len(kfs))
        return weighted / model.cell_measure, exact_t

    D1, exact_thermal = _eval_bcd(km1)
    km2 = _refine_kmesh(model, km1)
    D2, _ = _eval_bcd(km2)
    diff = float(np.max(np.abs(D2 - D1)))
    scale = max(float(np.max(np.abs(D2))), 1e-12)
    conv = diff <= max(1e-4, 0.1 * scale)

    op_qual, notes = _position_op_status(model)
    if not exact_thermal:
        notes.append("temperature_K <= 0: used Gaussian smearing for (-df0/dE)")
    if not conv:
        notes.append(f"Nonlinear Hall BCD mesh refinement diff={diff:.3e}")

    # Sodemann-Fu: chi^{NLH}_{a, b, c} / tau = -0.5 * (e^3 / hbar^2) * eps_{a, b, lam} D_{c, lam}
    # Symmetrized in (b, c): -0.25 * (e^3 / hbar^2) * (eps_{a,b,lam} D_{c,lam} + eps_{a,c,lam} D_{b,lam})
    # Note D_{c, lam} has units: 3D dimensionless, 2D Angstrom (1e-10 m).
    # Prefactor (e^3 / hbar^2) = (e / hbar_SI) * (e^2 / hbar_SI) -> wait: check with D_3D [1]:
    # [chi_3D] = A/V^2 -> [chi_3D / tau] = A/(V^2 * s).
    # Wait: (e^3 / hbar^2) * D_3D * [hbar * v / (eV * ...)] -> D_{c, lam} = int d^3k/(2pi)^3 (-df/dE_{eV}) (hbar v_c [eV*A]) Omega_lam [A^2]
    # Note (-df/dE_{eV}) * (hbar v [eV*A]) * Omega [A^2] * (1/V[A^3]) is dimensionless!
    # In SI, (-df/dE_J) * (v_SI / 1) * Omega_m2 / V_m3 = (-df/dE_eV / e_J) * (v_eVA * 1e-10 / hbar_eVs) * (Omega_A2 * 1e-20) / (V_A3 * 1e-30)
    # = D_3D / (e_SI * hbar_eVs) = D_3D / hbar_SI!
    # Multiply by (e^3 / hbar_SI^2)? Wait: Sodemann-Fu Eq. (4) is chi_{abc} = -eps_{abd} e^3 tau / (2 hbar^2 (1 + i w tau)) * int d^dk/(2pi)^d f_0 d_c Omega_d!
    # Check units of e^3 * tau / hbar^2 * (1/m^3 * m^3) = C^3 * s / (J^2 s^2) = C^3 / (J^2 s) = A / V^2!
    # Since int d^3k/(2pi)^3 f_0 d_c Omega_d = -D_3D_SI / 1 = D_3D (Wait: d_c f_0 = (df_0/dE) d_c E = (-df_0/dE) (-hbar v_c), and d_c in k_m-1 cancels m^-3 * m^2 = m^-1 * m = 1!)
    # Check! D_3D_SI = int d^3k/(2pi)^3 (-df_0/dE_J) (dE_J/dk_m^-1) Omega_m^2 = int d^3k/(2pi)^3 (-df_0/dE_eV) (dE_eV/dk_A^-1) Omega_A^2 * (1e-10 * 1e-20 / 1e-30) = D_3D_code!
    # So D_3D_code is ALREADY equal to D_3D_SI (dimensionless)!
    # Therefore chi_3D / tau [A/(V^2*s)] = 0.5 * (E_CHARGE_SI**3 / _HBAR_SI**2) * eps_D!
    # And in 2D, D_2D_SI = 1e-10 * D_2D_code [m], so chi_2D / tau [A*m/(V^2*s)] = 0.5 * (E_CHARGE_SI**3 / _HBAR_SI**2) * 1e-10 * eps_D!
    eps = np.zeros((3, 3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                if (a, b, c) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                    eps[a, b, c] = 1.0
                elif (a, b, c) in ((2, 1, 0), (0, 2, 1), (1, 0, 2)):
                    eps[a, b, c] = -1.0

    # Unsymmetrized and symmetrized in (b, c)
    raw_epsD = np.einsum("abl,cl->abc", eps, D2)
    sym_epsD = 0.5 * (raw_epsD + np.swapaxes(raw_epsD, 1, 2))
    pref_nlh = -0.5 * (E_CHARGE_SI ** 3) / (_HBAR_SI ** 2)
    if model.dimension == 2:
        pref_nlh *= 1e-10
        unit_over_tau = "A*m/(V^2*s)"
        unit_chi = "A*m/V^2"
    else:
        unit_over_tau = "A/(V^2*s)"
        unit_chi = "A/V^2"

    chi_over_tau = pref_nlh * sym_epsD
    chi_abs: Optional[np.ndarray] = None
    if tau_s is not None:
        tau = float(tau_s)
        if tau <= 0.0:
            raise AWError(ERR_INPUT_INVALID, f"tau_s must be positive, got {tau_s}")
        w_si = float(omega_eV) / HBAR_EV_S
        chi_abs = (tau / (1.0 + 1j * w_si * tau)) * chi_over_tau

    int_status = ("converged" if conv else "not_converged") if exact_thermal else "approximate"
    st = PropertyStatus(
        execution="computed",
        integration=int_status,
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "dimension": model.dimension,
        "berry_curvature_dipole": D2,
        "chi_nlh_over_tau": chi_over_tau,
        "chi_nlh": chi_abs,
        "tau_s": float(tau_s) if tau_s is not None else None,
        "omega_eV": float(omega_eV),
        "fermi_energy_eV": float(ef_use),
        "temperature_K": float(temperature_K),
        "kmesh_coarse": list(km1),
        "kmesh_fine": list(km2),
        "mesh_max_diff": diff,
    }
    units = {"chi_nlh_over_tau": unit_over_tau, "berry_curvature_dipole": "Angstrom" if model.dimension == 2 else "dimensionless"}
    if chi_abs is not None:
        units["chi_nlh"] = unit_chi
    return build_property_payload(
        property_name="nonlinear_hall",
        category="optics",
        status=st,
        data=data,
        units=units,
        conventions={"nlh": "chi^{NLH}_{abc} = -e^3 tau / (4 hbar^2 (1+iw*tau)) * (eps_{abl} D_{cl} + eps_{acl} D_{bl})"},
        assumptions=_IPA_CAVEATS + ("Extrinsic skew-scattering / side-jump nonlinear Hall mechanisms omitted",),
    )


def compute_magneto_optics(
    model: WannierModel,
    *,
    omega_eV: Optional[Sequence[float]] = None,
    fermi_energy_eV: Optional[float] = None,
    n_occ: Optional[int] = None,
    kmesh: Optional[Sequence[int]] = None,
    temperature_K: float = 0.0,
    eta_eV: float = 0.05,
    substrate_index: float = 1.0,
    spin_factor: Optional[float] = None,
    use_velocity_gauge: bool = False,
    deg_tol: float = 1e-5,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Compute antisymmetric Hall optical conductivity sigma_xy^{antisym}(w) and Kerr/Faraday rotation estimates."""
    if model.dimension not in (2, 3):
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Magneto-optics requires 2D or 3D model (got dimension={model.dimension})"],
        )
        return build_property_payload(property_name="magneto_optics", category="optics", status=st, data=None)

    lin = compute_linear_optics(
        model,
        omega_eV=omega_eV,
        fermi_energy_eV=fermi_energy_eV,
        n_occ=n_occ,
        kmesh=kmesh,
        temperature_K=temperature_K,
        eta_eV=eta_eV,
        spin_factor=spin_factor,
        use_velocity_gauge=use_velocity_gauge,
        deg_tol=deg_tol,
        check_convergence=check_convergence,
    )
    if lin["status"]["execution"] != "computed":
        return build_property_payload(
            property_name="magneto_optics",
            category="optics",
            status=PropertyStatus(**lin["status"]),
            data=lin.get("data"),
            assumptions=_IPA_CAVEATS,
        )

    ld = lin["data"]
    omega = np.asarray(ld["omega_eV"], dtype=np.float64)
    # Reconstruct complex sigma_nat from json-sanitized or direct array
    raw_inter = ld["sigma_inter_natural"]
    if isinstance(raw_inter, dict) and "real" in raw_inter:
        s_nat = np.asarray(raw_inter["real"], dtype=np.float64) + 1j * np.asarray(raw_inter["imag"], dtype=np.float64)
    else:
        s_nat = np.asarray(raw_inter, dtype=np.complex128)

    s_antisym_nat = 0.5 * (s_nat - np.swapaxes(s_nat, 1, 2))
    s_xx_nat = 0.5 * (s_nat[:, 0, 0] + s_nat[:, 1, 1])
    s_xy_anti_nat = s_antisym_nat[:, 0, 1]

    if model.dimension == 3:
        raw_eps = ld["dielectric_tensor"]
        if isinstance(raw_eps, dict) and "real" in raw_eps:
            eps = np.asarray(raw_eps["real"], dtype=np.float64) + 1j * np.asarray(raw_eps["imag"], dtype=np.float64)
        else:
            eps = np.asarray(raw_eps, dtype=np.complex128)
        eps_xx = 0.5 * (eps[:, 0, 0] + eps[:, 1, 1])
        eps_xy = 0.5 * (eps[:, 0, 1] - eps[:, 1, 0])
        eps_yz = 0.5 * (eps[:, 1, 2] - eps[:, 2, 1])
        eps_zx = 0.5 * (eps[:, 2, 0] - eps[:, 0, 2])
        # Normal-incidence bulk Kerr complex angle: theta_K + i*eta_K = i * eps_xy / (sqrt(eps_xx) * (eps_xx - 1))
        n_xx = np.sqrt(eps_xx)
        n_xx = np.where(np.real(n_xx) < 0.0, -n_xx, n_xx)
        denom = n_xx * (eps_xx - 1.0)
        safe = np.abs(denom) > 1e-12
        kerr_complex = np.where(safe, 1j * eps_xy / np.where(safe, denom, 1.0), 0.0 + 0.0j)
        # Characteristic Faraday rotation per unit thickness [rad / um] for thin film limit:
        # theta_F / d ~ i * (w / (2 c n_xx)) * eps_xy
        w_si = omega / HBAR_EV_S
        faraday_per_m = np.where(np.abs(n_xx) > 1e-12, 0.5 * w_si * eps_xy / (_C_LIGHT_SI * np.where(np.abs(n_xx) > 1e-12, n_xx, 1.0)), 0.0j)
        sigma_antisym_phys = _E2_OVER_HBAR_SI * 1e8 * s_antisym_nat
        data = {
            "dimension": 3,
            "omega_eV": omega,
            "sigma_antisym_S_per_cm": sigma_antisym_phys,
            "sigma_xy_antisym_S_per_cm": sigma_antisym_phys[:, 0, 1],
            "epsilon_xx": eps_xx,
            "epsilon_xy_antisym": eps_xy,
            "epsilon_yz_antisym": eps_yz,
            "epsilon_zx_antisym": eps_zx,
            "kerr_angle_rad": np.real(kerr_complex),
            "kerr_ellipticity_rad": np.imag(kerr_complex),
            "kerr_angle_deg": np.degrees(np.real(kerr_complex)),
            "faraday_per_um_rad": np.real(faraday_per_m) * 1e-6,
            "kmesh_coarse": ld["kmesh_coarse"],
            "kmesh_fine": ld["kmesh_fine"],
            "mesh_max_rel_diff": ld["mesh_max_rel_diff"],
        }
        units = {
            "omega_eV": "eV",
            "sigma_antisym_S_per_cm": "S/cm",
            "kerr_angle_rad": "rad",
            "kerr_ellipticity_rad": "rad",
            "faraday_per_um_rad": "rad/um",
        }
    else:
        n_sub = float(substrate_index)
        s_xx_si = _E2_OVER_HBAR_SI * s_xx_nat
        s_xy_si = _E2_OVER_HBAR_SI * s_xy_anti_nat
        # 2D thin-film transfer matrix on dielectric substrate (normal incidence):
        # theta_F + i*eta_F = Z0 * sigma_xy / (1 + n_s + Z0 * sigma_xx)
        # theta_K + i*eta_K = 2 * Z0 * sigma_xy / ((1 + Z0 * sigma_xx)^2 - n_s^2) (when n_s != 1 + Z0*s_xx)
        faraday_c = _Z0_SI * s_xy_si / (1.0 + n_sub + _Z0_SI * s_xx_si)
        k_den = (1.0 + _Z0_SI * s_xx_si) ** 2 - n_sub ** 2
        safe_k = np.abs(k_den) > 1e-12
        kerr_c = np.where(safe_k, 2.0 * _Z0_SI * s_xy_si / np.where(safe_k, k_den, 1.0), 0.0 + 0.0j)
        data = {
            "dimension": 2,
            "omega_eV": omega,
            "substrate_index": n_sub,
            "sigma_antisym_e2_hbar": s_antisym_nat,
            "sigma_xy_antisym_e2_hbar": s_xy_anti_nat,
            "sigma_xy_antisym_SI": s_xy_si,
            "kerr_angle_rad": np.real(kerr_c),
            "kerr_ellipticity_rad": np.imag(kerr_c),
            "kerr_angle_deg": np.degrees(np.real(kerr_c)),
            "faraday_angle_rad": np.real(faraday_c),
            "faraday_ellipticity_rad": np.imag(faraday_c),
            "faraday_angle_deg": np.degrees(np.real(faraday_c)),
            "kmesh_coarse": ld["kmesh_coarse"],
            "kmesh_fine": ld["kmesh_fine"],
            "mesh_max_rel_diff": ld["mesh_max_rel_diff"],
        }
        units = {
            "omega_eV": "eV",
            "sigma_antisym_e2_hbar": "e^2/hbar",
            "kerr_angle_rad": "rad",
            "faraday_angle_rad": "rad",
        }

    return build_property_payload(
        property_name="magneto_optics",
        category="optics",
        status=PropertyStatus(**lin["status"]),
        data=data,
        units=units,
        conventions={
            "antisymmetric_hall": "sigma_ab^{antisym}(w) = 0.5 * (sigma_ab(w) - sigma_ba(w))",
            "kerr_3d": "theta_K + i*eta_K = i * eps_xy / (sqrt(eps_xx) * (eps_xx - 1))",
            "faraday_2d": "theta_F + i*eta_F = Z0 * sigma_xy / (1 + n_s + Z0 * sigma_xx)",
        },
        assumptions=_IPA_CAVEATS,
    )


def register_properties(registry: PropertyRegistry) -> None:
    """Register all optical and nonlinear response property calculators."""
    specs = (
        PropertySpec(
            name="jdos",
            category="optics",
            calculator=compute_jdos,
            required_operators=(),
            optional_operators=("S_R",),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=_IPA_CAVEATS,
            description="Joint Density of States JDOS(omega) across energy grid omega_eV",
        ),
        PropertySpec(
            name="linear_optics",
            category="optics",
            calculator=compute_linear_optics,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=_IPA_CAVEATS,
            description="Linear Kubo-Greenwood optical conductivity, Drude, dielectric, absorption, sheet absorbance, and dichroism",
        ),
        PropertySpec(
            name="shift_current",
            category="optics",
            calculator=compute_shift_current,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=_IPA_CAVEATS,
            description="Second-order DC shift current conductivity using covariant generalized derivatives",
        ),
        PropertySpec(
            name="injection_current",
            category="optics",
            calculator=compute_injection_current,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=_IPA_CAVEATS,
            description="Second-order linear and circular injection current rate tensor",
        ),
        PropertySpec(
            name="cpge",
            category="optics",
            calculator=compute_cpge,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(2, 3),
            assumptions=_IPA_CAVEATS,
            description="Circular photogalvanic effect (CPGE) tensor from antisymmetric interband circular injection",
        ),
        PropertySpec(
            name="shg",
            category="optics",
            calculator=compute_shg,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=_IPA_CAVEATS,
            description="Second-harmonic generation susceptibility chi^(2)(-2w; w, w) in length-gauge Wannier interpolation",
        ),
        PropertySpec(
            name="nonlinear_hall",
            category="optics",
            calculator=compute_nonlinear_hall,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=True,
            supported_dimensions=(2, 3),
            assumptions=_IPA_CAVEATS + ("Extrinsic skew-scattering / side-jump mechanisms omitted",),
            description="Nonlinear Hall susceptibility from Fermi-surface Berry curvature dipole",
        ),
        PropertySpec(
            name="magneto_optics",
            category="optics",
            calculator=compute_magneto_optics,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(2, 3),
            assumptions=_IPA_CAVEATS,
            description="Antisymmetric optical Hall conductivity and Kerr/Faraday rotation estimates",
        ),
    )
    for sp in specs:
        registry.register(sp)


__all__ = [
    "compute_cpge",
    "compute_injection_current",
    "compute_jdos",
    "compute_linear_optics",
    "compute_magneto_optics",
    "compute_nonlinear_hall",
    "compute_shift_current",
    "compute_shg",
    "register_properties",
]
