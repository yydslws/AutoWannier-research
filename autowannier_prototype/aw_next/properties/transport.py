"""Boltzmann constant-relaxation-time approximation (CRTA) electronic transport calculators."""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from ..constants import (
    E2_OVER_EPS0,
    E2_OVER_H_SI,
    E_CHARGE_SI,
    HBAR_EV_S,
    KB_EV_PER_K,
)
from ..interpolation import WannierInterpolator
from ..ir import AWError, ERR_INPUT_INVALID
from ..model import WannierModel
from ..status import PropertyStatus
from .electronic import _build_kgrid, _fermi_dirac, _infer_spin_factor, _refine_kmesh, _validate_kmesh
from .registry import PropertyRegistry, PropertySpec, build_property_payload


def _minus_df_dE(E: np.ndarray, mu: float, temperature_K: float) -> np.ndarray:
    """Compute (-df_0/dE) in 1/eV without floating-point overflow."""
    kbt = KB_EV_PER_K * float(temperature_K)
    x = np.clip((E - mu) / kbt, -300.0, 300.0)
    ex = np.exp(-np.abs(x))
    return ex / (kbt * (1.0 + ex) ** 2)


def _eval_crta_at_mu_T(
    *,
    E: np.ndarray,
    vel: np.ndarray,
    mu: float,
    temperature_K: float,
    spin_fac: float,
    measure: float,
    vol: float,
    ndim: int,
    per_axes: tuple[int, ...],
    tau_s: Optional[float],
) -> dict[str, Any]:
    nk = len(E)
    df = _minus_df_dE(E, mu, temperature_K)  # (nk, nw) in 1/eV
    dE = E - mu  # (nk, nw) in eV

    # K^(m)_{ab} = (spin_fac / (nk * measure)) * sum_{k,n} v_{na} v_{nb} (E-mu)^m (-df/dE)
    # where v is in eV*A and (-df/dE) is in 1/eV.
    vv = np.einsum("kna,knb->knab", vel, vel)  # (eV*A)^2
    scale_evA = spin_fac / (float(nk) * measure)
    K0_evA = scale_evA * np.einsum("kn,knab->ab", df, vv)
    K1_evA = scale_evA * np.einsum("kn,knab->ab", df * dE, vv)
    K2_evA = scale_evA * np.einsum("kn,knab->ab", df * (dE ** 2), vv)

    # Convert to SI velocity/measure factor:
    # v_SI = v_{eV*A} * (1e-10 / hbar_{eV*s}) [m/s]
    # measure_SI = measure * (1e-10)^ndim [m^ndim]
    # sigma/tau = e_SI * K0_SI where K0_SI uses v_SI^2 / measure_SI and (-df/dE_{eV})
    v_to_si = 1e-10 / HBAR_EV_S
    meas_to_si = (1e-10) ** ndim
    si_pref = E_CHARGE_SI * (v_to_si ** 2) / meas_to_si

    sigma_over_tau_si = si_pref * K0_evA  # S/(m*s) in 3D; S/s (Ohm^-1 s^-1) in 2D; S*m/s in 1D

    # Drude plasma frequency squared [eV^2] and 2D sheet Drude weight [eV^2*A]
    drude_sheet_tensor = E2_OVER_EPS0 * K0_evA
    if ndim == 2:
        omega_p_sq_bulk = E2_OVER_EPS0 * K0_evA * (measure / vol)
    elif ndim == 1:
        omega_p_sq_bulk = E2_OVER_EPS0 * K0_evA * (measure / vol)
    else:
        omega_p_sq_bulk = drude_sheet_tensor

    # Seebeck and kappa_e/tau on periodic axes subblock
    seebeck_uV_K: Optional[np.ndarray] = None
    kappa_over_tau_si = np.zeros((3, 3), dtype=np.float64)
    idx_p = np.ix_(per_axes, per_axes)
    K0_sub = K0_evA[idx_p]
    K1_sub = K1_evA[idx_p]
    K2_sub = K2_evA[idx_p]

    svals = np.linalg.svd(K0_sub, compute_uv=False)
    smax = float(svals[0]) if len(svals) else 0.0
    smin = float(svals[-1]) if len(svals) else 0.0
    # Check well-conditioned non-zero conduction weight
    if smax > 1e-24 and smin > 1e-12 * smax:
        K0_inv_K1 = np.linalg.solve(K0_sub, K1_sub)
        S_sub = -(1.0e6 / float(temperature_K)) * K0_inv_K1  # uV/K
        S_full = np.zeros((3, 3), dtype=np.float64)
        S_full[idx_p] = S_sub
        seebeck_uV_K = S_full

        K_term_sub = K2_sub - K1_sub @ K0_inv_K1
        K_term_full = np.zeros((3, 3), dtype=np.float64)
        K_term_full[idx_p] = K_term_sub
        kappa_over_tau_si = (si_pref / float(temperature_K)) * K_term_full
    else:
        kappa_over_tau_si = (si_pref / float(temperature_K)) * K2_evA

    out: dict[str, Any] = {
        "mu_eV": float(mu),
        "temperature_K": float(temperature_K),
        "sigma_over_tau_SI": sigma_over_tau_si,
        "seebeck_uV_per_K": seebeck_uV_K,
        "kappa_e_over_tau_SI": kappa_over_tau_si,
        "omega_p_sq_eV2": omega_p_sq_bulk,
    }
    if ndim == 3:
        # 1 S/(m*s) = 1e-14 S/(cm*ps)
        out["sigma_over_tau_S_per_cm_ps"] = sigma_over_tau_si * 1e-14
    elif ndim == 2:
        e2_over_hbar = 2.0 * math.pi * E2_OVER_H_SI
        out["sigma_over_tau_e2_hbar_per_s"] = sigma_over_tau_si / e2_over_hbar
        out["drude_weight_sheet_eV2_A"] = drude_sheet_tensor
    else:
        e2_over_hbar = 2.0 * math.pi * E2_OVER_H_SI
        out["sigma_over_tau_e2_hbar_A_per_s"] = sigma_over_tau_si / (e2_over_hbar * 1e-10)
        out["drude_weight_line_eV2_A2"] = drude_sheet_tensor

    if tau_s is None:
        out["sigma_absolute"] = None
        out["kappa_e_absolute"] = None
        out["mobility_absolute"] = None
    else:
        sigma_abs = sigma_over_tau_si * float(tau_s)
        kappa_abs = kappa_over_tau_si * float(tau_s)
        out["sigma_absolute"] = sigma_abs
        out["kappa_e_absolute"] = kappa_abs
        # Carrier mobility mu = sigma / (e * n_carrier) when carrier density is non-zero
        occ = _fermi_dirac(E, mu, temperature_K)
        # Estimate excess carriers relative to Fermi level (or gap if present)
        nw = E.shape[1]
        best_split: Optional[int] = None
        best_dist = float("inf")
        for b in range(1, nw):
            v_max = float(np.max(E[:, b - 1]))
            c_min = float(np.min(E[:, b]))
            if c_min > v_max + 1e-6:
                dist = abs(mu - 0.5 * (v_max + c_min))
                if dist < best_dist:
                    best_dist = dist
                    best_split = b
        if best_split is not None:
            n_car_cell = float(spin_fac * np.mean(np.sum(occ[:, best_split:], axis=1) + np.sum(1.0 - occ[:, :best_split], axis=1)))
        else:
            n_car_cell = float(spin_fac * np.mean(np.sum(occ, axis=1)))
        n_car_si = n_car_cell / (measure * meas_to_si)
        if n_car_si > 1e-12:
            # mu_SI in m^2/(V*s) (3D/2D/1D: sigma_SI [S/m^(d-2)] / (e * n_SI [m^-d]) = m^2/(V*s))
            mu_si = sigma_abs / (E_CHARGE_SI * n_car_si)
            out["mobility_absolute"] = mu_si * 1e4  # cm^2/(V*s)
        else:
            out["mobility_absolute"] = None
    return out


def compute_boltzmann_crta(
    model: WannierModel,
    *,
    mu_grid: Optional[Sequence[float] | np.ndarray] = None,
    temperature_K: float = 300.0,
    kmesh: Optional[Sequence[int]] = None,
    tau_s: Optional[float] = None,
    band_indices: Optional[Sequence[int]] = None,
    check_convergence: bool = True,
    spin_factor: Optional[float] = None,
) -> dict[str, Any]:
    """Compute CRTA Boltzmann transport tensors (sigma/tau, Seebeck, kappa_e/tau, Drude weight) with 2D sheet vs 3D bulk normalization.

    Never fabricates absolute conductivity or mobility when `tau_s is None`.
    """
    if model.dimension == 0:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["0D model has no periodic transport axes"],
        )
        return build_property_payload(property_name="boltzmann_crta", category="transport", status=st, data=None)

    if not np.isfinite(temperature_K) or temperature_K <= 0.0:
        raise AWError(ERR_INPUT_INVALID, f"temperature_K must be positive, got {temperature_K}")
    if tau_s is not None:
        tau_val = float(tau_s)
        if not np.isfinite(tau_val) or tau_val <= 0.0:
            raise AWError(ERR_INPUT_INVALID, f"tau_s must be positive when provided, got {tau_s}")
    else:
        tau_val = None

    if mu_grid is None:
        if model.fermi_energy_eV is None:
            st = PropertyStatus(
                execution="failed",
                integration="unsupported",
                operator_quality="unsupported",
                reference_validation="unsupported",
                notes=["missing fermi_energy_eV and mu_grid (never silently defaulted to 0.0)"],
            )
            return build_property_payload(property_name="boltzmann_crta", category="transport", status=st, data=None)
        mus = np.array([float(model.fermi_energy_eV)], dtype=np.float64)
    else:
        mus = np.asarray(list(mu_grid), dtype=np.float64).ravel()
        if len(mus) == 0 or not np.all(np.isfinite(mus)):
            raise AWError(ERR_INPUT_INVALID, "mu_grid must be non-empty and finite")

    if band_indices is not None:
        b_idx = np.asarray(list(band_indices), dtype=int)
        if b_idx.size == 0 or np.any(b_idx < 0) or np.any(b_idx >= model.num_wann):
            raise AWError(ERR_INPUT_INVALID, f"Invalid band_indices {band_indices} for nw={model.num_wann}")
    else:
        b_idx = None

    spin_fac, notes = _infer_spin_factor(model, spin_factor)
    mesh1 = _validate_kmesh(model, kmesh, base_1d=240, base_2d=36, base_3d=14)
    mesh2 = _refine_kmesh(model, mesh1) if check_convergence else mesh1

    interp = WannierInterpolator(model)
    E1, vel1 = interp.eval_E_vel_batch(_build_kgrid(mesh1))
    if b_idx is not None:
        E1 = E1[:, b_idx]
        vel1 = vel1[:, b_idx, :]

    if check_convergence and mesh2 != mesh1:
        E2, vel2 = interp.eval_E_vel_batch(_build_kgrid(mesh2))
        if b_idx is not None:
            E2 = E2[:, b_idx]
            vel2 = vel2[:, b_idx, :]
    else:
        E2, vel2 = E1, vel1

    ndim = model.dimension
    per_axes = model.periodic_axis_indices
    measure = model.cell_measure
    vol = model.cell_volume

    results_fine = [
        _eval_crta_at_mu_T(
            E=E2,
            vel=vel2,
            mu=float(m),
            temperature_K=float(temperature_K),
            spin_fac=spin_fac,
            measure=measure,
            vol=vol,
            ndim=ndim,
            per_axes=per_axes,
            tau_s=tau_val,
        )
        for m in mus
    ]

    mesh_rel_diff = 0.0
    converged = True
    if check_convergence and mesh2 != mesh1:
        results_coarse = [
            _eval_crta_at_mu_T(
                E=E1,
                vel=vel1,
                mu=float(m),
                temperature_K=float(temperature_K),
                spin_fac=spin_fac,
                measure=measure,
                vol=vol,
                ndim=ndim,
                per_axes=per_axes,
                tau_s=tau_val,
            )
            for m in mus
        ]
        max_sig = max(float(np.max(np.abs(r["sigma_over_tau_SI"]))) for r in results_fine)
        if max_sig > 0.0:
            diffs = [
                float(np.max(np.abs(rf["sigma_over_tau_SI"] - rc["sigma_over_tau_SI"]))) / max_sig
                for rf, rc in zip(results_fine, results_coarse)
            ]
            mesh_rel_diff = max(diffs)
            converged = mesh_rel_diff < 0.05

    norm_scope = "3D_bulk" if ndim == 3 else ("2D_sheet" if ndim == 2 else "1D_line")
    notes.append(f"normalization={norm_scope}")
    if tau_val is None:
        notes.append("CRTA_tau_unspecified")

    st = PropertyStatus(
        execution="computed",
        integration=("converged" if (check_convergence and converged) else ("not_converged" if check_convergence else "approximate")),
        operator_quality="computed",
        reference_validation="unsupported",
        notes=notes,
    )

    sigma_unit_si = "S/(m*s)" if ndim == 3 else ("Ohm^-1*s^-1" if ndim == 2 else "S*m/s")
    kappa_unit_si = "W/(m*K*s)" if ndim == 3 else ("W/(K*s)" if ndim == 2 else "W*m/(K*s)")
    abs_sigma_unit = None if tau_val is None else ("S/m" if ndim == 3 else ("S" if ndim == 2 else "S*m"))

    first = results_fine[0]
    data: dict[str, Any] = {
        "normalization_scope": norm_scope,
        "dimension": ndim,
        "periodic_axes": list(per_axes),
        "temperature_K": float(temperature_K),
        "mu_grid_eV": mus,
        "tau_s": tau_val,
        "tau_note": "CRTA_tau_unspecified" if tau_val is None else f"explicit_tau_s={tau_val:.3e}",
        "spin_factor": spin_fac,
        "results": results_fine,
        # Top-level summary arrays / scalars for single-mu or grid convenience
        "sigma_over_tau_SI": first["sigma_over_tau_SI"] if len(mus) == 1 else [r["sigma_over_tau_SI"] for r in results_fine],
        "seebeck_uV_per_K": first["seebeck_uV_per_K"] if len(mus) == 1 else [r["seebeck_uV_per_K"] for r in results_fine],
        "kappa_e_over_tau_SI": first["kappa_e_over_tau_SI"] if len(mus) == 1 else [r["kappa_e_over_tau_SI"] for r in results_fine],
        "omega_p_sq_eV2": first["omega_p_sq_eV2"] if len(mus) == 1 else [r["omega_p_sq_eV2"] for r in results_fine],
        "sigma_absolute": None if tau_val is None else (first["sigma_absolute"] if len(mus) == 1 else [r["sigma_absolute"] for r in results_fine]),
        "mobility_absolute": None if tau_val is None else (first["mobility_absolute"] if len(mus) == 1 else [r["mobility_absolute"] for r in results_fine]),
        "kmesh_coarse": list(mesh1),
        "kmesh_fine": list(mesh2),
        "mesh_rel_diff": mesh_rel_diff,
        "converged": converged,
    }

    units = {
        "mu_grid_eV": "eV",
        "temperature_K": "K",
        "sigma_over_tau_SI": sigma_unit_si,
        "seebeck_uV_per_K": "uV/K",
        "kappa_e_over_tau_SI": kappa_unit_si,
        "omega_p_sq_eV2": "eV^2",
    }
    if abs_sigma_unit is not None:
        units["sigma_absolute"] = abs_sigma_unit
        units["mobility_absolute"] = "cm^2/(V*s)"

    return build_property_payload(
        property_name="boltzmann_crta",
        category="transport",
        status=st,
        data=data,
        units=units,
        conventions={"seebeck_sign": "S = -(1/(e*T)) * L0^-1 L1 (n-type < 0, p-type > 0)"},
        assumptions=(
            "constant_relaxation_time_approximation_CRTA",
            "independent_particle_boltzmann_transport",
            "no_fabricated_tau_when_unspecified",
        ),
    )


def compute_transport_scan(
    model: WannierModel,
    *,
    mu_grid: Optional[Sequence[float] | np.ndarray] = None,
    temperatures_K: Sequence[float] = (100.0, 200.0, 300.0, 400.0),
    kmesh: Optional[Sequence[int]] = None,
    tau_s: Optional[float] = None,
    band_indices: Optional[Sequence[int]] = None,
    check_convergence: bool = True,
    spin_factor: Optional[float] = None,
) -> dict[str, Any]:
    """Scan CRTA Boltzmann transport tensors across a grid of temperatures and chemical potentials."""
    if model.dimension == 0:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["0D model has no periodic transport axes"],
        )
        return build_property_payload(property_name="transport_scan", category="transport", status=st, data=None)

    temps = [float(t) for t in temperatures_K]
    if not temps or any((not np.isfinite(t) or t <= 0.0) for t in temps):
        raise AWError(ERR_INPUT_INVALID, f"temperatures_K must be non-empty positive floats, got {temperatures_K}")
    if tau_s is not None:
        tau_val = float(tau_s)
        if not np.isfinite(tau_val) or tau_val <= 0.0:
            raise AWError(ERR_INPUT_INVALID, f"tau_s must be positive when provided, got {tau_s}")
    else:
        tau_val = None

    if band_indices is not None:
        b_idx = np.asarray(list(band_indices), dtype=int)
        if b_idx.size == 0 or np.any(b_idx < 0) or np.any(b_idx >= model.num_wann):
            raise AWError(ERR_INPUT_INVALID, f"Invalid band_indices {band_indices} for nw={model.num_wann}")
    else:
        b_idx = None

    spin_fac, notes = _infer_spin_factor(model, spin_factor)
    mesh1 = _validate_kmesh(model, kmesh, base_1d=200, base_2d=32, base_3d=12)
    mesh2 = _refine_kmesh(model, mesh1) if check_convergence else mesh1

    interp = WannierInterpolator(model)
    E1, vel1 = interp.eval_E_vel_batch(_build_kgrid(mesh1))
    if b_idx is not None:
        E1 = E1[:, b_idx]
        vel1 = vel1[:, b_idx, :]
    if check_convergence and mesh2 != mesh1:
        E2, vel2 = interp.eval_E_vel_batch(_build_kgrid(mesh2))
        if b_idx is not None:
            E2 = E2[:, b_idx]
            vel2 = vel2[:, b_idx, :]
    else:
        E2, vel2 = E1, vel1

    if mu_grid is None:
        emin, emax = float(np.min(E2)), float(np.max(E2))
        center = model.fermi_energy_eV if model.fermi_energy_eV is not None else 0.5 * (emin + emax)
        span = min(2.0, 0.5 * max(emax - emin, 0.5))
        mus = np.linspace(center - span, center + span, 21, dtype=np.float64)
    else:
        mus = np.asarray(list(mu_grid), dtype=np.float64).ravel()
        if len(mus) == 0 or not np.all(np.isfinite(mus)):
            raise AWError(ERR_INPUT_INVALID, "mu_grid must be non-empty and finite")

    ndim = model.dimension
    per_axes = model.periodic_axis_indices
    measure = model.cell_measure
    vol = model.cell_volume

    scan: dict[str, list[dict[str, Any]]] = {}
    for temp in temps:
        key = f"T_{temp:.1f}K"
        scan[key] = [
            _eval_crta_at_mu_T(
                E=E2,
                vel=vel2,
                mu=float(m),
                temperature_K=temp,
                spin_fac=spin_fac,
                measure=measure,
                vol=vol,
                ndim=ndim,
                per_axes=per_axes,
                tau_s=tau_val,
            )
            for m in mus
        ]

    mesh_rel_diff = 0.0
    converged = True
    if check_convergence and mesh2 != mesh1:
        mid_mu = float(mus[len(mus) // 2])
        mid_T = temps[0]
        rf = _eval_crta_at_mu_T(
            E=E2, vel=vel2, mu=mid_mu, temperature_K=mid_T, spin_fac=spin_fac,
            measure=measure, vol=vol, ndim=ndim, per_axes=per_axes, tau_s=tau_val,
        )
        rc = _eval_crta_at_mu_T(
            E=E1, vel=vel1, mu=mid_mu, temperature_K=mid_T, spin_fac=spin_fac,
            measure=measure, vol=vol, ndim=ndim, per_axes=per_axes, tau_s=tau_val,
        )
        denom = max(float(np.max(np.abs(rf["sigma_over_tau_SI"]))), 1e-30)
        mesh_rel_diff = float(np.max(np.abs(rf["sigma_over_tau_SI"] - rc["sigma_over_tau_SI"]))) / denom
        converged = mesh_rel_diff < 0.05

    if tau_val is None:
        notes.append("CRTA_tau_unspecified")
    notes.append(f"normalization={'3D_bulk' if ndim == 3 else ('2D_sheet' if ndim == 2 else '1D_line')}")

    st = PropertyStatus(
        execution="computed",
        integration=("converged" if (check_convergence and converged) else ("not_converged" if check_convergence else "approximate")),
        operator_quality="computed",
        reference_validation="unsupported",
        notes=notes,
    )
    return build_property_payload(
        property_name="transport_scan",
        category="transport",
        status=st,
        data={
            "temperatures_K": temps,
            "mu_grid_eV": mus,
            "tau_s": tau_val,
            "tau_note": "CRTA_tau_unspecified" if tau_val is None else f"explicit_tau_s={tau_val:.3e}",
            "sigma_absolute": None if tau_val is None else "per_entry_in_scan",
            "mobility_absolute": None if tau_val is None else "per_entry_in_scan",
            "scan": scan,
            "kmesh_coarse": list(mesh1),
            "kmesh_fine": list(mesh2),
            "mesh_rel_diff": mesh_rel_diff,
            "converged": converged,
        },
        units={"mu_grid_eV": "eV", "temperatures_K": "K", "seebeck_uV_per_K": "uV/K"},
        assumptions=("constant_relaxation_time_approximation_CRTA", "no_fabricated_tau_when_unspecified"),
    )


def register_properties(registry: PropertyRegistry) -> None:
    """Register P1 CRTA Boltzmann transport calculators."""
    registry.register(
        PropertySpec(
            name="boltzmann_crta",
            category="transport",
            calculator=compute_boltzmann_crta,
            supported_dimensions=(1, 2, 3),
            assumptions=(
                "constant_relaxation_time_approximation_CRTA",
                "independent_particle_boltzmann_transport",
                "no_fabricated_tau_when_unspecified",
            ),
            description="CRTA Boltzmann transport (sigma/tau, Seebeck, kappa_e/tau, Drude weight) with 2D sheet vs 3D bulk normalization.",
        )
    )
    registry.register(
        PropertySpec(
            name="transport_scan",
            category="transport",
            calculator=compute_transport_scan,
            supported_dimensions=(1, 2, 3),
            assumptions=(
                "constant_relaxation_time_approximation_CRTA",
                "no_fabricated_tau_when_unspecified",
            ),
            description="Temperature and chemical-potential scan of CRTA Boltzmann transport coefficients.",
        )
    )
