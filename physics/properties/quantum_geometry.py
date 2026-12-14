"""Quantum geometry and Moire flat-band calculators (flat bands, layer/valley, metric/QGT, form factors, compression)."""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from ..constants import CONVENTIONS
from ..interpolation import WannierInterpolator
from ..ir import AWError, ERR_INPUT_INVALID
from ..model import ProjectedOperatorRecord, WannierModel
from ..status import PropertyStatus
from .electronic import _build_kgrid, _refine_kmesh, _validate_kmesh
from .registry import PropertyRegistry, PropertySpec, build_property_payload


def _select_target_bands(
    E_grid: np.ndarray,
    model: WannierModel,
    *,
    band_indices: Optional[Sequence[int]] = None,
    n_flat_bands: Optional[int] = None,
    fermi_energy_eV: Optional[float] = None,
    n_occ: Optional[int] = None,
) -> list[int]:
    nw = model.num_wann
    if band_indices is not None:
        idxs = sorted({int(i) for i in band_indices})
        if not idxs or idxs[0] < 0 or idxs[-1] >= nw:
            raise AWError(ERR_INPUT_INVALID, f"band_indices {band_indices} out of range 0..{nw - 1}")
        return idxs

    ef = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
    if n_flat_bands is not None:
        nf = int(n_flat_bands)
        if nf <= 0 or nf > nw:
            raise AWError(ERR_INPUT_INVALID, f"n_flat_bands={nf} out of range 1..{nw}")
        # Choose contiguous window of nf bands closest to Fermi energy (or narrowest bandwidth)
        if ef is not None:
            means = np.mean(E_grid, axis=0)
            best_start = 0
            best_dist = float("inf")
            for s in range(nw - nf + 1):
                center = 0.5 * float(means[s] + means[s + nf - 1])
                d = abs(center - float(ef))
                if d < best_dist:
                    best_dist = d
                    best_start = s
            return list(range(best_start, best_start + nf))
        best_start = 0
        best_w = float("inf")
        for s in range(nw - nf + 1):
            w = float(np.max(E_grid[:, s + nf - 1]) - np.min(E_grid[:, s]))
            if w < best_w:
                best_w = w
                best_start = s
        return list(range(best_start, best_start + nf))

    if n_occ is not None and 0 < int(n_occ) < nw:
        return list(range(0, int(n_occ)))

    if ef is not None:
        # Pick the single band (or narrow manifold if nw >= 4) nearest Ef
        means = np.mean(E_grid, axis=0)
        nearest = int(np.argmin(np.abs(means - float(ef))))
        return [nearest]

    # Pick single band with smallest bandwidth
    widths = np.max(E_grid, axis=0) - np.min(E_grid, axis=0)
    return [int(np.argmin(widths))]


def compute_flat_band_analysis(
    model: WannierModel,
    *,
    band_indices: Optional[Sequence[int]] = None,
    n_flat_bands: Optional[int] = None,
    fermi_energy_eV: Optional[float] = None,
    kmesh: Optional[Sequence[int]] = None,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Compute flat-band manifold bandwidth W (meV), isolation gaps (meV), flatness ratio, and mesh convergence."""
    if model.dimension == 0:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["0D model has no Brillouin-zone band dispersion"],
        )
        return build_property_payload(property_name="flat_band_analysis", category="quantum_geometry", status=st, data=None)

    interp = WannierInterpolator(model)
    km1 = _validate_kmesh(model, kmesh, base_1d=60, base_2d=18, base_3d=10)

    def _eval_fb(km: tuple[int, int, int], fixed_bands: Optional[list[int]]) -> dict[str, Any]:
        kfs = _build_kgrid(km)
        E_grid = interp.solve_k(kfs, return_vectors=False)
        bands = fixed_bands if fixed_bands is not None else _select_target_bands(
            E_grid,
            model,
            band_indices=band_indices,
            n_flat_bands=n_flat_bands,
            fermi_energy_eV=fermi_energy_eV,
        )
        E_sub = E_grid[:, bands]
        e_min = float(np.min(E_sub))
        e_max = float(np.max(E_sub))
        w_eV = e_max - e_min
        per_band_w_meV = [float((np.max(E_grid[:, b]) - np.min(E_grid[:, b])) * 1000.0) for b in bands]

        b_lo = min(bands)
        b_hi = max(bands)
        gap_below_eV: Optional[float] = None
        direct_below_eV: Optional[float] = None
        if b_lo > 0:
            gap_below_eV = float(e_min - np.max(E_grid[:, b_lo - 1]))
            direct_below_eV = float(np.min(E_grid[:, b_lo] - E_grid[:, b_lo - 1]))

        gap_above_eV: Optional[float] = None
        direct_above_eV: Optional[float] = None
        if b_hi + 1 < model.num_wann:
            gap_above_eV = float(np.min(E_grid[:, b_hi + 1]) - e_max)
            direct_above_eV = float(np.min(E_grid[:, b_hi + 1] - E_grid[:, b_hi]))

        avail_gaps = [g for g in (gap_below_eV, gap_above_eV) if g is not None]
        iso_gap_eV: Optional[float] = float(min(avail_gaps)) if avail_gaps else None
        flat_ratio: Optional[float] = None
        if iso_gap_eV is not None:
            flat_ratio = float(iso_gap_eV / max(w_eV, 1e-12))

        return {
            "bands": bands,
            "e_min_eV": e_min,
            "e_max_eV": e_max,
            "bandwidth_eV": w_eV,
            "bandwidth_meV": w_eV * 1000.0,
            "per_band_widths_meV": per_band_w_meV,
            "gap_below_meV": gap_below_eV * 1000.0 if gap_below_eV is not None else None,
            "gap_above_meV": gap_above_eV * 1000.0 if gap_above_eV is not None else None,
            "direct_gap_below_meV": direct_below_eV * 1000.0 if direct_below_eV is not None else None,
            "direct_gap_above_meV": direct_above_eV * 1000.0 if direct_above_eV is not None else None,
            "isolation_gap_meV": iso_gap_eV * 1000.0 if iso_gap_eV is not None else None,
            "flatness_ratio": flat_ratio,
            "isolated": bool(iso_gap_eV > 0.0) if iso_gap_eV is not None else False,
        }

    fb1 = _eval_fb(km1, None)
    notes: list[str] = []
    if check_convergence:
        km2 = _refine_kmesh(model, km1)
        fb2 = _eval_fb(km2, fb1["bands"])
        w_diff_meV = abs(fb2["bandwidth_meV"] - fb1["bandwidth_meV"])
        tol_meV = max(0.5, 0.05 * fb2["bandwidth_meV"])
        conv = w_diff_meV <= tol_meV
        int_status = "converged" if conv else "not_converged"
        if not conv:
            notes.append(f"Flat-band bandwidth mesh diff {w_diff_meV:.3f} meV > {tol_meV:.3f} meV")
        fb_use = fb2
    else:
        km2 = None
        w_diff_meV = None
        int_status = "approximate"
        fb_use = fb1

    st = PropertyStatus(
        execution="computed",
        integration=int_status,
        operator_quality="computed",
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "dimension": model.dimension,
        "band_indices": fb_use["bands"],
        "n_manifold_bands": len(fb_use["bands"]),
        "bandwidth_meV": fb_use["bandwidth_meV"],
        "bandwidth_eV": fb_use["bandwidth_eV"],
        "bandwidth_coarse_meV": fb1["bandwidth_meV"],
        "per_band_widths_meV": fb_use["per_band_widths_meV"],
        "e_min_eV": fb_use["e_min_eV"],
        "e_max_eV": fb_use["e_max_eV"],
        "gap_below_meV": fb_use["gap_below_meV"],
        "gap_above_meV": fb_use["gap_above_meV"],
        "direct_gap_below_meV": fb_use["direct_gap_below_meV"],
        "direct_gap_above_meV": fb_use["direct_gap_above_meV"],
        "isolation_gap_meV": fb_use["isolation_gap_meV"],
        "flatness_ratio": fb_use["flatness_ratio"],
        "isolated": fb_use["isolated"],
        "kmesh_coarse": list(km1),
        "kmesh_fine": list(km2) if km2 is not None else None,
        "bandwidth_mesh_diff_meV": w_diff_meV,
    }
    return build_property_payload(
        property_name="flat_band_analysis",
        category="quantum_geometry",
        status=st,
        data=data,
        units={
            "bandwidth_meV": "meV",
            "bandwidth_eV": "eV",
            "gap_below_meV": "meV",
            "gap_above_meV": "meV",
            "isolation_gap_meV": "meV",
            "flatness_ratio": "dimensionless",
        },
        conventions={"flatness_ratio": "Delta_gap / W where Delta_gap = min(gap_below, gap_above)"},
        assumptions=["Non-interacting Bloch band manifold; bandwidth/gaps sampled on discrete BZ grids"],
    )


def _eval_subset_operator_k(
    model: WannierModel,
    interp: WannierInterpolator,
    k_fracs: np.ndarray,
    indices: Sequence[int],
) -> np.ndarray:
    """Evaluate S-metric subset operator 0.5*(D_I S(k) + S(k) D_I) in Wannier/AO basis."""
    nw = model.num_wann
    mask = np.zeros(nw, dtype=np.float64)
    for idx in indices:
        ii = int(idx)
        if not (0 <= ii < nw):
            raise AWError(ERR_INPUT_INVALID, f"Orbital index {ii} out of range 0..{nw - 1}")
        mask[ii] = 1.0
    D_I = np.diag(mask.astype(np.complex128))
    if model.S_R is None:
        return np.broadcast_to(D_I, (len(k_fracs), nw, nw)).copy()
    S_k = interp.bloch_S(k_fracs)
    out = 0.5 * (D_I[None, :, :] @ S_k + S_k @ D_I[None, :, :])
    return 0.5 * (out + np.swapaxes(out.conj(), -1, -2))


def _default_valley_centers(model: WannierModel) -> dict[str, list[float]]:
    if model.dimension == 2:
        ax1, ax2 = model.periodic_axis_indices
        a1 = model.lattice[:, ax1]
        a2 = model.lattice[:, ax2]
        n1 = float(np.linalg.norm(a1))
        n2 = float(np.linalg.norm(a2))
        cos_t = float(np.dot(a1, a2) / max(n1 * n2, 1e-12))
        if abs(n1 - n2) / max(n1, n2, 1e-12) < 1e-2 and abs(abs(cos_t) - 0.5) < 1e-2:
            kp = [0.0, 0.0, 0.0]
            km = [0.0, 0.0, 0.0]
            if cos_t < 0:
                kp[ax1], kp[ax2] = 1.0 / 3.0, 1.0 / 3.0
                km[ax1], km[ax2] = -1.0 / 3.0, -1.0 / 3.0
            else:
                kp[ax1], kp[ax2] = 1.0 / 3.0, -1.0 / 3.0
                km[ax1], km[ax2] = -1.0 / 3.0, 1.0 / 3.0
            return {"K": kp, "K_prime": km}
    # Generic 1D/2D/3D positive vs negative half-BZ reference centers
    axes = model.periodic_axis_indices
    if not axes:
        return {"Gamma": [0.0, 0.0, 0.0]}
    p_pos = [0.0, 0.0, 0.0]
    p_neg = [0.0, 0.0, 0.0]
    p_pos[axes[0]] = 0.25
    p_neg[axes[0]] = -0.25
    return {"plus_k": p_pos, "minus_k": p_neg}


def compute_layer_valley_analysis(
    model: WannierModel,
    *,
    n_occ: Optional[int] = None,
    fermi_energy_eV: Optional[float] = None,
    band_indices: Optional[Sequence[int]] = None,
    kmesh: Optional[Sequence[int]] = None,
    layer_subsets: Optional[Mapping[str, Sequence[int]]] = None,
    sublattice_subsets: Optional[Mapping[str, Sequence[int]]] = None,
    z_split: Optional[float] = None,
    valley_centers: Optional[Mapping[str, Sequence[float]]] = None,
    valley_radius_frac: float = 0.12,
    deg_tol: float = 1e-5,
) -> dict[str, Any]:
    """Compute layer, sublattice, and valley (K vs K') polarization / imbalance (S-metric aware)."""
    interp = WannierInterpolator(model)
    km = _validate_kmesh(model, kmesh, base_1d=48, base_2d=18, base_3d=8)
    kfs = _build_kgrid(km)
    E_all, C_all = interp.solve_k(kfs, return_vectors=True)

    # Determine target bands
    if band_indices is not None:
        target_bands = sorted({int(i) for i in band_indices})
    elif n_occ is not None:
        target_bands = list(range(0, int(n_occ)))
    elif model.n_valence is not None:
        nv = min(model.num_wann, max(1, int(model.n_valence) - int(model.semicore_excluded_bands or 0)))
        target_bands = list(range(0, nv))
    else:
        ef_u = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
        if ef_u is not None:
            occ_n = int(np.sum(np.mean(E_all, axis=0) < float(ef_u)))
            target_bands = list(range(0, max(1, occ_n)))
        else:
            target_bands = list(range(0, max(1, model.num_wann // 2)))

    notes: list[str] = []
    if model.r_R is None or model.position_operator_mode == "missing":
        op_qual = "missing_operators"
        notes.append("r_R is missing; valley Berry curvature uses DD (velocity-gauge interband) term only")
    elif model.position_operator_mode == "finite_diff_fallback":
        op_qual = "approximate"
        notes.append("position_operator_mode='finite_diff_fallback' is approximate")
    else:
        op_qual = "computed"

    def _merge_op_qual(cur: str, cand: str) -> str:
        rank = {"computed": 0, "approximate": 1, "missing_operators": 2, "unsupported": 3}
        return cur if rank.get(cur, 0) >= rank.get(cand, 0) else cand

    # Collect layer and sublattice operators (from extra_operators_R, explicit subsets, or centres_cart z-split)
    layer_ops_k: dict[str, np.ndarray] = {}
    layer_specs: dict[str, ProjectedOperatorRecord | list[int]] = {}
    sublat_ops_k: dict[str, np.ndarray] = {}
    op_sources: dict[str, str] = {}

    for key, rec in model.extra_operators_R.items():
        if key.startswith("layer:") or rec.kind == "layer":
            lbl = key.split(":", 1)[1] if ":" in key else key
            layer_ops_k[lbl] = interp.bloch_eval(rec.blocks_R, kfs, R=rec.R, deg=rec.deg, hermitize=True)
            layer_specs[lbl] = rec
            op_sources[f"layer:{lbl}"] = "extra_operators_R"
            op_qual = _merge_op_qual(op_qual, rec.operator_quality)
        elif key.startswith("sublattice:") or rec.kind == "sublattice":
            lbl = key.split(":", 1)[1] if ":" in key else key
            sublat_ops_k[lbl] = interp.bloch_eval(rec.blocks_R, kfs, R=rec.R, deg=rec.deg, hermitize=True)
            op_sources[f"sublattice:{lbl}"] = "extra_operators_R"
            op_qual = _merge_op_qual(op_qual, rec.operator_quality)

    if layer_subsets is not None:
        for lbl, idxs in layer_subsets.items():
            idx_list = [int(i) for i in idxs]
            layer_ops_k[str(lbl)] = _eval_subset_operator_k(model, interp, kfs, idx_list)
            layer_specs[str(lbl)] = idx_list
            op_sources[f"layer:{lbl}"] = "explicit_orbital_subset"

    if sublattice_subsets is not None:
        for lbl, idxs in sublattice_subsets.items():
            sublat_ops_k[str(lbl)] = _eval_subset_operator_k(model, interp, kfs, idxs)
            op_sources[f"sublattice:{lbl}"] = "explicit_orbital_subset"

    if not layer_ops_k and model.centres_cart is not None:
        z_coords = model.centres_cart[2]
        z_span = float(np.max(z_coords) - np.min(z_coords))
        if z_span > 1e-4:
            z_sp = float(z_split) if z_split is not None else float(0.5 * (np.min(z_coords) + np.max(z_coords)))
            bot = np.where(z_coords <= z_sp)[0].tolist()
            top = np.where(z_coords > z_sp)[0].tolist()
            if bot and top:
                layer_ops_k["bottom"] = _eval_subset_operator_k(model, interp, kfs, bot)
                layer_ops_k["top"] = _eval_subset_operator_k(model, interp, kfs, top)
                layer_specs["bottom"] = bot
                layer_specs["top"] = top
                op_sources["layer:bottom"] = "centres_cart_z_split"
                op_sources["layer:top"] = "centres_cart_z_split"

    if not sublat_ops_k:
        atom_recs = {k: r for k, r in model.extra_operators_R.items() if k.startswith("atom:") or r.kind == "atom"}
        if len(atom_recs) == 2:
            for k, r in atom_recs.items():
                lbl = k.split(":", 1)[1] if ":" in k else k
                sublat_ops_k[lbl] = interp.bloch_eval(r.blocks_R, kfs, R=r.R, deg=r.deg, hermitize=True)
                op_sources[f"sublattice:{lbl}"] = "extra_operators_R_atoms"
                op_qual = _merge_op_qual(op_qual, r.operator_quality)

    def _expectation_on_k(op_k: np.ndarray, C_k: np.ndarray) -> np.ndarray:
        # (nk, nw) expectations <psi_kn | O(k) | psi_kn>
        tmp = np.einsum("kij,kjn->kin", op_k, C_k)
        return np.real(np.einsum("kin,kin->kn", C_k.conj(), tmp))

    layer_weights: dict[str, float] = {}
    for lbl, op_k in layer_ops_k.items():
        w = _expectation_on_k(op_k, C_all)[:, target_bands]
        layer_weights[lbl] = float(np.mean(np.sum(w, axis=1)) / len(target_bands))

    sublat_weights: dict[str, float] = {}
    for lbl, op_k in sublat_ops_k.items():
        w = _expectation_on_k(op_k, C_all)[:, target_bands]
        sublat_weights[lbl] = float(np.mean(np.sum(w, axis=1)) / len(target_bands))

    layer_polarization: Optional[float] = None
    if len(layer_weights) >= 2:
        keys = list(layer_weights.keys())
        layer_polarization = float(layer_weights[keys[-1]] - layer_weights[keys[0]])

    sublattice_imbalance: Optional[float] = None
    if len(sublat_weights) >= 2:
        keys = list(sublat_weights.keys())
        sublattice_imbalance = float(sublat_weights[keys[0]] - sublat_weights[keys[1]])

    # Valley analysis
    valleys = (
        {str(k): [float(x) for x in v] for k, v in valley_centers.items()}
        if valley_centers is not None
        else _default_valley_centers(model)
    )
    v_centers = {k: np.asarray(v, dtype=np.float64).reshape(3) for k, v in valleys.items()}

    # Evaluate exact valley centers + BZ points inside each valley region
    valley_summary: dict[str, Any] = {}
    per = model.periodic_axis_indices
    n_occ_v = max(target_bands) + 1
    for v_name, kc in v_centers.items():
        Ev, Cv = interp.solve_k(kc[None, :], return_vectors=True)
        ev0 = Ev[0]
        gap_v = float(ev0[n_occ_v] - ev0[n_occ_v - 1]) if n_occ_v < model.num_wann else None
        omega_z_v: Optional[float] = None
        if model.dimension >= 2 and len(per) >= 2:
            b_res = interp.berry_curvature(kc, n_occ_v, alpha=per[0], beta=per[1], deg_tol=deg_tol)
            omega_z_v = float(b_res["omega_total"])

        # Region mask around valley center modulo 1 on periodic axes
        dk = ((kfs - kc[None, :] + 0.5) % 1.0) - 0.5
        if per:
            dist = np.linalg.norm(dk[:, per], axis=1)
        else:
            dist = np.zeros(len(kfs))
        reg_mask = dist <= float(valley_radius_frac)
        n_reg = int(np.sum(reg_mask))

        v_layer: dict[str, float] = {}
        for lbl, op_k in layer_ops_k.items():
            if n_reg > 0:
                w = _expectation_on_k(op_k[reg_mask], C_all[reg_mask])[:, target_bands]
                v_layer[lbl] = float(np.mean(np.sum(w, axis=1)) / len(target_bands))
            else:
                spec = layer_specs.get(lbl)
                if isinstance(spec, ProjectedOperatorRecord):
                    op_c = interp.bloch_eval(spec.blocks_R, kc[None, :], R=spec.R, deg=spec.deg, hermitize=True)
                elif spec is not None:
                    op_c = _eval_subset_operator_k(model, interp, kc[None, :], spec)
                elif layer_subsets is not None and lbl in layer_subsets:
                    op_c = _eval_subset_operator_k(model, interp, kc[None, :], layer_subsets[lbl])
                else:
                    continue
                w = _expectation_on_k(op_c, Cv)[0, target_bands]
                v_layer[lbl] = float(np.mean(w))

        v_sublat: dict[str, float] = {}
        for lbl, op_k in sublat_ops_k.items():
            if n_reg > 0:
                w = _expectation_on_k(op_k[reg_mask], C_all[reg_mask])[:, target_bands]
                v_sublat[lbl] = float(np.mean(np.sum(w, axis=1)) / len(target_bands))

        v_spin: Optional[list[float]] = None
        if model.spin_R is not None and model.spin_operator_mode != "missing":
            sk = interp.bloch_spin(kc[None, :])[0]  # (3, nw, nw)
            c0 = Cv[0][:, target_bands]
            sv = [float(np.real(np.trace(c0.conj().T @ sk[a] @ c0)) / len(target_bands)) for a in range(3)]
            v_spin = sv

        valley_summary[v_name] = {
            "k_frac": kc,
            "n_grid_points_in_valley": n_reg,
            "energies_eV": ev0,
            "direct_gap_eV": gap_v,
            "berry_curvature_A2": omega_z_v,
            "layer_weights": v_layer,
            "sublattice_weights": v_sublat,
            "mean_spin_hbar_over_2": v_spin,
        }

    # Valley contrast (e.g. K vs K')
    valley_contrast: dict[str, Any] = {}
    v_names = list(valley_summary.keys())
    if len(v_names) >= 2:
        v1, v2 = valley_summary[v_names[0]], valley_summary[v_names[1]]
        if v1["berry_curvature_A2"] is not None and v2["berry_curvature_A2"] is not None:
            valley_contrast["berry_difference_A2"] = float(v1["berry_curvature_A2"] - v2["berry_curvature_A2"])
            valley_contrast["berry_sum_A2"] = float(v1["berry_curvature_A2"] + v2["berry_curvature_A2"])
        if v1["direct_gap_eV"] is not None and v2["direct_gap_eV"] is not None:
            valley_contrast["gap_difference_eV"] = float(v1["direct_gap_eV"] - v2["direct_gap_eV"])
        if v1["mean_spin_hbar_over_2"] is not None and v2["mean_spin_hbar_over_2"] is not None:
            s1 = np.asarray(v1["mean_spin_hbar_over_2"])
            s2 = np.asarray(v2["mean_spin_hbar_over_2"])
            valley_contrast["spin_difference"] = (s1 - s2).tolist()

    if not layer_ops_k and not sublat_ops_k:
        notes.append("No layer or sublattice operators/subsets present; performed valley-resolved momentum analysis only")

    st = PropertyStatus(
        execution="computed",
        integration="approximate",
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "dimension": model.dimension,
        "target_bands": target_bands,
        "kmesh": list(km),
        "operator_sources": op_sources,
        "layer_weights": layer_weights,
        "layer_polarization": layer_polarization,
        "sublattice_weights": sublat_weights,
        "sublattice_imbalance": sublattice_imbalance,
        "valleys": valley_summary,
        "valley_contrast": valley_contrast,
    }
    return build_property_payload(
        property_name="layer_valley_analysis",
        category="quantum_geometry",
        status=st,
        data=data,
        units={"berry_curvature_A2": "Angstrom^2", "direct_gap_eV": "eV"},
        conventions={"s_metric_projection": "P_I = 0.5*(D_I S(k) + S(k) D_I) when S_R is present"},
        assumptions=["Valley regions partitioned by Euclidean radius in fractional periodic coordinates"],
    )


def _compute_qgt_on_kpoints(
    interp: WannierInterpolator,
    k_fracs: np.ndarray,
    manifold_indices: Sequence[int],
    *,
    deg_tol: float = 1e-5,
    eta: float = 0.0,
) -> dict[str, Any]:
    """Compute Abelian & non-Abelian QGT Q_{ab} = g_{ab} - i/2 Omega_{ab} on k_fracs."""
    model = interp.model
    nk = len(k_fracs)
    nw = model.num_wann
    m_idx = np.asarray(sorted({int(i) for i in manifold_indices}), dtype=int)
    if len(m_idx) == 0 or m_idx[0] < 0 or m_idx[-1] >= nw:
        raise AWError(ERR_INPUT_INVALID, f"Invalid manifold_indices {manifold_indices} for num_wann={nw}")
    comp_mask = np.ones(nw, dtype=bool)
    comp_mask[m_idx] = False
    c_idx = np.where(comp_mask)[0]
    n_m = len(m_idx)

    E_all, C_all = interp.solve_k(k_fracs, return_vectors=True)
    dH_all = [interp.bloch_dH(k_fracs, a) for a in range(3)]
    dS_all = [interp.bloch_dS(k_fracs, a) for a in range(3)] if model.S_R is not None else None

    pos_mode = model.position_operator_mode
    has_pos = (model.r_R is not None) and (pos_mode != "missing")
    has_quad = has_pos and (model.quadrupole_R is not None)
    if has_pos:
        AW_all = [interp.bloch_AW(k_fracs, a) for a in range(3)]
        r_raw_all = [interp.bloch_r_raw(k_fracs, a) for a in range(3)] if (model.S_R is not None or has_quad) else AW_all
        dAW_all = {
            (a, b): interp.bloch_dAW(k_fracs, a, b)
            for a in range(3)
            for b in range(3)
            if a != b
        }
        dr_raw_all = (
            {(a, b): interp.bloch_dr_raw(k_fracs, a, b) for a in range(3) for b in range(3)}
            if (model.S_R is not None or has_quad)
            else {}
        )
        Q_op_all = (
            {(a, b): interp.bloch_Q(k_fracs, a, b) for a in range(3) for b in range(a, 3)}
            if has_quad
            else {}
        )
    else:
        AW_all = []
        r_raw_all = []
        dAW_all = {}
        dr_raw_all = {}
        Q_op_all = {}

    Q_proj = np.zeros((nk, 3, 3), dtype=np.complex128)
    g_proj_tensor = np.zeros((nk, 3, 3), dtype=np.float64)
    g_cont_corr = np.zeros((nk, 3, 3), dtype=np.float64)
    g_tensor = np.zeros((nk, 3, 3), dtype=np.float64)
    omega_proj = np.zeros((nk, 3, 3), dtype=np.float64)
    omega_wysv = np.zeros((nk, 3, 3), dtype=np.float64)
    g_nonabelian = np.zeros((nk, 3, 3, n_m, n_m), dtype=np.complex128)

    per = model.periodic_axis_indices
    min_q_eig = float("inf")
    min_cs_margin = float("inf")
    min_tr_margin = float("inf")

    for ik in range(nk):
        E = E_all[ik]
        C = C_all[ik]
        A_tilde: list[np.ndarray] = []
        Abar_list: list[np.ndarray] = []
        D_list: list[np.ndarray] = []

        for a in range(3):
            Da = interp.compute_D_tilde(
                E,
                C,
                dH_all[a][ik],
                dS_all[a][ik] if dS_all is not None else None,
                deg_tol=deg_tol,
                eta=eta,
            )
            D_list.append(Da)
            if has_pos:
                m_a = C.conj().T @ AW_all[a][ik] @ C
                Abar_a = 0.5 * (m_a + m_a.conj().T)
                Abar_list.append(Abar_a)
                A_tilde.append(Abar_a + 1j * Da)
            else:
                Abar_list.append(np.zeros((nw, nw), dtype=np.complex128))
                A_tilde.append(1j * Da)

        if len(c_idx) > 0:
            Q_na_k = np.zeros((3, 3, n_m, n_m), dtype=np.complex128)
            for a in range(3):
                Aa_mc = A_tilde[a][np.ix_(m_idx, c_idx)]  # (n_m, n_c)
                for b in range(3):
                    Ab_cm = A_tilde[b][np.ix_(c_idx, m_idx)]  # (n_c, n_m)
                    q_ab_mat = Aa_mc @ Ab_cm  # (n_m, n_m)
                    Q_na_k[a, b] = q_ab_mat
                    q_ab = complex(np.trace(q_ab_mat))
                    Q_proj[ik, a, b] = q_ab
                    g_tensor[ik, a, b] = float(np.real(q_ab))
                    omega_proj[ik, a, b] = float(-2.0 * np.imag(q_ab))

            # Symmetrized non-Abelian metric g^{NA}_{ab} = 0.5*(Q^{NA}_{ab} + Q^{NA}_{ba})
            g_nonabelian[ik] = 0.5 * (Q_na_k + np.swapaxes(Q_na_k, 0, 1))

        # Symmetrize projected g against tiny roundoff
        g_proj_tensor[ik] = 0.5 * (g_tensor[ik] + g_tensor[ik].T)
        omega_proj[ik] = 0.5 * (omega_proj[ik] - omega_proj[ik].T)

        if has_pos and pos_mode != "tight_binding_diagonal_or_tb_only":
            if model.S_R is not None:
                Dcov_list = [
                    interp.compute_D_cov(E, C, dH_all[a][ik], dS_all[a][ik], occ_idx=m_idx, deg_tol=deg_tol, eta=eta)
                    for a in range(3)
                ]
                rbar_raw = [C.conj().T @ r_raw_all[a][ik] @ C for a in range(3)]
                for a in range(3):
                    for b in range(a + 1, 3):
                        Ombar = C.conj().T @ (dr_raw_all[(a, b)][ik] - dr_raw_all[(b, a)][ik]) @ C
                        M_tot = (
                            Ombar
                            - 1j * (Dcov_list[a] @ Dcov_list[b] - Dcov_list[b] @ Dcov_list[a])
                            + (
                                Dcov_list[a].conj().T @ rbar_raw[b]
                                + rbar_raw[b] @ Dcov_list[a]
                                - Dcov_list[b].conj().T @ rbar_raw[a]
                                - rbar_raw[a] @ Dcov_list[b]
                            )
                        )
                        val = float(np.real(np.trace(M_tot[np.ix_(m_idx, m_idx)])))
                        omega_wysv[ik, a, b] = val
                        omega_wysv[ik, b, a] = -val
            else:
                for a in range(3):
                    for b in range(a + 1, 3):
                        OmW = dAW_all[(a, b)][ik] - dAW_all[(b, a)][ik]
                        OmW = 0.5 * (OmW + OmW.conj().T)
                        Ombar = C.conj().T @ OmW @ C
                        om_bar = float(np.real(np.sum(np.diag(Ombar)[m_idx])))
                        Aa_mc = Abar_list[a][np.ix_(m_idx, c_idx)] if len(c_idx) else np.zeros((n_m, 0))
                        Ab_cm = Abar_list[b][np.ix_(c_idx, m_idx)] if len(c_idx) else np.zeros((0, n_m))
                        om_aa = float(-2.0 * np.imag(np.sum(Aa_mc * Ab_cm.T))) if len(c_idx) else 0.0
                        val = omega_proj[ik, a, b] - om_aa + om_bar
                        omega_wysv[ik, a, b] = val
                        omega_wysv[ik, b, a] = -val
        else:
            omega_wysv[ik] = omega_proj[ik]

        # Exact continuum quadrupole correction to quantum metric:
        # Delta g_{ab}(k) = Re Tr_M [ C^H ( Q_{ab}(k) + i d_b r_a(k) - r_a(k) S(k)^{-1} r_b(k)^H ) C ]
        # Gauge-invariant under arbitrary U(k) inside M, positive semi-definite (completes 1 - P_basis).
        if has_quad:
            Cm = C[:, m_idx]
            rC_all = [r_raw_all[a][ik] @ C for a in range(3)]
            CmH_rC = [Cm.conj().T @ rC_all[a] for a in range(3)]
            for a in range(3):
                for b in range(a, 3):
                    Q2_ab = Q_op_all[(a, b)][ik] + 1j * dr_raw_all[(b, a)][ik]
                    term_q = np.trace(Cm.conj().T @ Q2_ab @ Cm)
                    term_proj = np.sum(CmH_rC[a] * CmH_rC[b].conj())
                    dg_ab = float(np.real(term_q - term_proj))
                    g_cont_corr[ik, a, b] = dg_ab
                    g_cont_corr[ik, b, a] = dg_ab
            g_tensor[ik] = g_proj_tensor[ik] + g_cont_corr[ik]
            g_tensor[ik] = 0.5 * (g_tensor[ik] + g_tensor[ik].T)
            Q_check_k = g_tensor[ik] - 0.5j * omega_wysv[ik]
            om_check_k = omega_wysv[ik]
        else:
            g_tensor[ik] = g_proj_tensor[ik]
            Q_check_k = Q_proj[ik]
            om_check_k = omega_proj[ik]

        # Inequality checks on periodic subblock
        if len(per) >= 1:
            q_sub = 0.5 * (Q_check_k[np.ix_(per, per)] + Q_check_k[np.ix_(per, per)].conj().T)
            min_q_eig = min(min_q_eig, float(np.min(np.linalg.eigvalsh(q_sub))))
        if len(per) >= 2:
            for ia in range(len(per)):
                for ib in range(ia + 1, len(per)):
                    a, b = per[ia], per[ib]
                    det_g = g_tensor[ik, a, a] * g_tensor[ik, b, b] - g_tensor[ik, a, b] ** 2
                    cs_margin = float(det_g - 0.25 * (om_check_k[a, b] ** 2))
                    tr_margin = float(g_tensor[ik, a, a] + g_tensor[ik, b, b] - abs(om_check_k[a, b]))
                    min_cs_margin = min(min_cs_margin, cs_margin)
                    min_tr_margin = min(min_tr_margin, tr_margin)

    return {
        "Q_proj": Q_proj,
        "g": g_tensor,
        "g_proj": g_proj_tensor,
        "g_continuum_correction": g_cont_corr,
        "continuum_quadrupole_included": bool(has_quad),
        "omega_proj": omega_proj,
        "omega_wysv": omega_wysv,
        "g_nonabelian": g_nonabelian,
        "min_q_eig": min_q_eig if math.isfinite(min_q_eig) else 0.0,
        "min_cs_margin": min_cs_margin if math.isfinite(min_cs_margin) else 0.0,
        "min_tr_margin": min_tr_margin if math.isfinite(min_tr_margin) else 0.0,
        "has_pos": has_pos,
        "pos_mode": pos_mode,
        "manifold": m_idx.tolist(),
    }


def compute_quantum_metric_and_qgt(
    model: WannierModel,
    *,
    k_fracs: Optional[Sequence[Sequence[float]]] = None,
    kmesh: Optional[Sequence[int]] = None,
    n_occ: Optional[int] = None,
    band_indices: Optional[Sequence[int]] = None,
    fermi_energy_eV: Optional[float] = None,
    deg_tol: float = 1e-5,
    eta: float = 0.0,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Compute Quantum Metric g_{ab}, QGT Q_{ab} = g_{ab} - (i/2) Omega_{ab}, non-Abelian metric, and inequality checks."""
    if model.dimension == 0:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["0D model has no reciprocal-space quantum metric"],
        )
        return build_property_payload(property_name="quantum_metric_qgt", category="quantum_geometry", status=st, data=None)

    if band_indices is None and n_occ is None and model.num_wann < 2:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=[f"Quantum metric / QGT requires num_wann >= 2 to partition occupied and unoccupied bands (got num_wann={model.num_wann})"],
        )
        return build_property_payload(property_name="quantum_metric_qgt", category="quantum_geometry", status=st, data=None)

    interp = WannierInterpolator(model)
    if band_indices is not None:
        m_indices = sorted({int(i) for i in band_indices})
    elif n_occ is not None:
        m_indices = list(range(0, int(n_occ)))
    elif model.n_valence is not None:
        nv = min(model.num_wann - 1, max(1, int(model.n_valence) - int(model.semicore_excluded_bands or 0)))
        m_indices = list(range(0, nv))
    else:
        ef_u = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
        if ef_u is not None:
            e0 = interp.solve_k(np.zeros((1, 3)), return_vectors=False)[0]
            nv = max(1, min(model.num_wann - 1, int(np.sum(e0 < float(ef_u)))))
            m_indices = list(range(0, nv))
        else:
            m_indices = list(range(0, max(1, model.num_wann // 2)))

    if model.r_R is None or model.position_operator_mode == "missing":
        op_qual = "missing_operators"
        notes = ["r_R is missing; QGT uses DD (velocity-gauge interband) term only"]
    elif model.position_operator_mode == "finite_diff_fallback":
        op_qual = "approximate"
        notes = ["position_operator_mode='finite_diff_fallback' is approximate"]
    else:
        op_qual = "computed"
        notes = []

    if k_fracs is not None:
        k_pts = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        res = _compute_qgt_on_kpoints(interp, k_pts, m_indices, deg_tol=deg_tol, eta=eta)
        int_status = "unsupported"
        km1, km2, rel_diff = None, None, None
    else:
        km1 = _validate_kmesh(model, kmesh, base_1d=48, base_2d=18, base_3d=8)
        k_pts1 = _build_kgrid(km1)
        res1 = _compute_qgt_on_kpoints(interp, k_pts1, m_indices, deg_tol=deg_tol, eta=eta)
        if check_convergence:
            km2 = _refine_kmesh(model, km1)
            k_pts2 = _build_kgrid(km2)
            res2 = _compute_qgt_on_kpoints(interp, k_pts2, m_indices, deg_tol=deg_tol, eta=eta)
            g_mean1 = np.mean(res1["g"], axis=0)
            g_mean2 = np.mean(res2["g"], axis=0)
            diff = float(np.max(np.abs(g_mean2 - g_mean1)))
            scale = max(float(np.max(np.abs(g_mean2))), 1e-12)
            rel_diff = diff / scale
            conv = rel_diff <= 0.10 or diff <= 1e-5
            int_status = "converged" if conv else "not_converged"
            if not conv:
                notes.append(f"QGT metric mesh refinement max rel diff {rel_diff:.3e} > 0.10")
            res, k_pts = res2, k_pts2
        else:
            km2 = None
            rel_diff = None
            int_status = "approximate"
            res, k_pts = res1, k_pts1

    g_arr = res["g"]
    g_mean = np.mean(g_arr, axis=0)
    tr_g = np.trace(g_arr, axis1=1, axis2=2)
    per_idx = model.periodic_axis_indices
    tr_g_per = np.sum(g_arr[:, per_idx, per_idx], axis=1) if len(per_idx) else tr_g
    q_volume = float(np.mean(tr_g) / model.cell_measure)
    bz_int_tr_g_over_2pi = float(
        ((2.0 * math.pi) ** max(0, model.dimension - 1)) * float(np.mean(tr_g_per)) / model.cell_measure
    )

    cs_ok = res["min_cs_margin"] >= -1e-10
    tr_ok = res["min_tr_margin"] >= -1e-10
    psd_ok = res["min_q_eig"] >= -1e-10
    if not (cs_ok and tr_ok and psd_ok):
        notes.append(
            f"QGT positivity margin warning: min_q_eig={res['min_q_eig']:.3e}, "
            f"min_cs={res['min_cs_margin']:.3e}, min_tr={res['min_tr_margin']:.3e}"
        )

    st = PropertyStatus(
        execution="computed",
        integration=int_status,
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "dimension": model.dimension,
        "manifold_bands": res["manifold"],
        "k_fracs": k_pts,
        "g_tensor_A2": g_arr,
        "g_mean_A2": g_mean,
        "g_proj_mean_A2": np.mean(res["g_proj"], axis=0),
        "g_continuum_correction_mean_A2": np.mean(res["g_continuum_correction"], axis=0),
        "continuum_quadrupole_included": bool(res["continuum_quadrupole_included"]),
        "g_trace_mean_A2": float(np.mean(tr_g)),
        "g_trace_periodic_mean_A2": float(np.mean(tr_g_per)),
        "bz_integrated_tr_g_over_2pi": bz_int_tr_g_over_2pi,
        "quantum_volume_A2_per_measure": q_volume,
        "Q_tensor_A2": res["Q_proj"],
        "omega_tensor_proj_A2": res["omega_proj"],
        "omega_tensor_wysv06_A2": res["omega_wysv"],
        "g_nonabelian_A2": res["g_nonabelian"],
        "qgt_psd_ok": bool(psd_ok),
        "cauchy_schwarz_ok": bool(cs_ok),
        "trace_inequality_ok": bool(tr_ok),
        "min_qgt_eigenvalue_A2": float(res["min_q_eig"]),
        "min_cauchy_schwarz_margin_A4": float(res["min_cs_margin"]),
        "min_trace_inequality_margin_A2": float(res["min_tr_margin"]),
        "position_operator_mode": res["pos_mode"],
        "kmesh_coarse": list(km1) if km1 is not None else None,
        "kmesh_fine": list(km2) if km2 is not None else None,
        "mesh_max_rel_diff": rel_diff,
    }
    return build_property_payload(
        property_name="quantum_metric_qgt",
        category="quantum_geometry",
        status=st,
        data=data,
        units={"g_tensor_A2": "Angstrom^2", "Q_tensor_A2": "Angstrom^2", "quantum_volume_A2_per_measure": "Angstrom^(2-d)"},
        conventions={
            "qgt": "Q_{ab}(k) = g_{ab}(k) - (i/2) Omega_{ab}(k) = sum_{n in M, m not in M} A~_{a,nm} A~_{b,mn}",
            "cauchy_schwarz": "g_{aa}*g_{bb} - g_{ab}^2 >= (1/4) Omega_{ab}^2",
            "trace_inequality": "g_{aa} + g_{bb} >= |Omega_{ab}|",
        },
        assumptions=["Non-interacting Bloch manifold M; non-Abelian metric g^{NA}_{ab} = 0.5*(Q^{NA}_{ab} + Q^{NA}_{ba})"],
    )


def _compute_form_factors_raw(
    interp: WannierInterpolator,
    k_fracs: np.ndarray,
    q_fracs: np.ndarray,
    *,
    band_indices: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    """Evaluate Lambda_{nm}(k, q) = <u_{nk} | exp(-i q.r) | u_{m, k+q}> and unitarity diagnostics."""
    model = interp.model
    nk = len(k_fracs)
    nq = len(q_fracs)
    nw = model.num_wann
    m_idx = sorted({int(i) for i in band_indices}) if band_indices is not None else list(range(nw))

    _, C_k = interp.solve_k(k_fracs, return_vectors=True)
    Lambda_full = np.zeros((nq, nk, nw, nw), dtype=np.complex128)
    Lambda_sub = np.zeros((nq, nk, len(m_idx), len(m_idx)), dtype=np.complex128)

    max_unitarity_defect = 0.0
    max_unitarity_defect_small_q = 0.0
    min_sv_full = float("inf")
    max_sv_full = 0.0
    min_sv_sub = float("inf")
    max_sv_sub = 0.0

    for iq, qf in enumerate(q_fracs):
        k_plus_q = k_fracs + qf[None, :]
        _, C_kq = interp.solve_k(k_plus_q, return_vectors=True)
        q_cart = model.rlat @ qf  # (3,) in 1/Angstrom
        is_small_q = float(np.linalg.norm(qf)) <= 0.15

        if model.S_R is None:
            if model.centres_cart is not None:
                tau_ph = np.exp(-1j * (model.centres_cart.T @ q_cart))  # (nw,)
                C_kq_dressed = tau_ph[None, :, None] * C_kq
            else:
                C_kq_dressed = C_kq
            lam_q = np.einsum("kin,kim->knm", C_k.conj(), C_kq_dressed)
        else:
            k_mid = k_fracs + 0.5 * qf[None, :]
            S_mid = interp.bloch_S(k_mid)
            if model.centres_cart is not None:
                half_ph = np.exp(-0.5j * (model.centres_cart.T @ q_cart))
                Ck_p = np.conj(half_ph)[None, :, None] * C_k
                Ckq_p = half_ph[None, :, None] * C_kq
                lam_q = np.einsum("kin,kij,kjm->knm", Ck_p.conj(), S_mid, Ckq_p)
            else:
                lam_q = np.einsum("kin,kij,kjm->knm", C_k.conj(), S_mid, C_kq)

        Lambda_full[iq] = lam_q
        lam_s = lam_q[:, np.ix_(m_idx, m_idx)[0], np.ix_(m_idx, m_idx)[1]]
        Lambda_sub[iq] = lam_s

        for ik in range(nk):
            sv = np.linalg.svd(lam_q[ik], compute_uv=False)
            min_sv_full = min(min_sv_full, float(sv[-1]))
            max_sv_full = max(max_sv_full, float(sv[0]))
            defect = float(np.linalg.norm(lam_q[ik].conj().T @ lam_q[ik] - np.eye(nw)))
            max_unitarity_defect = max(max_unitarity_defect, defect)
            if is_small_q:
                max_unitarity_defect_small_q = max(max_unitarity_defect_small_q, defect)

            sv_s = np.linalg.svd(lam_s[ik], compute_uv=False)
            min_sv_sub = min(min_sv_sub, float(sv_s[-1]))
            max_sv_sub = max(max_sv_sub, float(sv_s[0]))

    # Fubini-Study overlap trace |Lambda|^2 / n_m
    fs_trace = np.real(np.einsum("qknm,qknm->qk", Lambda_sub.conj(), Lambda_sub)) / float(len(m_idx))

    return {
        "Lambda_full": Lambda_full,
        "Lambda_sub": Lambda_sub,
        "manifold": m_idx,
        "fubini_study_fidelity": fs_trace,
        "min_sv_full": min_sv_full if math.isfinite(min_sv_full) else 1.0,
        "max_sv_full": max_sv_full,
        "max_unitarity_defect_full": max_unitarity_defect,
        "max_unitarity_defect_small_q": max_unitarity_defect_small_q,
        "min_sv_manifold": min_sv_sub if math.isfinite(min_sv_sub) else 1.0,
        "max_sv_manifold": max_sv_sub,
    }


def compute_form_factors(
    model: WannierModel,
    *,
    k_fracs: Optional[Sequence[Sequence[float]]] = None,
    kmesh: Optional[Sequence[int]] = None,
    q_fracs: Optional[Sequence[Sequence[float]]] = None,
    band_indices: Optional[Sequence[int]] = None,
    n_occ: Optional[int] = None,
) -> dict[str, Any]:
    """Compute Bloch form factors Lambda_{nm}(k, q) = <u_{nk} | exp(-i q.r) | u_{m,k+q}> with S-metric & unitarity checks."""
    if model.dimension == 0:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["0D model has no reciprocal-space form factors"],
        )
        return build_property_payload(property_name="form_factors", category="quantum_geometry", status=st, data=None)

    interp = WannierInterpolator(model)
    if k_fracs is not None:
        k_pts = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
        km_used = None
    else:
        km_used = _validate_kmesh(model, kmesh, base_1d=24, base_2d=12, base_3d=6)
        k_pts = _build_kgrid(km_used)

    if q_fracs is not None:
        q_pts = np.atleast_2d(np.asarray(q_fracs, dtype=np.float64))
    else:
        # Default probe q vectors: origin, small momentum transfers along periodic axes, and zone-edge
        q_list = [[0.0, 0.0, 0.0]]
        for ax in model.periodic_axis_indices:
            q_small = [0.0, 0.0, 0.0]
            q_small[ax] = 0.05
            q_list.append(q_small)
            q_half = [0.0, 0.0, 0.0]
            q_half[ax] = 0.5
            q_list.append(q_half)
        q_pts = np.asarray(q_list, dtype=np.float64)

    m_idx = (
        sorted({int(i) for i in band_indices})
        if band_indices is not None
        else (list(range(0, int(n_occ))) if n_occ is not None else list(range(model.num_wann)))
    )

    res = _compute_form_factors_raw(interp, k_pts, q_pts, band_indices=m_idx)
    op_qual = "approximate" if model.S_R is not None else ("computed" if model.centres_cart is not None else "approximate")
    notes: list[str] = []
    if model.S_R is not None:
        notes.append("Non-orthogonal AO form factors evaluated via S-metric midpoint overlap S(k + q/2)")
    if model.centres_cart is None:
        notes.append("centres_cart is None; intra-unit-cell orbital phase exp(-i q.tau) omitted")

    st = PropertyStatus(
        execution="computed",
        integration="unsupported",
        operator_quality=op_qual,
        reference_validation="unsupported",
        notes=notes,
    )
    data = {
        "dimension": model.dimension,
        "kmesh": list(km_used) if km_used is not None else None,
        "k_fracs": k_pts,
        "q_fracs": q_pts,
        "q_cart_Ainv": (model.rlat @ q_pts.T).T,
        "manifold_bands": res["manifold"],
        "form_factors_manifold": res["Lambda_sub"],
        "form_factors_full": res["Lambda_full"],
        "fubini_study_fidelity": res["fubini_study_fidelity"],
        "mean_fubini_study_fidelity_per_q": np.mean(res["fubini_study_fidelity"], axis=1),
        "min_singular_value_full": float(res["min_sv_full"]),
        "max_singular_value_full": float(res["max_sv_full"]),
        "max_unitarity_defect_full": float(res["max_unitarity_defect_full"]),
        "max_unitarity_defect_small_q": float(res["max_unitarity_defect_small_q"]),
        "min_singular_value_manifold": float(res["min_sv_manifold"]),
        "max_singular_value_manifold": float(res["max_sv_manifold"]),
    }
    return build_property_payload(
        property_name="form_factors",
        category="quantum_geometry",
        status=st,
        data=data,
        units={"q_cart_Ainv": "1/Angstrom", "form_factors_manifold": "dimensionless"},
        conventions={"form_factor": "Lambda_{nm}(k, q) = <u_{nk} | exp(-i q.r) | u_{m, k+q}>"},
        assumptions=["Tight-binding / S-metric midpoint overlap approximation for cell-periodic Bloch overlaps"],
    )


def analyze_moire_compression(
    model: WannierModel,
    *,
    reference_model: Optional[WannierModel] = None,
    band_indices: Optional[Sequence[int]] = None,
    reference_band_indices: Optional[Sequence[int]] = None,
    n_flat_bands: Optional[int] = None,
    fermi_energy_eV: Optional[float] = None,
    kmesh: Optional[Sequence[int]] = None,
    q_fracs: Optional[Sequence[Sequence[float]]] = None,
    bandwidth_tol_meV: float = 2.0,
    band_rms_tol_meV: float = 5.0,
    qgt_rel_tol: float = 0.10,
    fidelity_tol: float = 0.90,
) -> dict[str, Any]:
    """Compare compressed Wannier model vs reference/full model across flat-band width, gaps, QGT, and form factors."""
    if model.dimension == 0:
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality="unsupported",
            reference_validation="unsupported",
            notes=["0D model has no Moire Brillouin-zone bands"],
        )
        return build_property_payload(property_name="moire_compression", category="quantum_geometry", status=st, data=None)

    km = _validate_kmesh(model, kmesh, base_1d=24, base_2d=12, base_3d=6)
    k_pts = _build_kgrid(km)
    interp_c = WannierInterpolator(model)
    E_c = interp_c.solve_k(k_pts, return_vectors=False)
    bands_c = _select_target_bands(
        E_c,
        model,
        band_indices=band_indices,
        n_flat_bands=n_flat_bands,
        fermi_energy_eV=fermi_energy_eV,
    )

    fb_c = compute_flat_band_analysis(
        model,
        band_indices=bands_c,
        fermi_energy_eV=fermi_energy_eV,
        kmesh=km,
        check_convergence=False,
    )["data"]
    qgt_c = _compute_qgt_on_kpoints(interp_c, k_pts, bands_c)

    if q_fracs is not None:
        q_pts = np.atleast_2d(np.asarray(q_fracs, dtype=np.float64))
    else:
        q_list = [[0.0, 0.0, 0.0]]
        for ax in model.periodic_axis_indices:
            qp = [0.0, 0.0, 0.0]
            qp[ax] = 0.1
            q_list.append(qp)
        q_pts = np.asarray(q_list, dtype=np.float64)
    ff_c = _compute_form_factors_raw(interp_c, k_pts, q_pts, band_indices=bands_c)

    def _pos_op_qual(m: WannierModel) -> tuple[str, list[str]]:
        if m.r_R is None or m.position_operator_mode == "missing":
            return "missing_operators", ["r_R is missing; QGT uses DD (velocity-gauge interband) term only"]
        if m.position_operator_mode == "finite_diff_fallback":
            return "approximate", ["position_operator_mode='finite_diff_fallback' is approximate"]
        return "computed", []

    op_qual_c, op_notes_c = _pos_op_qual(model)

    if reference_model is None:
        st = PropertyStatus(
            execution="computed",
            integration="approximate",
            operator_quality=op_qual_c,
            reference_validation="unsupported",
            notes=["No reference_model provided; returning compressed model metrics only"] + op_notes_c,
        )
        data = {
            "moire_compression_ratio": None,
            "compressed_num_wann": model.num_wann,
            "reference_num_wann": None,
            "compressed_bands": bands_c,
            "compressed_flat_band": fb_c,
            "compressed_g_trace_mean_A2": float(np.mean(np.trace(qgt_c["g"], axis1=1, axis2=2))),
            "compressed_mean_fubini_study_fidelity": float(np.mean(ff_c["fubini_study_fidelity"])),
            "kmesh": list(km),
        }
        return build_property_payload(
            property_name="moire_compression",
            category="quantum_geometry",
            status=st,
            data=data,
            units={"bandwidth_meV": "meV", "compressed_g_trace_mean_A2": "Angstrom^2"},
            assumptions=["Compressed-model self-diagnostics only when reference_model is omitted"],
        )

    interp_r = WannierInterpolator(reference_model)
    E_r = interp_r.solve_k(k_pts, return_vectors=False)
    bands_r = _select_target_bands(
        E_r,
        reference_model,
        band_indices=reference_band_indices,
        n_flat_bands=len(bands_c),
        fermi_energy_eV=fermi_energy_eV,
    )
    if len(bands_r) != len(bands_c):
        raise AWError(
            ERR_INPUT_INVALID,
            f"Target manifold sizes must match: compressed={len(bands_c)}, reference={len(bands_r)}",
        )

    fb_r = compute_flat_band_analysis(
        reference_model,
        band_indices=bands_r,
        fermi_energy_eV=fermi_energy_eV,
        kmesh=km,
        check_convergence=False,
    )["data"]
    qgt_r = _compute_qgt_on_kpoints(interp_r, k_pts, bands_r)
    ff_r = _compute_form_factors_raw(interp_r, k_pts, q_pts, band_indices=bands_r)

    comp_ratio = float(reference_model.num_wann) / float(model.num_wann)
    band_rms_meV = float(np.sqrt(np.mean((E_c[:, bands_c] - E_r[:, bands_r]) ** 2)) * 1000.0)
    bw_err_meV = abs(float(fb_c["bandwidth_meV"]) - float(fb_r["bandwidth_meV"]))

    gap_below_err: Optional[float] = None
    if fb_c["gap_below_meV"] is not None and fb_r["gap_below_meV"] is not None:
        gap_below_err = abs(float(fb_c["gap_below_meV"]) - float(fb_r["gap_below_meV"]))
    gap_above_err: Optional[float] = None
    if fb_c["gap_above_meV"] is not None and fb_r["gap_above_meV"] is not None:
        gap_above_err = abs(float(fb_c["gap_above_meV"]) - float(fb_r["gap_above_meV"]))

    tr_c = np.trace(qgt_c["g"], axis1=1, axis2=2)
    tr_r = np.trace(qgt_r["g"], axis1=1, axis2=2)
    qgt_trace_abs_err = float(np.sqrt(np.mean((tr_c - tr_r) ** 2)))
    qgt_trace_rel_err = float(qgt_trace_abs_err / max(float(np.mean(tr_r)), 1e-12))

    g_err = float(np.sqrt(np.mean((qgt_c["g"] - qgt_r["g"]) ** 2)))
    om_err = float(np.sqrt(np.mean((qgt_c["omega_wysv"] - qgt_r["omega_wysv"]) ** 2)))

    # Gauge-invariant form-factor fidelity: compare singular value spectra & Fubini-Study traces
    sv_diffs: list[float] = []
    lam_c_sub = ff_c["Lambda_sub"]
    lam_r_sub = ff_r["Lambda_sub"]
    for iq in range(len(q_pts)):
        for ik in range(len(k_pts)):
            svc = np.linalg.svd(lam_c_sub[iq, ik], compute_uv=False)
            svr = np.linalg.svd(lam_r_sub[iq, ik], compute_uv=False)
            sv_diffs.append(float(np.linalg.norm(svc - svr) / math.sqrt(len(bands_c))))
    sv_rms = float(np.sqrt(np.mean(np.square(sv_diffs)))) if sv_diffs else 0.0
    fs_diff = float(np.sqrt(np.mean((ff_c["fubini_study_fidelity"] - ff_r["fubini_study_fidelity"]) ** 2)))
    form_factor_fidelity = max(0.0, min(1.0, 1.0 - max(sv_rms, fs_diff)))

    passed = (
        band_rms_meV <= band_rms_tol_meV
        and bw_err_meV <= bandwidth_tol_meV
        and qgt_trace_rel_err <= qgt_rel_tol
        and form_factor_fidelity >= fidelity_tol
    )
    op_qual_r, op_notes_r = _pos_op_qual(reference_model)
    rank_q = {"computed": 0, "approximate": 1, "missing_operators": 2, "unsupported": 3}
    op_qual = op_qual_c if rank_q.get(op_qual_c, 0) >= rank_q.get(op_qual_r, 0) else op_qual_r
    notes: list[str] = list(dict.fromkeys(op_notes_c + op_notes_r))
    if not passed:
        notes.append(
            f"Compression accuracy check failed: band_rms={band_rms_meV:.2f} meV, "
            f"bw_err={bw_err_meV:.2f} meV, qgt_rel={qgt_trace_rel_err:.3f}, ff_fid={form_factor_fidelity:.3f}"
        )

    st = PropertyStatus(
        execution="computed",
        integration="approximate",
        operator_quality=op_qual,
        reference_validation="reference_validated" if passed else "failed",
        notes=notes,
    )
    data = {
        "moire_compression_ratio": comp_ratio,
        "compressed_num_wann": model.num_wann,
        "reference_num_wann": reference_model.num_wann,
        "compressed_bands": bands_c,
        "reference_bands": bands_r,
        "band_rms_meV": band_rms_meV,
        "compressed_bandwidth_meV": fb_c["bandwidth_meV"],
        "reference_bandwidth_meV": fb_r["bandwidth_meV"],
        "bandwidth_error_meV": bw_err_meV,
        "gap_below_error_meV": gap_below_err,
        "gap_above_error_meV": gap_above_err,
        "qgt_trace_rmse_A2": qgt_trace_abs_err,
        "qgt_trace_rel_err": qgt_trace_rel_err,
        "metric_tensor_rmse_A2": g_err,
        "berry_curvature_rmse_A2": om_err,
        "form_factor_sv_rmse": sv_rms,
        "fubini_study_rmse": fs_diff,
        "form_factor_fidelity": form_factor_fidelity,
        "validation_passed": bool(passed),
        "kmesh": list(km),
    }
    return build_property_payload(
        property_name="moire_compression",
        category="quantum_geometry",
        status=st,
        data=data,
        units={
            "band_rms_meV": "meV",
            "bandwidth_error_meV": "meV",
            "qgt_trace_rmse_A2": "Angstrom^2",
            "form_factor_fidelity": "dimensionless in [0, 1]",
        },
        conventions={
            "compression_ratio": "reference_num_wann / compressed_num_wann",
            "form_factor_fidelity": "1 - max(RMSE(svd(Lambda)), RMSE(FS_trace))",
        },
        assumptions=["Compares compressed vs reference models on identical k-mesh and q-transfers"],
    )




def verify_qgt_gauge_invariance(
    model: WannierModel,
    k_fracs: np.ndarray,
    band_indices: Sequence[int],
    *,
    seed: int = 20261214,
    deg_tol: float = 1e-5,
    eta: float = 0.0,
    tol: float = 1e-11,
) -> dict[str, Any]:
    """Verify exact gauge invariance of total (projected + continuum quadrupole) g_{ab}(k) and Omega_{ab}(k).

    Tests BOTH:
    1. An arbitrary global unitary rotation V in U(nw) applied to (H_R, r_R, quadrupole_R).
    2. A smooth k-dependent unitary gauge V(k) = Q diag(exp(i theta_n(k))) Q^H applied directly in k-space
       via exact covariant operator transformations:
         H'(k)      = V^H H V
         A'_a(k)    = V^H A_a V + i V^H d_a V
         G'_ab(k)   = V^H G_ab V + i V^H A_a d_b V - i (d_a V^H) A_b V + (d_a V^H)(d_b V)
       confirming exact invariance (< tol, default 1e-11) of g_{ab}(k), g_cont(k), and Omega_{ab}(k).
    """
    from dataclasses import replace

    k_pts = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))
    nk = len(k_pts)
    nw = model.num_wann
    m_idx = np.asarray(sorted({int(i) for i in band_indices}), dtype=int)
    comp_mask = np.ones(nw, dtype=bool)
    comp_mask[m_idx] = False
    c_idx = np.where(comp_mask)[0]

    interp0 = WannierInterpolator(model)
    base = _compute_qgt_on_kpoints(interp0, k_pts, m_idx, deg_tol=deg_tol, eta=eta)
    g0 = base["g"]
    om0 = base["omega_wysv"]

    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((nw, nw)) + 1j * rng.standard_normal((nw, nw))
    V_glob, _ = np.linalg.qr(Z)

    H_rot = np.einsum("ai,rij,jb->rab", V_glob.conj().T, model.H_R, V_glob, optimize=True)
    r_rot = np.einsum("ai,rcij,jb->rcab", V_glob.conj().T, model.r_R, V_glob, optimize=True) if model.r_R is not None else None
    q_rot = np.einsum("ai,rcij,jb->rcab", V_glob.conj().T, model.quadrupole_R, V_glob, optimize=True) if model.quadrupole_R is not None else None
    s_rot = np.einsum("ai,rij,jb->rab", V_glob.conj().T, model.S_R, V_glob, optimize=True) if model.S_R is not None else None
    m_glob = replace(model, H_R=H_rot, S_R=s_rot, r_R=r_rot, quadrupole_R=q_rot)
    res_glob = _compute_qgt_on_kpoints(WannierInterpolator(m_glob), k_pts, m_idx, deg_tol=deg_tol, eta=eta)
    max_g_glob = float(np.max(np.abs(res_glob["g"] - g0)))
    max_om_glob = float(np.max(np.abs(res_glob["omega_wysv"] - om0)))

    # k-dependent gauge transformation (orthonormal Wannier model S_R is None)
    max_g_kdep = max_g_glob
    max_om_kdep = max_om_glob
    if model.S_R is None and model.r_R is not None and model.position_operator_mode != "missing":
        Zq = rng.standard_normal((nw, nw)) + 1j * rng.standard_normal((nw, nw))
        Q_u, _ = np.linalg.qr(Zq)
        # Smooth periodic phase theta_n(k) = sum_{mu in per} amp[n, mu] * sin(2pi k_mu)
        # Cartesian derivative d_{k_a} theta_n = sum_mu amp[n, mu] * cos(2pi k_mu) * lat[a, mu]
        amps = rng.uniform(-0.35, 0.35, size=(nw, 3))
        for ax in range(3):
            if not model.periodic_axes[ax]:
                amps[:, ax] = 0.0
        lat = model.lattice  # (3, 3) A_col: d(2pi k_mu)/d(k_cart_a) = lat[a, mu]

        E_all, C_all = interp0.solve_k(k_pts, return_vectors=True)
        H_all = interp0.bloch_H(k_pts)
        dH_all = [interp0.bloch_dH(k_pts, a) for a in range(3)]
        AW_all = [interp0.bloch_AW(k_pts, a) for a in range(3)]
        dr_all = {(a, b): interp0.bloch_dr_raw(k_pts, a, b) for a in range(3) for b in range(3)}
        has_quad = model.quadrupole_R is not None
        Q_op_all = {(a, b): interp0.bloch_Q(k_pts, a, b) for a in range(3) for b in range(a, 3)} if has_quad else {}

        g_kdep = np.zeros_like(g0)
        om_kdep = np.zeros_like(om0)
        for ik in range(nk):
            kf = k_pts[ik]
            s2 = np.sin(2.0 * np.pi * kf)
            c2 = np.cos(2.0 * np.pi * kf)
            theta = amps @ s2  # (nw,)
            # dtheta[a, n] = d/dk_cart_a theta_n
            dtheta = lat @ (amps * c2[None, :]).T  # (3, nw)
            # d2theta[a, b, n] = d^2/(dk_a dk_b) theta_n
            d2theta = np.einsum("am,bm,nm->abn", lat, lat, -amps * s2[None, :])  # (3, 3, nw)

            ph = np.exp(1j * theta)
            Vk = (Q_u * ph[None, :]) @ Q_u.conj().T
            dVk = [((Q_u * (1j * dtheta[a] * ph)[None, :]) @ Q_u.conj().T) for a in range(3)]
            d2Vk = {
                (a, b): ((Q_u * ((1j * d2theta[a, b] - dtheta[a] * dtheta[b]) * ph)[None, :]) @ Q_u.conj().T)
                for a in range(3) for b in range(3)
            }

            # Transformed Hamiltonian & eigenvectors: C' = V^H C, dH' = d(V^H H V)
            Hk = H_all[ik]
            Cp = Vk.conj().T @ C_all[ik]
            E = E_all[ik]
            dHp = [
                dVk[a].conj().T @ Hk @ Vk + Vk.conj().T @ dH_all[a][ik] @ Vk + Vk.conj().T @ Hk @ dVk[a]
                for a in range(3)
            ]
            # Transformed Berry connection A'_a = V^H A_a V + i V^H d_a V
            Ap = [Vk.conj().T @ AW_all[a][ik] @ Vk + 1j * (Vk.conj().T @ dVk[a]) for a in range(3)]
            Ap = [0.5 * (m + m.conj().T) for m in Ap]
            # Exact derivative d_a A'_b
            dAp = {}
            for a in range(3):
                for b in range(3):
                    m = (
                        dVk[a].conj().T @ AW_all[b][ik] @ Vk
                        + Vk.conj().T @ dr_all[(a, b)][ik] @ Vk
                        + Vk.conj().T @ AW_all[b][ik] @ dVk[a]
                        + 1j * (dVk[a].conj().T @ dVk[b] + Vk.conj().T @ d2Vk[(a, b)])
                    )
                    dAp[(a, b)] = 0.5 * (m + m.conj().T)

            A_tilde_p = []
            Abar_p = []
            for a in range(3):
                Da = interp0.compute_D_tilde(E, Cp, dHp[a], None, deg_tol=deg_tol, eta=eta)
                Ab = 0.5 * (Cp.conj().T @ Ap[a] @ Cp + (Cp.conj().T @ Ap[a] @ Cp).conj().T)
                Abar_p.append(Ab)
                A_tilde_p.append(Ab + 1j * Da)

            gp = np.zeros((3, 3), dtype=np.float64)
            omp = np.zeros((3, 3), dtype=np.float64)
            if len(c_idx) > 0:
                for a in range(3):
                    Aa_mc = A_tilde_p[a][np.ix_(m_idx, c_idx)]
                    for b in range(3):
                        Ab_cm = A_tilde_p[b][np.ix_(c_idx, m_idx)]
                        q_ab = complex(np.trace(Aa_mc @ Ab_cm))
                        gp[a, b] = float(np.real(q_ab))
                        omp[a, b] = float(-2.0 * np.imag(q_ab))
            gp = 0.5 * (gp + gp.T)
            omp = 0.5 * (omp - omp.T)

            # WYSV06 Omega'
            om_w = np.zeros((3, 3), dtype=np.float64)
            for a in range(3):
                for b in range(a + 1, 3):
                    OmW = dAp[(a, b)] - dAp[(b, a)]
                    OmW = 0.5 * (OmW + OmW.conj().T)
                    Ombar = Cp.conj().T @ OmW @ Cp
                    om_bar = float(np.real(np.sum(np.diag(Ombar)[m_idx])))
                    Aa_mc = Abar_p[a][np.ix_(m_idx, c_idx)] if len(c_idx) else np.zeros((len(m_idx), 0))
                    Ab_cm = Abar_p[b][np.ix_(c_idx, m_idx)] if len(c_idx) else np.zeros((0, len(m_idx)))
                    om_aa = float(-2.0 * np.imag(np.sum(Aa_mc * Ab_cm.T))) if len(c_idx) else 0.0
                    val = omp[a, b] - om_aa + om_bar
                    om_w[a, b] = val
                    om_w[b, a] = -val
            om_kdep[ik] = om_w

            # Continuum quadrupole correction under V(k)
            if has_quad:
                Cm_p = Cp[:, m_idx]
                ApCp = [Ap[a] @ Cp for a in range(3)]
                CmH_ApCp = [Cm_p.conj().T @ ApCp[a] for a in range(3)]
                dg = np.zeros((3, 3), dtype=np.float64)
                for a in range(3):
                    for b in range(a, 3):
                        G_orig = Q_op_all[(a, b)][ik] + 1j * dr_all[(b, a)][ik]
                        G_prime = (
                            Vk.conj().T @ G_orig @ Vk
                            + 1j * (Vk.conj().T @ AW_all[a][ik] @ dVk[b])
                            - 1j * (dVk[a].conj().T @ AW_all[b][ik] @ Vk)
                            + (dVk[a].conj().T @ dVk[b])
                        )
                        term_q = np.trace(Cm_p.conj().T @ G_prime @ Cm_p)
                        term_proj = np.sum(CmH_ApCp[a] * CmH_ApCp[b].conj())
                        val = float(np.real(term_q - term_proj))
                        dg[a, b] = val
                        dg[b, a] = val
                g_kdep[ik] = 0.5 * ((gp + dg) + (gp + dg).T)
            else:
                g_kdep[ik] = gp

        max_g_kdep = float(np.max(np.abs(g_kdep - g0)))
        max_om_kdep = float(np.max(np.abs(om_kdep - om0)))

    g_scale = max(1.0, float(np.max(np.abs(g0))))
    om_scale = max(1.0, float(np.max(np.abs(om0))), g_scale)
    q_scale = g_scale
    if model.quadrupole_R is not None:
        q_scale = max(g_scale, float(np.max(np.abs(model.quadrupole_R))))
    rel_g_glob = max_g_glob / q_scale
    rel_om_glob = max_om_glob / om_scale
    rel_g_kdep = max_g_kdep / q_scale
    rel_om_kdep = max_om_kdep / om_scale
    passed = (rel_g_glob < tol) and (rel_om_glob < tol) and (rel_g_kdep < tol) and (rel_om_kdep < tol)
    return {
        "passed": bool(passed),
        "tol": float(tol),
        "max_g_diff_global_A2": max_g_glob,
        "max_omega_diff_global_A2": max_om_glob,
        "max_g_diff_kdep_A2": max_g_kdep,
        "max_omega_diff_kdep_A2": max_om_kdep,
        "rel_g_diff_global": rel_g_glob,
        "rel_omega_diff_global": rel_om_glob,
        "rel_g_diff_kdep": rel_g_kdep,
        "rel_omega_diff_kdep": rel_om_kdep,
        "continuum_quadrupole_included": bool(base["continuum_quadrupole_included"]),
    }


def register_properties(registry: PropertyRegistry) -> None:
    """Register all quantum geometry and Moire flat-band calculators."""
    specs = (
        PropertySpec(
            name="flat_band_analysis",
            category="quantum_geometry",
            calculator=compute_flat_band_analysis,
            required_operators=(),
            optional_operators=("S_R",),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=("Non-interacting Bloch manifold",),
            description="Flat-band manifold bandwidth W (meV), isolation gaps, flatness ratio, and mesh convergence",
        ),
        PropertySpec(
            name="layer_valley_analysis",
            category="quantum_geometry",
            calculator=compute_layer_valley_analysis,
            required_operators=(),
            optional_operators=("extra_operators_R", "spin_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(0, 1, 2, 3),
            assumptions=("S-metric projection for layer/sublattice orbital subsets",),
            description="Layer, sublattice, and valley (K vs K') polarization and Berry/spin contrast",
        ),
        PropertySpec(
            name="quantum_metric_qgt",
            category="quantum_geometry",
            calculator=compute_quantum_metric_and_qgt,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=("Non-interacting Bloch manifold QGT",),
            description="Quantum metric, QGT, non-Abelian metric, Cauchy-Schwarz and trace inequality checks",
        ),
        PropertySpec(
            name="form_factors",
            category="quantum_geometry",
            calculator=compute_form_factors,
            required_operators=(),
            optional_operators=("S_R",),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=("S-metric midpoint overlap for non-orthogonal AO models",),
            description="Bloch form factors Lambda_{nm}(k, q) with singular-value and unitarity diagnostics",
        ),
        PropertySpec(
            name="moire_compression",
            category="quantum_geometry",
            calculator=analyze_moire_compression,
            required_operators=(),
            optional_operators=("r_R", "S_R"),
            requires_fermi=False,
            supported_dimensions=(1, 2, 3),
            assumptions=("Direct comparison of compressed Wannier model against reference model",),
            description="Moire Wannier compression ratio vs flat-band, QGT, and form-factor accuracy benchmark",
        ),
    )
    for sp in specs:
        registry.register(sp)


__all__ = [
    "analyze_moire_compression",
    "compute_flat_band_analysis",
    "compute_form_factors",
    "compute_layer_valley_analysis",
    "compute_quantum_metric_and_qgt",
    "register_properties",
]
