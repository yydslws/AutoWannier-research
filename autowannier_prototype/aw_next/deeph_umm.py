"""Direction B: Real DeepH-UMM neural-network Hamiltonian calibration, audit, and error decomposition.

Addresses a core experimental gap in AutoWannier: separating neural-network Hamiltonian
prediction error (DeepH-UMM vs DFT) from AutoWannier low-energy reduction error on real
NN-predicted Hamiltonians (Wannier(UMM) vs UMM), while properly recalibrating the
energy-zero / Fermi level shift (~12-14 eV in DeepH-UMM Eagle models).
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import scipy.linalg as la

from .adapters.deeph import detect_dimensionality, detect_spin_mode
from .backends.external import cross_validate_ao_vs_wannier
from .interpolation import WannierInterpolator
from .ir import AWError, ERR_USAGE, TightBindingIR
from .model import WannierModel
from .properties.registry import json_sanitize
from .reduction import bloch_sparse
from .wannier.kmesh import construct_kmesh


def recompute_fermi_energy_from_occupation(
    ir: TightBindingIR,
    occupation: float,
    *,
    kmesh: Optional[Sequence[int]] = None,
    spin_degeneracy: Optional[float] = None,
) -> tuple[float, dict[str, Any]]:
    """Compute exact Fermi energy E_F directly from (H_R, S_R) and electron count `occupation`.

    Crucial for real DeepH-UMM predictions where standardize_gauge shifts all eigenvalues by
    a constant energy-zero offset Delta E (often 10-15 eV relative to DFT). Never copies DFT E_F.
    """
    if occupation <= 0.0:
        raise AWError(ERR_USAGE, f"occupation must be positive, got {occupation}")
    _, periodic = detect_dimensionality(ir)
    if kmesh is None:
        mesh = [4 if periodic[0] else 1, 4 if periodic[1] else 1, 4 if periodic[2] else 1]
    else:
        mesh = [max(1, int(x)) for x in kmesh]
    k_fracs = construct_kmesh(mesh)
    nk = len(k_fracs)

    deg_s = float(spin_degeneracy) if spin_degeneracy is not None else (1.0 if ir.spinful else 2.0)
    n_occ_per_k = occupation / deg_s
    filled_total = int(round(n_occ_per_k * nk))
    if filled_total <= 0 or filled_total >= ir.n_ao * nk:
        raise AWError(ERR_USAGE, f"Invalid filled state count {filled_total} for occupation={occupation}, n_ao={ir.n_ao}, nk={nk}")

    all_evals: list[np.ndarray] = []
    for ik in range(nk):
        Hk = bloch_sparse(ir.H_R, k_fracs[ik], hermitian=True).toarray()
        Sk = bloch_sparse(ir.S_R, k_fracs[ik], hermitian=True).toarray()
        all_evals.append(la.eigvalsh(Hk, Sk))

    edges = np.sort(np.concatenate(all_evals))
    vbm_est = float(edges[filled_total - 1])
    cbm_est = float(edges[filled_total])
    ef = 0.5 * (vbm_est + cbm_est)
    gap_est = max(0.0, cbm_est - vbm_est)
    info = {
        "fermi_energy_eV": ef,
        "vbm_mesh_eV": vbm_est,
        "cbm_mesh_eV": cbm_est,
        "mesh_gap_eV": gap_est,
        "occupation": float(occupation),
        "spin_degeneracy": deg_s,
        "n_occ_bands": float(n_occ_per_k),
        "kmesh": list(mesh),
    }
    return ef, info


def audit_deeph_prediction_vs_dft(
    ir_umm: TightBindingIR,
    ir_dft: TightBindingIR,
    *,
    kmesh: Optional[Sequence[int]] = None,
    n_bands_around_ef: int = 8,
    window_halfwidth_eV: float = 2.0,
) -> dict[str, Any]:
    """Compare a real DeepH-UMM neural-network Hamiltonian against its paired DFT reference.

    Separates:
      - Hermiticity residual & S-conditioning of H_UMM
      - Constant energy-zero offset Delta_E = E_F(UMM) - E_F(DFT)
      - Real-space hopping difference ||H_UMM(R) - H_DFT(R) - Delta_E * S(R)||
      - Aligned low-energy band RMS/max (meV) around E_F and in [E_F - w, E_F + w].
    """
    if ir_umm.n_ao != ir_dft.n_ao:
        raise AWError(ERR_USAGE, f"AO dimension mismatch: UMM={ir_umm.n_ao} vs DFT={ir_dft.n_ao}")
    if ir_umm.fermi_energy_eV is None or ir_dft.fermi_energy_eV is None:
        raise AWError(ERR_USAGE, "Both ir_umm and ir_dft must have fermi_energy_eV set")

    _, periodic = detect_dimensionality(ir_dft)
    mesh = [4 if periodic[0] else 1, 4 if periodic[1] else 1, 4 if periodic[2] else 1] if kmesh is None else [max(1, int(x)) for x in kmesh]
    k_fracs = construct_kmesh(mesh)
    nk = len(k_fracs)

    ef_umm = float(ir_umm.fermi_energy_eV)
    ef_dft = float(ir_dft.fermi_energy_eV)
    delta_ef = ef_umm - ef_dft

    # Hermiticity & S-PD audit on H_UMM
    max_herm_umm = 0.0
    min_s_eig = float("inf")
    for R, H_blk in ir_umm.H_R.items():
        neg_R = (-R[0], -R[1], -R[2])
        if neg_R in ir_umm.H_R:
            diff = (H_blk - ir_umm.H_R[neg_R].getH()).tocoo()
            if diff.nnz:
                max_herm_umm = max(max_herm_umm, float(np.max(np.abs(diff.data))))

    # Solve bands on mesh and measure aligned error around E_F
    target_diffs: list[float] = []
    win_diffs: list[float] = []
    occ_counts_umm: list[int] = []
    occ_counts_dft: list[int] = []
    for ik in range(nk):
        Hu = bloch_sparse(ir_umm.H_R, k_fracs[ik], hermitian=True).toarray()
        Su = bloch_sparse(ir_umm.S_R, k_fracs[ik], hermitian=True).toarray()
        Hd = bloch_sparse(ir_dft.H_R, k_fracs[ik], hermitian=True).toarray()
        Sd = bloch_sparse(ir_dft.S_R, k_fracs[ik], hermitian=True).toarray()

        s_ev = la.eigvalsh(Su)
        min_s_eig = min(min_s_eig, float(np.min(s_ev)))

        eu = la.eigvalsh(Hu, Su)
        ed = la.eigvalsh(Hd, Sd)
        n_occ_u = int(np.sum(eu < ef_umm))
        n_occ_d = int(np.sum(ed < ef_dft))
        occ_counts_umm.append(n_occ_u)
        occ_counts_dft.append(n_occ_d)

        # Match band indices shifted by occupation difference (in case semicore bands differ)
        shift = n_occ_u - n_occ_d
        half_n = max(1, n_bands_around_ef // 2)
        lo_d = max(0, n_occ_d - half_n)
        hi_d = min(ir_dft.n_ao, n_occ_d + half_n)
        for idx_d in range(lo_d, hi_d):
            idx_u = idx_d + shift
            if 0 <= idx_u < ir_umm.n_ao:
                target_diffs.append(float((eu[idx_u] - ef_umm) - (ed[idx_d] - ef_dft)))

        for idx_d, ev_d in enumerate(ed):
            if abs(ev_d - ef_dft) <= window_halfwidth_eV:
                idx_u = idx_d + shift
                if 0 <= idx_u < ir_umm.n_ao:
                    win_diffs.append(float((eu[idx_u] - ef_umm) - (ev_d - ef_dft)))

    # Optimal constant alignment shift (removes residual VBM/Ef definition shift inside gap)
    def _stats(diffs: list[float]) -> dict[str, Any]:
        if not diffs:
            return {"count": 0, "ef_aligned_rms_meV": None, "mean_shifted_rms_meV": None, "max_abs_meV": None, "residual_shift_eV": None}
        arr = np.asarray(diffs, dtype=np.float64)
        mean_shift = float(np.mean(arr))
        centered = arr - mean_shift
        return {
            "count": int(arr.size),
            "ef_aligned_rms_meV": float(np.sqrt(np.mean(arr ** 2)) * 1000.0),
            "mean_shifted_rms_meV": float(np.sqrt(np.mean(centered ** 2)) * 1000.0),
            "max_abs_meV": float(np.max(np.abs(centered)) * 1000.0),
            "residual_shift_eV": mean_shift,
        }

    return json_sanitize({
        "n_ao": int(ir_umm.n_ao),
        "kmesh": list(mesh),
        "ef_umm_eV": ef_umm,
        "ef_dft_eV": ef_dft,
        "energy_zero_offset_eV": delta_ef,
        "umm_hermitian_residual_eV": max_herm_umm,
        "umm_min_S_eigenvalue": min_s_eig,
        "median_occ_umm": int(np.median(occ_counts_umm)),
        "median_occ_dft": int(np.median(occ_counts_dft)),
        "around_ef_bands": _stats(target_diffs),
        "ef_window_bands": _stats(win_diffs),
    })


def align_model_energy_zero(model: WannierModel, energy_shift_eV: float) -> WannierModel:
    """Return a copy of `model` shifted by H(R) -> H(R) + shift * S(R) (or I * delta_{R,0}) and E_F -> E_F + shift."""
    shift = float(energy_shift_eV)
    H_new = model.H_R.copy()
    if model.S_R is not None:
        H_new = H_new + shift * model.S_R
    else:
        for iR, Rvec in enumerate(model.R):
            if Rvec[0] == 0 and Rvec[1] == 0 and Rvec[2] == 0:
                H_new[iR] = H_new[iR] + shift * float(model.deg[iR]) * np.eye(model.num_wann, dtype=np.complex128)
                break
    ef_new = (float(model.fermi_energy_eV) + shift) if model.fermi_energy_eV is not None else None
    return WannierModel(
        num_wann=model.num_wann,
        lattice=model.lattice.copy(),
        rlat=model.rlat.copy(),
        R=model.R.copy(),
        deg=model.deg.copy(),
        H_R=H_new,
        S_R=model.S_R.copy() if model.S_R is not None else None,
        r_R=model.r_R.copy() if model.r_R is not None else None,
        spin_R=model.spin_R.copy() if model.spin_R is not None else None,
        orbital_moment_R=model.orbital_moment_R.copy() if model.orbital_moment_R is not None else None,
        centres_cart=model.centres_cart.copy() if model.centres_cart is not None else None,
        orbital_shells=list(model.orbital_shells),
        extra_operators_R=dict(model.extra_operators_R),
        fermi_energy_eV=ef_new,
        n_valence=model.n_valence,
        semicore_excluded_bands=model.semicore_excluded_bands,
        spin_mode=model.spin_mode,
        dimension=model.dimension,
        periodic_axes=model.periodic_axes,
        position_operator_mode=model.position_operator_mode,
        spin_operator_mode=model.spin_operator_mode,
        provenance={**model.provenance, "energy_zero_shift_eV": shift},
    )


def decompose_umm_wannier_errors(
    ao_dft: WannierModel,
    ao_umm: WannierModel,
    wann_dft: WannierModel,
    wann_umm: WannierModel,
    *,
    properties: Sequence[str] = ("bands", "band_edges_and_gaps", "dos", "berry_curvature_grid"),
    kmesh: Optional[Sequence[int]] = None,
    window_rel_eV: Optional[tuple[float, float]] = None,
) -> dict[str, Any]:
    """Perform exact 4-channel error decomposition for Universal Low-Energy Modeling (DeepH-UMM + AutoWannier):

      1. `nn_error_umm_vs_dft`          : AO(UMM, aligned) vs AO(DFT)      [pure neural-network error]
      2. `reduction_error_on_umm`       : Wannier(UMM) vs AO(UMM)          [AutoWannier fidelity on NN H]
      3. `reduction_error_on_dft`       : Wannier(DFT) vs AO(DFT)          [AutoWannier baseline on DFT H]
      4. `end_to_end_wann_umm_vs_dft`   : Wannier(UMM, aligned) vs AO(DFT) [total UMM + AutoWannier error]

    Directly answers whether NN Hamiltonian noise degrades Wannierizability or downstream properties.
    """
    if ao_dft.fermi_energy_eV is None or ao_umm.fermi_energy_eV is None:
        raise AWError(ERR_USAGE, "Both ao_dft and ao_umm must define fermi_energy_eV for alignment")

    ef_dft = float(ao_dft.fermi_energy_eV)
    ef_umm = float(ao_umm.fermi_energy_eV)
    shift_to_dft = ef_dft - ef_umm

    ao_umm_aligned = align_model_energy_zero(ao_umm, shift_to_dft)
    wann_umm_aligned = align_model_energy_zero(wann_umm, shift_to_dft)

    win_dft = (ef_dft + window_rel_eV[0], ef_dft + window_rel_eV[1]) if window_rel_eV is not None else None
    win_umm = (ef_umm + window_rel_eV[0], ef_umm + window_rel_eV[1]) if window_rel_eV is not None else None

    nn_err = cross_validate_ao_vs_wannier(
        ao_dft,
        ao_umm_aligned,
        properties=properties,
        kmesh=kmesh,
        window_eV=win_dft,
    )
    red_umm = cross_validate_ao_vs_wannier(
        ao_umm,
        wann_umm,
        properties=properties,
        kmesh=kmesh,
        window_eV=win_umm,
    )
    red_dft = cross_validate_ao_vs_wannier(
        ao_dft,
        wann_dft,
        properties=properties,
        kmesh=kmesh,
        window_eV=win_dft,
    )
    e2e = cross_validate_ao_vs_wannier(
        ao_dft,
        wann_umm_aligned,
        properties=properties,
        kmesh=kmesh,
        window_eV=win_dft,
    )

    rms_umm = (red_umm.get("properties", {}).get("bands") or {}).get("band_rms_meV")
    rms_dft = (red_dft.get("properties", {}).get("bands") or {}).get("band_rms_meV")
    rms_nn = (nn_err.get("properties", {}).get("bands") or {}).get("band_rms_meV")
    rms_e2e = (e2e.get("properties", {}).get("bands") or {}).get("band_rms_meV")

    return json_sanitize({
        "energy_zero_shift_applied_eV": shift_to_dft,
        "summary_band_rms_meV": {
            "nn_umm_vs_dft": rms_nn,
            "reduction_on_umm": rms_umm,
            "reduction_on_dft": rms_dft,
            "end_to_end_wann_umm_vs_dft": rms_e2e,
            "umm_reduction_overhead_meV": (rms_umm - rms_dft) if (rms_umm is not None and rms_dft is not None) else None,
        },
        "nn_error_umm_vs_dft": nn_err,
        "reduction_error_on_umm": red_umm,
        "reduction_error_on_dft": red_dft,
        "end_to_end_wann_umm_vs_dft": e2e,
    })
