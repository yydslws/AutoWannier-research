#!/usr/bin/env python3
"""V7 Tasks 4-7 core library: descriptors, routing, anisotropic Lowdin oversampling,
Hermitian real-space truncation, and total-cost selector."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lowdin_downfold import (
    compute_bloch_matrices,
    hr_hermiticity_and_decay,
    lowdin_hk_list,
    uniform_mp_kmesh,
)
from physics.wannier_io import write_wannier_hr


def _herm(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + np.conj(M.T))


def compute_self_energy_descriptors(
    Hk_mesh: np.ndarray,
    V: np.ndarray,
    r: int,
    win_abs: Tuple[float, float],
    e0: float,
    *,
    eta_eV: float = 1e-3,
    n_e_samples: int = 5,
    max_k_sigma: int = 16,
) -> Dict[str, float]:
    """Compute Delta_Q, C_PQ, PT2 ratio, d_pole, and static self-energy variation delta_Sigma."""
    nw = V.shape[0]
    wlo, whi = float(win_abs[0]), float(win_abs[1])
    if r >= nw:
        return {
            "delta_q_eV": float("inf"),
            "c_pq_eV": 0.0,
            "pt2_ratio_eV": 0.0,
            "d_pole_eV": float("inf"),
            "delta_sigma_eV": 0.0,
        }

    H_rot = np.einsum("ai,kab,bj->kij", np.conj(V), Hk_mesh, V, optimize=True)
    Hpq = H_rot[:, :r, r:]
    Hqp = H_rot[:, r:, :r]
    Hqq = H_rot[:, r:, r:]
    nk = len(Hk_mesh)
    Iq = np.eye(nw - r, dtype=np.complex128)

    delta_q = float("inf")
    d_pole = float("inf")
    c_pq = 0.0
    for i in range(nk):
        q_eigs = np.linalg.eigvalsh(_herm(Hqq[i]))
        if q_eigs.size > 0:
            dist = np.maximum(0.0, np.maximum(wlo - q_eigs, q_eigs - whi))
            delta_q = min(delta_q, float(np.min(dist)))
            d_pole = min(d_pole, float(np.min(np.abs(q_eigs - e0))))
        if Hpq[i].size > 0:
            c_pq = max(c_pq, float(np.linalg.svd(Hpq[i], compute_uv=False)[0]))

    pt2 = 0.0 if (delta_q <= 1e-12 and c_pq <= 1e-12) else (
        float("inf") if delta_q <= 1e-12 else (c_pq * c_pq) / delta_q
    )

    k_idx = np.linspace(0, nk - 1, max_k_sigma, dtype=int) if nk > max_k_sigma else np.arange(nk, dtype=int)
    e_pts = np.linspace(wlo, whi, max(2, int(n_e_samples))) if whi > wlo + 1e-9 else np.array([e0])

    delta_sigma = 0.0
    if delta_q > 1e-6:
        eta2 = eta_eV * eta_eV
        for i in k_idx:
            qq = _herm(Hqq[i])
            D0 = e0 * Iq - qq
            S0 = _herm(Hpq[i] @ _herm(np.linalg.solve(D0 @ D0 + eta2 * Iq, D0)) @ Hqp[i])
            for ej in e_pts:
                Dj = float(ej) * Iq - qq
                Sj = _herm(Hpq[i] @ _herm(np.linalg.solve(Dj @ Dj + eta2 * Iq, Dj)) @ Hqp[i])
                dn = float(np.linalg.svd(Sj - S0, compute_uv=False)[0])
                if dn > delta_sigma:
                    delta_sigma = dn
    else:
        delta_sigma = float("inf")

    return {
        "delta_q_eV": delta_q,
        "c_pq_eV": c_pq,
        "pt2_ratio_eV": pt2,
        "d_pole_eV": d_pole,
        "delta_sigma_eV": delta_sigma,
    }


def select_reduction_method_v7(
    w_retained: float,
    delta_q_eV: float,
    c_pq_eV: float,
    d_pole_eV: float,
    delta_sigma_eV: float,
    tol_eV: float,
    *,
    eta_eV: float = 1e-3,
    d_pole_floor_eV: float = 0.05,
    delta_sigma_factor: float = 5.0,
) -> str:
    """Physics-guided routing with low-cost trial-and-verify for safe-gap Lowdin."""
    pt2 = (c_pq_eV * c_pq_eV / delta_q_eV) if delta_q_eV > 1e-12 else float("inf")
    if w_retained >= 0.995 and delta_q_eV > 0.0 and pt2 <= tol_eV:
        return "direct_spectral_truncation"
    pole_safe = d_pole_eV >= max(d_pole_floor_eV, 2.0 * eta_eV)
    if delta_q_eV > 0.0 and pole_safe and delta_sigma_eV <= max(0.05, delta_sigma_factor * tol_eV):
        return "lowdin_realspace"
    if delta_q_eV > 0.0 and d_pole_eV >= 0.10:
        return "lowdin_realspace_trial"
    return "nonlinear_reopt"


def axis_boundary_hopping_meV(
    cells: Sequence[Tuple[int, int, int]],
    H_R: np.ndarray,
    eff_mesh: Sequence[int],
) -> List[float]:
    """Max |H_R| in meV on boundary shells along each axis (0.0 for non-periodic axes)."""
    arr = np.asarray(cells, dtype=np.int64)
    out = [0.0, 0.0, 0.0]
    for a in range(3):
        if int(eff_mesh[a]) <= 1 or len(arr) == 0:
            continue
        amax = int(np.max(np.abs(arr[:, a])))
        if amax <= 0:
            continue
        mask = np.abs(arr[:, a]) >= math.ceil(0.75 * amax)
        out[a] = float(np.max(np.abs(H_R[mask]))) * 1000.0 if np.any(mask) else 0.0
    return out


def truncate_hr_blocks(
    cells: Sequence[Tuple[int, int, int]],
    degs: Sequence[int],
    H_R: np.ndarray,
    cutoff_eV: float,
) -> Tuple[List[Tuple[int, int, int]], List[int], np.ndarray, int]:
    """Hermitian-preserving block truncation removing R != 0 blocks below cutoff_eV."""
    if cutoff_eV <= 0.0:
        return list(cells), list(degs), H_R.copy(), len(cells)
    keep_idx: List[int] = []
    idx_map = {tuple(c): i for i, c in enumerate(cells)}
    for i, c in enumerate(cells):
        tc = (int(c[0]), int(c[1]), int(c[2]))
        if tc == (0, 0, 0):
            keep_idx.append(i)
            continue
        nc = (-tc[0], -tc[1], -tc[2])
        m_i = float(np.max(np.abs(H_R[i])))
        m_j = float(np.max(np.abs(H_R[idx_map[nc]]))) if nc in idx_map else 0.0
        if max(m_i, m_j) >= cutoff_eV:
            keep_idx.append(i)
    return [cells[i] for i in keep_idx], [degs[i] for i in keep_idx], H_R[keep_idx].copy(), len(keep_idx)


def write_hr_from_blocks(
    out_path: Path,
    cells: Sequence[Tuple[int, int, int]],
    degs: Sequence[int],
    H_R: np.ndarray,
    comment: str = "AutoWannier V7 adaptive downfold",
) -> None:
    nr = len(cells)
    nw = H_R.shape[1]
    lines: List[str] = [f"{comment}\n", f"{nw:12d}\n", f"{nr:12d}\n"]
    for i in range(0, nr, 15):
        lines.append("".join(f"{int(d):5d}" for d in degs[i : i + 15]) + "\n")
    for idx, (rx, ry, rz) in enumerate(cells):
        blk = H_R[idx]
        for j in range(nw):
            for i in range(nw):
                v = blk[i, j]
                lines.append(
                    f"{rx:5d}{ry:5d}{rz:5d}{i+1:5d}{j+1:5d}{float(v.real):18.10f}{float(v.imag):18.10f}\n"
                )
    out_path.write_text("".join(lines), encoding="utf-8")


def adaptive_lowdin_export(
    out_dir: Path,
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    V: np.ndarray,
    r: int,
    base_kmesh: Sequence[int],
    win_abs: Tuple[float, float],
    e0: float,
    *,
    tol_meV: float = 2.0,
    eta_eV: float = 1e-3,
    max_ov: int = 3,
    hr_cutoff_eV: float = 0.0,
    lattice_cols: Optional[np.ndarray] = None,
    src_report: Optional[Dict[str, Any]] = None,
    src_scdm_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Export Lowdin H_eff(R) with adaptive anisotropic Fourier oversampling & truncation."""
    t0 = time.perf_counter()
    ov = [1, 1, 1]
    edge_thr_meV = min(1.0, max(0.25, 0.5 * float(tol_meV)))
    history: List[Dict[str, Any]] = []
    cells_f: List[Tuple[int, int, int]] = []
    degs_f: List[int] = []
    H_R_f = np.zeros((0, r, r), dtype=np.complex128)
    eff_mesh_f = [int(m) for m in base_kmesh]
    min_pole_f = float("inf")

    for step in range(max_ov):
        eff_mesh = [int(m) * ov[a] if int(m) > 1 else 1 for a, m in enumerate(base_kmesh)]
        ks = uniform_mp_kmesh(eff_mesh)
        Hk_grid = compute_bloch_matrices(R, deg, H, ks)
        Heff_k, min_pole = lowdin_hk_list(Hk_grid, V, r, e0=e0, eta_eV=eta_eV)
        out_dir.mkdir(parents=True, exist_ok=True)
        hr_path = out_dir / "wannier90_hr.dat"
        cells, degs, H_R = write_wannier_hr(hr_path, Heff_k, ks, eff_mesh, lattice_cols=lattice_cols)
        axis_edges = axis_boundary_hopping_meV(cells, H_R, eff_mesh)
        cells_f, degs_f, H_R_f, eff_mesh_f, min_pole_f = cells, degs, H_R, eff_mesh, min_pole
        history.append({"ov": list(ov), "eff_mesh": list(eff_mesh), "axis_edge_meV": [round(x, 4) for x in axis_edges], "nr": len(cells)})

        next_ov = list(ov)
        for a in range(3):
            if int(base_kmesh[a]) > 1 and axis_edges[a] > edge_thr_meV and ov[a] < max_ov:
                next_ov[a] = ov[a] + 1
        if next_ov == ov or step == max_ov - 1:
            break
        ov = next_ov

    nr_before = len(cells_f)
    kept_nr = nr_before
    if hr_cutoff_eV > 0.0:
        cells_f, degs_f, H_R_f, kept_nr = truncate_hr_blocks(cells_f, degs_f, H_R_f, hr_cutoff_eV)
        write_hr_from_blocks(out_dir / "wannier90_hr.dat", cells_f, degs_f, H_R_f)

    max_herm, h_edge_meV, h_edge_ratio = hr_hermiticity_and_decay(cells_f, H_R_f, lattice_cols)
    t_reduce = time.perf_counter() - t0

    if src_report is not None:
        rep = dict(src_report)
        rep["num_wann"] = int(r)
        rep["kmesh"] = list(eff_mesh_f)
        rep["adaptive_lowdin"] = {
            "orig_nw": int(H.shape[1]),
            "rank": int(r),
            "ov_axes": list(ov),
            "hr_cutoff_eV": float(hr_cutoff_eV),
            "nr_before": nr_before,
            "nr_kept": kept_nr,
            "t_reduce_s": round(t_reduce, 4),
            "h_edge_meV": round(h_edge_meV, 4),
            "max_herm_err_eV": max_herm,
            "history": history,
        }
        (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if src_scdm_cfg is not None:
        sc = dict(src_scdm_cfg)
        sc["num_wann"] = int(r)
        sc["kmesh"] = list(eff_mesh_f)
        (out_dir / "scdm_config.json").write_text(json.dumps(sc, indent=2), encoding="utf-8")

    hr_path = out_dir / "wannier90_hr.dat"
    return {
        "hr_path": str(hr_path),
        "hr_bytes": hr_path.stat().st_size,
        "ov_axes": list(ov),
        "eff_mesh": eff_mesh_f,
        "nr_before": nr_before,
        "nr_kept": kept_nr,
        "t_reduce_s": round(t_reduce, 4),
        "min_q_pole_dist_eV": round(min_pole_f, 5) if math.isfinite(min_pole_f) else None,
        "max_herm_err_eV": max_herm,
        "h_edge_meV": round(h_edge_meV, 4),
        "h_edge_ratio": round(h_edge_ratio, 6),
        "history": history,
    }


def total_model_cost_s(t_build_s: float, t_reduce_s: float, t_interp_s: float, n_query: int) -> float:
    return float(t_build_s) + float(t_reduce_s) + float(n_query) * float(t_interp_s)


def select_best_by_total_cost(
    candidates: Sequence[Dict[str, Any]],
    tol_meV: float,
    n_query: int = 10_000,
    rms_key: str = "internal_rms_mev",
    sp_key: str = "internal_sp",
    ms_key: str = "internal_ms",
) -> Optional[Dict[str, Any]]:
    """Minimize T_build + T_reduce + N_query * t_interp subject to precision & 0/0."""
    feasible = [
        c for c in candidates
        if c.get(rms_key) is not None and float(c[rms_key]) <= tol_meV
        and int(c.get(sp_key, 0)) == 0 and int(c.get(ms_key, 0)) == 0
    ]
    pool = feasible if feasible else list(candidates)
    if not pool:
        return None
    return min(
        pool,
        key=lambda c: total_model_cost_s(
            float(c.get("t_build_s", 0.0)),
            float(c.get("t_reduce_s", 0.0)),
            float(c.get("interp_us", 0.0)) * 1e-6,
            n_query,
        ),
    )
