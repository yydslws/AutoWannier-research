#!/usr/bin/env python3
"""Physical descriptors, adaptive reduction path selector, and standalone real-space
Lowdin downfolding exporter (reusing `physics.wannier_io` Wigner-Seitz conventions)."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physics.wannier_io import write_wannier_hr


def uniform_mp_kmesh(kmesh: Sequence[int]) -> np.ndarray:
    n1, n2, n3 = [max(1, int(x)) for x in kmesh]
    return np.asarray(
        [[i / n1, j / n2, k / n3] for i in range(n1) for j in range(n2) for k in range(n3)],
        dtype=np.float64,
    )


def compute_bloch_matrices(R: np.ndarray, deg: np.ndarray, H: np.ndarray, kpts: np.ndarray) -> np.ndarray:
    """Assemble Hermitian Bloch Hamiltonians H_W(k) of shape (nk, nw, nw)."""
    nw = H.shape[1]
    H_w = (H / deg[:, None, None]).reshape(len(R), nw * nw)
    phases = np.exp((2.0j * np.pi) * (np.atleast_2d(kpts) @ R.T))
    Hk = (phases @ H_w).reshape(len(kpts), nw, nw)
    return 0.5 * (Hk + np.conj(np.swapaxes(Hk, -1, -2)))


def build_target_density_matrix(
    Hk_all: np.ndarray,
    win_abs: Tuple[float, float],
    n_target_hint: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute rho_target on construction-mesh Bloch matrices -> (evals desc, V)."""
    nw = Hk_all.shape[1]
    rho = np.zeros((nw, nw), dtype=np.complex128)
    wlo, whi = float(win_abs[0]), float(win_abs[1])
    mid = 0.5 * (wlo + whi)
    for Hk in Hk_all:
        evals, vecs = np.linalg.eigh(Hk)
        idx = np.where((evals >= wlo - 5e-3) & (evals <= whi + 5e-3))[0]
        if len(idx) == 0 and n_target_hint:
            idx = np.argsort(np.abs(evals - mid))[:n_target_hint]
        if len(idx) > 0:
            Ut = vecs[:, idx]
            rho += Ut @ np.conj(Ut.T)
    rho = 0.5 * (rho + np.conj(rho.T)) / max(1, len(Hk_all))
    lam, V = np.linalg.eigh(rho)
    order = np.argsort(lam)[::-1]
    return np.maximum(np.real(lam[order]), 0.0), V[:, order]


def compute_downfold_descriptors(
    Hk_mesh: np.ndarray,
    lam: np.ndarray,
    V: np.ndarray,
    r: int,
    win_abs: Tuple[float, float],
) -> Dict[str, float]:
    """Compute build-mesh descriptors: w_retained, Delta_Q, C_PQ, and C_PQ^2 / Delta_Q."""
    nw = V.shape[0]
    lam_sum = float(np.sum(lam))
    w_retained = float(np.sum(lam[:r]) / lam_sum) if lam_sum > 0.0 else 1.0
    if r >= nw:
        return {
            "w_retained": w_retained,
            "delta_q_eV": float("inf"),
            "c_pq_eV": 0.0,
            "pt2_ratio_eV": 0.0,
        }
    wlo, whi = float(win_abs[0]), float(win_abs[1])
    H_rot = np.einsum("ai,kab,bj->kij", np.conj(V), Hk_mesh, V, optimize=True)
    Hpq = H_rot[:, :r, r:]
    Hqq = H_rot[:, r:, r:]
    delta_q = float("inf")
    c_pq = 0.0
    for i in range(len(Hk_mesh)):
        q_eigs = np.linalg.eigvalsh(0.5 * (Hqq[i] + np.conj(Hqq[i].T)))
        if q_eigs.size > 0:
            # Exact distance from the entire target window [wlo, whi]
            dist = np.maximum(0.0, np.maximum(wlo - q_eigs, q_eigs - whi))
            delta_q = min(delta_q, float(np.min(dist)))
        if Hpq[i].size > 0:
            s_max = float(np.linalg.svd(Hpq[i], compute_uv=False)[0])
            c_pq = max(c_pq, s_max)
    if delta_q <= 1e-12:
        pt2 = float("inf") if c_pq > 1e-12 else 0.0
    else:
        pt2 = (c_pq * c_pq) / delta_q
    return {
        "w_retained": w_retained,
        "delta_q_eV": delta_q,
        "c_pq_eV": c_pq,
        "pt2_ratio_eV": pt2,
    }


def select_reduction_method(
    w_retained: float,
    delta_q_eV: float,
    c_pq_eV: float,
    tol_eV: float,
    win_width_eV: float,
) -> str:
    """Choose between direct_spectral_truncation, lowdin_realspace, and nonlinear_reopt."""
    pt2 = (c_pq_eV * c_pq_eV / delta_q_eV) if delta_q_eV > 1e-12 else float("inf")
    if w_retained >= 0.995 and delta_q_eV > 0.0 and pt2 <= tol_eV:
        return "direct_spectral_truncation"
    if delta_q_eV >= max(0.15, 1.5 * max(0.0, win_width_eV)) and pt2 > tol_eV:
        return "lowdin_realspace"
    return "nonlinear_reopt"


def lowdin_hk_list(
    Hk_all: np.ndarray,
    V: np.ndarray,
    r: int,
    e0: float,
    eta_eV: float = 1e-3,
) -> Tuple[List[np.ndarray], float]:
    """Build Hermitian static Lowdin H_eff(k) matrices on every k-point in Hk_all."""
    nw = V.shape[0]
    if r >= nw:
        return [0.5 * (Hk_all[i] + np.conj(Hk_all[i].T)) for i in range(len(Hk_all))], 0.0
    H_rot = np.einsum("ai,kab,bj->kij", np.conj(V), Hk_all, V, optimize=True)
    Hpp = H_rot[:, :r, :r]
    Hpq = H_rot[:, :r, r:]
    Hqp = H_rot[:, r:, :r]
    Hqq = H_rot[:, r:, r:]
    q_dim = nw - r
    Iq = np.eye(q_dim, dtype=np.complex128)
    out: List[np.ndarray] = []
    min_pole_dist = float("inf")
    for i in range(len(Hk_all)):
        qq = 0.5 * (Hqq[i] + np.conj(Hqq[i].T))
        q_eigs = np.linalg.eigvalsh(qq)
        if q_eigs.size > 0:
            min_pole_dist = min(min_pole_dist, float(np.min(np.abs(q_eigs - e0))))
        D = e0 * Iq - qq
        G_real = np.linalg.solve(D @ D + (eta_eV * eta_eV) * Iq, D)
        G_real = 0.5 * (G_real + np.conj(G_real.T))
        Heff = Hpp[i] + Hpq[i] @ G_real @ Hqp[i]
        out.append(0.5 * (Heff + np.conj(Heff.T)))
    return out, min_pole_dist


def load_lattice_from_input(ao_dir: Optional[Path]) -> Optional[np.ndarray]:
    if ao_dir is None:
        return None
    lat_file = ao_dir / "lat.dat"
    if not lat_file.is_file():
        return None
    vals = np.loadtxt(lat_file, dtype=np.float64)
    if vals.size != 9:
        return None
    # DeepH lat.dat stores lattice vectors as rows; wannier_io expects columns
    return vals.reshape(3, 3).T


def hr_hermiticity_and_decay(
    cells: Sequence[Tuple[int, int, int]],
    H_R: np.ndarray,
    lattice_cols: Optional[np.ndarray],
) -> Tuple[float, float, float]:
    """Return (max_herm_err_eV, h_edge_meV, h_edge_ratio) on exported H_eff(R)."""
    idx_map = {tuple(c): idx for idx, c in enumerate(cells)}
    max_herm = 0.0
    for idx, c in enumerate(cells):
        nc = (-c[0], -c[1], -c[2])
        if nc in idx_map:
            j = idx_map[nc]
            err = float(np.max(np.abs(H_R[idx] - np.conj(H_R[j].T))))
            if err > max_herm:
                max_herm = err
    if lattice_cols is not None:
        R_cart = np.asarray(cells, dtype=np.float64) @ lattice_cols.T
        norms = np.linalg.norm(R_cart, axis=1)
    else:
        norms = np.linalg.norm(np.asarray(cells, dtype=np.float64), axis=1)
    r_max = float(np.max(norms)) if norms.size else 0.0
    h0 = float(np.max(np.abs(H_R[idx_map[(0, 0, 0)]]))) if (0, 0, 0) in idx_map else float(np.max(np.abs(H_R)))
    # Trace-subtracted energy-shift-invariant scale
    if (0, 0, 0) in idx_map:
        H0 = H_R[idx_map[(0, 0, 0)]]
        mu = np.trace(H0) / max(1, H0.shape[0])
        h_scale = max(float(np.max(np.abs(H0 - mu * np.eye(H0.shape[0])))), float(np.max(np.abs(H_R[norms > 0])) if np.any(norms > 0) else 0.0))
    else:
        h_scale = h0
    edge_mask = norms >= 0.75 * r_max if r_max > 0.0 else np.zeros(len(cells), dtype=bool)
    h_edge_eV = float(np.max(np.abs(H_R[edge_mask]))) if np.any(edge_mask) else 0.0
    ratio = h_edge_eV / h_scale if h_scale > 1e-12 else 0.0
    return max_herm, h_edge_eV * 1000.0, ratio


def export_lowdin_hr_dat(
    out_dir: Path,
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    V: np.ndarray,
    r: int,
    kmesh: Sequence[int],
    e0: float,
    *,
    eta_eV: float = 1e-3,
    oversample: int = 1,
    lattice_cols: Optional[np.ndarray] = None,
    src_report: Optional[Dict[str, Any]] = None,
    src_scdm_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct standalone real-space Lowdin wannier90_hr.dat + wrapper metadata."""
    t0 = time.perf_counter()
    ov = max(1, int(oversample))
    eff_mesh = [int(m) * ov if int(m) > 1 else 1 for m in kmesh]
    ks = uniform_mp_kmesh(eff_mesh)
    Hk_grid = compute_bloch_matrices(R, deg, H, ks)
    Heff_k, min_pole = lowdin_hk_list(Hk_grid, V, r, e0=e0, eta_eV=eta_eV)
    out_dir.mkdir(parents=True, exist_ok=True)
    hr_path = out_dir / "wannier90_hr.dat"
    cells, degs, H_R = write_wannier_hr(hr_path, Heff_k, ks, eff_mesh, lattice_cols=lattice_cols)
    max_herm, h_edge_meV, h_edge_ratio = hr_hermiticity_and_decay(cells, H_R, lattice_cols)
    t_downfold = time.perf_counter() - t0

    # Wrapper metadata so tools/eval_offgrid.py can score this standalone model directly
    if src_report is not None:
        rep = dict(src_report)
        rep["num_wann"] = int(r)
        rep["kmesh"] = list(eff_mesh)
        rep["lowdin_downfold"] = {
            "orig_nw": int(H.shape[1]),
            "rank": int(r),
            "e0_eV": float(e0),
            "eta_eV": float(eta_eV),
            "oversample": ov,
            "t_downfold_s": round(t_downfold, 4),
            "min_q_pole_dist_eV": round(min_pole, 5) if math.isfinite(min_pole) else None,
            "max_herm_err_eV": max_herm,
            "h_edge_meV": round(h_edge_meV, 4),
            "h_edge_ratio": round(h_edge_ratio, 6),
        }
        (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if src_scdm_cfg is not None:
        sc = dict(src_scdm_cfg)
        sc["num_wann"] = int(r)
        sc["kmesh"] = list(eff_mesh)
        (out_dir / "scdm_config.json").write_text(json.dumps(sc, indent=2), encoding="utf-8")

    return {
        "hr_path": str(hr_path),
        "hr_bytes": hr_path.stat().st_size,
        "eff_mesh": eff_mesh,
        "nr": len(cells),
        "t_downfold_s": round(t_downfold, 4),
        "min_q_pole_dist_eV": round(min_pole, 5) if math.isfinite(min_pole) else None,
        "max_herm_err_eV": max_herm,
        "h_edge_meV": round(h_edge_meV, 4),
        "h_edge_ratio": round(h_edge_ratio, 6),
    }
