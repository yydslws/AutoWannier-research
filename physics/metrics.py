"""Multi-dimensional Evaluator (spectral, completeness, localization, symmetry/orbital fidelity) and downstream physics checks."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .constants import E2_OVER_EPS0, HBAR2_OVER_M0
from .interpolation import WannierInterpolator, generate_trims
from .ir import AWError, ERR_INPUT_INVALID, EvaluationConfig, SpinMode
from .model import WannierModel
from .status import PropertyStatus, aggregate_status
from .wannier_io import eval_hr_bloch, read_wannier_hr, read_wannier_tb


def match_states(
    delta: np.ndarray,
    limit_meV: Optional[float],
    *,
    unconstrained_norm: str = "l2",
) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one state matching maximizing valid pair count (within limit_meV), then minimizing error."""
    cost = np.abs(delta)
    if cost.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    if limit_meV is None:
        if unconstrained_norm == "l1":
            return linear_sum_assignment(cost)
        scale = max(1.0, float(np.max(cost)))
        return linear_sum_assignment(np.square(cost / scale))
    if not np.isfinite(limit_meV) or limit_meV < 0:
        raise ValueError("max_match_delta_meV must be finite and nonnegative")
    cutoff = float(limit_meV) / 1000.0
    eps = np.finfo(float).eps * max(1.0, cutoff)
    valid = (cost <= cutoff + eps) if limit_meV else (cost == 0.0)
    # Every legal edge has normalized squared cost <= 1. One forbidden edge of cost
    # min(m, n) + 1 therefore outweighs any improvement across all legal edges.
    scale = max(1.0, cutoff)
    squared = np.square(np.where(valid, cost, 0.0) / scale)
    forbidden = float(min(cost.shape) + 1)
    ii, jj = linear_sum_assignment(np.where(valid, squared, forbidden))
    keep = valid[ii, jj]
    return ii[keep], jj[keep]


def _weighted_distance(errors_meV: list[float], log_weights: np.ndarray) -> Optional[float]:
    if not errors_meV:
        return None
    lw = np.asarray(log_weights, dtype=np.float64)
    m = float(np.max(lw))
    if not np.isfinite(m):
        return None
    w = np.exp(lw - m)
    s = float(np.sum(w))
    if s <= 0.0:
        return None
    return float(np.sqrt(np.sum(w * np.square(errors_meV)) / s))


def _match_summary(errors_meV: list[float], n_ref: int, n_wann: int) -> dict[str, Any]:
    n_matched = len(errors_meV)
    missing = n_ref - n_matched
    unmatched_wann = n_wann - n_matched
    return {
        "matched_count": n_matched,
        "missing_count": missing,
        "missing_ratio": float(missing / n_ref) if n_ref > 0 else None,
        "coverage": float(n_matched / n_ref) if n_ref > 0 else None,
        "unmatched_wannier_count": unmatched_wann,
        "unmatched_wannier_ratio": float(unmatched_wann / n_wann) if n_wann > 0 else None,
        "matched_rms": float(np.sqrt(np.mean(np.square(errors_meV)))) if n_matched > 0 else None,
        "max_matched_error": float(np.max(np.abs(errors_meV))) if n_matched > 0 else None,
    }


def audit_hr_decay(R: np.ndarray, H: np.ndarray, A_rows: np.ndarray) -> dict[str, Any]:
    R_cart = R @ A_rows
    r_norms = np.linalg.norm(R_cart, axis=1)
    h_norms = np.max(np.abs(H), axis=(1, 2))
    idx0 = np.where((R[:, 0] == 0) & (R[:, 1] == 0) & (R[:, 2] == 0))[0]
    h0 = float(h_norms[idx0[0]]) if len(idx0) else float(np.max(h_norms))
    max_r = float(np.max(r_norms)) if len(r_norms) else 0.0
    edge = h_norms[(r_norms >= 0.75 * max_r) & (r_norms > 1e-6)]
    h_edge = float(np.max(edge)) if len(edge) else 0.0
    return {
        "num_R": int(len(R)),
        "max_R_angstrom": round(max_r, 3),
        "max_H0_eV": round(h0, 6),
        "max_H_edge_eV": round(h_edge, 6),
        "edge_to_origin_ratio": round(h_edge / max(h0, 1e-12), 6),
    }


def compute_orbital_character_overlap_error(
    C_dft_target: list[np.ndarray],
    W_wann: list[np.ndarray],
    S_list: list[np.ndarray],
) -> Optional[float]:
    """Mean 1 - ||C_dft_target^H S W||_F^2 / n_target across k-points (0 = exact target orbital fidelity)."""
    errs: list[float] = []
    for C_t, W_k, S_k in zip(C_dft_target, W_wann, S_list):
        if C_t.shape[1] == 0:
            continue
        M = C_t.conj().T @ (S_k @ W_k)
        fidelity = float(np.sum(np.abs(M) ** 2)) / float(C_t.shape[1])
        errs.append(max(0.0, 1.0 - fidelity))
    return float(np.mean(errs)) if errs else None


class Evaluator:
    """Multi-dimensional Wannier model evaluator."""

    def __init__(self, eval_cfg: Optional[EvaluationConfig] = None) -> None:
        self.cfg = eval_cfg or EvaluationConfig()

    def evaluate(
        self,
        *,
        points: np.ndarray,
        ref_targets: list[list[float]],
        hr_path: str | Path,
        lattice_rows: np.ndarray,
        true_ef: float,
        window: Optional[tuple[float, float]] = None,
        hw: Optional[float] = None,
        ref_ef2: Optional[list[list[float]]] = None,
        ref_full: Optional[list[list[float]]] = None,
        evaluation_set: str = "holdout",
        spread_stats: Optional[dict[str, Any]] = None,
        orbital_char_err: Optional[float] = None,
        trs_audit: Optional[dict[str, Any]] = None,
        hr_roundtrip_max_diff_eV: Optional[float] = None,
        position_operator_quality: str = "unknown",
    ) -> dict[str, Any]:
        nw, R, deg, H_R = read_wannier_hr(hr_path)
        wann_all = eval_hr_bloch(R, deg, H_R, points)
        decay = audit_hr_decay(R, H_R, lattice_rows)

        win_global = list(window) if window is not None else ([true_ef - hw, true_ef + hw] if hw is not None else None)
        has_win = win_global is not None

        raw_errors: list[float] = []
        raw_ref: list[float] = []
        raw_wan: list[float] = []
        errors: list[float] = []
        sweep: dict[float, list[float]] = {float(t): [] for t in self.cfg.sensitivity_meV}
        error_records: list[tuple[float, int, list[float], float, float, float]] = []
        ghost_records: list[tuple[int, list[float], float]] = []
        ef2_errors: list[float] = []
        raw_missing = missing = ghosts = index_ghosts = boundary_crossings = 0
        ref_vbm, ref_cbm = -np.inf, np.inf

        for idx, (k, target) in enumerate(zip(points, ref_targets)):
            energies = wann_all[idx]
            target_arr = np.asarray(target, dtype=np.float64)
            diff = np.subtract.outer(target_arr, energies)

            # Unconstrained matching (raw/fixed-scope distances)
            ir_raw, jr_raw = match_states(diff, None)
            raw_missing += len(target_arr) - len(ir_raw)
            for ii, jj in zip(ir_raw, jr_raw):
                raw_errors.append(float(diff[ii, jj] * 1000.0))
                raw_ref.append(float(target_arr[ii]))
                raw_wan.append(float(energies[jj]))

            # Primary constrained/unconstrained matching
            i_m, j_m = match_states(diff, self.cfg.max_match_delta_meV)
            for ii, jj in zip(i_m, j_m):
                err_meV = float(diff[ii, jj] * 1000.0)
                errors.append(err_meV)
                error_records.append((abs(err_meV), idx, list(k), float(target_arr[ii]), float(energies[jj]), err_meV))
            missing += len(target_arr) - len(i_m)

            for thr in sweep:
                it, jt = match_states(diff, thr)
                for ii, jj in zip(it, jt):
                    sweep[thr].append(float(diff[ii, jj] * 1000.0))

            # Reference VBM/CBM tracking
            ref_src = None
            if ref_full is not None and idx < len(ref_full) and ref_full[idx]:
                ref_src = np.asarray(ref_full[idx], dtype=np.float64)
            elif ref_ef2 is not None and idx < len(ref_ef2) and ref_ef2[idx]:
                ref_src = np.asarray(ref_ef2[idx], dtype=np.float64)
            if ref_src is not None and len(ref_src) > 0:
                rb = ref_src[ref_src <= true_ef]
                ra = ref_src[ref_src > true_ef]
                if len(rb):
                    ref_vbm = max(ref_vbm, float(np.max(rb)))
                if len(ra):
                    ref_cbm = min(ref_cbm, float(np.min(ra)))

            unmatched = np.ones(len(energies), dtype=bool)
            unmatched[j_m] = False
            if win_global is None:
                if len(target_arr) > 0:
                    index_ghosts += int(np.count_nonzero(unmatched & (energies >= float(np.min(target_arr))) & (energies <= float(np.max(target_arr)))))
            else:
                unmatched_in_win = energies[unmatched & (energies >= win_global[0]) & (energies <= win_global[1])]
                if len(unmatched_in_win) > 0:
                    out_dft: Optional[list[float]] = None
                    if ref_full is not None and idx < len(ref_full) and ref_full[idx]:
                        rf = np.asarray(ref_full[idx], dtype=np.float64)
                        out_dft = [float(x) for x in rf[(rf < win_global[0]) | (rf > win_global[1])]]
                    for e_val in unmatched_in_win:
                        near_edge = min(abs(float(e_val) - win_global[0]), abs(float(e_val) - win_global[1])) <= 0.05
                        matched_boundary = False
                        if near_edge and out_dft:
                            best_k = min(range(len(out_dft)), key=lambda u: abs(out_dft[u] - float(e_val)))
                            if abs(out_dft[best_k] - float(e_val)) <= 0.05:
                                out_dft.pop(best_k)
                                boundary_crossings += 1
                                matched_boundary = True
                        if not matched_boundary:
                            ghosts += 1
                            ghost_records.append((idx, list(k), float(e_val)))

        # Band gap & Ef+/-2 eV
        ref_gap = wann_gap = gap_err_meV = None
        gap_note = ef2_note = None
        ref_split = float(true_ef)
        if np.isfinite(ref_vbm) and np.isfinite(ref_cbm):
            ref_gap = max(0.0, float(ref_cbm - ref_vbm))
            if ref_gap > 0.05:
                ref_split = 0.5 * (ref_vbm + ref_cbm)

        has_below = any(e <= ref_split for t in ref_targets for e in t)
        has_above = any(e > ref_split for t in ref_targets for e in t)
        if has_below and not has_above:
            gap_note = ef2_note = "valence_only_model"
        elif has_above and not has_below:
            gap_note = ef2_note = "conduction_only_model"
        else:
            if ref_ef2 is not None:
                for idx, energies in enumerate(wann_all):
                    if idx < len(ref_ef2) and ref_ef2[idx]:
                        t2 = np.asarray(ref_ef2[idx], dtype=np.float64)
                        if len(energies) >= len(t2):
                            d2 = np.subtract.outer(t2, energies)
                            i2, j2 = linear_sum_assignment(np.abs(d2))
                            if len(i2) == len(t2):
                                ef2_errors.extend((d2[i2, j2] * 1000.0).tolist())
            if ref_gap is not None:
                w_vbm, w_cbm = -np.inf, np.inf
                hb = ha = False
                for energies in wann_all:
                    wb = energies[energies <= ref_split]
                    wa = energies[energies > ref_split]
                    if len(wb):
                        hb = True
                        w_vbm = max(w_vbm, float(np.max(wb)))
                    if len(wa):
                        ha = True
                        w_cbm = min(w_cbm, float(np.min(wa)))
                if hb and ha:
                    wann_gap = max(0.0, float(w_cbm - w_vbm))
                    gap_err_meV = abs(wann_gap - ref_gap) * 1000.0
                elif hb:
                    gap_note = "valence_only_model"
                elif ha:
                    gap_note = "conduction_only_model"

        n_ref = sum(len(t) for t in ref_targets)
        n_wann = nw * len(points)
        raw_complete = n_ref > 0 and raw_missing == 0 and len(raw_errors) == n_ref
        raw_rmse = float(np.sqrt(np.mean(np.square(raw_errors)))) if raw_complete else None
        raw_max = float(np.max(np.abs(raw_errors))) if raw_complete else None

        weighted_rmse = eta2_meV = None
        eta_ref = float(self.cfg.cbm_eV) if self.cfg.eta_reference == "cbm" and self.cfg.cbm_eV is not None else float(true_ef)
        if raw_complete:
            offset = np.asarray(raw_ref, dtype=np.float64) - true_ef
            if self.cfg.weighting == "gaussian":
                weighted_rmse = _weighted_distance(raw_errors, -0.5 * np.square(offset / self.cfg.sigma_eV))
            elif self.cfg.weighting == "windows":
                w = np.ones(len(offset), dtype=np.float64)
                for lo, hi, wt in self.cfg.energy_weights:
                    w[(lo <= offset) & (offset < hi)] = wt
                if np.any(w > 0):
                    weighted_rmse = float(np.sqrt(np.average(np.square(raw_errors), weights=w)))
            else:
                weighted_rmse = raw_rmse
            cut = eta_ref + self.cfg.nu_eV
            log_fd0 = -np.logaddexp(0.0, (np.asarray(raw_ref) - cut) / self.cfg.tau_eV)
            log_fd1 = -np.logaddexp(0.0, (np.asarray(raw_wan) - cut) / self.cfg.tau_eV)
            eta2_meV = _weighted_distance(raw_errors, 0.5 * (log_fd0 + log_fd1))

        abs_err = np.abs(errors) if errors else np.array([])
        error_records.sort(key=lambda t: t[0], reverse=True)
        worst_states = [
            {
                "k_index": int(r[1]),
                "k_frac": [round(float(x), 6) for x in r[2]],
                "ref_eV": round(r[3], 6),
                "wann_eV": round(r[4], 6),
                "err_meV": round(r[5], 3),
            }
            for r in error_records[:5]
        ]
        worst_ghosts = [
            {
                "k_index": int(g[0]),
                "k_frac": [round(float(x), 6) for x in g[1]],
                "wann_eV": round(g[2], 6),
            }
            for g in ghost_records[:5]
        ]
        pcts = (
            {
                "p50": round(float(np.percentile(abs_err, 50)), 3),
                "p90": round(float(np.percentile(abs_err, 90)), 3),
                "p95": round(float(np.percentile(abs_err, 95)), 3),
                "p99": round(float(np.percentile(abs_err, 99)), 3),
            }
            if len(abs_err) > 0
            else None
        )

        spurious = int(ghosts if has_win else index_ghosts)
        summary = _match_summary(errors, n_ref, n_wann)

        sp_mean = sp_max = om_tot = om_i = om_tilde = None
        if spread_stats is not None:
            sp_mean = spread_stats.get("spread_mean")
            sp_max = spread_stats.get("spread_max")
            om_tot = spread_stats.get("omega_total")
            om_i = spread_stats.get("omega_i")
            om_tilde = spread_stats.get("omega_tilde")

        return {
            **summary,
            "evaluation_set": evaluation_set,
            "holdout_rmse": raw_rmse if evaluation_set == "holdout" else None,
            "raw_rmse": raw_rmse,
            "unweighted_rmse": raw_rmse,
            "weighted_rmse": weighted_rmse,
            "weighting": self.cfg.weighting,
            "eta2_meV": eta2_meV,
            "eta_reference": self.cfg.eta_reference,
            "eta_reference_eV": eta_ref,
            "nu_eV": self.cfg.nu_eV,
            "tau_eV": self.cfg.tau_eV,
            "sigma_eV": self.cfg.sigma_eV,
            "energy_weights": self.cfg.energy_weights,
            "max_match_delta_meV": self.cfg.max_match_delta_meV,
            "max_error": raw_max,
            "match_sensitivity": {str(int(t) if float(t).is_integer() else t): _match_summary(v, n_ref, n_wann) for t, v in sweep.items()},
            "spurious_count": spurious,
            "spurious_ratio": float(spurious / n_wann) if n_wann > 0 else None,
            "validation_points": len(points),
            "matched_targets": len(errors),
            "unmatched_targets": missing,
            "target_rms_meV": raw_rmse if missing == 0 else None,
            "target_max_meV": raw_max if missing == 0 else None,
            "error_percentiles_meV": pcts,
            "worst_target_states": worst_states,
            "worst_ghost_states": worst_ghosts,
            "ef2_rms_meV": float(np.sqrt(np.mean(np.square(ef2_errors)))) if ef2_errors else None,
            "ef2_max_meV": float(np.max(np.abs(ef2_errors))) if ef2_errors else None,
            "ef2_matched_targets": len(ef2_errors) if (ref_ef2 is not None and ef2_note is None) else None,
            "ef2_note": ef2_note,
            "ref_band_gap_eV": round(ref_gap, 6) if ref_gap is not None else None,
            "wann_band_gap_eV": round(wann_gap, 6) if wann_gap is not None else None,
            "band_gap_error_meV": round(gap_err_meV, 4) if gap_err_meV is not None else None,
            "band_gap_note": gap_note,
            "unmatched_inside_target_span": int(index_ghosts) if not has_win else None,
            "excess_window_states": int(ghosts) if has_win else None,
            "boundary_crossing_states": int(boundary_crossings) if has_win else None,
            "ghosts_total": spurious,
            "spread_mean": sp_mean,
            "spread_max": sp_max,
            "omega_total": om_tot,
            "omega_i": om_i,
            "omega_tilde": om_tilde,
            "hr_realspace_decay": decay,
            "edge_to_origin_ratio": decay["edge_to_origin_ratio"],
            "orbital_character_overlap_error": orbital_char_err,
            "trs_audit": trs_audit,
            "hr_roundtrip_max_diff_eV": hr_roundtrip_max_diff_eV,
            "position_operator_quality": position_operator_quality,
        }


def _eval_E_vel_batch(k_fracs: np.ndarray, R: np.ndarray, deg: np.ndarray, H: np.ndarray, A_rows: np.ndarray, chunk: int = 1024):
    model = WannierModel(
        num_wann=H.shape[1],
        lattice=A_rows.T,
        rlat=2.0 * np.pi * np.linalg.inv(A_rows.T).T,
        R=R,
        deg=deg,
        H_R=H,
    )
    return WannierInterpolator(model).eval_E_vel_batch(k_fracs, chunk=chunk)


def effective_mass_at(
    k0_frac: np.ndarray,
    band_idx: int,
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    B_rows: np.ndarray,
    dk_cart: float = 0.01,
    dims: tuple[int, ...] = (0, 1, 2),
) -> list[Optional[float]]:
    """Return signed principal effective masses m*/m0 sorted by |m*/m0|."""
    A_col = 2.0 * np.pi * np.linalg.inv(B_rows)
    model = WannierModel(
        num_wann=H.shape[1],
        lattice=A_col,
        rlat=B_rows.T,
        R=R,
        deg=deg,
        H_R=H,
    )
    info = WannierInterpolator(model).effective_mass_tensor(k0_frac, band_idx, dims=dims, dk_cart=dk_cart)
    return info["m_over_m0"]


def kubo_berry_z(
    k_frac: np.ndarray,
    n_occ: int,
    A_rows: np.ndarray,
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    pos: Optional[np.ndarray] = None,
    *,
    alpha: int = 0,
    beta: int = 1,
    position_operator_mode: Optional[str] = None,
) -> tuple[Optional[float], float]:
    A_col = A_rows.T
    B_col = 2.0 * np.pi * np.linalg.inv(A_col).T
    pos_use = pos
    mode = position_operator_mode
    if pos_use is not None and float(np.max(np.abs(pos_use))) <= 1e-14 and mode != "tight_binding_diagonal_or_tb_only":
        pos_use = None
        mode = "missing"
    elif mode is None:
        mode = "exact_continuum_ao" if pos_use is not None else "missing"
    model = WannierModel(
        num_wann=H.shape[1],
        lattice=A_col,
        rlat=B_col,
        R=R,
        deg=deg,
        H_R=H,
        r_R=pos_use,
        position_operator_mode=mode,
    )
    bc = WannierInterpolator(model).berry_curvature(k_frac, n_occ, alpha=alpha, beta=beta)
    return (None if pos_use is None else bc["omega_total"]), bc["omega_dd"]


def fhs_chern_2d(
    nk: int,
    n_occ: int,
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    *,
    plane_axes: tuple[int, int] = (0, 1),
) -> float:
    lat = np.eye(3, dtype=np.float64)
    model = WannierModel(num_wann=H.shape[1], lattice=lat, rlat=2.0 * np.pi * lat, R=R, deg=deg, H_R=H)
    return float(WannierInterpolator(model).fhs_chern_2d(nk, n_occ, plane_axes=plane_axes, check_convergence=False)["chern"])


def wilson_loop_z2_2d(
    nk1: int,
    nk2: int,
    n_occ: int,
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    *,
    plane_axes: tuple[int, int] = (0, 1),
    require_trs: bool = False,
) -> Optional[int]:
    lat = np.eye(3, dtype=np.float64)
    model = WannierModel(num_wann=H.shape[1], lattice=lat, rlat=2.0 * np.pi * lat, R=R, deg=deg, H_R=H)
    res = WannierInterpolator(model).wilson_loop_z2_2d(
        nk1, nk2, n_occ, plane_axes=plane_axes, require_trs=require_trs, check_convergence=False
    )
    return res["z2"]


def _pos_operator_quality(model: WannierModel) -> str:
    if model.r_R is None or model.position_operator_mode == "missing":
        return "missing_operators"
    if model.position_operator_mode == "finite_diff_fallback":
        return "approximate"
    return "computed"


def _is_hexagonal_2d(lattice_cols: np.ndarray, ax1: int, ax2: int) -> tuple[bool, float]:
    a1 = lattice_cols[:, ax1]
    a2 = lattice_cols[:, ax2]
    n1 = float(np.linalg.norm(a1))
    n2 = float(np.linalg.norm(a2))
    if n1 < 1e-12 or n2 < 1e-12:
        return False, 0.0
    cos_t = float(np.dot(a1, a2) / (n1 * n2))
    is_hex = (abs(n1 - n2) / max(n1, n2) < 1e-2) and (abs(abs(cos_t) - 0.5) < 1e-2)
    return is_hex, cos_t


def _sample_bz_grid(per_axes: tuple[int, ...], kgrid: Optional[int]) -> tuple[np.ndarray, int]:
    ndim = len(per_axes)
    if ndim == 0:
        return np.zeros((1, 3), dtype=np.float64), 1
    if ndim == 1:
        nk = kgrid or 120
        g = np.linspace(0.0, 1.0, nk, endpoint=False)
        kfs = np.zeros((nk, 3), dtype=np.float64)
        kfs[:, per_axes[0]] = g
        return kfs, nk
    if ndim == 2:
        nk = kgrid or 36
        g = np.linspace(0.0, 1.0, nk, endpoint=False)
        gx, gy = np.meshgrid(g, g, indexing="ij")
        kfs = np.zeros((gx.size, 3), dtype=np.float64)
        kfs[:, per_axes[0]] = gx.ravel()
        kfs[:, per_axes[1]] = gy.ravel()
        return kfs, nk
    nk = kgrid or 16
    g = np.linspace(0.0, 1.0, nk, endpoint=False)
    gx, gy, gz = np.meshgrid(g, g, g, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]), nk


def _isolate_ef_manifold(E: np.ndarray, ef: float) -> Optional[tuple[int, int]]:
    """Find connected band manifold around Ef separated by energy gaps from other bands."""
    nw = E.shape[1]
    med = np.median(E, axis=0)
    ib = int(np.sum(med <= ef))
    lo = max(0, ib - 1)
    hi = min(nw, ib + 1)
    if lo >= hi:
        return None
    while lo > 0 and float(np.min(E[:, lo]) - np.max(E[:, lo - 1])) <= 0.02:
        lo -= 1
    while hi < nw and float(np.min(E[:, hi]) - np.max(E[:, hi - 1])) <= 0.02:
        hi += 1
    return lo, hi


def _compute_nc_spin_moment(
    interp: WannierInterpolator,
    per_axes: tuple[int, ...],
    ef: float,
    kgrid: Optional[int],
) -> dict[str, Any]:
    """Compute <2 S> (in mu_B/cell) over occupied states when spin_R is present."""
    model = interp.model
    if model.spin_R is None:
        cached = model.provenance.get("report_spin_moment_vector_muB")
        st = PropertyStatus(
            execution="computed" if cached is not None else "unsupported",
            integration="unsupported",
            operator_quality="missing_operators",
            reference_validation="unsupported",
            notes=["spin_R operator is missing; cannot compute spin moment from Wannier spin matrices"],
        )
        out: dict[str, Any] = {"status": st.to_dict()}
        if isinstance(cached, dict):
            out["report_cached_muB"] = cached
        return out

    def _eval_moment(nk_dens: int) -> np.ndarray:
        kfs, _ = _sample_bz_grid(per_axes, nk_dens)
        E, C = interp.solve_k(kfs, return_vectors=True)
        Sk = interp.bloch_spin(kfs)  # (nk, 3, nw, nw)
        # Occ weights (Fermi step at Ef)
        occ = (E <= ef).astype(np.float64)
        # m_alpha = 2 * <S_alpha> = 2 * mean_k sum_n f_{nk} Re(C_{nk}^H S_alpha(k) C_{nk})
        m_vec = np.zeros(3, dtype=np.float64)
        for ax in range(3):
            exp_val = np.real(np.einsum("kin,kij,kjn->kn", C.conj(), Sk[:, ax], C))
            m_vec[ax] = 2.0 * float(np.mean(np.sum(occ * exp_val, axis=1)))
        return m_vec

    nk1 = kgrid or (48 if len(per_axes) == 1 else (16 if len(per_axes) == 2 else 8))
    nk2 = max(nk1 + 4, int(np.ceil(1.5 * nk1))) if len(per_axes) > 0 else 1
    m1 = _eval_moment(nk1)
    m2 = _eval_moment(nk2) if len(per_axes) > 0 else m1
    diff = float(np.linalg.norm(m2 - m1))
    conv = diff < 0.02
    op_q = "approximate" if model.spin_operator_mode in ("collinear_diagonal", "approx_spin_channel") else "computed"
    st = PropertyStatus(
        execution="computed",
        integration="converged" if conv else "not_converged",
        operator_quality=op_q,
        reference_validation="unsupported",
        notes=[f"spin_operator_mode={model.spin_operator_mode}", f"mesh_diff_muB={diff:.4e}"],
    )
    return {
        "mx_muB": round(float(m2[0]), 5),
        "my_muB": round(float(m2[1]), 5),
        "mz_muB": round(float(m2[2]), 5),
        "magnitude_muB": round(float(np.linalg.norm(m2)), 5),
        "mesh_diff_muB": round(diff, 6),
        "converged": conv,
        "status": st.to_dict(),
    }


def run_physics_check(
    out_dir: str | Path,
    *,
    spin_down_dir: Optional[str | Path] = None,
    kgrid: Optional[int] = None,
    fermi_energy_eV: Optional[float] = None,
) -> dict[str, Any]:
    """Canonical downstream condensed-matter physics checker for AutoWannier/Wannier90 models."""
    out_p = Path(out_dir)
    model = WannierModel.from_wannier_dir(out_p, fermi_energy_eV=fermi_energy_eV)
    if model.fermi_energy_eV is None:
        raise AWError(
            ERR_INPUT_INVALID,
            f"Missing fermi_energy_eV in {out_p} (report.json/reference.json absent or omit Fermi energy; pass --fermi-energy)",
        )
    ef = float(model.fermi_energy_eV)
    interp = WannierInterpolator(model)
    per_axes = model.periodic_axis_indices
    ndim = model.dimension
    nw = model.num_wann
    spin_mode = model.spin_mode
    is_soc = spin_mode == SpinMode.NONCOLLINEAR
    is_nc_mag = spin_mode == SpinMode.NONCOLLINEAR_MAGNETIC
    is_collinear = spin_mode == SpinMode.COLLINEAR

    decay = model.audit_hr_decay()
    section_statuses: list[PropertyStatus] = []

    hr_conv_ok = decay["edge_to_origin_ratio"] < 0.1
    hr_status = PropertyStatus(
        execution="computed",
        integration="converged" if hr_conv_ok else "not_converged",
        operator_quality="computed",
        reference_validation="unsupported",
        notes=([] if hr_conv_ok else [f"H(R) edge_to_origin_ratio={decay['edge_to_origin_ratio']} >= 0.1"]),
    )
    section_statuses.append(hr_status)

    res: dict[str, Any] = {
        "model_dir": str(out_p.resolve()),
        "num_wann": nw,
        "dimension": ndim,
        "periodic_axes": list(per_axes),
        "spin_mode": spin_mode.value,
        "fermi_energy_eV": ef,
        "position_operator": model.position_operator_mode,
        "position_operator_mode": model.position_operator_mode,
        "spin_operator_mode": model.spin_operator_mode,
        "hr_realspace_decay": {**decay, "status": hr_status.to_dict()},
    }

    if is_soc:
        trs_info = interp.check_trs(n_samples=64, tol_eV=1e-4)
        trs_meV = trs_info["trs_max_diff_eV"] * 1000.0
        trs_status = PropertyStatus(
            execution="computed",
            integration="converged" if trs_info["trs_ok"] else "not_converged",
            operator_quality="computed",
            reference_validation="unsupported",
            notes=([] if trs_info["trs_ok"] else [f"TRS violation max |E(k)-E(-k)|={trs_meV:.3f} meV"]),
        )
        section_statuses.append(trs_status)
        res["trs_audit"] = {
            "offgrid_k_minus_k_max_diff_meV": float(f"{trs_meV:.3e}"),
            "trs_ok": trs_info["trs_ok"],
            "trs_optimization_constrained": model.provenance.get("trs_optimization_constrained"),
            "trs_subspace_defect": model.provenance.get("trs_subspace_defect"),
            "status": trs_status.to_dict(),
        }

    if is_nc_mag:
        nc_res = _compute_nc_spin_moment(interp, per_axes, ef, kgrid)
        res["noncollinear_magnet"] = nc_res
        section_statuses.append(PropertyStatus(**nc_res["status"]))

    kfs, nk_used = _sample_bz_grid(per_axes, kgrid)
    E = interp.solve_k(kfs, return_vectors=False)
    occ_k = np.sum(E <= ef, axis=1)
    n_occ_min, n_occ_max = int(np.min(occ_k)), int(np.max(occ_k))
    is_gapped = (n_occ_min == n_occ_max) and (0 < n_occ_min < nw)
    is_valence_only = (n_occ_min == n_occ_max) and (n_occ_min == nw)
    is_conduction_only = (n_occ_min == n_occ_max) and (n_occ_min == 0)

    if ndim == 0:
        # 0D molecule or Gamma-only tight-binding model
        e0 = E[0]
        v_below = e0[e0 <= ef]
        c_above = e0[e0 > ef]
        homo = float(np.max(v_below)) if len(v_below) else None
        lumo = float(np.min(c_above)) if len(c_above) else None
        gap0 = float(lumo - homo) if (homo is not None and lumo is not None) else None
        st0 = PropertyStatus(execution="computed", integration="unsupported", operator_quality="computed", reference_validation="unsupported")
        section_statuses.append(st0)
        res["electronic_phase"] = "zero_dimensional_or_gamma_only"
        res["zero_dim"] = {
            "n_occ_in_model": int(len(v_below)),
            "homo_eV": round(homo, 6) if homo is not None else None,
            "lumo_eV": round(lumo, 6) if lumo is not None else None,
            "homo_lumo_gap_eV": round(gap0, 6) if gap0 is not None else None,
            "status": st0.to_dict(),
        }
    elif is_gapped:
        n_occ = n_occ_min
        vbm = float(np.max(E[:, n_occ - 1]))
        cbm = float(np.min(E[:, n_occ]))
        gap = cbm - vbm
        iv = int(np.argmax(E[:, n_occ - 1]))
        ic = int(np.argmin(E[:, n_occ]))
        kv, kc = kfs[iv], kfs[ic]
        e_kc = interp.solve_k(kc[None, :], return_vectors=False)[0]
        is_direct = bool((float(e_kc[n_occ] - e_kc[n_occ - 1]) - gap) < 0.005)

        me_info = interp.effective_mass_tensor(kc, n_occ, dims=per_axes)
        mh_info = interp.effective_mass_tensor(kv, n_occ - 1, dims=per_axes)
        em_conv = me_info["converged"] and mh_info["converged"]
        semi_st = PropertyStatus(
            execution="computed",
            integration="converged" if em_conv else "not_converged",
            operator_quality="computed",
            reference_validation="unsupported",
            notes=([] if em_conv else [f"effective mass step_rel_diff e={me_info['step_rel_diff']}, h={mh_info['step_rel_diff']}"]),
        )
        section_statuses.append(semi_st)

        res["electronic_phase"] = "insulator_or_semiconductor"
        res["semiconductor"] = {
            "n_occ_in_model": n_occ,
            "gap_eV": round(gap, 4),
            "direct": is_direct,
            "vbm_kfrac": [round(float(x), 4) for x in kv],
            "cbm_kfrac": [round(float(x), 4) for x in kc],
            "m_e_over_m0": me_info["m_over_m0"],
            "m_h_over_m0": mh_info["m_over_m0"],
            "effective_mass_tensor_e": me_info,
            "effective_mass_tensor_h": mh_info,
            "status": semi_st.to_dict(),
        }

        if ndim == 2:
            ax1, ax2 = per_axes
            # Determine Berry curvature Cartesian component (perpendicular to the 2D plane)
            ax3 = ({0, 1, 2} - {ax1, ax2}).pop()
            is_hex, cos_t = _is_hexagonal_2d(model.lattice, ax1, ax2)

            def _pt(u: float, v: float) -> np.ndarray:
                q = np.zeros(3, dtype=np.float64)
                q[ax1] = u
                q[ax2] = v
                return q

            if is_hex:
                cands = [_pt(1.0 / 3.0, 1.0 / 3.0), _pt(1.0 / 3.0, -1.0 / 3.0)]
            else:
                # Pick highest |Omega_dd| on a quick sample or high-symmetry points
                cands = [_pt(0.25, 0.25), _pt(0.5, 0.0), _pt(0.0, 0.5), kv]

            best_k = cands[0]
            best_bc = interp.berry_curvature(best_k, n_occ, alpha=ax1, beta=ax2)
            for ck in cands[1:]:
                bc_c = interp.berry_curvature(ck, n_occ, alpha=ax1, beta=ax2)
                if abs(bc_c["omega_dd"]) > abs(best_bc["omega_dd"]):
                    best_k = ck
                    best_bc = bc_c

            bc_minus = interp.berry_curvature(-best_k, n_occ, alpha=ax1, beta=ax2)
            trs_anti_err = abs(
                (best_bc["omega_total"] if best_bc["omega_total"] is not None else best_bc["omega_dd"])
                + (bc_minus["omega_total"] if bc_minus["omega_total"] is not None else bc_minus["omega_dd"])
            )
            chern_info = interp.fhs_chern_2d(max(24, kgrid or 24), n_occ, plane_axes=(ax1, ax2), check_convergence=True)
            pos_qual = _pos_operator_quality(model)
            berry_st = PropertyStatus(
                execution="computed",
                integration="converged" if chern_info["converged"] else "not_converged",
                operator_quality=pos_qual,
                reference_validation="unsupported",
                notes=(
                    [f"position_operator_mode={model.position_operator_mode}"]
                    + ([] if chern_info["converged"] else [f"FHS Chern non-converged (diff={chern_info['mesh_diff']:.2e}, gap={chern_info['min_direct_gap_eV']:.3e})"])
                ),
            )
            section_statuses.append(berry_st)
            res["berry_2d"] = {
                "plane_axes": [ax1, ax2],
                "normal_axis": ax3,
                "K_frac": [round(float(x), 4) for x in best_k],
                "Omega_z_K_full_TB_A2": round(best_bc["omega_total"], 4) if model.r_R is not None else None,
                "Omega_z_K_dH_only_A2": round(best_bc["omega_dd"], 4),
                "breakdown": best_bc,
                "TRS_antisymmetry_err_A2": float(f"{trs_anti_err:.2e}"),
                "total_Chern": round(chern_info["chern"], 6),
                "chern_convergence": chern_info,
                "status": berry_st.to_dict(),
            }
            if is_soc:
                trims = generate_trims(model.periodic_axes)
                Et = interp.solve_k(trims, return_vectors=False)
                kram = float(np.max(np.abs(Et[:, 1::2] - Et[:, 0::2])) * 1000.0) if nw >= 2 else 0.0
                Ek = interp.solve_k(best_k[None, :], return_vectors=False)[0]
                vbm_spl = float((Ek[n_occ - 1] - Ek[n_occ - 2]) * 1000.0) if n_occ >= 2 else 0.0
                wl_res = interp.wilson_loop_z2_2d(24, 25, n_occ, plane_axes=(ax1, ax2), require_trs=True, check_convergence=True)
                soc_conv = wl_res["converged"] and (kram <= 1.0)
                soc_st = PropertyStatus(
                    execution="computed" if wl_res["z2"] is not None else "failed",
                    integration="converged" if soc_conv else "not_converged",
                    operator_quality="computed",
                    reference_validation="unsupported",
                    notes=([] if wl_res["trs_ok"] else [wl_res.get("reason", "TRS check failed")]),
                )
                section_statuses.append(soc_st)
                res["soc_2d"] = {
                    "plane_axes": [ax1, ax2],
                    "Kramers_max_splitting_TRIMs_meV": round(kram, 4),
                    "VBM_SOC_splitting_K_meV": round(vbm_spl, 2),
                    "Z2_invariant": wl_res["z2"],
                    "z2_diagnostics": {k: v for k, v in wl_res.items() if k != "wcc"},
                    "status": soc_st.to_dict(),
                }
        elif ndim == 3 and is_soc:
            trims = generate_trims(model.periodic_axes)
            Et = interp.solve_k(trims, return_vectors=False)
            kram = float(np.max(np.abs(Et[:, 1::2] - Et[:, 0::2])) * 1000.0) if nw >= 2 else 0.0
            z2_3d = interp.z2_3d_invariants(18, 19, n_occ)
            soc3_st = PropertyStatus(
                execution="computed" if z2_3d["nu"] is not None else "failed",
                integration="converged" if (z2_3d["converged"] and kram <= 1.0) else "not_converged",
                operator_quality="computed",
                reference_validation="unsupported",
            )
            section_statuses.append(soc3_st)
            res["soc_3d"] = {
                "Kramers_max_splitting_TRIMs_meV": round(kram, 4),
                **z2_3d,
                "status": soc3_st.to_dict(),
            }
    elif is_valence_only:
        vbm = float(np.max(E[:, nw - 1]))
        iv = int(np.argmax(E[:, nw - 1]))
        kv = kfs[iv]
        mh_info = interp.effective_mass_tensor(kv, nw - 1, dims=per_axes)
        val_st = PropertyStatus(
            execution="computed",
            integration="converged" if mh_info["converged"] else "not_converged",
            operator_quality="computed",
            reference_validation="unsupported",
        )
        section_statuses.append(val_st)
        res["electronic_phase"] = "valence_only_model"
        res["valence_only"] = {
            "n_occ_in_model": nw,
            "vbm_eV": round(vbm, 4),
            "vbm_below_ef_eV": round(ef - vbm, 4),
            "vbm_kfrac": [round(float(x), 4) for x in kv],
            "m_h_over_m0": mh_info["m_over_m0"],
            "effective_mass_tensor_h": mh_info,
            "status": val_st.to_dict(),
        }
        if is_soc and ndim >= 1 and nw >= 2 and nw % 2 == 0:
            trims = generate_trims(model.periodic_axes)
            Et = interp.solve_k(trims, return_vectors=False)
            kram = float(np.max(np.abs(Et[:, 1::2] - Et[:, 0::2])) * 1000.0)
            soc_st = PropertyStatus(
                execution="computed",
                integration="converged" if kram <= 1.0 else "not_converged",
                operator_quality="computed",
                reference_validation="unsupported",
            )
            section_statuses.append(soc_st)
            res["soc_2d" if ndim == 2 else "soc_trims"] = {
                "Kramers_max_splitting_TRIMs_meV": round(kram, 4),
                "status": soc_st.to_dict(),
            }
    elif is_conduction_only:
        cbm = float(np.min(E[:, 0]))
        ic = int(np.argmin(E[:, 0]))
        kc = kfs[ic]
        me_info = interp.effective_mass_tensor(kc, 0, dims=per_axes)
        con_st = PropertyStatus(
            execution="computed",
            integration="converged" if me_info["converged"] else "not_converged",
            operator_quality="computed",
            reference_validation="unsupported",
        )
        section_statuses.append(con_st)
        res["electronic_phase"] = "conduction_only_model"
        res["conduction_only"] = {
            "n_occ_in_model": 0,
            "cbm_eV": round(cbm, 4),
            "cbm_above_ef_eV": round(cbm - ef, 4),
            "cbm_kfrac": [round(float(x), 4) for x in kc],
            "m_e_over_m0": me_info["m_over_m0"],
            "effective_mass_tensor_e": me_info,
            "status": con_st.to_dict(),
        }
    else:
        # Check whether this is a genuine narrow moire flat-band system vs dispersive metal
        is_moire_flat = False
        moire_bw_meV = None
        moire_range = None
        a_norms = [float(np.linalg.norm(model.lattice[:, i])) for i in range(3)]
        if ndim == 2 and max(a_norms[per_axes[0]], a_norms[per_axes[1]]) > 20.0:
            mani = _isolate_ef_manifold(E, ef)
            if mani is not None:
                lo_i, hi_i = mani
                Ef_bands = E[:, lo_i:hi_i] - ef
                bw = float(np.max(Ef_bands) - np.min(Ef_bands))
                if bw < 0.25 and (hi_i - lo_i) < nw:
                    is_moire_flat = True
                    moire_bw_meV = bw * 1000.0
                    moire_range = [round(float(np.min(Ef_bands) * 1000.0), 2), round(float(np.max(Ef_bands) * 1000.0), 2)]
                elif bw < 0.25 and model.provenance.get("report_present"):
                    # Small isolated flat-band model on >20 A supercell
                    is_moire_flat = True
                    moire_bw_meV = bw * 1000.0
                    moire_range = [round(float(np.min(Ef_bands) * 1000.0), 2), round(float(np.max(Ef_bands) * 1000.0), 2)]

        if is_moire_flat and moire_bw_meV is not None:
            m_st = PropertyStatus(execution="computed", integration="approximate", operator_quality="computed", reference_validation="unsupported")
            section_statuses.append(m_st)
            res["electronic_phase"] = "moire_flat_band"
            res["moire"] = {
                "moire_lattice_A": round(max(a_norms[per_axes[0]], a_norms[per_axes[1]]), 2),
                "flat_band_width_meV": round(moire_bw_meV, 2),
                "flat_band_range_meV": moire_range,
                "status": m_st.to_dict(),
            }
        else:
            # Metal: Monte Carlo BZ integration with 2-sample convergence check and 2D vs 3D normalization
            rng = np.random.default_rng(20261210)
            n_mc = 4000 if not kgrid else max(1000, kgrid ** max(1, min(ndim, 3)))
            kmc = np.zeros((n_mc, 3), dtype=np.float64)
            for ax in per_axes:
                kmc[:, ax] = rng.random(n_mc)
            Em, vel = interp.eval_E_vel_batch(kmc)
            spin_fac = 1.0 if (is_soc or is_collinear or is_nc_mag) else 2.0
            sigma = 0.08
            kT = 0.04

            def _metal_eval(e_sub: np.ndarray, v_sub: np.ndarray) -> tuple[float, np.ndarray, float]:
                dos_k = np.sum(np.exp(-0.5 * ((e_sub - ef) / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi)), axis=1)
                n_ef = float(spin_fac * np.mean(dos_k))
                xf = np.clip((e_sub - ef) / kT, -50.0, 50.0)
                df = np.exp(xf) / (kT * (1.0 + np.exp(xf)) ** 2)
                # Full 3x3 velocity-squared tensor weighted by (-df/dE)
                v_outer = np.einsum("kna,knb,kn->kab", v_sub, v_sub, df)
                drude_raw = spin_fac * E2_OVER_EPS0 * np.mean(v_outer, axis=0)
                occ_avg = float(np.mean(np.sum(e_sub <= ef, axis=1)))
                return n_ef, drude_raw, occ_avg

            n_ef_half, _, _ = _metal_eval(Em[: n_mc // 2], vel[: n_mc // 2])
            N_ef, drude_raw, occ_avg = _metal_eval(Em, vel)
            mc_rel = abs(N_ef - n_ef_half) / max(abs(N_ef), 1e-6)
            mc_conv = mc_rel < 0.05

            measure = model.cell_measure
            vol = model.cell_volume
            # Sheet vs bulk normalization
            if ndim == 2:
                drude_sheet = drude_raw / measure  # eV^2 * Angstrom (independent of vacuum Lz!)
                v2_mean = float(np.mean([drude_raw[ax, ax] for ax in per_axes]))
                wp_bulk = float(np.sqrt(max(0.0, v2_mean / vol)))
                wp_sheet_coeff = float(v2_mean / measure)
            elif ndim == 1:
                drude_sheet = drude_raw / measure
                v2_mean = float(drude_raw[per_axes[0], per_axes[0]])
                wp_bulk = float(np.sqrt(max(0.0, v2_mean / vol)))
                wp_sheet_coeff = float(v2_mean / measure)
            else:
                drude_sheet = drude_raw / vol
                v2_mean = float(np.mean([drude_raw[ax, ax] for ax in per_axes]))
                wp_bulk = float(np.sqrt(max(0.0, v2_mean / vol)))
                wp_sheet_coeff = None

            notes_m = [f"normalization={'2D_sheet' if ndim == 2 else ('1D_line' if ndim == 1 else '3D_bulk')}"]
            if is_collinear and spin_down_dir is None:
                notes_m.append("single_collinear_spin_channel_only")
            if model.provenance.get("report_present") is None and spin_mode == SpinMode.SPINLESS:
                notes_m.append("spinless_assumed_no_report_json")

            m_st = PropertyStatus(
                execution="computed",
                integration="converged" if mc_conv else "not_converged",
                operator_quality="computed",
                reference_validation="unsupported",
                notes=notes_m,
            )
            section_statuses.append(m_st)
            res["electronic_phase"] = "metal"
            res["metal"] = {
                "mc_points": n_mc,
                "mc_rel_diff": round(mc_rel, 5),
                "N_Ef_states_per_eV_cell": round(N_ef, 4),
                "N_Ef_normalized": round(N_ef / measure, 6),
                "normalization_measure": "A2" if ndim == 2 else ("A" if ndim == 1 else "A3"),
                "hbar_omega_p_eV": round(wp_bulk, 4),
                "drude_tensor": np.round(drude_sheet, 6).tolist(),
                "sheet_drude_coeff_eV2_A": round(wp_sheet_coeff, 4) if wp_sheet_coeff is not None else None,
                "n_occ_in_model": round(occ_avg, 4),
                "scope": "single_spin_channel" if (is_collinear and spin_down_dir is None) else "full_model",
                "status": m_st.to_dict(),
            }

            if spin_down_dir is not None:
                dn_p = Path(spin_down_dir)
                model_dn = WannierModel.from_wannier_dir(dn_p, fermi_energy_eV=fermi_energy_eV)
                if not np.allclose(model.lattice, model_dn.lattice, atol=1e-4):
                    raise AWError(ERR_INPUT_INVALID, "Spin-up and spin-down lattices do not match")
                if model_dn.fermi_energy_eV is None or abs(model_dn.fermi_energy_eV - ef) > 1e-3:
                    raise AWError(
                        ERR_INPUT_INVALID,
                        f"Spin-up Ef ({ef}) and spin-down Ef ({model_dn.fermi_energy_eV}) mismatch",
                    )
                interp_dn = WannierInterpolator(model_dn)
                Ed, veld = interp_dn.eval_E_vel_batch(kmc)
                N_dn = float(np.mean(np.sum(np.exp(-0.5 * ((Ed - ef) / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi)), axis=1)))
                occ_up_model = float(np.mean(np.sum(Em <= ef, axis=1)))
                occ_dn_model = float(np.mean(np.sum(Ed <= ef, axis=1)))
                semi_up = model.semicore_excluded_bands
                semi_dn = model_dn.semicore_excluded_bands
                fm_notes: list[str] = []
                if semi_up is not None and semi_dn is not None:
                    occ_up_tot = occ_up_model + semi_up
                    occ_dn_tot = occ_dn_model + semi_dn
                    if semi_up != semi_dn:
                        fm_notes.append(f"unequal_semicore_excluded_bands_up={semi_up}_dn={semi_dn}")
                else:
                    occ_up_tot = occ_up_model
                    occ_dn_tot = occ_dn_model
                    if (semi_up is not None) != (semi_dn is not None):
                        fm_notes.append("partial_semicore_excluded_bands_ignored")

                xfd = np.clip((Ed - ef) / kT, -50.0, 50.0)
                dfd = np.exp(xfd) / (kT * (1.0 + np.exp(xfd)) ** 2)
                v2_up = np.mean(vel[:, :, per_axes] ** 2, axis=2)
                v2_dn = np.mean(veld[:, :, per_axes] ** 2, axis=2)
                wp_tot = float(
                    np.sqrt(max(0.0, E2_OVER_EPS0 / vol * (np.mean(np.sum(v2_up * np.exp(np.clip((Em - ef) / kT, -50.0, 50.0)) / (kT * (1.0 + np.exp(np.clip((Em - ef) / kT, -50.0, 50.0))) ** 2), axis=1)) + np.mean(np.sum(v2_dn * dfd, axis=1)))))
                )
                fm_st = PropertyStatus(
                    execution="computed",
                    integration="converged" if mc_conv else "not_converged",
                    operator_quality="computed",
                    reference_validation="unsupported",
                    notes=fm_notes,
                )
                section_statuses.append(fm_st)
                res["ferromagnet"] = {
                    "magnetic_moment_muB_per_cell": round(occ_up_tot - occ_dn_tot, 4),
                    "model_only_moment_muB": round(occ_up_model - occ_dn_model, 4),
                    "N_up_Ef_per_cell": round(N_ef, 4),
                    "N_dn_Ef_per_cell": round(N_dn, 4),
                    "spin_polarization_at_Ef": round((N_ef - N_dn) / max(N_ef + N_dn, 1e-12), 4),
                    "total_hbar_omega_p_eV": round(wp_tot, 4),
                    "status": fm_st.to_dict(),
                }

    res["summary_status"] = aggregate_status(section_statuses).to_dict()
    return res
