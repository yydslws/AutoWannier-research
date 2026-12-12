"""Multi-dimensional Evaluator (spectral, completeness, localization, symmetry/orbital fidelity) and downstream physics checks."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .ir import EvaluationConfig
from .wannier.export import eval_hr_bloch, read_wannier_hr, read_wannier_tb

HBAR2_OVER_M0 = 7.619964231073853  # eV * Angstrom^2
E2_OVER_EPS0 = 180.95128169876497  # eV * Angstrom


def match_states(delta: np.ndarray, limit_meV: Optional[float]) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one state matching maximizing valid pair count (within limit_meV), then minimizing squared error."""
    cost = np.abs(delta)
    if cost.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    if limit_meV is None:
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
    nk = len(k_fracs)
    nw = H.shape[1]
    E_out = np.empty((nk, nw), dtype=np.float64)
    vel_out = np.empty((nk, nw, 3), dtype=np.float64)
    R_cart = R @ A_rows
    for s in range(0, nk, chunk):
        kf = k_fracs[s : s + chunk]
        phases = np.exp(2j * np.pi * (kf @ R.T)) / deg[None, :]
        Hk = np.tensordot(phases, H, axes=([1], [0]))
        Hk = 0.5 * (Hk + np.swapaxes(Hk.conj(), -1, -2))
        E, V = np.linalg.eigh(Hk)
        E_out[s : s + chunk] = E
        for alpha in range(3):
            p_a = phases * (1j * R_cart[:, alpha])[None, :]
            dHa = np.tensordot(p_a, H, axes=([1], [0]))
            dHa = 0.5 * (dHa + np.swapaxes(dHa.conj(), -1, -2))
            tmp = np.einsum("kij,kjn->kin", dHa, V)
            vel_out[s : s + chunk, :, alpha] = np.real(np.einsum("kin,kin->kn", V.conj(), tmp))
    return E_out, vel_out


def effective_mass_at(k0_frac: np.ndarray, band_idx: int, R: np.ndarray, deg: np.ndarray, H: np.ndarray, B_rows: np.ndarray, dk_cart: float = 0.01, dims: tuple[int, ...] = (0, 1, 2)):
    B_inv = np.linalg.inv(B_rows)

    def energy_at(dk_c: np.ndarray) -> float:
        kf = k0_frac + dk_c @ B_inv
        return float(eval_hr_bloch(R, deg, H, kf[None, :])[0, band_idx])

    e0 = energy_at(np.zeros(3))
    nd = len(dims)
    hess = np.zeros((nd, nd), dtype=np.float64)
    for i, a in enumerate(dims):
        da = np.zeros(3)
        da[a] = dk_cart
        hess[i, i] = (energy_at(da) - 2.0 * e0 + energy_at(-da)) / (dk_cart ** 2)
        for j in range(i + 1, nd):
            b = dims[j]
            db = np.zeros(3)
            db[b] = dk_cart
            hij = (energy_at(da + db) - energy_at(da - db) - energy_at(-da + db) + energy_at(-da - db)) / (4.0 * dk_cart ** 2)
            hess[i, j] = hess[j, i] = hij
    curv = np.linalg.eigvalsh(hess)
    return sorted(
        [round(float(abs(HBAR2_OVER_M0 / c)), 4) if abs(c) > 1e-6 else None for c in curv],
        key=lambda x: float("inf") if x is None else x,
    )


def kubo_berry_z(k_frac: np.ndarray, n_occ: int, A_rows: np.ndarray, R: np.ndarray, deg: np.ndarray, H: np.ndarray, pos: Optional[np.ndarray] = None):
    ph = np.exp(2j * np.pi * (R @ k_frac)) / deg
    R_cart = R @ A_rows
    Hk = np.tensordot(ph, H, axes=(0, 0))
    Hk = 0.5 * (Hk + Hk.conj().T)
    E, U = np.linalg.eigh(Hk)
    dH_H = []
    for a in range(2):
        dHa = np.tensordot(ph * (1j * R_cart[:, a]), H, axes=(0, 0))
        dHa = 0.5 * (dHa + dHa.conj().T)
        dH_H.append(U.conj().T @ dHa @ U)
    D = [np.zeros_like(Hk) for _ in range(2)]
    for a in range(2):
        for n in range(n_occ):
            for m in range(n_occ, len(E)):
                de = E[n] - E[m]
                if abs(de) > 1e-7:
                    D[a][m, n] = dH_H[a][m, n] / de
                    D[a][n, m] = -np.conj(D[a][m, n])
    om_dd = float(-2.0 * np.imag(np.sum(D[0][:n_occ, n_occ:] * D[1][n_occ:, :n_occ].T)))
    if pos is None:
        return om_dd, om_dd
    AW = [0.5 * (np.tensordot(ph, pos[:, a], axes=(0, 0)) + np.tensordot(ph, pos[:, a], axes=(0, 0)).conj().T) for a in range(2)]
    dxy = np.tensordot(ph * (1j * R_cart[:, 0]), pos[:, 1], axes=(0, 0))
    dyx = np.tensordot(ph * (1j * R_cart[:, 1]), pos[:, 0], axes=(0, 0))
    OmW = 0.5 * ((dxy - dyx) + (dxy - dyx).conj().T)
    Abar = [U.conj().T @ AW[a] @ U for a in range(2)]
    Ombar = U.conj().T @ OmW @ U
    om_bar = float(np.real(np.trace(Ombar[:n_occ, :n_occ])))
    om_da = float(-2.0 * np.real(np.sum(Abar[0][:n_occ, n_occ:] * D[1][n_occ:, :n_occ].T + D[0][:n_occ, n_occ:] * Abar[1][n_occ:, :n_occ].T)))
    return float(om_bar + om_da + om_dd), om_dd


def fhs_chern_2d(nk: int, n_occ: int, R: np.ndarray, deg: np.ndarray, H: np.ndarray) -> float:
    u_grid = np.empty((nk, nk, H.shape[1], n_occ), dtype=np.complex128)
    for ix in range(nk):
        kfs = np.column_stack([np.full(nk, ix / nk), np.arange(nk) / nk, np.zeros(nk)])
        _, V = eval_hr_bloch(R, deg, H, kfs, return_vectors=True)
        u_grid[ix] = V[:, :, :n_occ]
    tot = 0.0
    for ix in range(nk):
        ix1 = (ix + 1) % nk
        for iy in range(nk):
            iy1 = (iy + 1) % nk
            U1 = np.linalg.det(u_grid[ix, iy].conj().T @ u_grid[ix1, iy])
            U2 = np.linalg.det(u_grid[ix1, iy].conj().T @ u_grid[ix1, iy1])
            U3 = np.linalg.det(u_grid[ix1, iy1].conj().T @ u_grid[ix, iy1])
            U4 = np.linalg.det(u_grid[ix, iy1].conj().T @ u_grid[ix, iy])
            tot += float(np.angle(U1 * U2 * U3 * U4))
    return float(tot / (2.0 * np.pi))


def wilson_loop_z2_2d(nk1: int, nk2: int, n_occ: int, R: np.ndarray, deg: np.ndarray, H: np.ndarray) -> int:
    k2s = np.linspace(0.0, 0.5, nk2)
    wcc = np.zeros((nk2, n_occ), dtype=np.float64)
    for j, k2 in enumerate(k2s):
        kfs = np.column_stack([np.arange(nk1) / nk1, np.full(nk1, k2), np.zeros(nk1)])
        _, V = eval_hr_bloch(R, deg, H, kfs, return_vectors=True)
        U_occ = V[:, :, :n_occ]
        W = np.eye(n_occ, dtype=np.complex128)
        for i in range(nk1):
            M = U_occ[i].conj().T @ U_occ[(i + 1) % nk1]
            u, _, vh = np.linalg.svd(M)
            W = W @ (u @ vh)
        wcc[j] = np.sort(np.angle(np.linalg.eigvals(W)) / (2.0 * np.pi))
    z2 = 0
    for j in range(nk2 - 1):
        th, th2 = wcc[j], wcc[j + 1]
        g1 = np.diff(np.append(th, th[0] + 1.0))
        ig1 = int(np.argmax(g1))
        m1 = th[ig1] + 0.5 * g1[ig1]
        m1 -= 1.0 if m1 >= 0.5 else 0.0
        g2 = np.diff(np.append(th2, th2[0] + 1.0))
        ig2 = int(np.argmax(g2))
        m2 = th2[ig2] + 0.5 * g2[ig2]
        m2 -= 1.0 if m2 >= 0.5 else 0.0
        d = (m2 - m1 + 0.5) % 1.0 - 0.5
        if d > 0:
            z2 += sum(1 for x in th2 if 0 < ((x - m1) % 1.0) < d)
        else:
            z2 += sum(1 for x in th2 if 0 < ((m1 - x) % 1.0) < (-d))
    return int(z2 % 2)


def run_physics_check(
    out_dir: str | Path,
    *,
    spin_down_dir: Optional[str | Path] = None,
    kgrid: Optional[int] = None,
) -> dict[str, Any]:
    """Compute downstream condensed-matter physics observables from a Wannier output directory."""
    out_p = Path(out_dir)
    rep_p = out_p / "report.json"
    tb_p = out_p / "wannier90_tb.dat"
    if not tb_p.is_file():
        raise FileNotFoundError(f"Missing wannier90_tb.dat in {out_p}")
    rep = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.is_file() else {}
    A_rows, B_rows, vol, nw, R, deg, H, pos = read_wannier_tb(tb_p)

    ef = float(rep.get("fermi_energy_eV", 0.0))
    mesh = rep.get("kmesh") or [4, 4, 1]
    per_axes = [i for i in range(3) if mesh[i] > 1]
    if not per_axes:
        per_axes = [0, 1]
    ndim = len(per_axes)
    spin_mode = rep.get("spin_mode", "spinless")
    is_soc = spin_mode == "noncollinear"
    is_nc_mag = spin_mode == "noncollinear_magnetic"
    is_collinear = spin_mode == "collinear"
    a_norms = [float(np.linalg.norm(A_rows[i])) for i in range(3)]

    res: dict[str, Any] = {
        "model_dir": str(out_p.resolve()),
        "num_wann": nw,
        "dimension": ndim,
        "spin_mode": spin_mode,
        "fermi_energy_eV": ef,
        "position_operator": rep.get("position_operator_quality", rep.get("position_operator", "unknown")),
        "hr_realspace_decay": audit_hr_decay(R, H, A_rows),
    }
    if is_soc:
        rng_trs = np.random.default_rng(20261211)
        k_trs = np.zeros((64, 3), dtype=np.float64)
        for ax in per_axes:
            k_trs[:, ax] = rng_trs.uniform(0.05, 0.45, size=64)
        e_p = eval_hr_bloch(R, deg, H, k_trs)
        e_m = eval_hr_bloch(R, deg, H, -k_trs)
        res["trs_audit"] = {
            "offgrid_k_minus_k_max_diff_meV": float(f"{float(np.max(np.abs(e_p - e_m))) * 1000.0:.3e}"),
        }

    if ndim == 1:
        nk = kgrid or 120
        g = np.linspace(0.0, 1.0, nk, endpoint=False)
        kfs = np.zeros((nk, 3), dtype=np.float64)
        kfs[:, per_axes[0]] = g
    elif ndim == 2:
        nk = kgrid or 36
        g = np.linspace(0.0, 1.0, nk, endpoint=False)
        gx, gy = np.meshgrid(g, g, indexing="ij")
        kfs = np.zeros((gx.size, 3), dtype=np.float64)
        kfs[:, per_axes[0]] = gx.ravel()
        kfs[:, per_axes[1]] = gy.ravel()
    else:
        nk = kgrid or 16
        g = np.linspace(0.0, 1.0, nk, endpoint=False)
        gx, gy, gz = np.meshgrid(g, g, g, indexing="ij")
        kfs = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    E = eval_hr_bloch(R, deg, H, kfs)
    occ_k = np.sum(E <= ef, axis=1)
    n_occ_min, n_occ_max = int(np.min(occ_k)), int(np.max(occ_k))
    is_gapped = (n_occ_min == n_occ_max) and (0 < n_occ_min < nw)
    is_valence_only = (n_occ_min == n_occ_max) and (n_occ_min == nw)
    is_conduction_only = (n_occ_min == n_occ_max) and (n_occ_min == 0)

    if is_gapped:
        n_occ = n_occ_min
        vbm = float(np.max(E[:, n_occ - 1]))
        cbm = float(np.min(E[:, n_occ]))
        gap = cbm - vbm
        iv = int(np.argmax(E[:, n_occ - 1]))
        ic = int(np.argmin(E[:, n_occ]))
        kv, kc = kfs[iv], kfs[ic]
        e_kc = eval_hr_bloch(R, deg, H, kc[None, :])[0]
        is_direct = bool((float(e_kc[n_occ] - e_kc[n_occ - 1]) - gap) < 0.005)
        res["electronic_phase"] = "insulator_or_semiconductor"
        res["semiconductor"] = {
            "n_occ_in_model": n_occ,
            "gap_eV": round(gap, 4),
            "direct": is_direct,
            "vbm_kfrac": [round(float(x), 4) for x in kv],
            "cbm_kfrac": [round(float(x), 4) for x in kc],
            "m_e_over_m0": effective_mass_at(kc, n_occ, R, deg, H, B_rows, dims=tuple(per_axes)),
            "m_h_over_m0": effective_mass_at(kv, n_occ - 1, R, deg, H, B_rows, dims=tuple(per_axes)),
        }
        if ndim == 2 and per_axes == [0, 1]:
            kK1 = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])
            kK2 = np.array([1.0 / 3.0, -1.0 / 3.0, 0.0])
            om_f1, om_d1 = kubo_berry_z(kK1, n_occ, A_rows, R, deg, H, pos)
            om_f2, om_d2 = kubo_berry_z(kK2, n_occ, A_rows, R, deg, H, pos)
            kK, om_full, om_dd = (kK2, om_f2, om_d2) if abs(om_d2) > abs(om_d1) else (kK1, om_f1, om_d1)
            om_full_m, _ = kubo_berry_z(-kK, n_occ, A_rows, R, deg, H, pos)
            chern = fhs_chern_2d(24, n_occ, R, deg, H)
            res["berry_2d"] = {
                "K_frac": [round(float(x), 4) for x in kK],
                "Omega_z_K_full_TB_A2": round(om_full, 3),
                "Omega_z_K_dH_only_A2": round(om_dd, 3),
                "TRS_antisymmetry_err_A2": float(f"{abs(om_full + om_full_m):.2e}"),
                "total_Chern": round(chern, 6),
            }
            if is_soc:
                trims = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]], dtype=np.float64)
                Et = eval_hr_bloch(R, deg, H, trims)
                kram = float(np.max(np.abs(Et[:, 1::2] - Et[:, 0::2])) * 1000.0) if nw >= 2 else 0.0
                res["soc_2d"] = {
                    "Kramers_max_splitting_TRIMs_meV": round(kram, 4),
                    "Z2_invariant": wilson_loop_z2_2d(24, 25, n_occ, R, deg, H),
                }
    elif is_valence_only:
        vbm = float(np.max(E[:, nw - 1]))
        iv = int(np.argmax(E[:, nw - 1]))
        kv = kfs[iv]
        res["electronic_phase"] = "valence_only_model"
        res["valence_only"] = {
            "n_occ_in_model": nw,
            "vbm_eV": round(vbm, 4),
            "vbm_below_ef_eV": round(ef - vbm, 4),
            "vbm_kfrac": [round(float(x), 4) for x in kv],
            "m_h_over_m0": effective_mass_at(kv, nw - 1, R, deg, H, B_rows, dims=tuple(per_axes)),
        }
        if is_soc and ndim == 2 and per_axes == [0, 1] and nw >= 2 and nw % 2 == 0:
            trims = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]], dtype=np.float64)
            Et = eval_hr_bloch(R, deg, H, trims)
            kram = float(np.max(np.abs(Et[:, 1::2] - Et[:, 0::2])) * 1000.0)
            res["soc_2d"] = {
                "Kramers_max_splitting_TRIMs_meV": round(kram, 4),
            }
    elif is_conduction_only:
        cbm = float(np.min(E[:, 0]))
        ic = int(np.argmin(E[:, 0]))
        kc = kfs[ic]
        res["electronic_phase"] = "conduction_only_model"
        res["conduction_only"] = {
            "n_occ_in_model": 0,
            "cbm_eV": round(cbm, 4),
            "cbm_above_ef_eV": round(cbm - ef, 4),
            "cbm_kfrac": [round(float(x), 4) for x in kc],
            "m_e_over_m0": effective_mass_at(kc, 0, R, deg, H, B_rows, dims=tuple(per_axes)),
        }
    elif ndim == 2 and max(a_norms[per_axes[0]], a_norms[per_axes[1]]) > 20.0:
        med = np.median(E, axis=0)
        ib = int(np.sum(med <= ef))
        lo_i = max(0, ib - 2)
        hi_i = min(nw, lo_i + 4)
        Ef_bands = E[:, lo_i:hi_i] - ef
        bw_meV = float((np.max(Ef_bands) - np.min(Ef_bands)) * 1000.0)
        res["electronic_phase"] = "moire_flat_band"
        res["moire"] = {
            "moire_lattice_A": round(a_norms[per_axes[0]], 2),
            "flat_band_width_meV": round(bw_meV, 2),
        }
    else:
        rng = np.random.default_rng(20261210)
        n_mc = 2000
        kmc = np.zeros((n_mc, 3), dtype=np.float64)
        for ax in per_axes:
            kmc[:, ax] = rng.random(n_mc)
        Em, vel = _eval_E_vel_batch(kmc, R, deg, H, A_rows)
        spin_fac = 1.0 if (is_soc or is_collinear or is_nc_mag) else 2.0
        sigma = 0.08
        N_ef = float(spin_fac * np.mean(np.sum(np.exp(-0.5 * ((Em - ef) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)), axis=1)))
        kT = 0.04
        xf = np.clip((Em - ef) / kT, -50.0, 50.0)
        df = np.exp(xf) / (kT * (1.0 + np.exp(xf)) ** 2)
        v2 = np.mean(vel[:, :, per_axes] ** 2, axis=2)
        wp = float(np.sqrt(max(0.0, spin_fac * E2_OVER_EPS0 / vol * np.mean(np.sum(v2 * df, axis=1)))))
        res["electronic_phase"] = "metal"
        res["metal"] = {
            "mc_points": n_mc,
            "N_Ef_states_per_eV_cell": round(N_ef, 3),
            "hbar_omega_p_eV": round(wp, 3),
            "n_occ_in_model": round(float(np.mean(np.sum(Em <= ef, axis=1))), 4),
        }
        if spin_down_dir is not None and (Path(spin_down_dir) / "wannier90_tb.dat").is_file():
            _, _, _, _, Rd, degd, Hd, _ = read_wannier_tb(Path(spin_down_dir) / "wannier90_tb.dat")
            Ed, veld = _eval_E_vel_batch(kmc, Rd, degd, Hd, A_rows)
            N_dn = float(np.mean(np.sum(np.exp(-0.5 * ((Ed - ef) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)), axis=1)))
            occ_up = float(np.mean(np.sum(Em <= ef, axis=1)))
            occ_dn = float(np.mean(np.sum(Ed <= ef, axis=1)))
            res["ferromagnet"] = {
                "magnetic_moment_muB_per_cell": round(occ_up - occ_dn, 4),
                "N_up_Ef_per_cell": round(N_ef, 3),
                "N_dn_Ef_per_cell": round(N_dn, 3),
            }
    return res
