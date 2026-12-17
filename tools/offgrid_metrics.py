"""Strict target-window 1-to-1 band matching and symmetric off-grid scoring metrics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

def match_1to1_order_preserving(
    ao_sorted: np.ndarray,
    wann_sorted: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact order-preserving 1-to-1 minimum-L1 matching between two sorted 1D spectra."""
    a = np.asarray(ao_sorted, dtype=np.float64)
    b = np.asarray(wann_sorted, dtype=np.float64)
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    swapped = False
    if m > n:
        a, b = b, a
        m, n = n, m
        swapped = True

    inf = 1e30
    dp = np.full((m + 1, n + 1), inf, dtype=np.float64)
    dp[0, :] = 0.0
    take = np.zeros((m + 1, n + 1), dtype=np.int8)

    for i in range(1, m + 1):
        ai = a[i - 1]
        for j in range(i, n + 1):
            c_skip = dp[i, j - 1]
            c_take = dp[i - 1, j - 1] + abs(ai - b[j - 1])
            if c_take < c_skip:
                dp[i, j] = c_take
                take[i, j] = 1
            else:
                dp[i, j] = c_skip
                take[i, j] = 0

    idx_a = np.empty(m, dtype=np.int64)
    idx_b = np.empty(m, dtype=np.int64)
    i, j = m, n
    while i > 0:
        if take[i, j] == 1:
            idx_a[i - 1] = i - 1
            idx_b[i - 1] = j - 1
            i -= 1
            j -= 1
        else:
            j -= 1

    if swapped:
        return idx_b, idx_a
    return idx_a, idx_b


def _band_index_margins(
    ao_target_rel: Sequence[np.ndarray],
    ao_full_rel: Sequence[Optional[np.ndarray]],
    global_bw: float,
) -> Tuple[float, float]:
    """Compute finite gap-bounded lower/upper margins (eV) for band_index mode.

    When `ao_full_rel` provides positive global remote gaps on either side of the
    target manifold, use half the gap (capped at 0.25 eV). Otherwise use a finite
    bandwidth-scaled margin in [0.10, 0.25] eV so escaped Wannier bands far outside
    the target manifold are NEVER eligible to match target AO states.
    """
    all_t = [float(x) for arr in ao_target_rel for x in arr]
    default_m = min(max(0.25 * float(global_bw), 0.10), 0.25)
    if not all_t:
        return default_m, default_m
    tmin, tmax = min(all_t), max(all_t)
    belows: List[float] = []
    aboves: List[float] = []
    for at, af in zip(ao_target_rel, ao_full_rel):
        if af is None or len(at) == 0:
            continue
        b_mask = af < (float(at[0]) - 1e-6)
        a_mask = af > (float(at[-1]) + 1e-6)
        if np.any(b_mask):
            belows.append(float(np.max(af[b_mask])))
        if np.any(a_mask):
            aboves.append(float(np.min(af[a_mask])))
    g_lo = (tmin - max(belows)) if belows else None
    g_hi = (min(aboves) - tmax) if aboves else None
    m_lo = min(0.5 * g_lo, 0.25) if (g_lo is not None and g_lo > 0.0) else default_m
    m_hi = min(0.5 * g_hi, 0.25) if (g_hi is not None and g_hi > 0.0) else default_m
    return float(m_lo), float(m_hi)



def _fermi_sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic 1 / (1 + exp(-x))."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def bilateral_fermi_weight(e: np.ndarray, wlo: float, whi: float, tau_eV: float = 0.05) -> np.ndarray:
    """Bilateral Fermi-smearing window weight f_win(e) = sigma((e-wlo)/tau) * sigma((whi-e)/tau)."""
    t = max(float(tau_eV), 1e-6)
    return _fermi_sigmoid((e - wlo) / t) * _fermi_sigmoid((whi - e) / t)


def adaptive_eta_tau(wlo_rel: float, whi_rel: float, max_tau_eV: float = 0.05) -> float:
    """Narrow-window adaptive smearing tau_eff = min(0.05 eV, 0.10 * (whi - wlo))."""
    width = max(float(whi_rel) - float(wlo_rel), 0.0)
    if width <= 1e-6:
        return min(max_tau_eV, 1e-3)
    return max(1e-4, min(float(max_tau_eV), 0.10 * width))


def compute_bilateral_eta_win(
    ao_matched_rel: Sequence[float],
    wann_matched_rel: Sequence[float],
    wlo_rel: float,
    whi_rel: float,
    tau_eV: Optional[float] = None,
) -> Optional[float]:
    """Bilateral Fermi-smoothed band distance eta_win(tau) in meV (comparable to Marzari Extended-PDWF)."""
    if not ao_matched_rel or len(ao_matched_rel) != len(wann_matched_rel):
        return None
    tau_use = adaptive_eta_tau(wlo_rel, whi_rel) if tau_eV is None else float(tau_eV)
    ea = np.asarray(ao_matched_rel, dtype=np.float64)
    ew = np.asarray(wann_matched_rel, dtype=np.float64)
    fa = bilateral_fermi_weight(ea, wlo_rel, whi_rel, tau_use)
    fw = bilateral_fermi_weight(ew, wlo_rel, whi_rel, tau_use)
    ftilde = np.sqrt(np.maximum(fa * fw, 0.0))
    denom = float(np.sum(ftilde))
    if denom <= 1e-15:
        return None
    diff_mev = (ew - ea) * 1000.0
    return round(float(np.sqrt(np.sum(ftilde * (diff_mev ** 2)) / denom)), 6)


def score_offgrid_spectra(
    kpts: np.ndarray,
    ao_target_list: Sequence[Sequence[float]],
    wann_list: Sequence[Sequence[float]],
    ef_eV: float,
    target_window_eV: Optional[Tuple[float, float]] = None,
    ao_full_list: Optional[Sequence[Optional[Sequence[float]]]] = None,
    boundary_tol_eV: float = 0.05,
) -> Dict[str, Any]:
    """Compute rigorous off-grid error, spurious band, and missing band metrics.

    In `energy_window` mode (`target_window_eV` given):
      - Wannier candidates are restricted STRICTLY to `[wlo, whi]`:
        `w_in = [e in w_all : wlo <= e <= whi]`.
      - Out-of-window Wannier states are NEVER matched to target AO states.
      - Symmetric 1-to-1 matching yields `min(len(ao_t), len(w_in))` pairs,
        `missing_bands_k = max(0, len(ao_t) - len(w_in))`, and
        `spurious_bands_k = max(0, len(w_in) - len(ao_t))`.
      - `boundary_crossing_states` and `boundary_escaping_missing` are reported
        purely as informational diagnostics and are NOT subtracted from counts.

    In `band_index` mode (`target_window_eV is None`):
      - Wannier candidates at each k-point are restricted to the finite gap-bounded
        interval `[ao_t[0] - m_lo, ao_t[-1] + m_hi]` so far-escaped Wannier bands
        cannot hide missing target bands; spurious bands are unmatched Wannier
        states falling inside `[ao_t[0], ao_t[-1]]`.
    """
    kpts = np.atleast_2d(np.asarray(kpts, dtype=np.float64))
    nk = len(kpts)
    if len(ao_target_list) != nk or len(wann_list) != nk:
        raise ValueError(
            f"Length mismatch: nk={nk}, len(ao_target)={len(ao_target_list)}, len(wann)={len(wann_list)}"
        )

    ef = float(ef_eV)
    win_rel: Optional[Tuple[float, float]] = None
    if target_window_eV is not None:
        wlo, whi = float(target_window_eV[0]), float(target_window_eV[1])
        if whi < wlo:
            raise ValueError(f"Invalid target_window_eV: [{wlo}, {whi}]")
        win_rel = (wlo - ef, whi - ef)

    ao_rel_list = [np.sort(np.asarray(ao_target_list[ik], dtype=np.float64) - ef) for ik in range(nk)]
    wan_rel_list = [np.sort(np.asarray(wann_list[ik], dtype=np.float64) - ef) for ik in range(nk)]
    ao_full_rel_list: List[Optional[np.ndarray]] = []
    for ik in range(nk):
        if ao_full_list is not None and ik < len(ao_full_list) and ao_full_list[ik] is not None:
            ao_full_rel_list.append(np.sort(np.asarray(ao_full_list[ik], dtype=np.float64) - ef))
        else:
            ao_full_rel_list.append(None)

    all_ao_target_rel = [float(x) for arr in ao_rel_list for x in arr]
    if all_ao_target_rel:
        emin_rel: Optional[float] = float(min(all_ao_target_rel))
        emax_rel: Optional[float] = float(max(all_ao_target_rel))
        target_bandwidth_ev: Optional[float] = emax_rel - emin_rel
    else:
        emin_rel = emax_rel = target_bandwidth_ev = None

    m_lo_bi = m_hi_bi = None
    if win_rel is None:
        m_lo_bi, m_hi_bi = _band_index_margins(
            ao_rel_list, ao_full_rel_list, target_bandwidth_ev or 0.0
        )

    signed_errs_mev: List[float] = []
    abs_errs_mev: List[float] = []
    eta_ao_rel: List[float] = []
    eta_w_rel: List[float] = []
    eta_bounds = win_rel if win_rel is not None else ((emin_rel, emax_rel) if (emin_rel is not None and emax_rel is not None) else None)
    eta_tau_eff = adaptive_eta_tau(eta_bounds[0], eta_bounds[1]) if eta_bounds is not None else 0.05
    spurious_total = 0
    spurious_k_points = 0
    missing_total = 0
    missing_k_points = 0
    boundary_crossings_total = 0
    boundary_escaping_total = 0
    total_target_states = 0
    total_wann_states = 0
    worst_records: List[Tuple[float, int, List[float], float, float, float]] = []
    spurious_records: List[Dict[str, Any]] = []
    missing_records: List[Dict[str, Any]] = []
    per_k_summary: List[Dict[str, Any]] = []

    for ik in range(nk):
        k = kpts[ik]
        k_round = [round(float(x), 6) for x in k]
        ao_t = ao_rel_list[ik]
        wan = wan_rel_list[ik]
        af = ao_full_rel_list[ik]
        # Cross-boundary smooth pairing for eta_win on [wlo - 6*tau_eff, whi + 6*tau_eff] BEFORE hard window truncation
        if eta_bounds is not None:
            eb_lo, eb_hi = eta_bounds[0] - 6.0 * eta_tau_eff, eta_bounds[1] + 6.0 * eta_tau_eff
            ao_src_eta = af if (af is not None and len(af) > 0) else ao_t
            ao_buf = ao_src_eta[(ao_src_eta >= eb_lo) & (ao_src_eta <= eb_hi)]
            w_buf = wan[(wan >= eb_lo) & (wan <= eb_hi)]
            if len(ao_buf) > 0 and len(w_buf) > 0:
                ei, ej = match_1to1_order_preserving(ao_buf, w_buf)
                for a_idx, w_idx in zip(ei, ej):
                    eta_ao_rel.append(float(ao_buf[a_idx]))
                    eta_w_rel.append(float(w_buf[w_idx]))
        total_target_states += len(ao_t)
        total_wann_states += len(wan)

        if win_rel is not None:
            wlo_r, whi_r = win_rel
            w_cand = wan[(wan >= wlo_r) & (wan <= whi_r)]
            w_out = wan[(wan < wlo_r) | (wan > whi_r)]
        elif len(ao_t) > 0:
            lo_k = float(ao_t[0]) - float(m_lo_bi)
            hi_k = float(ao_t[-1]) + float(m_hi_bi)
            w_cand = wan[(wan >= lo_k) & (wan <= hi_k)]
            w_out = wan[(wan < lo_k) | (wan > hi_k)]
        else:
            w_cand = np.empty(0, dtype=np.float64)
            w_out = wan

        mi, mj = match_1to1_order_preserving(ao_t, w_cand)
        missing_k = int(len(ao_t) - len(mi))
        missing_total += missing_k
        if missing_k > 0:
            missing_k_points += 1

        k_abs_errs: List[float] = []
        for ai, wj in zip(mi, mj):
            e_ao = float(ao_t[ai])
            e_w = float(w_cand[wj])
            err_mev = (e_w - e_ao) * 1000.0
            aerr = abs(err_mev)
            signed_errs_mev.append(err_mev)
            abs_errs_mev.append(aerr)
            k_abs_errs.append(aerr)
            worst_records.append((aerr, ik, k_round, e_ao, e_w, err_mev))

        # Record unmatched AO target states (missing bands) + boundary-escaping diagnostic
        esc_k = 0
        if missing_k > 0:
            matched_a = np.zeros(len(ao_t), dtype=bool)
            if len(mi) > 0:
                matched_a[mi] = True
            unmatched_ao = ao_t[~matched_a]
            out_w_pool = w_out.tolist()
            for ea in unmatched_ao:
                eaf = float(ea)
                nearest_out_mev = (
                    round(float(min(abs(w - eaf) for w in out_w_pool)) * 1000.0, 4)
                    if out_w_pool
                    else None
                )
                if win_rel is not None:
                    edge_dist = min(abs(eaf - win_rel[0]), abs(eaf - win_rel[1]))
                    if edge_dist <= boundary_tol_eV and out_w_pool:
                        best_u = min(range(len(out_w_pool)), key=lambda u: abs(out_w_pool[u] - eaf))
                        if abs(out_w_pool[best_u] - eaf) <= boundary_tol_eV:
                            out_w_pool.pop(best_u)
                            esc_k += 1
                missing_records.append({
                    "k_index": ik,
                    "k_frac": k_round,
                    "ao_rel_ef_eV": round(eaf, 6),
                    "nearest_out_wann_mev": nearest_out_mev,
                })
        boundary_escaping_total += esc_k

        # Record unmatched Wannier states (spurious bands) + boundary-crossing diagnostic
        unmatched_w_mask = np.ones(len(w_cand), dtype=bool)
        if len(mj) > 0:
            unmatched_w_mask[mj] = False
        unmatched_w = w_cand[unmatched_w_mask]

        spurious_k = 0
        bc_k = 0
        if win_rel is not None:
            wlo_r, whi_r = win_rel
            spurious_k = int(len(unmatched_w))
            out_ao = af[(af < wlo_r) | (af > whi_r)].tolist() if af is not None else None
            for e in unmatched_w:
                efl = float(e)
                spurious_records.append({
                    "k_index": ik,
                    "k_frac": k_round,
                    "wann_rel_ef_eV": round(efl, 6),
                })
                if out_ao and min(abs(efl - wlo_r), abs(efl - whi_r)) <= boundary_tol_eV:
                    best_u = min(range(len(out_ao)), key=lambda u: abs(out_ao[u] - efl))
                    if abs(out_ao[best_u] - efl) <= boundary_tol_eV:
                        out_ao.pop(best_u)
                        bc_k += 1
        elif len(ao_t) > 0:
            span_lo, span_hi = float(ao_t[0]), float(ao_t[-1])
            unmatched_in_span = unmatched_w[(unmatched_w >= span_lo) & (unmatched_w <= span_hi)]
            spurious_k = int(len(unmatched_in_span))
            for e in unmatched_in_span:
                spurious_records.append({
                    "k_index": ik,
                    "k_frac": k_round,
                    "wann_rel_ef_eV": round(float(e), 6),
                })

        spurious_total += spurious_k
        boundary_crossings_total += bc_k
        if spurious_k > 0:
            spurious_k_points += 1

        per_k_summary.append({
            "k_index": ik,
            "k_frac": k_round,
            "n_ao_target": int(len(ao_t)),
            "n_wann_in_window": int(len(w_cand)),
            "n_matched": int(len(mi)),
            "missing_bands": missing_k,
            "spurious_bands": spurious_k,
            "boundary_crossings": bc_k,
            "boundary_escaping_missing": esc_k,
            "rms_mev": round(float(np.sqrt(np.mean(np.square(k_abs_errs)))), 6) if k_abs_errs else None,
            "max_mev": round(float(np.max(k_abs_errs)), 6) if k_abs_errs else None,
        })

    abs_arr = np.asarray(abs_errs_mev, dtype=np.float64)
    sgn_arr = np.asarray(signed_errs_mev, dtype=np.float64)
    has_errs = len(abs_arr) > 0

    worst_records.sort(key=lambda t: t[0], reverse=True)
    worst_states = [
        {
            "k_index": int(r[1]),
            "k_frac": r[2],
            "ao_rel_ef_eV": round(r[3], 6),
            "wann_rel_ef_eV": round(r[4], 6),
            "err_mev": round(r[5], 4),
        }
        for r in worst_records[:10]
    ]

    return {
        "n_offgrid_k": int(nk),
        "ef_eV": ef,
        "energy_zero": "E_F",
        "global_energy_shift_applied": False,
        "matching_method": "order_preserving_1to1",
        "matching_window_policy": (
            "strict_target_window" if win_rel is not None else "gap_bounded_per_k_span"
        ),
        "band_index_margin_eV": (
            [round(m_lo_bi, 6), round(m_hi_bi, 6)] if win_rel is None else None
        ),
        "target_mode": "energy_window" if win_rel is not None else "band_index",
        "target_window_rel_ef_eV": (
            [round(win_rel[0], 6), round(win_rel[1], 6)] if win_rel is not None else None
        ),
        "target_window_width_ev": (
            round(win_rel[1] - win_rel[0], 6) if win_rel is not None else None
        ),
        "target_emin_rel_ef_eV": round(emin_rel, 6) if emin_rel is not None else None,
        "target_emax_rel_ef_eV": round(emax_rel, 6) if emax_rel is not None else None,
        "target_bandwidth_ev": round(target_bandwidth_ev, 6) if target_bandwidth_ev is not None else None,
        "n_total_target_states": int(total_target_states),
        "n_matched_states": int(len(abs_errs_mev)),
        "n_total_wannier_states": int(total_wann_states),
        "rms_mev": round(float(np.sqrt(np.mean(np.square(abs_arr)))), 6) if has_errs else None,
        "eta_win_mev": (
            compute_bilateral_eta_win(
                eta_ao_rel,
                eta_w_rel,
                eta_bounds[0],
                eta_bounds[1],
                tau_eV=eta_tau_eff,
            )
            if eta_bounds is not None and eta_ao_rel
            else None
        ),
        "eta_win_tau_eV": round(float(eta_tau_eff), 6),
        "p50_mev": round(float(np.percentile(abs_arr, 50)), 6) if has_errs else None,
        "p90_mev": round(float(np.percentile(abs_arr, 90)), 6) if has_errs else None,
        "p95_mev": round(float(np.percentile(abs_arr, 95)), 6) if has_errs else None,
        "p99_mev": round(float(np.percentile(abs_arr, 99)), 6) if has_errs else None,
        "max_mev": round(float(np.max(abs_arr)), 6) if has_errs else None,
        "mean_signed_err_mev": round(float(np.mean(sgn_arr)), 6) if has_errs else None,
        "spurious_bands": int(spurious_total),
        "spurious_k_points": int(spurious_k_points),
        "boundary_crossing_states": int(boundary_crossings_total),
        "missing_bands": int(missing_total),
        "missing_k_points": int(missing_k_points),
        "boundary_escaping_missing": int(boundary_escaping_total),
        "worst_states": worst_states,
        "spurious_details": spurious_records[:25],
        "missing_details": missing_records[:25],
        "per_k": per_k_summary,
    }
