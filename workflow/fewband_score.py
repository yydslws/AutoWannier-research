"""Compare the written Fourier model to independent fixed-mesh references.

Reports target-band RMS/Max, ghost counts, Ef+/-2 eV RMS, and band-gap error
on the exact same validation point set.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_states(delta, limit):
    """Maximize valid pair count, then minimize absolute energy differences."""
    cost = np.abs(delta)
    if limit is None:
        return linear_sum_assignment(cost)
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("max_match_delta_meV must be finite and nonnegative")
    cutoff = limit / 1000
    valid = cost <= cutoff + np.finfo(float).eps * max(1., cutoff) if limit else cost == 0
    # The scaled cost of every legal edge is <= 1. One forbidden edge
    # therefore costs more than any improvement among all legal edges.
    squared = np.square(np.where(valid, cost, 0.) / max(1., limit / 1000))
    i, j = linear_sum_assignment(np.where(valid, squared, min(cost.shape) + 1))
    keep = valid[i, j]
    return i[keep], j[keep]


def match_summary(pairs, n_ref, n_wann):
    n = len(pairs)
    return dict(matched_rms=float(np.sqrt(np.mean(np.square(pairs)))) if n else None,
                max_matched_error=float(np.max(np.abs(pairs))) if n else None,
                unmatched_wannier_count=n_wann - n,
                unmatched_wannier_ratio=(n_wann - n) / n_wann if n_wann else None,
                missing_count=n_ref - n,
                missing_ratio=(n_ref - n) / n_ref if n_ref else None,
                coverage=n / n_ref if n_ref else None)


def weighted_distance(delta, log_weights):
    if not len(delta) or not np.isfinite(log_weights).any():
        return None
    w = np.exp(log_weights - np.max(log_weights))
    return float(np.sqrt(np.average(np.square(delta), weights=w)))


out = Path(sys.argv[1])
data = json.loads((out / "reference.json").read_text())
hr_name = sys.argv[2] if len(sys.argv) > 2 else "wannier90_hr.dat"
with (out / hr_name).open() as stream:
    next(stream)
    nw, nr = int(next(stream)), int(next(stream))
    weights = np.fromstring(" ".join(next(stream) for _ in range((nr + 14) // 15)), sep=" ")
    rows = np.loadtxt(stream).reshape(nr, nw, nw, 7)
cells = rows[:, 0, 0, :3]
h = (rows[..., 5] + 1j * rows[..., 6]).transpose(0, 2, 1)

true_ef = float(data["true_ef"]) if data.get("true_ef") is not None else float(data["ef"])
ref_ef2_list = data.get("ref_ef2")
ref_full_list = data.get("ref_full")

policy = data.get("evaluation", {})
bands = policy.get("energy_weights", [])
mode = policy.get("weighting", "windows" if bands else "uniform")
if mode not in ("windows", "uniform", "gaussian") or (mode == "windows") != bool(bands):
    raise ValueError("Use uniform, gaussian, or windows with energy_weights")
for lo, hi, weight in bands:
    if not np.isfinite([lo, hi, weight]).all() or lo >= hi or weight < 0:
        raise ValueError("energy_weights requires [lower_eV, upper_eV, nonnegative weight]")
ordered = sorted(bands)
if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
    raise ValueError("energy_weights windows overlap")
sigma = float(policy.get("sigma_eV", 1.0))
nu = float(policy.get("nu_eV", 2.0))
tau = float(policy.get("tau_eV", .1))
if not np.isfinite([sigma, nu, tau]).all() or min(sigma, tau) <= 0:
    raise ValueError("sigma_eV and tau_eV must be positive and finite; nu_eV must be finite")
origin = policy.get("eta_reference", "fermi")
if origin not in ("fermi", "cbm"):
    raise ValueError("eta_reference must be fermi or cbm")
eta_ref = true_ef if origin == "fermi" else float(policy["cbm_eV"])
if not np.isfinite(eta_ref):
    raise ValueError("A finite fixed reference energy is required")
limit = policy.get("max_match_delta_meV")
sweep = {v: [] for v in policy.get("sensitivity_meV", [])}
errors, raw_errors, raw_ref, raw_wan = [], [], [], []
if len(data["points"]) != len(data["ref"]):
    raise ValueError("Each validation point needs its own target spectrum")
error_records = []
ghost_records = []
ef2_errors = []
ghosts = missing = index_ghosts = boundary_crossings = 0
ref_vbm, ref_cbm = -np.inf, np.inf
wann_all = []
has_win = (data.get("window") is not None) or (data["hw"] is not None)
win_global = data.get("window")
if win_global is None and data["hw"] is not None:
    win_global = [data["ef"] - data["hw"], data["ef"] + data["hw"]]

for idx, (k, target) in enumerate(zip(data["points"], data["ref"])):
    phase = np.exp(2j * np.pi * (cells @ k)) / weights
    energies = np.linalg.eigvalsh(np.einsum("r,rij->ij", phase, h))
    wann_all.append(energies)
    diff = np.subtract.outer(target, energies)
    a, b = match_states(diff, None)
    raw_errors.extend(diff[a, b] * 1000)
    raw_ref.extend(np.asarray(target)[a])
    raw_wan.extend(energies[b])
    i, j = (a, b) if limit is None else match_states(diff, limit)
    for threshold, values in sweep.items():
        x, y = match_states(diff, threshold)
        values.extend(diff[x, y] * 1000)
    for ii, jj in zip(i, j):
        err_meV = float(diff[ii, jj] * 1000.0)
        errors.append(err_meV)
        error_records.append((abs(err_meV), idx, k, float(target[ii]), float(energies[jj]), err_meV))
    missing += len(target) - len(i)

    # Track reference VBM / CBM around true_ef for fundamental band gap
    ref_src = None
    if ref_full_list is not None and idx < len(ref_full_list) and ref_full_list[idx]:
        ref_src = np.asarray(ref_full_list[idx], dtype=float)
    elif ref_ef2_list is not None and idx < len(ref_ef2_list) and ref_ef2_list[idx]:
        ref_src = np.asarray(ref_ef2_list[idx], dtype=float)
    if ref_src is not None and len(ref_src) > 0:
        rb = ref_src[ref_src <= true_ef]
        ra = ref_src[ref_src > true_ef]
        if len(rb):
            ref_vbm = max(ref_vbm, float(np.max(rb)))
        if len(ra):
            ref_cbm = min(ref_cbm, float(np.min(ra)))

    if win_global is None:
        unmatched = np.ones(len(energies), dtype=bool)
        unmatched[j] = False
        if target:
            index_ghosts += np.count_nonzero(unmatched & (energies >= min(target)) & (energies <= max(target)))
        continue

    # Window-mode ghost detection: distinguish genuine spurious states from real DFT bands
    # sitting just outside the hard window cutoff that cross the boundary by <= 50 meV.
    unmatched_mask = np.ones(len(energies), dtype=bool)
    unmatched_mask[j] = False
    unmatched_in_win = energies[unmatched_mask & (energies >= win_global[0]) & (energies <= win_global[1])]
    if len(unmatched_in_win) > 0:
        out_dft = None
        if ref_full_list is not None and idx < len(ref_full_list) and ref_full_list[idx]:
            rf_arr = np.asarray(ref_full_list[idx], dtype=float)
            out_dft = list(rf_arr[(rf_arr < win_global[0]) | (rf_arr > win_global[1])])
        for e in unmatched_in_win:
            near_edge = min(abs(e - win_global[0]), abs(e - win_global[1])) <= 0.05
            matched_boundary = False
            if near_edge and out_dft:
                best_k = min(range(len(out_dft)), key=lambda u: abs(out_dft[u] - e))
                if abs(out_dft[best_k] - e) <= 0.05:
                    out_dft.pop(best_k)
                    boundary_crossings += 1
                    matched_boundary = True
            if not matched_boundary:
                ghosts += 1
                ghost_records.append((idx, k, float(e)))

ref_gap = None
wann_gap = None
gap_err_meV = None
gap_note = None
ef2_note = None
ref_split = true_ef
if np.isfinite(ref_vbm) and np.isfinite(ref_cbm):
    ref_gap = max(0.0, float(ref_cbm - ref_vbm))
    if ref_gap > 0.05:
        ref_split = 0.5 * (ref_vbm + ref_cbm)

# Determine whether the target itself spans valence, conduction, or both sides of ref_split
target_has_below = any(e <= ref_split for t in data["ref"] for e in t)
target_has_above = any(e > ref_split for t in data["ref"] for e in t)

if target_has_below and not target_has_above:
    gap_note = "valence_only_model"
    ef2_note = "valence_only_model"
elif target_has_above and not target_has_below:
    gap_note = "conduction_only_model"
    ef2_note = "conduction_only_model"
else:
    if ref_ef2_list is not None:
        for idx, energies in enumerate(wann_all):
            if idx < len(ref_ef2_list) and ref_ef2_list[idx]:
                t2 = ref_ef2_list[idx]
                if len(energies) >= len(t2):
                    d2 = np.subtract.outer(t2, energies)
                    i2, j2 = linear_sum_assignment(np.abs(d2))
                    if len(i2) == len(t2):
                        ef2_errors.extend(d2[i2, j2] * 1000.0)
    if ref_gap is not None:
        wann_vbm, wann_cbm = -np.inf, np.inf
        has_wann_below = has_wann_above = False
        for energies in wann_all:
            wb = energies[energies <= ref_split]
            wa = energies[energies > ref_split]
            if len(wb):
                has_wann_below = True
                wann_vbm = max(wann_vbm, float(np.max(wb)))
            if len(wa):
                has_wann_above = True
                wann_cbm = min(wann_cbm, float(np.min(wa)))
        if has_wann_below and has_wann_above:
            wann_gap = max(0.0, float(wann_cbm - wann_vbm))
            gap_err_meV = abs(wann_gap - ref_gap) * 1000.0
        elif has_wann_below:
            gap_note = "valence_only_model"
        elif has_wann_above:
            gap_note = "conduction_only_model"

abs_err = np.abs(errors) if errors else np.array([])
error_records.sort(key=lambda t: t[0], reverse=True)
worst_states = [
    dict(
        k_index=int(r[1]),
        k_frac=[round(float(x), 6) for x in r[2]],
        ref_eV=round(r[3], 6),
        wann_eV=round(r[4], 6),
        err_meV=round(r[5], 3),
    )
    for r in error_records[:5]
]
worst_ghosts = [
    dict(
        k_index=int(g[0]),
        k_frac=[round(float(x), 6) for x in g[1]],
        wann_eV=round(g[2], 6),
    )
    for g in ghost_records[:5]
]
pcts = (
    dict(
        p50=round(float(np.percentile(abs_err, 50)), 3),
        p90=round(float(np.percentile(abs_err, 90)), 3),
        p95=round(float(np.percentile(abs_err, 95)), 3),
        p99=round(float(np.percentile(abs_err, 99)), 3),
    )
    if len(abs_err) > 0
    else None
)

n_ref = sum(map(len, data["ref"]))
n_wann = nw * len(data["points"])
raw_complete = n_ref > 0 and len(raw_errors) == n_ref
raw_rmse = float(np.sqrt(np.mean(np.square(raw_errors)))) if raw_complete else None
maximum = float(np.max(np.abs(raw_errors))) if raw_complete else None
weighted = eta = None
if raw_complete:
    # Evaluate fixed-scope distances before threshold rejection, never on a trimmed subset.
    offset = np.asarray(raw_ref) - true_ef
    if mode == "gaussian":
        weighted = weighted_distance(raw_errors, -.5 * np.square(offset / sigma))
    elif mode == "windows":
        w = np.ones(len(offset))
        for lo, hi, weight in bands:
            w[(lo <= offset) & (offset < hi)] = weight
        if np.any(w):
            weighted = float(np.sqrt(np.average(np.square(raw_errors), weights=w)))
    else:
        weighted = raw_rmse
    cut = eta_ref + nu
    log_fd = [-np.logaddexp(0, (np.asarray(e) - cut) / tau) for e in (raw_ref, raw_wan)]
    eta = weighted_distance(raw_errors, .5 * (log_fd[0] + log_fd[1]))

metrics = dict(
    **match_summary(errors, n_ref, n_wann),
    evaluation_set=data.get("evaluation_set", "unspecified"),
    holdout_rmse=raw_rmse if data.get("evaluation_set") == "holdout" else None,
    raw_rmse=raw_rmse, unweighted_rmse=raw_rmse, weighted_rmse=weighted, weighting=mode,
    eta2_meV=eta, eta_reference=origin, eta_reference_eV=eta_ref,
    nu_eV=nu, tau_eV=tau, sigma_eV=sigma, energy_weights=bands,
    max_match_delta_meV=limit, max_error=maximum,
    match_sensitivity={str(t): match_summary(v, n_ref, n_wann) for t, v in sweep.items()},
    spurious_count=int(ghosts if has_win else index_ghosts),
    spurious_ratio=float(ghosts if has_win else index_ghosts) / n_wann if n_wann else None,
    validation_points=len(data["points"]),
    matched_targets=len(errors),
    unmatched_targets=missing,
    target_rms_meV=raw_rmse if not missing else None,
    target_max_meV=maximum if not missing else None,
    error_percentiles_meV=pcts,
    worst_target_states=worst_states,
    worst_ghost_states=worst_ghosts,
    ef2_rms_meV=float(np.sqrt(np.mean(np.square(ef2_errors)))) if ef2_errors else None,
    ef2_max_meV=float(np.max(np.abs(ef2_errors))) if ef2_errors else None,
    ef2_matched_targets=len(ef2_errors) if (ref_ef2_list is not None and ef2_note is None) else None,
    ef2_note=ef2_note,
    ref_band_gap_eV=round(ref_gap, 6) if ref_gap is not None else None,
    wann_band_gap_eV=round(wann_gap, 6) if wann_gap is not None else None,
    band_gap_error_meV=round(gap_err_meV, 4) if gap_err_meV is not None else None,
    band_gap_note=gap_note,
    unmatched_inside_target_span=int(index_ghosts) if not has_win else None,
    excess_window_states=int(ghosts) if has_win else None,
    boundary_crossing_states=int(boundary_crossings) if has_win else None,
    ghosts_total=int(ghosts) if has_win else int(index_ghosts),
)
(out / "metrics.json").write_text(json.dumps(metrics))
