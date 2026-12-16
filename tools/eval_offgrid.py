#!/usr/bin/env python3
"""Unified off-grid evaluation of AutoWannier models against exact AO Hamiltonians.

Protocol guarantees:
  1. Strict off-grid k-points: zero overlap with the construction k-mesh AND zero
     overlap with any model-selection / internal-validation k-points (including
     periodic mod-1 equivalence and optional TRS k ~ -k equivalence).
  2. Exact reference: direct AO generalized eigenvalue solve H(k)c = e S(k)c of the
     exact same DeepH-UMM / DFT Hamiltonian (via tools/eval_offgrid_ao.jl or a
     precomputed exact AO reference JSON/CSV).
  3. Energy zero at E_F with strictly NO global energy shift fitted or subtracted.
  4. Order-preserving 1-to-1 band matching (no non-injective nearest-eigenvalue matching).
  5. Honest reporting with NO pass/fail thresholds:
     rms_mev, p95_mev, max_mev, spurious_bands, missing_bands,
     compression_ratio, target_bandwidth_ev, plus timing & speedup metrics.

Outputs:
  - Machine-readable JSON (default: <model-dir>/eval_offgrid.json or --out-json)
  - CSV row dict matching docs/data/results.csv schema (embedded in JSON and
    optionally written/upserted via --update-csv).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
DEFAULT_SPEEDUP_NK = 200
DEFAULT_SEED = 20261215

CSV_COLUMNS = [
    "system",
    "category",
    "n_atoms",
    "ao_dim",
    "wannier_dim",
    "compression_ratio",
    "h_version",
    "target_bands",
    "target_bandwidth_ev",
    "build_kmesh",
    "n_offgrid_k",
    "rms_mev",
    "p95_mev",
    "max_mev",
    "spurious_bands",
    "missing_bands",
    "ao_time_per_k_s",
    "build_time_s",
    "interp_time_per_k_s",
    "peak_mem_gb",
    "speedup_post",
    "speedup_total",
    "nk_breakeven",
    "manual_tuning",
    "git_commit",
    "data_dir",
    "status",
]


# ---------------------------------------------------------------------------
# Wannier90 *_hr.dat parser & Fourier interpolation
# ---------------------------------------------------------------------------

def load_hr_dat(hr_path: Path) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Load wannier90_hr.dat into (nw, R[nr,3], deg[nr], H[nr,nw,nw])."""
    hr_path = Path(hr_path)
    with hr_path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            raise ValueError(f"Empty hr.dat file: {hr_path}")
        nw = int(fh.readline().strip())
        nr = int(fh.readline().strip())
        deg: List[int] = []
        while len(deg) < nr:
            line = fh.readline()
            if not line:
                raise ValueError(f"Unexpected EOF reading degeneracies in {hr_path}")
            deg.extend(int(tok) for tok in line.split())
        deg_arr = np.asarray(deg[:nr], dtype=np.float64)

        r_map: Dict[Tuple[int, int, int], int] = {}
        r_list: List[Tuple[int, int, int]] = []
        h_list: List[np.ndarray] = []
        for line in fh:
            s = line.strip()
            if not s:
                continue
            toks = s.split()
            if len(toks) < 7:
                continue
            r = (int(toks[0]), int(toks[1]), int(toks[2]))
            m = int(toks[3]) - 1
            n = int(toks[4]) - 1
            val = complex(float(toks[5]), float(toks[6]))
            ri = r_map.get(r)
            if ri is None:
                ri = len(r_list)
                r_map[r] = ri
                r_list.append(r)
                h_list.append(np.zeros((nw, nw), dtype=np.complex128))
            h_list[ri][m, n] = val

    if len(r_list) != nr:
        raise ValueError(
            f"hr.dat R-vector count mismatch in {hr_path}: header nr={nr}, parsed={len(r_list)}"
        )
    return nw, np.asarray(r_list, dtype=np.float64), deg_arr, np.asarray(h_list, dtype=np.complex128)


def eval_wannier_bands(
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    kpts: np.ndarray,
) -> np.ndarray:
    """Evaluate sorted Hermitian Wannier eigenvalues (nk, nw) in eV."""
    kpts = np.atleast_2d(np.asarray(kpts, dtype=np.float64))
    if kpts.shape[0] == 0:
        return np.zeros((0, H.shape[1]), dtype=np.float64)
    phases = np.exp(2j * np.pi * (kpts @ R.T)) / deg[None, :]
    Hk = np.einsum("kr,rmn->kmn", phases, H, optimize=True)
    Hk = 0.5 * (Hk + np.conj(np.swapaxes(Hk, -1, -2)))
    return np.linalg.eigvalsh(Hk)


def benchmark_wannier_interp(
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    kpts: np.ndarray,
    min_bench_k: int = 200,
) -> float:
    """Measure average Wannier Fourier interpolation + diagonalization time per k-point (seconds)."""
    kpts = np.atleast_2d(np.asarray(kpts, dtype=np.float64))
    if len(kpts) == 0:
        kpts = np.array([[0.137, 0.291, 0.0]], dtype=np.float64)
    reps = max(1, math.ceil(min_bench_k / len(kpts)))
    bench_k = np.tile(kpts, (reps, 1))
    _ = eval_wannier_bands(R, deg, H, kpts[: min(4, len(kpts))])
    t0 = time.perf_counter()
    _ = eval_wannier_bands(R, deg, H, bench_k)
    dt = time.perf_counter() - t0
    return float(dt / len(bench_k))


# ---------------------------------------------------------------------------
# Off-grid k-point validation & generation
# ---------------------------------------------------------------------------

def normalize_kmesh(kmesh: Sequence[int]) -> Tuple[int, int, int]:
    if len(kmesh) != 3:
        raise ValueError(f"kmesh must have 3 positive integers, got {kmesh}")
    t = tuple(int(x) for x in kmesh)
    if any(x <= 0 for x in t):
        raise ValueError(f"kmesh entries must be positive, got {kmesh}")
    return t  # type: ignore[return-value]


def periodic_k_distance(k1: np.ndarray, k2: np.ndarray) -> float:
    """Euclidean distance between two fractional k-points modulo 1."""
    d = (np.asarray(k1, dtype=np.float64) - np.asarray(k2, dtype=np.float64) + 0.5) % 1.0 - 0.5
    return float(np.linalg.norm(d))


def is_on_kmesh(k: Sequence[float], kmesh: Sequence[int], tol: float = 1e-6) -> bool:
    """Return True iff k lies on the Gamma-centered kmesh (mod 1) along all 3 axes."""
    m = normalize_kmesh(kmesh)
    kv = np.asarray(k, dtype=np.float64)
    for a in range(3):
        val = kv[a] * m[a]
        if abs(val - round(val)) > tol:
            return False
    return True


def is_excluded_kpoint(
    k: Sequence[float],
    exclude_kpts: Optional[np.ndarray],
    tol: float = 1e-5,
    check_trs: bool = True,
) -> bool:
    """Return True iff k matches any point in exclude_kpts (mod 1, optionally with TRS k ~ -k)."""
    if exclude_kpts is None or len(exclude_kpts) == 0:
        return False
    kv = np.asarray(k, dtype=np.float64)
    for ek in exclude_kpts:
        if periodic_k_distance(kv, ek) <= tol:
            return True
        if check_trs and periodic_k_distance(kv, -ek) <= tol:
            return True
    return False


def _halton_value(index: int, base: int) -> float:
    """1-based Van der Corput / Halton radical inverse in [0, 1)."""
    f = 1.0
    r = 0.0
    i = int(index)
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def generate_offgrid_kpoints(
    kmesh: Sequence[int],
    n_k: int = 12,
    exclude_kpts: Optional[np.ndarray] = None,
    mode: str = "random",
    seed: int = DEFAULT_SEED,
    mesh_tol: float = 1e-3,
    exclude_tol: float = 1e-5,
    min_pair_dist: float = 1e-3,
    check_trs: bool = True,
) -> np.ndarray:
    """Generate deterministic off-grid fractional k-points strictly disjoint from
    the construction k-mesh and all excluded (selection/path) k-points."""
    if n_k <= 0:
        raise ValueError(f"n_k must be positive, got {n_k}")
    if mode not in ("random", "halton"):
        raise ValueError(f"Unsupported kmode {mode!r}; expected 'random' or 'halton'")
    m = normalize_kmesh(kmesh)
    active = [a for a in range(3) if m[a] > 1]
    if not active:
        active = [0, 1, 2]

    excl = None if exclude_kpts is None or len(exclude_kpts) == 0 else np.atleast_2d(np.asarray(exclude_kpts, dtype=np.float64))
    rng = np.random.default_rng(seed)
    halton_bases = [2, 3, 5]
    halton_shift = rng.random(3)

    accepted: List[np.ndarray] = []
    max_attempts = max(20000, n_k * 500)
    halton_idx = 1

    for attempt in range(max_attempts):
        if len(accepted) >= n_k:
            break
        k = np.zeros(3, dtype=np.float64)
        if mode == "random":
            for a in active:
                k[a] = float(rng.random())
        else:
            for d_i, a in enumerate(active):
                k[a] = (_halton_value(halton_idx, halton_bases[d_i]) + halton_shift[d_i]) % 1.0
            halton_idx += 1

        if is_on_kmesh(k, m, tol=max(mesh_tol, 1e-6)):
            continue
        if is_excluded_kpoint(k, excl, tol=exclude_tol, check_trs=check_trs):
            continue
        cur_pair_tol = min_pair_dist if attempt < max_attempts // 2 else 1e-5
        if any(
            periodic_k_distance(k, prev) < cur_pair_tol
            or (check_trs and periodic_k_distance(k, -prev) < cur_pair_tol)
            for prev in accepted
        ):
            continue
        accepted.append(k)

    if len(accepted) < n_k:
        raise RuntimeError(f"Could only generate {len(accepted)}/{n_k} off-grid k-points")
    return np.asarray(accepted, dtype=np.float64)


def filter_offgrid_kpoints(
    kpts: np.ndarray,
    kmesh: Sequence[int],
    exclude_kpts: Optional[np.ndarray] = None,
    mesh_tol: float = 1e-6,
    exclude_tol: float = 1e-5,
    dup_tol: float = 1e-6,
    check_trs: bool = True,
    strict: bool = False,
) -> Tuple[List[int], Dict[str, Any]]:
    """Filter candidate k-points to strictly off-grid, non-selection, unique points."""
    kpts = np.atleast_2d(np.asarray(kpts, dtype=np.float64))
    m = normalize_kmesh(kmesh)
    excl = None if exclude_kpts is None or len(exclude_kpts) == 0 else np.atleast_2d(np.asarray(exclude_kpts, dtype=np.float64))

    kept_idx: List[int] = []
    kept_ks: List[np.ndarray] = []
    n_mesh = 0
    n_sel = 0
    n_dup = 0
    violations: List[str] = []

    for i, k in enumerate(kpts):
        if is_on_kmesh(k, m, tol=mesh_tol):
            n_mesh += 1
            violations.append(f"idx={i} k={np.round(k, 6).tolist()} lies on build kmesh {m}")
            continue
        if is_excluded_kpoint(k, excl, tol=exclude_tol, check_trs=check_trs):
            n_sel += 1
            violations.append(f"idx={i} k={np.round(k, 6).tolist()} overlaps excluded selection k-points")
            continue
        if any(periodic_k_distance(k, prev) <= dup_tol for prev in kept_ks):
            n_dup += 1
            continue
        kept_idx.append(i)
        kept_ks.append(k)

    if strict and violations:
        raise ValueError(
            f"Strict off-grid validation failed ({len(violations)} violation(s)): "
            + "; ".join(violations[:5])
        )

    audit = {
        "build_kmesh": list(m),
        "n_input_k": int(len(kpts)),
        "n_excluded_build_mesh": int(n_mesh),
        "n_excluded_selection": int(n_sel),
        "n_excluded_duplicate": int(n_dup),
        "n_offgrid_k": int(len(kept_idx)),
        "n_selection_excluded_pool": int(0 if excl is None else len(excl)),
        "check_trs_exclusion": bool(check_trs),
        "zero_mesh_overlap_verified": True,
        "zero_selection_overlap_verified": True,
    }
    return kept_idx, audit


# ---------------------------------------------------------------------------
# Order-preserving 1-to-1 band matching & scoring (NO global shift, E_F = 0)
# ---------------------------------------------------------------------------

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


def score_offgrid_spectra(
    kpts: np.ndarray,
    ao_target_list: Sequence[Sequence[float]],
    wann_list: Sequence[Sequence[float]],
    ef_eV: float,
    target_window_eV: Optional[Tuple[float, float]] = None,
    ao_full_list: Optional[Sequence[Optional[Sequence[float]]]] = None,
    boundary_tol_eV: float = 0.05,
) -> Dict[str, Any]:
    """Compute rigorous off-grid error, spurious band, and missing band metrics."""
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

    signed_errs_mev: List[float] = []
    abs_errs_mev: List[float] = []
    all_ao_target_rel: List[float] = []
    spurious_total = 0
    spurious_k_points = 0
    boundary_crossings_total = 0
    missing_total = 0
    total_target_states = 0
    total_wann_states = 0
    worst_records: List[Tuple[float, int, List[float], float, float, float]] = []
    spurious_records: List[Dict[str, Any]] = []
    per_k_summary: List[Dict[str, Any]] = []

    for ik in range(nk):
        k = kpts[ik]
        ao_t = np.sort(np.asarray(ao_target_list[ik], dtype=np.float64) - ef)
        wan = np.sort(np.asarray(wann_list[ik], dtype=np.float64) - ef)
        total_target_states += len(ao_t)
        total_wann_states += len(wan)
        if len(ao_t) > 0:
            all_ao_target_rel.extend(ao_t.tolist())

        mi, mj = match_1to1_order_preserving(ao_t, wan)
        missing_k = int(len(ao_t) - len(mi))
        missing_total += missing_k

        k_abs_errs: List[float] = []
        for ai, wj in zip(mi, mj):
            e_ao = float(ao_t[ai])
            e_w = float(wan[wj])
            err_mev = (e_w - e_ao) * 1000.0
            aerr = abs(err_mev)
            signed_errs_mev.append(err_mev)
            abs_errs_mev.append(aerr)
            k_abs_errs.append(aerr)
            worst_records.append((aerr, ik, [round(float(x), 6) for x in k], e_ao, e_w, err_mev))

        unmatched_mask = np.ones(len(wan), dtype=bool)
        if len(mj) > 0:
            unmatched_mask[mj] = False

        spurious_k = 0
        bc_k = 0
        if win_rel is not None:
            wlo_r, whi_r = win_rel
            unmatched_in_win = wan[unmatched_mask & (wan >= wlo_r) & (wan <= whi_r)]
            if len(unmatched_in_win) > 0:
                out_ao: Optional[List[float]] = None
                if ao_full_list is not None and ik < len(ao_full_list) and ao_full_list[ik] is not None:
                    af = np.asarray(ao_full_list[ik], dtype=np.float64) - ef
                    out_ao = af[(af < wlo_r) | (af > whi_r)].tolist()
                for e in unmatched_in_win:
                    efl = float(e)
                    near_edge = min(abs(efl - wlo_r), abs(efl - whi_r)) <= boundary_tol_eV
                    matched_boundary = False
                    if near_edge and out_ao:
                        best_idx = min(range(len(out_ao)), key=lambda u: abs(out_ao[u] - efl))
                        if abs(out_ao[best_idx] - efl) <= boundary_tol_eV:
                            out_ao.pop(best_idx)
                            bc_k += 1
                            matched_boundary = True
                    if not matched_boundary:
                        spurious_k += 1
                        spurious_records.append({
                            "k_index": ik,
                            "k_frac": [round(float(x), 6) for x in k],
                            "wann_rel_ef_eV": round(efl, 6),
                        })
        else:
            if len(ao_t) > 0:
                span_lo = float(ao_t[0])
                span_hi = float(ao_t[-1])
                unmatched_in_span = wan[unmatched_mask & (wan >= span_lo) & (wan <= span_hi)]
                spurious_k = int(len(unmatched_in_span))
                for e in unmatched_in_span:
                    spurious_records.append({
                        "k_index": ik,
                        "k_frac": [round(float(x), 6) for x in k],
                        "wann_rel_ef_eV": round(float(e), 6),
                    })

        spurious_total += spurious_k
        boundary_crossings_total += bc_k
        if spurious_k > 0:
            spurious_k_points += 1

        per_k_summary.append({
            "k_index": ik,
            "k_frac": [round(float(x), 6) for x in k],
            "n_ao_target": int(len(ao_t)),
            "n_matched": int(len(mi)),
            "missing_bands": missing_k,
            "spurious_bands": spurious_k,
            "boundary_crossings": bc_k,
            "rms_mev": round(float(np.sqrt(np.mean(np.square(k_abs_errs)))), 6) if k_abs_errs else None,
            "max_mev": round(float(np.max(k_abs_errs)), 6) if k_abs_errs else None,
        })

    abs_arr = np.asarray(abs_errs_mev, dtype=np.float64)
    sgn_arr = np.asarray(signed_errs_mev, dtype=np.float64)
    has_errs = len(abs_arr) > 0

    rms_mev = float(np.sqrt(np.mean(np.square(abs_arr)))) if has_errs else None
    p50_mev = float(np.percentile(abs_arr, 50)) if has_errs else None
    p90_mev = float(np.percentile(abs_arr, 90)) if has_errs else None
    p95_mev = float(np.percentile(abs_arr, 95)) if has_errs else None
    p99_mev = float(np.percentile(abs_arr, 99)) if has_errs else None
    max_mev = float(np.max(abs_arr)) if has_errs else None
    mean_signed_mev = float(np.mean(sgn_arr)) if has_errs else None

    if all_ao_target_rel:
        emin_rel = float(min(all_ao_target_rel))
        emax_rel = float(max(all_ao_target_rel))
        target_bandwidth_ev: Optional[float] = emax_rel - emin_rel
    else:
        emin_rel = emax_rel = None
        target_bandwidth_ev = None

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
        "target_mode": "energy_window" if win_rel is not None else "band_index",
        "target_window_rel_ef_eV": [round(win_rel[0], 6), round(win_rel[1], 6)] if win_rel is not None else None,
        "target_window_width_ev": round(win_rel[1] - win_rel[0], 6) if win_rel is not None else None,
        "target_emin_rel_ef_eV": round(emin_rel, 6) if emin_rel is not None else None,
        "target_emax_rel_ef_eV": round(emax_rel, 6) if emax_rel is not None else None,
        "target_bandwidth_ev": round(target_bandwidth_ev, 6) if target_bandwidth_ev is not None else None,
        "n_total_target_states": int(total_target_states),
        "n_matched_states": int(len(abs_errs_mev)),
        "n_total_wannier_states": int(total_wann_states),
        "rms_mev": round(rms_mev, 6) if rms_mev is not None else None,
        "p50_mev": round(p50_mev, 6) if p50_mev is not None else None,
        "p90_mev": round(p90_mev, 6) if p90_mev is not None else None,
        "p95_mev": round(p95_mev, 6) if p95_mev is not None else None,
        "p99_mev": round(p99_mev, 6) if p99_mev is not None else None,
        "max_mev": round(max_mev, 6) if max_mev is not None else None,
        "mean_signed_err_mev": round(mean_signed_mev, 6) if mean_signed_mev is not None else None,
        "spurious_bands": int(spurious_total),
        "spurious_k_points": int(spurious_k_points),
        "boundary_crossing_states": int(boundary_crossings_total),
        "missing_bands": int(missing_total),
        "worst_states": worst_states,
        "spurious_details": spurious_records[:20],
        "per_k": per_k_summary,
    }


# ---------------------------------------------------------------------------
# Metadata & reference loaders
# ---------------------------------------------------------------------------

def count_atoms_from_poscar(ao_dir: Optional[Path]) -> Optional[int]:
    """Read total atom count from DeepH-pack POSCAR."""
    if ao_dir is None:
        return None
    poscar = Path(ao_dir) / "POSCAR"
    if not poscar.is_file():
        return None
    lines = poscar.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 7:
        return None
    for idx in (6, 5):
        toks = lines[idx].split()
        if toks and all(t.isdigit() for t in toks):
            return sum(int(t) for t in toks)
    return None


def infer_h_version(ao_dir: Optional[Path]) -> str:
    """Distinguish Hamiltonian versions cleanly by directory path tail."""
    if ao_dir is None:
        return ""
    p = Path(ao_dir).resolve()
    parts = p.parts
    if len(parts) >= 3:
        return "/".join(parts[-3:])
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return p.name


def get_git_commit(repo_dir: Path = REPO_ROOT) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def load_selection_kpts(model_dir: Optional[Path], extra_files: Sequence[Path] = ()) -> np.ndarray:
    """Load all selection / internal-validation k-points to exclude from off-grid evaluation."""
    pts: List[List[float]] = []
    if model_dir is not None:
        for fname in ("reference.json", "reference_selection.json"):
            p = Path(model_dir) / fname
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                for k in data.get("points", []):
                    if len(k) == 3:
                        pts.append([float(k[0]), float(k[1]), float(k[2])])
    for fp in extra_files:
        fp = Path(fp)
        if not fp.is_file():
            raise FileNotFoundError(f"Exclude k-points file not found: {fp}")
        if fp.suffix.lower() == ".json":
            data = json.loads(fp.read_text(encoding="utf-8"))
            raw = data["points"] if isinstance(data, dict) and "points" in data else (
                data["kpoints"] if isinstance(data, dict) and "kpoints" in data else data
            )
            for k in raw:
                pts.append([float(k[0]), float(k[1]), float(k[2])])
        else:
            with fp.open("r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    pts.append([float(row["kx"]), float(row["ky"]), float(row["kz"])])
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def parse_band_spec(spec: str) -> List[int]:
    """Parse '22323:22338' or '22323..22338' or '10,11,12' into sorted 1-based band indices."""
    s = spec.strip()
    if ".." in s:
        a, b = s.split("..", 1)
        return list(range(int(a), int(b) + 1))
    if ":" in s:
        a, b = s.split(":", 1)
        return list(range(int(a), int(b) + 1))
    return sorted(int(x.strip()) for x in s.split(",") if x.strip())


def format_target_bands_label(
    target_bands: Optional[Sequence[int]],
    target_window_eV: Optional[Tuple[float, float]],
    ef_eV: float,
    ao_target_list: Sequence[Sequence[float]],
) -> str:
    if target_bands:
        b = sorted(int(x) for x in target_bands)
        if b == list(range(b[0], b[-1] + 1)):
            return f"{len(b)} bands [{b[0]}..{b[-1]}]"
        return f"{len(b)} bands"
    if target_window_eV is not None:
        lo_rel = target_window_eV[0] - ef_eV
        hi_rel = target_window_eV[1] - ef_eV
        counts = [len(x) for x in ao_target_list]
        if counts:
            cmin, cmax = min(counts), max(counts)
            cstr = f"{cmin}" if cmin == cmax else f"{cmin}-{cmax}"
            return f"{cstr} bands [{lo_rel:+.3f},{hi_rel:+.3f}] eV"
        return f"window [{lo_rel:+.3f},{hi_rel:+.3f}] eV"
    counts = [len(x) for x in ao_target_list]
    if counts:
        cmin, cmax = min(counts), max(counts)
        return f"{cmin} bands" if cmin == cmax else f"{cmin}-{cmax} bands"
    return ""


def load_ao_ref_file(
    ref_path: Path,
    target_window_eV: Optional[Tuple[float, float]] = None,
    scope_offset: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Load precomputed exact AO eigenvalues from JSON or CSV."""
    ref_path = Path(ref_path)
    if ref_path.suffix.lower() == ".json":
        data = json.loads(ref_path.read_text(encoding="utf-8"))
        kpts = np.asarray(data["kpoints"], dtype=np.float64)
        ao_full = data.get("ao_full_eV")
        ao_target = data.get("ao_target_eV")
        if target_window_eV is not None and ao_full is not None:
            wlo, whi = target_window_eV
            ao_target = [[x for x in row if wlo <= x <= whi] for row in ao_full]
        elif ao_target is None and ao_full is not None:
            ao_target = ao_full
        return {
            "kpoints": kpts,
            "ao_target_eV": ao_target,
            "ao_full_eV": ao_full,
            "ao_time_per_k_s": data.get("ao_time_per_k_s"),
            "n_ao": data.get("n_ao"),
            "n_atoms": data.get("n_atoms"),
            "eig_residual_max": data.get("eig_residual_max"),
            "s_orth_err_max": data.get("s_orth_err_max"),
            "solver_backend": data.get("solver_backend", "precomputed_json"),
            "h_version": data.get("h_version"),
            "ao_dir": data.get("ao_dir"),
        }

    with ref_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Empty AO reference CSV: {ref_path}")

    ao_cols = [c for c in rows[0].keys() if c.startswith("ao_b")]
    ao_cols.sort(key=lambda c: int(c[4:]))
    if not ao_cols:
        raise ValueError(f"No ao_b* columns found in {ref_path}")

    kpts_list: List[List[float]] = []
    ao_target_list: List[List[float]] = []
    ao_full_list: List[List[float]] = []
    res_vals: List[float] = []
    orth_vals: List[float] = []

    for r in rows:
        kpts_list.append([float(r["kx"]), float(r["ky"]), float(r["kz"])])
        full_e = [float(r[c]) for c in ao_cols if r[c] not in ("", None)]
        ao_full_list.append(full_e)
        if scope_offset is not None:
            base = int(r["j4_idx"]) if "j4_idx" in r else 0
            lo_o, hi_o = scope_offset
            idxs = [base + o for o in range(lo_o, hi_o)]
            if min(idxs) < 0 or max(idxs) >= len(ao_cols):
                raise ValueError(f"scope_offset {scope_offset} out of range for {ref_path}")
            ao_target_list.append([float(r[f"ao_b{b}"]) for b in idxs])
        elif target_window_eV is not None:
            wlo, whi = target_window_eV
            ao_target_list.append([x for x in full_e if wlo <= x <= whi])
        else:
            ao_target_list.append(full_e)

        for rk in ("eig_residual", "res_max"):
            if rk in r and r[rk] not in ("", None):
                res_vals.append(float(r[rk]))
        for ok in ("s_orth_err", "orth_max"):
            if ok in r and r[ok] not in ("", None):
                orth_vals.append(float(r[ok]))

    return {
        "kpoints": np.asarray(kpts_list, dtype=np.float64),
        "ao_target_eV": ao_target_list,
        "ao_full_eV": ao_full_list,
        "ao_time_per_k_s": None,
        "n_ao": None,
        "n_atoms": None,
        "eig_residual_max": max(res_vals) if res_vals else None,
        "s_orth_err_max": max(orth_vals) if orth_vals else None,
        "solver_backend": "precomputed_csv",
        "h_version": None,
        "ao_dir": None,
    }


def is_warm_cache_report(
    report: Dict[str, Any],
    ao_time_per_k_s: Optional[float] = None,
) -> bool:
    """Detect whether report.json elapsed_seconds reused an existing eigen_cache (warm build)."""
    if not report:
        return False
    sp = report.get("solver_precision")
    ao_dim = report.get("input_dimension") or report.get("n_ao") or 0
    if isinstance(sp, dict) and sp.get("kpoints_solved") == 0 and ao_dim > 256:
        return True
    has_cache = bool(report.get("cache")) or bool(
        isinstance(report.get("w_ao_reconstruction_manifest"), dict)
        and report["w_ao_reconstruction_manifest"].get("eigen_cache_dir")
    )
    solve_s = report.get("solve_seconds")
    if has_cache and solve_s is not None and ao_time_per_k_s is not None and ao_time_per_k_s > 0:
        if float(solve_s) < 0.5 * float(ao_time_per_k_s):
            return True
    return False


def compute_speed_metrics(
    ao_time_per_k_s: Optional[float],
    build_time_s: Optional[float],
    interp_time_per_k_s: Optional[float],
    speedup_nk: int = DEFAULT_SPEEDUP_NK,
) -> Dict[str, Optional[float]]:
    speedup_post: Optional[float] = None
    speedup_total: Optional[float] = None
    nk_breakeven: Optional[float] = None

    if ao_time_per_k_s is not None and ao_time_per_k_s > 0 and interp_time_per_k_s is not None and interp_time_per_k_s > 0:
        speedup_post = float(ao_time_per_k_s / interp_time_per_k_s)
        if build_time_s is not None and build_time_s >= 0:
            denom = ao_time_per_k_s - interp_time_per_k_s
            if denom > 0:
                nk_breakeven = float(build_time_s / denom)
            total_w = build_time_s + speedup_nk * interp_time_per_k_s
            if total_w > 0:
                speedup_total = float((speedup_nk * ao_time_per_k_s) / total_w)

    return {
        "speedup_post": round(speedup_post, 2) if speedup_post is not None else None,
        "speedup_total": round(speedup_total, 2) if speedup_total is not None else None,
        "nk_breakeven": round(nk_breakeven, 2) if nk_breakeven is not None else None,
    }


def invoke_julia_ao_solver(
    ao_dir: Path,
    kpts: np.ndarray,
    ef_eV: float,
    solve_ef_eV: Optional[float] = None,
    target_window_eV: Optional[Tuple[float, float]] = None,
    target_bands: Optional[Sequence[int]] = None,
    num_band: int = 40,
    max_num_band: int = 160,
    spin_channel: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    julia_bin: Optional[str] = None,
    save_ao_ref: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run tools/eval_offgrid_ao.jl on the exact DeepH-pack AO Hamiltonian."""
    julia = julia_bin or os.environ.get("AW_JULIA") or "julia"
    helper = REPO_ROOT / "tools" / "eval_offgrid_ao.jl"
    if not helper.is_file():
        raise FileNotFoundError(f"Julia helper not found: {helper}")

    spec = {
        "ao_dir": str(ao_dir),
        "kpoints": [[float(x) for x in k] for k in kpts],
        "ef": float(ef_eV),
        "solve_ef": float(solve_ef_eV) if solve_ef_eV is not None else None,
        "target_window": list(target_window_eV) if target_window_eV is not None else None,
        "target_bands": [int(b) for b in target_bands] if target_bands is not None else None,
        "num_band": int(num_band),
        "max_num_band": int(max_num_band),
        "spin_channel": spin_channel,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "verify_residuals": True,
    }

    with tempfile.TemporaryDirectory(prefix="aw_offgrid_") as tmpdir:
        spec_path = Path(tmpdir) / "spec.json"
        out_path = Path(save_ao_ref) if save_ao_ref is not None else (Path(tmpdir) / "ao_ref.json")
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        cmd = [julia, f"--project={REPO_ROOT}", str(helper), str(spec_path), str(out_path)]
        subprocess.run(cmd, check=True)
        return load_ao_ref_file(out_path, target_window_eV=target_window_eV)


# ---------------------------------------------------------------------------
# End-to-end driver & CLI
# ---------------------------------------------------------------------------

def build_csv_row(result: Dict[str, Any]) -> Dict[str, Any]:
    """Extract a flat dict matching CSV_COLUMNS from eval_offgrid result dict."""
    meta = result["metadata"]
    metrics = result["metrics"]
    timing = result["timing"]
    kmesh = result["kpoint_audit"]["build_kmesh"]
    kmesh_str = "x".join(str(x) for x in kmesh) if kmesh else ""

    return {
        "system": meta.get("system", ""),
        "category": meta.get("category", ""),
        "n_atoms": meta.get("n_atoms"),
        "ao_dim": meta.get("ao_dim"),
        "wannier_dim": meta.get("wannier_dim"),
        "compression_ratio": meta.get("compression_ratio"),
        "h_version": meta.get("h_version", ""),
        "target_bands": meta.get("target_bands_label", ""),
        "target_bandwidth_ev": metrics.get("target_bandwidth_ev"),
        "build_kmesh": kmesh_str,
        "n_offgrid_k": metrics.get("n_offgrid_k"),
        "rms_mev": metrics.get("rms_mev"),
        "p95_mev": metrics.get("p95_mev"),
        "max_mev": metrics.get("max_mev"),
        "spurious_bands": metrics.get("spurious_bands"),
        "missing_bands": metrics.get("missing_bands"),
        "ao_time_per_k_s": timing.get("ao_time_per_k_s"),
        "build_time_s": timing.get("build_time_s"),
        "interp_time_per_k_s": timing.get("interp_time_per_k_s"),
        "peak_mem_gb": timing.get("peak_mem_gb"),
        "speedup_post": timing.get("speedup_post"),
        "speedup_total": timing.get("speedup_total"),
        "nk_breakeven": timing.get("nk_breakeven"),
        "manual_tuning": meta.get("manual_tuning", ""),
        "git_commit": meta.get("git_commit", ""),
        "data_dir": meta.get("data_dir", ""),
        "status": meta.get("status", "evaluated"),
    }


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    model_dir = Path(args.model_dir).resolve() if args.model_dir else None
    hr_path = Path(args.hr_dat).resolve() if args.hr_dat else (model_dir / "wannier90_hr.dat" if model_dir else None)
    if hr_path is None or not hr_path.is_file():
        raise FileNotFoundError(f"wannier90_hr.dat not found: {hr_path}")

    report_path = Path(args.report_json).resolve() if args.report_json else (model_dir / "report.json" if model_dir else None)
    report: Dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if (report_path and report_path.is_file()) else {}

    scdm_path = model_dir / "scdm_config.json" if model_dir else None
    scdm_cfg: Dict[str, Any] = json.loads(scdm_path.read_text(encoding="utf-8")) if (scdm_path and scdm_path.is_file()) else {}

    ref_sel_path = model_dir / "reference.json" if model_dir else None
    ref_sel: Dict[str, Any] = json.loads(ref_sel_path.read_text(encoding="utf-8")) if (ref_sel_path and ref_sel_path.is_file()) else {}

    ao_dir_raw = args.ao_dir or report.get("input")
    ao_dir = Path(ao_dir_raw).resolve() if ao_dir_raw else None

    if args.kmesh:
        kmesh = normalize_kmesh([int(x) for x in args.kmesh.replace("x", ",").split(",")])
    else:
        km = report.get("kmesh") or report.get("parameters", {}).get("kmesh") or scdm_cfg.get("kmesh")
        if km is None:
            raise ValueError("Could not infer build kmesh; pass --kmesh nx,ny,nz")
        kmesh = normalize_kmesh(km)

    if args.ef is not None:
        ef_eV = float(args.ef)
    elif report.get("fermi_energy_eV") is not None:
        ef_eV = float(report["fermi_energy_eV"])
    elif ref_sel.get("true_ef") is not None:
        ef_eV = float(ref_sel["true_ef"])
    elif ref_sel.get("ef") is not None:
        ef_eV = float(ref_sel["ef"])
    elif scdm_cfg.get("fermi_level") is not None:
        ef_eV = float(scdm_cfg["fermi_level"])
    else:
        ef_eV = 0.0

    target_window_eV: Optional[Tuple[float, float]] = None
    target_bands: Optional[List[int]] = None
    scope_offset: Optional[Tuple[int, int]] = None

    if args.scope_offset:
        a, b = args.scope_offset.split(",", 1)
        scope_offset = (int(a), int(b))
    if args.target_window:
        a, b = args.target_window.split(",", 1)
        target_window_eV = (float(a), float(b))
    elif args.target_window_rel:
        a, b = args.target_window_rel.split(",", 1)
        target_window_eV = (ef_eV + float(a), ef_eV + float(b))
    elif args.target_bands:
        target_bands = parse_band_spec(args.target_bands)
    else:
        if report.get("target_window_eV") is not None:
            w = report["target_window_eV"]
            target_window_eV = (float(w[0]), float(w[1]))
        elif ref_sel.get("window") is not None:
            w = ref_sel["window"]
            target_window_eV = (float(w[0]), float(w[1]))
        elif ref_sel.get("hw") is not None:
            center = float(ref_sel.get("ef", ef_eV))
            hw = float(ref_sel["hw"])
            target_window_eV = (center - hw, center + hw)
        elif report.get("bands") is not None:
            target_bands = [int(b) for b in report["bands"]]

    extra_excl = [Path(p) for p in (args.exclude_kpts or [])]
    exclude_kpts = load_selection_kpts(model_dir, extra_files=extra_excl)
    check_trs = not args.no_trs_exclude

    nw, R, deg, H = load_hr_dat(hr_path)

    if args.ao_ref:
        raw_ref = load_ao_ref_file(
            Path(args.ao_ref),
            target_window_eV=target_window_eV,
            scope_offset=scope_offset,
        )
        kept_idx, k_audit = filter_offgrid_kpoints(
            raw_ref["kpoints"],
            kmesh,
            exclude_kpts=exclude_kpts,
            check_trs=check_trs,
            strict=args.strict_offgrid,
        )
        if not kept_idx:
            raise ValueError(
                f"Zero off-grid k-points remained after filtering {args.ao_ref} (audit={k_audit})"
            )
        kpts = raw_ref["kpoints"][kept_idx]
        ao_target = [raw_ref["ao_target_eV"][i] for i in kept_idx]
        ao_full = [raw_ref["ao_full_eV"][i] for i in kept_idx] if raw_ref.get("ao_full_eV") is not None else None
        ao_meta = raw_ref
    else:
        if ao_dir is None or not ao_dir.is_dir():
            raise FileNotFoundError(f"AO Hamiltonian directory not found: {ao_dir}")
        if args.kpts_file:
            kp_path = Path(args.kpts_file)
            if kp_path.suffix.lower() == ".json":
                kd = json.loads(kp_path.read_text(encoding="utf-8"))
                raw_k = kd["kpoints"] if isinstance(kd, dict) and "kpoints" in kd else (
                    kd["points"] if isinstance(kd, dict) and "points" in kd else kd
                )
                cand_k = np.asarray(raw_k, dtype=np.float64)
            else:
                with kp_path.open("r", encoding="utf-8") as fh:
                    cand_k = np.asarray([[float(r["kx"]), float(r["ky"]), float(r["kz"])] for r in csv.DictReader(fh)], dtype=np.float64)
            kept_idx, k_audit = filter_offgrid_kpoints(
                cand_k,
                kmesh,
                exclude_kpts=exclude_kpts,
                check_trs=check_trs,
                strict=args.strict_offgrid,
            )
            if not kept_idx:
                raise ValueError(f"Zero off-grid k-points remained in {kp_path} (audit={k_audit})")
            kpts = cand_k[kept_idx]
        else:
            kpts = generate_offgrid_kpoints(
                kmesh,
                n_k=args.n_k,
                exclude_kpts=exclude_kpts,
                mode=args.kmode,
                seed=args.seed,
                check_trs=check_trs,
            )
            _, k_audit = filter_offgrid_kpoints(
                kpts,
                kmesh,
                exclude_kpts=exclude_kpts,
                check_trs=check_trs,
                strict=True,
            )
            k_audit["generator_mode"] = args.kmode
            k_audit["generator_seed"] = int(args.seed)

        nb_default = int(
            args.num_band
            or report.get("outer_nb")
            or report.get("effective_nb")
            or report.get("parameters", {}).get("num_band")
            or scdm_cfg.get("num_band")
            or 48
        )
        solve_ef_eV: Optional[float] = None
        if target_window_eV is not None:
            solve_ef_eV = 0.5 * (target_window_eV[0] + target_window_eV[1])
        elif ref_sel.get("ref"):
            flat_ref = [float(x) for row in ref_sel["ref"] for x in row]
            if flat_ref:
                mid = 0.5 * (min(flat_ref) + max(flat_ref))
                if abs(mid - ef_eV) > 0.1:
                    solve_ef_eV = mid
        ao_meta = invoke_julia_ao_solver(
            ao_dir=ao_dir,
            kpts=kpts,
            ef_eV=ef_eV,
            solve_ef_eV=solve_ef_eV,
            target_window_eV=target_window_eV,
            target_bands=target_bands,
            num_band=nb_default,
            max_num_band=max(nb_default * 2, 160),
            spin_channel=args.spin_channel,
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
            julia_bin=args.julia_bin,
            save_ao_ref=Path(args.save_ao_ref) if args.save_ao_ref else None,
        )
        ao_target = ao_meta["ao_target_eV"]
        ao_full = ao_meta.get("ao_full_eV")

    wann_bands = eval_wannier_bands(R, deg, H, kpts)
    interp_time_per_k_s = benchmark_wannier_interp(R, deg, H, kpts, min_bench_k=200)

    metrics = score_offgrid_spectra(
        kpts=kpts,
        ao_target_list=ao_target,
        wann_list=wann_bands,
        ef_eV=ef_eV,
        target_window_eV=target_window_eV,
        ao_full_list=ao_full,
    )

    ao_dim = (
        args.ao_dim
        or ao_meta.get("n_ao")
        or report.get("input_dimension")
        or report.get("n_ao")
        or (int(round(float(report["dimension_ratio"]) * nw)) if report.get("dimension_ratio") else None)
    )
    n_atoms = args.n_atoms or ao_meta.get("n_atoms") or count_atoms_from_poscar(ao_dir)
    compression_ratio = round(float(ao_dim) / float(nw), 2) if (ao_dim and nw) else None

    ao_time_per_k_s = (
        float(args.ao_time_per_k_s)
        if args.ao_time_per_k_s is not None
        else (float(ao_meta["ao_time_per_k_s"]) if ao_meta.get("ao_time_per_k_s") is not None else None)
    )
    warm_cache_build = is_warm_cache_report(report, ao_time_per_k_s=ao_time_per_k_s)
    report_elapsed_raw = float(report["elapsed_seconds"]) if report.get("elapsed_seconds") is not None else None
    if args.build_time_s is not None:
        build_time_s: Optional[float] = float(args.build_time_s)
    elif getattr(args, "omit_build_time", False) or (warm_cache_build and not getattr(args, "allow_warm_build_time", False)):
        build_time_s = None
    else:
        build_time_s = report_elapsed_raw
    peak_mem_gb = (
        float(args.peak_mem_gb)
        if args.peak_mem_gb is not None
        else (
            round(float(report["peak_julia_rss_bytes"]) / (1024.0 ** 3), 2)
            if report.get("peak_julia_rss_bytes") is not None
            else None
        )
    )

    speed = compute_speed_metrics(
        ao_time_per_k_s=ao_time_per_k_s,
        build_time_s=build_time_s,
        interp_time_per_k_s=interp_time_per_k_s,
        speedup_nk=args.speedup_nk,
    )

    h_version = args.h_version or infer_h_version(ao_dir) or (ao_meta.get("h_version") or "")
    if args.manual_tuning is not None:
        manual_tuning = args.manual_tuning
    else:
        mp = report.get("manual_solver_parameters") or report.get("manual_parameters") or []
        manual_tuning = "none" if not mp else ";".join(str(x) for x in mp)

    system_name = args.system or (model_dir.name if model_dir else hr_path.parent.name)
    target_bands_label = args.target_bands_label or format_target_bands_label(
        target_bands, target_window_eV, ef_eV, ao_target
    )

    result: Dict[str, Any] = {
        "schema_version": "eval_offgrid_v1",
        "metadata": {
            "system": system_name,
            "category": args.category or "",
            "n_atoms": int(n_atoms) if n_atoms is not None else None,
            "ao_dim": int(ao_dim) if ao_dim is not None else None,
            "wannier_dim": int(nw),
            "compression_ratio": compression_ratio,
            "h_version": h_version,
            "ao_dir": str(ao_dir) if ao_dir else "",
            "model_dir": str(model_dir) if model_dir else str(hr_path.parent),
            "hr_dat": str(hr_path),
            "data_dir": args.data_dir or (str(model_dir) if model_dir else str(hr_path.parent)),
            "target_bands_label": target_bands_label,
            "target_bands_1based": target_bands,
            "target_window_abs_eV": list(target_window_eV) if target_window_eV is not None else None,
            "manual_tuning": manual_tuning,
            "git_commit": args.git_commit or get_git_commit(),
            "status": args.status or "evaluated",
        },
        "kpoint_audit": k_audit,
        "ao_reference": {
            "source": str(Path(args.ao_ref).resolve()) if args.ao_ref else "live_julia_direct_solve",
            "solver_backend": ao_meta.get("solver_backend"),
            "eig_residual_max": ao_meta.get("eig_residual_max"),
            "s_orth_err_max": ao_meta.get("s_orth_err_max"),
        },
        "metrics": metrics,
        "timing": {
            "ao_time_per_k_s": round(ao_time_per_k_s, 4) if ao_time_per_k_s is not None else None,
            "build_time_s": round(build_time_s, 2) if build_time_s is not None else None,
            "build_time_is_warm_cache": bool(warm_cache_build),
            "report_elapsed_seconds_raw": round(report_elapsed_raw, 2) if report_elapsed_raw is not None else None,
            "interp_time_per_k_s": float(f"{interp_time_per_k_s:.6g}"),
            "peak_mem_gb": round(peak_mem_gb, 2) if peak_mem_gb is not None else None,
            "speedup_post": speed["speedup_post"],
            "speedup_total": speed["speedup_total"],
            "speedup_total_nk": int(args.speedup_nk),
            "nk_breakeven": speed["nk_breakeven"],
        },
    }
    result["csv_row"] = build_csv_row(result)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate an AutoWannier model on strictly off-grid k-points against direct AO solve."
    )
    p.add_argument("--model-dir", help="AutoWannier model directory containing wannier90_hr.dat, report.json, reference.json")
    p.add_argument("--hr-dat", help="Explicit path to wannier90_hr.dat (overrides --model-dir/wannier90_hr.dat)")
    p.add_argument("--report-json", help="Explicit path to report.json")
    p.add_argument("--ao-dir", help="Path to DeepH-pack AO Hamiltonian directory (auto-read from report.json if omitted)")
    p.add_argument("--ao-ref", help="Precomputed exact AO reference JSON or CSV (skips live Julia solve)")
    p.add_argument("--save-ao-ref", help="Optional path to save live Julia AO reference JSON for reuse")
    p.add_argument("--cache-dir", help="Optional eigen_cache directory for live Julia AO solve")
    p.add_argument("--julia-bin", help="Path to julia binary (default: $AW_JULIA or julia)")
    p.add_argument("--spin-channel", choices=["up", "down"], help="Collinear spin channel (if applicable)")

    p.add_argument("--kmesh", help="Construction k-mesh as nx,ny,nz or nx x ny x nz (auto-read from report.json)")
    p.add_argument("--kpts-file", help="Optional explicit off-grid k-points JSON/CSV")
    p.add_argument("--exclude-kpts", action="append", help="Extra k-point JSON/CSV files to exclude (repeatable)")
    p.add_argument("--kmode", choices=["random", "halton"], default="random", help="Off-grid k-point generator mode (default: random)")
    p.add_argument("--n-k", type=int, default=12, help="Number of off-grid k-points to generate (default: 12)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Deterministic seed for k-point generation (default: {DEFAULT_SEED})")
    p.add_argument("--no-trs-exclude", action="store_true", help="Disable TRS (-k) check when excluding selection k-points")
    p.add_argument("--strict-offgrid", action="store_true", help="Error instead of filtering if input k-points hit build mesh or selection set")

    p.add_argument("--ef", type=float, help="True Fermi energy E_F in eV (energy zero)")
    p.add_argument("--target-window", help="Absolute target energy window 'lo,hi' in eV")
    p.add_argument("--target-window-rel", help="Target energy window relative to E_F 'dlo,dhi' in eV")
    p.add_argument("--target-bands", help="1-based global target band indices, e.g. '22323:22338' or '1,2,3,4'")
    p.add_argument("--scope-offset", help="For AO CSV with j4_idx/ao_b*, relative index slice 'lo,hi' (e.g. '-4,12')")
    p.add_argument("--num-band", type=int, help="Initial num_band for sparse AO shift-invert solver")

    p.add_argument("--system", help="System name for CSV row")
    p.add_argument("--category", help="System category for CSV row (e.g. 2D_moire, 2D_defect, 3D_defect, 3D_metal)")
    p.add_argument("--n-atoms", type=int, help="Override atom count")
    p.add_argument("--ao-dim", type=int, help="Override AO dimension")
    p.add_argument("--h-version", help="Override H version identifier")
    p.add_argument("--target-bands-label", help="Override target_bands CSV label")
    p.add_argument("--ao-time-per-k-s", type=float, help="Override direct AO solve time per k-point (seconds)")
    p.add_argument("--build-time-s", type=float, help="Override cold-start AutoWannier build time (seconds)")
    p.add_argument("--allow-warm-build-time", action="store_true", help="Allow warm-cache report.json elapsed_seconds as build_time_s")
    p.add_argument("--omit-build-time", action="store_true", help="Leave build_time_s/speedup_total/nk_breakeven blank")
    p.add_argument("--peak-mem-gb", type=float, help="Override peak memory (GB)")
    p.add_argument("--speedup-nk", type=int, default=DEFAULT_SPEEDUP_NK, help=f"Reference N_k for speedup_total (default: {DEFAULT_SPEEDUP_NK})")
    p.add_argument("--manual-tuning", help="Manual tuning summary string")
    p.add_argument("--git-commit", help="Override git commit hash")
    p.add_argument("--data-dir", help="Override data_dir path in CSV")
    p.add_argument("--status", help="Override status field in CSV (default: evaluated)")

    p.add_argument("--out-json", help="Output JSON path (default: <model-dir>/eval_offgrid.json or stdout)")
    p.add_argument("--update-csv", help="Optional path to results.csv to upsert the evaluated row immediately")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = run_evaluation(args)

    out_json = Path(args.out_json) if args.out_json else (
        (Path(args.model_dir) / "eval_offgrid.json") if args.model_dir else None
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if args.update_csv:
        if str(TOOLS_DIR) not in sys.path:
            sys.path.insert(0, str(TOOLS_DIR))
        from update_results_csv import upsert_rows
        upsert_rows(Path(args.update_csv), [result["csv_row"]], speedup_nk=args.speedup_nk)

    m = result["metrics"]
    meta = result["metadata"]
    t = result["timing"]
    print(
        f"[eval_offgrid] {meta['system']} | ao={meta['ao_dim']} -> nw={meta['wannier_dim']} "
        f"({meta['compression_ratio']}x) | n_offgrid_k={m['n_offgrid_k']} | "
        f"RMS={m['rms_mev']} P95={m['p95_mev']} Max={m['max_mev']} meV | "
        f"spurious={m['spurious_bands']} missing={m['missing_bands']} | "
        f"BW={m['target_bandwidth_ev']} eV | ao/k={('N/A' if t['ao_time_per_k_s'] is None else f"{t['ao_time_per_k_s']}s")} interp/k={t['interp_time_per_k_s']}s"
    )
    if out_json is not None:
        print(f"[eval_offgrid] Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
