#!/usr/bin/env python3
"""Candidate generation, unified internal evaluation, real-space cutoff sweep and query-aware
cost selection for adaptive downfolding (tasks 08, 09, 11, 12).

Unified internal reference for every candidate (original, direct truncation, Lowdin,
external nonlinear models):
  abs_*  : absolute error vs AO at build points (recovered frozen targets) and at the
           parent's own selection k-path (reference.json);
  mid_*  : added error vs the parent model at build-mesh midpoints.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lowdin_downfold import lowdin_hk_list
from offgrid_kpoints import benchmark_wannier_interp, eval_wannier_bands
from offgrid_metrics import score_offgrid_spectra
from adaptive_downfold_core import truncate_hr_blocks

QUERY_SCALES = (10_000, 100_000, 1_000_000)


# ----------------------------------------------------------------------------- ranks
def retained_weight(lam: np.ndarray, r: int) -> float:
    s = float(np.sum(lam))
    return float(np.sum(lam[:r]) / s) if s > 0.0 else 1.0


def propose_ranks(nw: int, n_t_max: int, lam: np.ndarray, *,
                  weights: Sequence[float] = (0.99, 0.999, 0.9999), max_coarse: int = 4) -> List[int]:
    """Few coarse ranks from the in-window state count, the density-matrix decay and nw."""
    r_min = max(1, int(n_t_max))
    cand = {r_min}
    cum = np.cumsum(lam) / max(float(np.sum(lam)), 1e-300)
    for w in weights:
        idx = int(np.searchsorted(cum, w) + 1)
        cand.add(max(r_min, idx))
    ranks = sorted(r for r in cand if 0 < r < nw)
    if len(ranks) < 2 and nw - 1 > r_min:  # flat decay: geometric ladder between r_min and nw
        r = r_min
        while r < nw and len(ranks) < max_coarse:
            ranks.append(r)
            r = max(r + 1, int(math.ceil(1.5 * r)))
        ranks = sorted(set(x for x in ranks if x < nw))
    if len(ranks) > max_coarse:
        keep = np.linspace(0, len(ranks) - 1, max_coarse).round().astype(int)
        ranks = [ranks[i] for i in sorted(set(keep))]
    return ranks


def refine_rank(feasible_by_rank: Dict[int, bool]) -> Optional[int]:
    """One extra rank between the largest infeasible rank below the smallest feasible one."""
    feas = sorted(r for r, ok in feasible_by_rank.items() if ok)
    if not feas:
        return None
    lo = [r for r, ok in feasible_by_rank.items() if not ok and r < feas[0]]
    if not lo:
        return None
    mid = (max(lo) + feas[0]) // 2
    return mid if mid not in feasible_by_rank and max(lo) < mid < feas[0] else None


def non_monotonic(feasible_by_rank: Dict[int, bool]) -> bool:
    rs = sorted(feasible_by_rank)
    seen_ok = False
    for r in rs:
        if feasible_by_rank[r]:
            seen_ok = True
        elif seen_ok:
            return True
    return False


# ----------------------------------------------------------------------------- evaluation
def _score(kpts, targets, eigs, ctx, full) -> Dict[str, Any]:
    win = ctx["win_abs"] if ctx["mode"] == "energy_window" else None
    return score_offgrid_spectra(kpts, targets, eigs, ctx["ef"], win, ao_full_list=full)


def _mid_targets(ctx) -> List[np.ndarray]:
    """Parent target states at midpoints (window, or the band positions seen at build points)."""
    par = ctx["mid_parent"]
    if ctx["mode"] == "energy_window":
        lo, hi = ctx["win_abs"]
        return [e[(e >= lo) & (e <= hi)] for e in par]
    pos_sets: Dict[Tuple[int, ...], int] = {}
    for e, tg in zip(ctx["build_full"], ctx["build_targets"]):
        p = tuple(int(np.argmin(np.abs(e - t))) for t in tg)
        pos_sets[p] = pos_sets.get(p, 0) + 1
    pos = list(max(pos_sets, key=pos_sets.get)) if pos_sets else []
    return [e[pos] for e in par]


def evaluate_model(ctx: Dict[str, Any], R, deg, H, *, bench_k: int = 200) -> Dict[str, Any]:
    t0 = time.perf_counter()
    eb = eval_wannier_bands(R, deg, H, ctx["build_k"])
    sb = _score(ctx["build_k"], ctx["build_targets"], eb, ctx, ctx["build_full"])
    n_b, sq_b = sb["n_matched_states"], (sb["rms_mev"] or 0.0) ** 2 * sb["n_matched_states"]
    out: Dict[str, Any] = {"build_rms_mev": round(float(sb["rms_mev"] or 0.0), 4),
                           "build_sp": int(sb["spurious_bands"]), "build_ms": int(sb["missing_bands"])}
    n_s = sq_s = 0.0
    sp, ms = out["build_sp"], out["build_ms"]
    if ctx.get("sel_k") is not None:
        es = eval_wannier_bands(R, deg, H, ctx["sel_k"])
        ss = _score(ctx["sel_k"], ctx["sel_targets"], es, ctx, ctx["sel_full"])
        n_s, sq_s = ss["n_matched_states"], (ss["rms_mev"] or 0.0) ** 2 * ss["n_matched_states"]
        out.update({"sel_rms_mev": round(float(ss["rms_mev"] or 0.0), 4), "sel_max_mev": round(float(ss["max_mev"] or 0.0), 4),
                    "sel_sp": int(ss["spurious_bands"]), "sel_ms": int(ss["missing_bands"])})
        sp, ms = sp + out["sel_sp"], ms + out["sel_ms"]
    out["abs_rms_mev"] = round(math.sqrt((sq_b + sq_s) / max(n_b + n_s, 1)), 4)
    out["abs_bnd_esc"] = int(sb.get("boundary_escaping_missing") or 0) + (int(ss.get("boundary_escaping_missing") or 0) if ctx.get("sel_k") is not None else 0)
    out["abs_sp"], out["abs_ms"] = int(sp), int(ms)
    em = eval_wannier_bands(R, deg, H, ctx["mid_k"])
    sm = _score(ctx["mid_k"], _mid_targets(ctx), em, ctx, list(ctx["mid_parent"]))
    out.update({"mid_rms_mev": round(float(sm["rms_mev"] or 0.0), 4), "mid_sp": int(sm["spurious_bands"]),
                "mid_ms": int(sm["missing_bands"])})
    out["interp_us"] = round(benchmark_wannier_interp(R, deg, H, ctx["mid_k"], min_bench_k=bench_k) * 1e6, 2)
    out["t_eval_s"] = round(time.perf_counter() - t0, 3)
    return out


def is_feasible(m: Dict[str, Any], tol_meV: float, parent: Optional[Dict[str, Any]] = None,
                sel_slack: float = 1.1) -> bool:
    """Judged separately on each internal set (a blended RMS would hide the parent's own selection
    error behind its exact build points):
      build points (exact AO)    : RMS <= tol;
      selection k-path (AO)      : RMS <= max(tol, sel_slack * parent RMS) - a reduction cannot be
                                   asked to beat its parent, only not to degrade it;
      midpoints (vs parent)      : added RMS <= tol and no state lost/added;
      sp / ms on build+selection : not more than the parent.
    """
    sp0 = parent.get("abs_sp", 0) if parent else 0
    ms0 = parent.get("abs_ms", 0) if parent else 0
    sel_cap = max(tol_meV, sel_slack * float(parent.get("sel_rms_mev", 0.0))) if parent else tol_meV
    ok_sel = m.get("sel_rms_mev") is None or float(m["sel_rms_mev"]) <= sel_cap
    return (m.get("build_rms_mev") is not None and float(m["build_rms_mev"]) <= tol_meV and ok_sel
            and int(m.get("abs_sp", 0)) <= sp0 and int(m.get("abs_ms", 0)) <= ms0
            and int(m.get("mid_sp", 0)) == 0 and int(m.get("mid_ms", 0)) == 0
            and float(m.get("mid_rms_mev", 0.0)) <= tol_meV)


def lowdin_kspace_check(ctx, V: np.ndarray, r: int, e0: float, eta_eV: float) -> Dict[str, Any]:
    """Static Lowdin straight in k-space (no Fourier error) at build and selection points."""
    t0 = time.perf_counter()
    heff, min_pole = lowdin_hk_list(ctx["Hk_mesh"], V, r, e0=e0, eta_eV=eta_eV)
    t_k = time.perf_counter() - t0
    eb = [np.linalg.eigvalsh(h) for h in heff]
    sb = _score(ctx["build_k"], ctx["build_targets"], eb, ctx, ctx["build_full"])
    out = {"k_build_rms_mev": round(float(sb["rms_mev"] or 0.0), 4), "k_build_sp": int(sb["spurious_bands"]),
           "k_build_ms": int(sb["missing_bands"]), "t_kspace_s": round(t_k, 4),
           "t_per_k_s": t_k / max(1, len(ctx["build_k"])), "min_pole_eV": min_pole}
    if ctx.get("sel_k") is not None:
        from lowdin_downfold import compute_bloch_matrices
        hs = compute_bloch_matrices(ctx["R"], ctx["deg"], ctx["H"], ctx["sel_k"])
        he, _ = lowdin_hk_list(hs, V, r, e0=e0, eta_eV=eta_eV)
        ss = _score(ctx["sel_k"], ctx["sel_targets"], [np.linalg.eigvalsh(h) for h in he], ctx, ctx["sel_full"])
        out.update({"k_sel_rms_mev": round(float(ss["rms_mev"] or 0.0), 4), "k_sel_sp": int(ss["spurious_bands"]),
                    "k_sel_ms": int(ss["missing_bands"])})
    return out


def cutoff_sweep(ctx, cells, degs, H_R, *, cutoffs_meV: Sequence[float] = (0.0, 0.03, 0.1, 0.3),
                 bench_k: int = 200) -> List[Dict[str, Any]]:
    """Truncate one untruncated real-space Lowdin model at several cutoffs (R/-R kept in pairs)."""
    R0 = np.asarray(cells, dtype=np.float64)
    e_ref = eval_wannier_bands(R0, np.asarray(degs, dtype=np.float64), H_R, ctx["mid_k"])
    out = []
    for c in cutoffs_meV:
        cl, dg, hr, nkept = truncate_hr_blocks(cells, degs, H_R, float(c) / 1000.0)
        Rc, dc = np.asarray(cl, dtype=np.float64), np.asarray(dg, dtype=np.float64)
        m = evaluate_model(ctx, Rc, dc, hr, bench_k=bench_k)
        ec = eval_wannier_bands(Rc, dc, hr, ctx["mid_k"])
        m.update({"hr_cutoff_meV": float(c), "nr_kept": int(nkept), "nr_before": len(cells),
                  "hr_nnz_blocks_bytes": int(hr.nbytes),
                  "band_change_vs_uncut_mev": round(float(np.max(np.abs(ec - e_ref))) * 1000.0, 4),
                  "_blocks": (cl, dg, hr)})
        out.append(m)
    return out


# ----------------------------------------------------------------------------- cost
def incremental_cost_s(c: Dict[str, Any], n_query: int) -> float:
    """Time still to pay for a user who already has the parent model."""
    return float(c.get("t_reduce_s", 0.0)) + float(c.get("t_own_build_s", 0.0)) + n_query * float(c["interp_us"]) * 1e-6


def scratch_cost_s(c: Dict[str, Any], n_query: int, t_parent_build: float) -> float:
    """Time for a user starting from the AO Hamiltonian (nonlinear models need no parent)."""
    base = float(c["t_own_build_s"]) if c.get("t_own_build_s") else t_parent_build
    return base + float(c.get("t_reduce_s", 0.0)) + n_query * float(c["interp_us"]) * 1e-6


def cost_table(cands: Sequence[Dict[str, Any]], t_parent_build: float) -> List[Dict[str, Any]]:
    rows = []
    for c in cands:
        row = {"label": c["label"], "interp_us": c["interp_us"], "t_reduce_s": c.get("t_reduce_s", 0.0)}
        for n in QUERY_SCALES:
            row[f"inc_{n}"] = round(incremental_cost_s(c, n), 3)
            row[f"scratch_{n}"] = round(scratch_cost_s(c, n, t_parent_build), 3)
        rows.append(row)
    return rows


def crossover_queries(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[float]:
    """Query count where two candidates cost the same (incremental scenario)."""
    da = float(a.get("t_reduce_s", 0.0)) + float(a.get("t_own_build_s", 0.0))
    db = float(b.get("t_reduce_s", 0.0)) + float(b.get("t_own_build_s", 0.0))
    ia, ib = float(a["interp_us"]) * 1e-6, float(b["interp_us"]) * 1e-6
    if abs(ia - ib) < 1e-15:
        return None
    n = (db - da) / (ia - ib)
    return n if n > 0 else None


def stop_before(best: Optional[Dict[str, Any]], n_query: int, predicted_next_s: float,
                interp_lower_bound_us: float = 0.0) -> bool:
    """Stop rule: skip the next reduction when even its best case cannot beat a feasible model.

    With interp_lower_bound_us = 0 this is the plain rule "the feasible cheap model's remaining
    query time is below the next reduction cost"; a positive lower bound (e.g. direct truncation
    at the same rank) also charges the reduced model's own queries.
    """
    if best is None:
        return False
    best_cost = float(best.get("t_reduce_s", 0.0)) + float(best.get("t_own_build_s", 0.0)) + n_query * float(best["interp_us"]) * 1e-6
    rest = n_query * float(best["interp_us"]) * 1e-6
    return rest < predicted_next_s or best_cost <= predicted_next_s + n_query * interp_lower_bound_us * 1e-6


def select_winner(cands: Sequence[Dict[str, Any]], n_query: int, *, has_parent: bool,
                  t_parent_build: float) -> Optional[Dict[str, Any]]:
    feas = [c for c in cands if c.get("feasible")]
    if not feas:
        return next((c for c in cands if c["method"] == "original"), None)
    key = (lambda c: incremental_cost_s(c, n_query)) if has_parent else (lambda c: scratch_cost_s(c, n_query, t_parent_build))
    return min(feas, key=key)


def winners_by_query(cands: Sequence[Dict[str, Any]], n_queries: Sequence[int], *, has_parent: bool,
                     t_parent_build: float) -> Dict[str, Any]:
    """Re-select from the SAME candidates for several query volumes (no recomputation)."""
    out = {}
    for n in n_queries:
        w = select_winner(cands, int(n), has_parent=has_parent, t_parent_build=t_parent_build)
        if w is not None:
            cost = incremental_cost_s(w, int(n)) if has_parent else scratch_cost_s(w, int(n), t_parent_build)
            out[str(int(n))] = {"label": w["label"], "rank": w["rank"], "cost_s": round(cost, 3)}
    return out
