#!/usr/bin/env python3
"""Adaptive downfolding CLI (tasks 08, 09, 11, 12).

Input: a built parent model directory, the target accuracy and the expected number of
future k-point queries. Everything needed (E_F, target window or band indices, lattice,
build mesh) is read from the model or given explicitly; independent off-grid AO data is
only used, if given, for the final report after selection.

Flow: rank proposal from the build mesh -> direct truncation for every rank (cheap) ->
one refinement rank -> rank-up when the eliminated space has poles in the window ->
static Lowdin (k-space check first, then adaptive real-space export and a cutoff sweep)
for the ranks where it can pay off -> external nonlinear models on the same internal
reference -> query-aware selection -> export + read-back plot of the chosen model.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from adaptive_downfold_core import (  # noqa: E402,F401  (re-exported for tests/back-compat)
    adaptive_lowdin_export,
    axis_boundary_hopping_meV,
    compute_self_energy_descriptors,
    select_best_by_total_cost,
    select_reduction_method_v7,
    total_model_cost_s,
    truncate_hr_blocks,
    write_hr_from_blocks,
)
from downfold_context import load_model_context, target_density_matrix  # noqa: E402
from downfold_search import (  # noqa: E402
    cost_table, crossover_queries, cutoff_sweep, evaluate_model, incremental_cost_s, is_feasible,
    lowdin_kspace_check, non_monotonic, propose_ranks, refine_rank, retained_weight, scratch_cost_s,
    select_winner, stop_before, winners_by_query,
)
from offgrid_kpoints import benchmark_wannier_interp, eval_wannier_bands, load_hr_dat  # noqa: E402

LOWDIN_ROUTES = ("lowdin_realspace", "lowdin_realspace_trial")


def _q_poles_in_window(Hk_mesh: np.ndarray, V: np.ndarray, r: int, win: Tuple[float, float]) -> int:
    Vq = V[:, r:]
    n_max = 0
    for Hk in Hk_mesh:
        q = np.linalg.eigvalsh(np.conj(Vq.T) @ Hk @ Vq)
        n_max = max(n_max, int(np.sum((q >= win[0]) & (q <= win[1]))))
    return n_max


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def run_adaptive_pipeline(
    model_dir: Path,
    ranks: Optional[Sequence[int]] = None,
    *,
    tol_meV: float = 2.0,
    n_query: int = 10_000,
    has_parent: bool = True,
    eta_eV: float = 1e-3,
    max_ov: int = 3,
    cutoffs_meV: Sequence[float] = (0.0, 0.03, 0.1, 0.3),
    max_lowdin: int = 3,
    export_dir: Optional[Path] = None,
    extra_nonlinear_dirs: Sequence[Path] = (),
    ao_ref_path: Optional[Path] = None,
    ef: Optional[float] = None,
    window: Optional[Tuple[float, float]] = None,
    kmesh: Optional[Sequence[int]] = None,
    lattice_path: Optional[Path] = None,
    force_lowdin: bool = False,
) -> Dict[str, Any]:
    t_all = time.perf_counter()
    lat = None
    if lattice_path is not None:
        from lowdin_downfold import load_lattice_from_input
        lat = load_lattice_from_input(Path(lattice_path))
    ctx = load_model_context(Path(model_dir), ef=ef, window=window, kmesh=kmesh, lattice_cols=lat)
    nw, R, deg, H, Hk_mesh = ctx["nw"], ctx["R"], ctx["deg"], ctx["H"], ctx["Hk_mesh"]
    tg_all = np.concatenate([t for t in ctx["build_targets"] if len(t)]) if ctx["n_t_max"] else np.zeros(0)
    win_d = ctx["win_abs"] or (float(tg_all.min()), float(tg_all.max()))
    e0 = 0.5 * (win_d[0] + win_d[1])
    lam, V = target_density_matrix(Hk_mesh, ctx["build_targets"])
    models: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    parent = evaluate_model(ctx, R, deg, H)
    cands: List[Dict[str, Any]] = [{"label": "original", "method": "original", "rank": nw, "t_reduce_s": 0.0, **parent}]
    models["original"] = (R, deg, H)
    ranks_auto = ranks is None
    coarse = [int(r) for r in (ranks or propose_ranks(nw, ctx["n_t_max"], lam)) if 0 < int(r) < nw]
    rank_rep: Dict[int, Dict[str, Any]] = {}
    feas_by_rank: Dict[int, bool] = {}

    def direct(r: int, origin: str) -> None:
        desc = compute_self_energy_descriptors(Hk_mesh, V, r, win_d, e0, eta_eV=eta_eV)
        w_ret = retained_weight(lam, r)
        route = select_reduction_method_v7(w_ret, desc["delta_q_eV"], desc["c_pq_eV"], desc["d_pole_eV"],
                                           desc["delta_sigma_eV"], tol_eV=tol_meV / 1000.0, eta_eV=eta_eV)
        t0 = time.perf_counter()
        Vr = V[:, :r]
        H_tr = np.einsum("ai,rab,bj->rij", np.conj(Vr), H, Vr, optimize=True)
        t_tr = time.perf_counter() - t0
        m = evaluate_model(ctx, R, deg, H_tr)
        lab = f"direct_r{r}"
        c = {"label": lab, "method": "direct_spectral_truncation", "rank": r, "t_reduce_s": round(t_tr, 4), **m}
        c["feasible"] = is_feasible(c, tol_meV, parent)
        cands.append(c)
        models[lab] = (R, deg, H_tr)
        feas_by_rank[r] = c["feasible"]
        rank_rep[r] = {"rank": r, "origin": origin, "w_retained": round(w_ret, 6), "route": route,
                       "q_poles_in_window": _q_poles_in_window(Hk_mesh, V, r, win_d),
                       **{k: (round(v, 5) if isinstance(v, float) and math.isfinite(v) else None) for k, v in desc.items()},
                       "direct_feasible": c["feasible"], "direct_abs_rms_mev": c["abs_rms_mev"]}

    for r in coarse:
        direct(r, "coarse")
    if ranks_auto:
        rf = refine_rank(feas_by_rank)
        if rf is not None:
            direct(rf, "refine")
    for r in sorted(list(rank_rep)):
        npole = rank_rep[r]["q_poles_in_window"]
        r_up = r + npole
        if npole > 0 and r_up < nw and r_up not in rank_rep:
            direct(r_up, f"rank_up_from_{r}")

    # ---- static Lowdin where it can pay off.
    # Only ranks below the smallest direct-feasible rank can beat direct truncation on interpolation
    # cost; the smallest direct-feasible rank is added when Lowdin is recommended, the window edge is
    # close to a Q pole, or the query volume is large ("most promising Lowdin even if direct passes").
    r_dir = min([r for r, ok in feas_by_rank.items() if ok], default=nw)
    # every rank below the smallest direct-feasible one gets the cheap k-space check; the pole route
    # is kept as a descriptor (and drives rank-up) but no longer vetoes the trial-and-verify
    lo_ranks = {r for r in rank_rep if r < r_dir}
    trigger = n_query >= 100_000 or any(
        rr["route"] == "lowdin_realspace" or (rr.get("d_pole_eV") is not None and rr["d_pole_eV"] < (win_d[1] - win_d[0]))
        for rr in rank_rep.values())
    if trigger and r_dir < nw:
        lo_ranks.add(r_dir)
    if force_lowdin:  # research mode: static Lowdin on every rank, no stop rule
        lo_ranks = set(rank_rep)
        max_lowdin = max(max_lowdin, len(rank_rep))
    work = Path(export_dir) / "work" if export_dir else Path(tempfile.mkdtemp(prefix="aw_downfold_"))
    lowdin_log: Dict[int, Dict[str, Any]] = {}
    kpass: Dict[int, bool] = {}
    n_per = sum(1 for m in ctx["kmesh"] if m > 1)
    calib = {"c": 8.0}  # export time ~ c * t_kspace * max_ov^n_periodic; recalibrated after each export

    def kcheck(r: int) -> None:
        # Static Lowdin straight in k-space has no Fourier error: if it is already off here,
        # oversampling cannot help -> rank up / nonlinear instead.
        kchk = lowdin_kspace_check(ctx, V, r, e0, eta_eV)
        sel_cap = max(tol_meV, 1.1 * float(parent.get("sel_rms_mev", 0.0)))
        ok = not (kchk["k_build_rms_mev"] > tol_meV or kchk.get("k_sel_rms_mev", 0.0) > sel_cap
                  or kchk["k_build_ms"] > parent.get("build_ms", 0) or kchk.get("k_sel_ms", 0) > parent.get("sel_ms", 0))
        kpass[r] = ok
        lowdin_log[r] = {"rank": r, **kchk, "decision": "k-space ok" if ok else
                         "static_lowdin_inaccurate_in_kspace -> rank up or nonlinear (no oversampling)"}

    for r in sorted(lo_ranks):
        kcheck(r)
    if ranks_auto:  # one refinement on "feasible by direct truncation or by k-space static Lowdin"
        rf2 = refine_rank({r: feas_by_rank.get(r, False) or kpass.get(r, False) for r in set(feas_by_rank) | set(kpass)})
        if rf2 is not None and rf2 not in rank_rep:
            direct(rf2, "refine_any")
            if not feas_by_rank.get(rf2, False):
                kcheck(rf2)
    n_export = 0
    lowdin_ok_rank: Optional[int] = None
    for r in sorted(x for x, ok in kpass.items() if ok):
        entry = lowdin_log[r]
        if lowdin_ok_rank is not None and not force_lowdin:
            entry["decision"] = f"k-space ok; not exported (Lowdin already feasible at smaller rank {lowdin_ok_rank})"
            continue
        if n_export >= max_lowdin:
            entry["decision"] = f"k-space ok; export skipped (max_lowdin={max_lowdin})"
            continue
        pred = calib["c"] * entry["t_kspace_s"] * (max_ov ** n_per)
        entry["predicted_export_s"] = round(pred, 3)
        best = select_winner([c for c in cands if c.get("feasible")], n_query, has_parent=True, t_parent_build=ctx["t_build_s"])
        t_lb = next((float(c["interp_us"]) for c in cands if c["label"] == f"direct_r{r}"), 0.0)
        entry["interp_lower_bound_us"] = t_lb
        if not force_lowdin and best is not None and best["method"] != "original" and stop_before(best, n_query, pred, t_lb):
            entry["decision"] = (f"skipped by stop rule: {best['label']} costs {incremental_cost_s(best, n_query):.2f}s <= "
                                 f"predicted Lowdin {pred:.2f}s + queries at >= {t_lb:.1f} us/k")
            continue
        n_export += 1
        exp = adaptive_lowdin_export(work / f"lowdin_r{r}", R, deg, H, V, r, ctx["kmesh"], win_d, e0,
                                     tol_meV=tol_meV, eta_eV=eta_eV, max_ov=max_ov, hr_cutoff_eV=0.0,
                                     lattice_cols=ctx["lattice_cols"])
        calib["c"] = max(1.0, float(exp["t_reduce_s"]) / max(entry["t_kspace_s"] * (max_ov ** n_per), 1e-9))
        _, Re, dege, He = load_hr_dat(work / f"lowdin_r{r}" / "wannier90_hr.dat")
        cells = [tuple(int(x) for x in row) for row in Re]
        for v in cutoff_sweep(ctx, cells, list(dege), He, cutoffs_meV=cutoffs_meV):
            lab = f"lowdin_r{r}_ov{''.join(map(str, exp['ov_axes']))}_cut{v['hr_cutoff_meV']:g}"
            cl, dg, hr = v["_blocks"]
            models[lab] = (np.asarray(cl, dtype=np.float64), np.asarray(dg, dtype=np.float64), hr)
            c = {"label": lab, "method": "lowdin_realspace", "rank": r, "ov_axes": exp["ov_axes"],
                 "t_reduce_s": exp["t_reduce_s"], "lowdin_history": exp["history"], **v}
            c["feasible"] = is_feasible(c, tol_meV, parent)
            if c["feasible"]:
                lowdin_ok_rank = r
            cands.append(c)
        entry["decision"] = f"exported ov={exp['ov_axes']}"
    lowdin_log = [lowdin_log[r] for r in sorted(lowdin_log)]  # type: ignore[assignment]
    for e in lowdin_log:  # type: ignore[union-attr]
        e.pop("t_per_k_s", None)

    for nd in extra_nonlinear_dirs:
        nd = Path(nd)
        if not (nd / "wannier90_hr.dat").is_file():
            continue
        nw_n, Rn, dn, Hn = load_hr_dat(nd / "wannier90_hr.dat")
        rep_n = json.loads((nd / "report.json").read_text(encoding="utf-8")) if (nd / "report.json").is_file() else {}
        lab = f"nonlinear:{nd.name}"
        c = {"label": lab, "method": "nonlinear_reopt", "rank": nw_n, "t_reduce_s": 0.0,
             "t_own_build_s": float(rep_n.get("elapsed_seconds") or 0.0), **evaluate_model(ctx, Rn, dn, Hn)}
        # an external model only competes if it targets the same states as the parent
        prep = ctx["report"]
        if ctx["mode"] == "band_index":
            same = list(rep_n.get("bands") or []) == list(prep.get("bands") or [])
        else:
            tw_n = rep_n.get("target_window_eV")
            same = tw_n is not None and ctx["win_abs"] is not None and all(abs(float(a) - float(b)) < 1e-6 for a, b in zip(tw_n, ctx["win_abs"]))
        c["target_matches_parent"] = bool(same)
        c["feasible"] = bool(same) and is_feasible(c, tol_meV, parent)
        cands.append(c)
        models[lab] = (Rn, dn, Hn)
    cands[0]["feasible"] = is_feasible(cands[0], tol_meV, parent)

    def win_now() -> Optional[Dict[str, Any]]:
        return select_winner(cands, n_query, has_parent=has_parent, t_parent_build=ctx["t_build_s"])

    winner = win_now()
    feas_sorted = sorted([c for c in cands if c.get("feasible")],
                         key=lambda c: incremental_cost_s(c, n_query) if has_parent else scratch_cost_s(c, n_query, ctx["t_build_s"]))
    if len(feas_sorted) >= 2:
        a, b = feas_sorted[0], feas_sorted[1]
        ca, cb = incremental_cost_s(a, n_query), incremental_cost_s(b, n_query)
        if abs(ca - cb) <= 0.1 * min(ca, cb):
            for c in (a, b):
                Rm, dm, Hm = models[c["label"]]
                c["interp_us"] = round(float(np.median([benchmark_wannier_interp(Rm, dm, Hm, ctx["mid_k"], min_bench_k=2000)
                                                         for _ in range(3)])) * 1e6, 2)
                c["interp_retimed"] = True
            winner = win_now()

    plan = None
    if winner is not None and winner["method"] == "original":
        nl = sorted(r for r, rr in rank_rep.items() if rr["route"] == "nonlinear_reopt")
        if nl:
            plan = {"suggested_num_wann": int(nl[-1]), "note": "static reductions infeasible; run the existing nonlinear re-optimisation "
                    "(autowannier with this num_wann, same input/target/mesh, reusing the parent's eigen cache)"}
    search_wall = time.perf_counter() - t_all
    out: Dict[str, Any] = {
        "system": Path(model_dir).name, "model_dir": str(model_dir), "orig_nw": nw, "kmesh": ctx["kmesh"],
        "mode": ctx["mode"], "ef_eV": ctx["ef"], "window_eV": ctx["win_abs"], "n_target_max": ctx["n_t_max"],
        "provenance": ctx["provenance"], "tol_meV": tol_meV, "n_query": n_query, "has_parent": has_parent,
        "ranks_auto": ranks_auto, "force_lowdin": force_lowdin, "ranks": [rank_rep[r] for r in sorted(rank_rep)],
        "non_monotonic_ranks": non_monotonic(feas_by_rank), "lowdin": lowdin_log, "candidates": cands,
        "winner": winner["label"] if winner else None, "nonlinear_plan": plan,
        "cost_table": cost_table(cands, ctx["t_build_s"]),
        "winners_by_query": winners_by_query(cands, (1_000, 10_000, 100_000, 1_000_000), has_parent=has_parent, t_parent_build=ctx["t_build_s"]),
        "search_wall_s": round(search_wall, 3), "t_parent_build_s": ctx["t_build_s"],
    }
    if winner is not None:
        xs = []
        for c in cands:
            if c.get("feasible") and c is not winner and float(c["interp_us"]) < float(winner["interp_us"]):
                n_x = crossover_queries(winner, c)
                xs.append({"vs": c["label"], "crossover_queries": round(n_x) if n_x else None})
        out["crossovers_vs_winner"] = sorted(xs, key=lambda x: x["crossover_queries"] or float("inf"))
    if winner is not None:
        out["winner_cost"] = {
            "predicted_incremental_s": round(incremental_cost_s(winner, n_query), 3),
            "predicted_scratch_s": round(scratch_cost_s(winner, n_query, ctx["t_build_s"]), 3),
            "actual_incremental_s": round(search_wall + n_query * winner["interp_us"] * 1e-6, 3),
            "actual_scratch_s": round(ctx["t_build_s"] + search_wall + n_query * winner["interp_us"] * 1e-6, 3),
        }
    if export_dir is not None and winner is not None:
        from downfold_export import export_selected
        out["export"] = export_selected(Path(export_dir), ctx, winner, models[winner["label"]], models["original"])
    if ao_ref_path is not None and Path(ao_ref_path).is_file():
        from downfold_export import final_offgrid_report
        out["final_offgrid"] = final_offgrid_report(Path(ao_ref_path), ctx, cands, models)
    if export_dir is None:
        shutil.rmtree(work, ignore_errors=True)
    return _clean(out)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Adaptive downfolding of a built AutoWannier model")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--tol-meV", type=float, default=2.0)
    p.add_argument("--n-query", type=int, default=10_000)
    p.add_argument("--from-scratch", action="store_true", help="cost includes building the parent")
    p.add_argument("--ranks", default="", help="optional explicit ranks (research); default: automatic")
    p.add_argument("--eta-eV", type=float, default=1e-3)
    p.add_argument("--max-ov", type=int, default=3)
    p.add_argument("--hr-cutoffs-meV", default="0,0.03,0.1,0.3")
    p.add_argument("--max-lowdin", type=int, default=3)
    p.add_argument("--ef", type=float, default=None)
    p.add_argument("--window", default=None, help="lo,hi absolute eV (overrides the model)")
    p.add_argument("--kmesh", default=None)
    p.add_argument("--lattice-dir", default=None, help="directory with lat.dat (default: report.input)")
    p.add_argument("--ao-ref", default=None, help="independent off-grid AO file, final report only")
    p.add_argument("--export-dir", default=None)
    p.add_argument("--extra-nonlinear", default="")
    p.add_argument("--force-lowdin", action="store_true", help="research: Lowdin on every rank, no stop rule")
    p.add_argument("--out-json", required=True)
    a = p.parse_args(argv)
    res = run_adaptive_pipeline(
        Path(a.model_dir).resolve(),
        [int(x) for x in a.ranks.split(",") if x.strip()] or None,
        tol_meV=a.tol_meV, n_query=a.n_query, has_parent=not a.from_scratch, eta_eV=a.eta_eV, max_ov=a.max_ov,
        cutoffs_meV=[float(x) for x in a.hr_cutoffs_meV.split(",") if x.strip()], max_lowdin=a.max_lowdin,
        export_dir=Path(a.export_dir).resolve() if a.export_dir else None,
        extra_nonlinear_dirs=[Path(x.strip()).resolve() for x in a.extra_nonlinear.split(",") if x.strip()],
        ao_ref_path=Path(a.ao_ref).resolve() if a.ao_ref else None, ef=a.ef,
        window=tuple(float(x) for x in a.window.split(",")) if a.window else None,
        kmesh=[int(x) for x in a.kmesh.split(",")] if a.kmesh else None,
        lattice_path=Path(a.lattice_dir) if a.lattice_dir else None, force_lowdin=a.force_lowdin,
    )
    out = Path(a.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"system": res["system"], "winner": res["winner"], "winner_cost": res.get("winner_cost"),
                      "ranks": [(r["rank"], r["route"], r["direct_feasible"]) for r in res["ranks"]],
                      "search_wall_s": res["search_wall_s"]}, indent=1))


if __name__ == "__main__":
    main()
