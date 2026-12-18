#!/usr/bin/env python3
"""Unified off-grid evaluation CLI for AutoWannier models against exact AO Hamiltonians.

Delegates k-point generation & strict target-window scoring to `tools/offgrid_metrics.py`
and reference IO / CSV formatting to `tools/offgrid_io.py` while re-exporting all public
helpers for backward compatibility.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _eval_common import DEFAULT_SPEEDUP_NK, compute_speed_metrics, count_atoms_from_poscar
from offgrid_io import (
    CSV_COLUMNS,
    build_arg_parser,
    build_csv_row,
    format_target_bands_label,
    get_git_commit,
    infer_h_version,
    is_warm_cache_report,
    load_ao_ref_file,
    load_selection_kpts,
    parse_band_spec,
)
from offgrid_kpoints import (
    DEFAULT_SEED,
    _halton_value,
    benchmark_wannier_interp,
    eval_wannier_bands,
    filter_offgrid_kpoints,
    generate_offgrid_kpoints,
    is_excluded_kpoint,
    is_on_kmesh,
    load_hr_dat,
    normalize_kmesh,
    periodic_k_distance,
)
from offgrid_metrics import (
    match_1to1_order_preserving,
    score_offgrid_spectra,
)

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
    defect_filter: Optional[Dict[str, Any]] = None,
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
        "solver_precision": "auto-ram-relief",
        "defect_filter": defect_filter,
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
        km = report.get("kmesh") or report.get("parameters", {}).get("kmesh") or report.get("defect_extract", {}).get("kmesh") or scdm_cfg.get("kmesh")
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
    defect_filter: Optional[Dict[str, Any]] = None
    solve_ef_override: Optional[float] = None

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
        elif report.get("execution_mode") == "defect-extract":
            def_p = (model_dir / "defect_extract_report.json") if model_dir else None
            def_rep = json.loads(def_p.read_text(encoding="utf-8")) if (def_p and def_p.is_file()) else (report.get("defect_extract") or {})
            env = list(def_rep.get("defect_energy_envelope_eV") or [])
            ov_p = (model_dir / "defect_overlay.csv") if model_dir else None
            if len(env) != 2 and ov_p and ov_p.is_file():
                with ov_p.open("r", encoding="utf-8") as fh:
                    vals = [float(r["E_ao_eV"]) for r in csv.DictReader(fh) if r.get("E_ao_eV")]
                if vals:
                    env = [min(vals), max(vals)]
            if len(env) != 2 and def_rep.get("defect_energies_gamma_eV"):
                de_g = [float(x) for x in def_rep["defect_energies_gamma_eV"]]
                env = [min(de_g), max(de_g)]
            if len(env) == 2:
                e_lo, e_hi = float(env[0]), float(env[1])
                if not args.ao_ref and def_rep.get("defect_center_cart_A") and def_rep.get("n_defect_states"):
                    defect_filter = {
                        "defect_center_cart_A": [float(x) for x in def_rep["defect_center_cart_A"]],
                        "n_defect_states": int(def_rep["n_defect_states"]),
                        "defect_energy_envelope_eV": [e_lo, e_hi],
                        "defect_energies_gamma_eV": [float(x) for x in def_rep.get("defect_energies_gamma_eV", [])],
                    }
                    solve_ef_override = 0.5 * (e_lo + e_hi)
                else:
                    pad = min(0.05, max(0.015, 0.25 * max(e_hi - e_lo, 0.02)))
                    hvbm, hcbm = def_rep.get("host_vbm_eV"), def_rep.get("host_cbm_eV")
                    wlo = max(float(hvbm) + 0.02, e_lo - pad) if (hvbm is not None and float(hvbm) < e_lo - 0.02) else (e_lo - pad)
                    whi = min(float(hcbm) - 0.02, e_hi + pad) if (hcbm is not None and float(hcbm) > e_hi + 0.02) else (e_hi + pad)
                    target_window_eV = (wlo, whi)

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
        solve_ef_eV: Optional[float] = solve_ef_override
        if solve_ef_eV is None and target_window_eV is not None:
            solve_ef_eV = 0.5 * (target_window_eV[0] + target_window_eV[1])
        elif solve_ef_eV is None and ref_sel.get("ref"):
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
            defect_filter=defect_filter,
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
    spread_per_w = None
    if isinstance(report.get("spread_mean"), (int, float)):
        spread_per_w = round(float(report["spread_mean"]), 4)
    elif isinstance((report.get("unsupervised_gate") or {}).get("spread", {}).get("omega_per_w"), (int, float)):
        spread_per_w = round(float(report["unsupervised_gate"]["spread"]["omega_per_w"]), 4)
    elif isinstance(report.get("Omega"), (int, float)) and nw:
        spread_per_w = round(float(report["Omega"]) / float(nw), 4)
    metrics["spread_per_wann_ang2"] = spread_per_w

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
    ao_k_str = "N/A" if t["ao_time_per_k_s"] is None else f"{t['ao_time_per_k_s']}s"
    print(
        f"[eval_offgrid] {meta['system']} | ao={meta['ao_dim']} -> nw={meta['wannier_dim']} "
        f"({meta['compression_ratio']}x) | n_offgrid_k={m['n_offgrid_k']} | "
        f"RMS={m['rms_mev']} eta_win={m.get('eta_win_mev')} P95={m['p95_mev']} Max={m['max_mev']} meV | Omega/NW={m.get('spread_per_wann_ang2')} A^2 | "
        f"spurious={m['spurious_bands']} missing={m['missing_bands']} | "
        f"BW={m['target_bandwidth_ev']} eV | ao/k={ao_k_str} interp/k={t['interp_time_per_k_s']}s"
    )
    if out_json is not None:
        print(f"[eval_offgrid] Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
