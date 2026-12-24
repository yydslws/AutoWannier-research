"""AO reference loading, metadata extraction, and CSV row formatting for off-grid evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
from _eval_common import DEFAULT_SPEEDUP_NK
from offgrid_kpoints import DEFAULT_SEED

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
            "defect_subspace_continuity": data.get("defect_subspace_continuity"),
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
    p.add_argument("--spin-channel", choices=["up", "dn", "down"], help="Collinear spin channel (up, dn, or down)")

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


def build_defect_filter(
    model_dir: Optional[Path],
    report: Dict[str, Any],
    *,
    has_ao_ref: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[float, float]], Optional[float]]:
    """Build defect-extract off-grid projection filter or fallback energy window."""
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
    if len(env) != 2:
        return None, None, None
    e_lo, e_hi = float(env[0]), float(env[1])
    if not has_ao_ref and def_rep.get("defect_center_cart_A") and def_rep.get("n_defect_states"):
        df = {
            "defect_center_cart_A": [float(x) for x in def_rep["defect_center_cart_A"]],
            "n_defect_states": int(def_rep["n_defect_states"]),
            "defect_energy_envelope_eV": [e_lo, e_hi],
            "defect_energies_gamma_eV": [float(x) for x in def_rep.get("defect_energies_gamma_eV", [])],
        }
        return df, None, 0.5 * (e_lo + e_hi)
    pad = min(0.05, max(0.015, 0.25 * max(e_hi - e_lo, 0.02)))
    hvbm, hcbm = def_rep.get("host_vbm_eV"), def_rep.get("host_cbm_eV")
    wlo = max(float(hvbm) + 0.02, e_lo - pad) if (hvbm is not None and float(hvbm) < e_lo - 0.02) else (e_lo - pad)
    whi = min(float(hcbm) - 0.02, e_hi + pad) if (hcbm is not None and float(hcbm) > e_hi + 0.02) else (e_hi + pad)
    return None, (wlo, whi), None
