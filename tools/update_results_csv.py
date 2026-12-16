#!/usr/bin/env python3
"""Create, upsert, and validate docs/data/results.csv from eval_offgrid.json + report.json.

Guarantees exact 27-column schema, one row per system (best current model),
automatic derivation of compression_ratio / speedup_post / speedup_total / nk_breakeven,
and preservation of manually curated fields (manual_tuning, peak_mem_gb, status, category)
unless explicitly overridden.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from eval_offgrid import CSV_COLUMNS, DEFAULT_SPEEDUP_NK, compute_speed_metrics

MANUAL_PRESERVE_FIELDS = {
    "category",
    "manual_tuning",
    "peak_mem_gb",
    "status",
    "h_version",
    "git_commit",
    "data_dir",
}

INT_FIELDS = {
    "n_atoms",
    "ao_dim",
    "wannier_dim",
    "n_offgrid_k",
    "spurious_bands",
    "missing_bands",
}

FLOAT_FORMATS = {
    "compression_ratio": "{:.2f}",
    "target_bandwidth_ev": "{:.6f}",
    "rms_mev": "{:.4f}",
    "p95_mev": "{:.4f}",
    "max_mev": "{:.4f}",
    "ao_time_per_k_s": "{:.4f}",
    "build_time_s": "{:.2f}",
    "interp_time_per_k_s": "{:.6g}",
    "peak_mem_gb": "{:.2f}",
    "speedup_post": "{:.2f}",
    "speedup_total": "{:.2f}",
    "nk_breakeven": "{:.2f}",
}


def _is_empty(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        return val.strip() == "" or val.strip().lower() in ("none", "null", "nan")
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return True
    return False


def _to_float(val: Any) -> Optional[float]:
    if _is_empty(val):
        return None
    try:
        x = float(val)
        return None if (math.isnan(x) or math.isinf(x)) else x
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> Optional[int]:
    if _is_empty(val):
        return None
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return None


def format_csv_row(row: Dict[str, Any], speedup_nk: int = DEFAULT_SPEEDUP_NK) -> Dict[str, str]:
    """Normalize types, derive ratios/speedups, and format a single results.csv row."""
    r = dict(row)

    # Auto-derive compression_ratio
    ao_dim = _to_int(r.get("ao_dim"))
    w_dim = _to_int(r.get("wannier_dim"))
    if _is_empty(r.get("compression_ratio")) and ao_dim and w_dim:
        r["compression_ratio"] = ao_dim / w_dim

    # Auto-derive speedups and nk_breakeven when timing values are present
    ao_t = _to_float(r.get("ao_time_per_k_s"))
    b_t = _to_float(r.get("build_time_s"))
    i_t = _to_float(r.get("interp_time_per_k_s"))
    derived = compute_speed_metrics(ao_t, b_t, i_t, speedup_nk=speedup_nk)
    for key in ("speedup_post", "speedup_total", "nk_breakeven"):
        if _is_empty(r.get(key)) and derived[key] is not None:
            r[key] = derived[key]

    out: Dict[str, str] = {}
    for col in CSV_COLUMNS:
        val = r.get(col)
        if _is_empty(val):
            out[col] = ""
        elif col in INT_FIELDS:
            iv = _to_int(val)
            out[col] = "" if iv is None else str(iv)
        elif col in FLOAT_FORMATS:
            fv = _to_float(val)
            out[col] = "" if fv is None else FLOAT_FORMATS[col].format(fv)
        else:
            out[col] = str(val).strip()
    return out


def row_from_eval_json(
    eval_path: Path,
    report_path: Optional[Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a results.csv row dict from eval_offgrid.json and optional report.json."""
    data = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    row: Dict[str, Any] = dict(data.get("csv_row", {}))

    if report_path is not None and Path(report_path).is_file():
        rep = json.loads(Path(report_path).read_text(encoding="utf-8"))
        if _is_empty(row.get("build_time_s")) and rep.get("elapsed_seconds") is not None:
            row["build_time_s"] = rep["elapsed_seconds"]
        if _is_empty(row.get("peak_mem_gb")) and rep.get("peak_julia_rss_bytes") is not None:
            row["peak_mem_gb"] = float(rep["peak_julia_rss_bytes"]) / (1024.0 ** 3)
        if _is_empty(row.get("ao_dim")) and rep.get("input_dimension") is not None:
            row["ao_dim"] = rep["input_dimension"]
        if _is_empty(row.get("wannier_dim")) and rep.get("num_wann") is not None:
            row["wannier_dim"] = rep["num_wann"]
        if _is_empty(row.get("build_kmesh")) and rep.get("kmesh"):
            row["build_kmesh"] = "x".join(str(x) for x in rep["kmesh"])
        if _is_empty(row.get("manual_tuning")):
            mp = rep.get("manual_solver_parameters") or rep.get("manual_parameters") or []
            row["manual_tuning"] = "none" if not mp else ";".join(str(x) for x in mp)

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                row[k] = v
        # If timing overrides were supplied, clear stale derived values so they recompute
        if any(overrides.get(k) is not None for k in ("ao_time_per_k_s", "build_time_s", "interp_time_per_k_s")):
            for dk in ("speedup_post", "speedup_total", "nk_breakeven"):
                if overrides.get(dk) is None:
                    row[dk] = None

    return row


def load_csv(csv_path: Path) -> List[Dict[str, str]]:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != CSV_COLUMNS:
            raise ValueError(
                f"CSV header mismatch in {csv_path}: expected {CSV_COLUMNS}, got {reader.fieldnames}"
            )
        return [dict(r) for r in reader]


def write_csv(csv_path: Path, rows: Sequence[Dict[str, str]]) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})


def upsert_rows(
    csv_path: Path,
    incoming_rows: Iterable[Dict[str, Any]],
    preserve_manual: bool = True,
    speedup_nk: int = DEFAULT_SPEEDUP_NK,
) -> List[Dict[str, str]]:
    """Upsert rows by system key, preserving order and existing manual fields."""
    existing = load_csv(csv_path)
    by_sys: Dict[str, int] = {r["system"]: i for i, r in enumerate(existing)}
    merged = list(existing)

    for raw in incoming_rows:
        sys_name = str(raw.get("system", "")).strip()
        if not sys_name:
            raise ValueError("Cannot upsert row with empty system name")
        combined = dict(raw)
        if sys_name in by_sys and preserve_manual:
            prev = merged[by_sys[sys_name]]
            for mf in MANUAL_PRESERVE_FIELDS:
                if _is_empty(combined.get(mf)) and not _is_empty(prev.get(mf)):
                    combined[mf] = prev[mf]
            for tf in ("ao_time_per_k_s", "build_time_s", "peak_mem_gb"):
                if _is_empty(combined.get(tf)) and not _is_empty(prev.get(tf)):
                    combined[tf] = prev[tf]
                    for dk in ("speedup_post", "speedup_total", "nk_breakeven"):
                        combined[dk] = None

        formatted = format_csv_row(combined, speedup_nk=speedup_nk)
        if sys_name in by_sys:
            merged[by_sys[sys_name]] = formatted
        else:
            by_sys[sys_name] = len(merged)
            merged.append(formatted)

    write_csv(csv_path, merged)
    return merged


def validate_csv(csv_path: Path) -> List[str]:
    """Validate schema, uniqueness, and formatting of docs/data/results.csv."""
    errors: List[str] = []
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return [f"Missing file: {csv_path}"]
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != CSV_COLUMNS:
            errors.append(f"Header mismatch: expected {CSV_COLUMNS}, got {reader.fieldnames}")
            return errors
        seen = set()
        for idx, row in enumerate(reader, start=2):
            sys_name = (row.get("system") or "").strip()
            if not sys_name:
                errors.append(f"Line {idx}: empty system name")
            elif sys_name in seen:
                errors.append(f"Line {idx}: duplicate system {sys_name!r}")
            seen.add(sys_name)
            for col, val in row.items():
                if val is not None and val.strip().lower() in ("none", "null", "nan", "inf"):
                    errors.append(f"Line {idx} ({sys_name}) col {col!r}: invalid literal {val!r}")
            # Guard against PBS tracejob parent-shell RSS (~13 MB) overwriting real kernel MaxRSS.
            ao_dim_str = (row.get("ao_dim") or "").strip()
            mem_str = (row.get("peak_mem_gb") or "").strip()
            if ao_dim_str and mem_str:
                try:
                    ao_dim_val = int(float(ao_dim_str))
                    mem_val = float(mem_str)
                except ValueError:
                    errors.append(
                        f"Line {idx} ({sys_name}): non-numeric ao_dim={ao_dim_str!r} or peak_mem_gb={mem_str!r}"
                    )
                else:
                    if ao_dim_val >= 1000 and mem_val < 0.05:
                        errors.append(
                            f"Line {idx} ({sys_name}): implausible peak_mem_gb={mem_val} GB for ao_dim={ao_dim_val} "
                            "(< 0.05 GB; likely PBS tracejob parent-shell RSS instead of kernel VmHWM/MaxRSS)"
                        )
    return errors


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Create, update, or validate docs/data/results.csv")
    p.add_argument("--csv", default=str(TOOLS_DIR.parent / "docs" / "data" / "results.csv"), help="Path to results.csv")
    p.add_argument("--eval-json", action="append", help="Path to eval_offgrid.json (repeatable)")
    p.add_argument("--report-json", help="Optional report.json paired with a single --eval-json")
    p.add_argument("--manifest", help="Optional JSON manifest listing [{eval_json, report_json?, overrides?}, ...]")
    p.add_argument("--no-preserve-manual", action="store_true", help="Do not preserve existing manual fields on upsert")
    p.add_argument("--speedup-nk", type=int, default=DEFAULT_SPEEDUP_NK, help=f"Reference N_k for speedup_total (default: {DEFAULT_SPEEDUP_NK})")
    p.add_argument("--validate", action="store_true", help="Validate CSV schema and contents")
    p.add_argument("--init-empty", action="store_true", help="Create empty CSV with header if missing")

    p.add_argument("--system")
    p.add_argument("--category")
    p.add_argument("--n-atoms", type=int)
    p.add_argument("--h-version")
    p.add_argument("--target-bands")
    p.add_argument("--ao-time-per-k-s", type=float)
    p.add_argument("--build-time-s", type=float)
    p.add_argument("--peak-mem-gb", type=float)
    p.add_argument("--manual-tuning")
    p.add_argument("--git-commit")
    p.add_argument("--data-dir")
    p.add_argument("--status")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    csv_path = Path(args.csv)

    if args.init_empty and not csv_path.is_file():
        write_csv(csv_path, [])
        print(f"[update_results_csv] Initialized empty {csv_path}")

    incoming: List[Dict[str, Any]] = []
    if args.manifest:
        entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        for entry in entries:
            ej = Path(entry["eval_json"])
            rp = Path(entry["report_json"]) if entry.get("report_json") else None
            incoming.append(row_from_eval_json(ej, report_path=rp, overrides=entry.get("overrides")))

    if args.eval_json:
        cli_ov = {
            "system": args.system,
            "category": args.category,
            "n_atoms": args.n_atoms,
            "h_version": args.h_version,
            "target_bands": args.target_bands,
            "ao_time_per_k_s": args.ao_time_per_k_s,
            "build_time_s": args.build_time_s,
            "peak_mem_gb": args.peak_mem_gb,
            "manual_tuning": args.manual_tuning,
            "git_commit": args.git_commit,
            "data_dir": args.data_dir,
            "status": args.status,
        }
        for ej_str in args.eval_json:
            rp = Path(args.report_json) if (args.report_json and len(args.eval_json) == 1) else None
            incoming.append(row_from_eval_json(Path(ej_str), report_path=rp, overrides=cli_ov))

    if incoming:
        rows = upsert_rows(
            csv_path,
            incoming,
            preserve_manual=not args.no_preserve_manual,
            speedup_nk=args.speedup_nk,
        )
        print(f"[update_results_csv] Upserted {len(incoming)} row(s) -> {csv_path} (total {len(rows)} rows)")

    if args.validate:
        errs = validate_csv(csv_path)
        if errs:
            for e in errs:
                print(f"[validate] ERROR: {e}", file=sys.stderr)
            return 1
        print(f"[validate] OK: {csv_path} passed all schema checks")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
