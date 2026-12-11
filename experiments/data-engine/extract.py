#!/usr/bin/env python3
"""Extract unified candidate-level search records (JSONL) from AutoWannier report.json files.

Each candidate in `report["controller"]["results"]` produces one JSONL row containing:
  - System features (composition, orbital basis, atoms, orbitals, dimension, spin,
    material class, Fermi energy, target window, nf, outer_nb, semicore/virtual cuts,
    DOS near Ef, overlap_max_sv)
  - Candidate parameters (phase, init_method, nw, outer_nb, kmesh, subspace_opt_mode,
    frozen settings)
  - Candidate results (selection RMS/max/ghosts, Omega, per-stage stop_reason/iterations/seconds,
    total candidate seconds)
  - System-level outcome (is_chosen, chosen_phase, chosen_nw, holdout RMS/max/ghosts, status)

If a report failed before evaluating any candidate, one row with `record_type="system_error"`
is emitted so failure cases remain visible in the dataset.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

Z_TO_SYM = {
    1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne",
    11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 18: "Ar",
    19: "K", 20: "Ca", 21: "Sc", 22: "Ti", 23: "V", 24: "Cr", 25: "Mn", 26: "Fe",
    27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 31: "Ga", 32: "Ge", 33: "As", 34: "Se",
    35: "Br", 36: "Kr", 37: "Rb", 38: "Sr", 39: "Y", 40: "Zr", 41: "Nb", 42: "Mo",
    43: "Tc", 44: "Ru", 45: "Rh", 46: "Pd", 47: "Ag", 48: "Cd", 49: "In", 50: "Sn",
    51: "Sb", 52: "Te", 53: "I", 54: "Xe", 55: "Cs", 56: "Ba", 57: "La", 58: "Ce",
    59: "Pr", 60: "Nd", 61: "Pm", 62: "Sm", 63: "Eu", 64: "Gd", 65: "Tb", 66: "Dy",
    67: "Ho", 68: "Er", 69: "Tm", 70: "Yb", 71: "Lu", 72: "Hf", 73: "Ta", 74: "W",
    75: "Re", 76: "Os", 77: "Ir", 78: "Pt", 79: "Au", 80: "Hg", 81: "Tl", 82: "Pb",
    83: "Bi", 84: "Po", 85: "At", 86: "Rn", 87: "Fr", 88: "Ra", 89: "Ac", 90: "Th",
    91: "Pa", 92: "U",
}

STAGE_NAMES = ("subspace_opt", "pre_joint_smv", "pre_mlwf", "post_mlwf")


def canonical_formula(elements: dict[str, int]) -> str:
    return "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(elements.items()))


def parse_input_metadata(
    input_path_str: str | None,
    aliases: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Read composition, orbital basis (zeta per l), natoms, norb_raw, and format from DeepH dir."""
    empty = {
        "input_format": None,
        "elements": None,
        "formula": None,
        "orbital_basis": None,
        "natoms": None,
        "norb_raw": None,
    }
    if not input_path_str:
        return empty
    p = Path(input_path_str)
    if not p.is_dir() and aliases:
        for old_pref, new_pref in aliases:
            if input_path_str.startswith(old_pref):
                cand = Path(new_pref + input_path_str[len(old_pref):])
                if cand.is_dir():
                    p = cand
                    break
    if not p.is_dir():
        return empty

    # DeepH v1: POSCAR + info.json
    if (p / "POSCAR").is_file() and (p / "info.json").is_file():
        try:
            info = json.loads((p / "info.json").read_text())
            lines = (p / "POSCAR").read_text().splitlines()
            elems = lines[5].split()
            cnts = [int(x) for x in lines[6].split()]
            elem_counts: dict[str, int] = {}
            for el, c in zip(elems, cnts):
                elem_counts[el] = elem_counts.get(el, 0) + c
            elem_counts = dict(sorted(elem_counts.items()))
            natoms = sum(cnts)
            spinful = bool(info.get("spinful", False))
            eomap = info.get("elements_orbital_map", {})
            orbital_basis: dict[str, dict[str, int]] = {}
            orb_per_atom = []
            for el in sorted(elem_counts.keys()):
                ls = eomap.get(el, [])
                orbital_basis[el] = {str(l): cnt for l, cnt in sorted(Counter(int(x) for x in ls).items())}
            for el, c in zip(elems, cnts):
                ls = eomap.get(el, [])
                n_el = sum(2 * int(l) + 1 for l in ls)
                orb_per_atom.extend([n_el] * c)
            norb_raw = sum(orb_per_atom) * (2 if spinful else 1) if orb_per_atom else None
            return {
                "input_format": "v1",
                "elements": elem_counts,
                "formula": canonical_formula(elem_counts),
                "orbital_basis": orbital_basis if orbital_basis else None,
                "natoms": natoms,
                "norb_raw": norb_raw,
            }
        except Exception:
            return empty

    # DeepH v0: element.dat + orbital_types.dat (+ info.json)
    if (p / "element.dat").is_file() and (p / "orbital_types.dat").is_file():
        try:
            el_lines = [ln.strip() for ln in (p / "element.dat").read_text().splitlines() if ln.strip()]
            elems = [Z_TO_SYM.get(int(x), x) if x.isdigit() else x for x in el_lines]
            natoms = len(elems)
            elem_counts = dict(sorted(Counter(elems).items()))
            ot_lines = [ln.strip() for ln in (p / "orbital_types.dat").read_text().splitlines() if ln.strip()]
            orbital_basis = {}
            orb_total = 0
            for el, ln in zip(elems, ot_lines):
                ls = [int(x) for x in ln.split()]
                orb_total += sum(2 * l + 1 for l in ls)
                if el not in orbital_basis:
                    orbital_basis[el] = {str(l): cnt for l, cnt in sorted(Counter(ls).items())}
            spinful = False
            if (p / "info.json").is_file():
                info = json.loads((p / "info.json").read_text())
                spinful = bool(info.get("isspinful", False))
            norb_raw = orb_total * (2 if spinful else 1)
            return {
                "input_format": "v0",
                "elements": elem_counts,
                "formula": canonical_formula(elem_counts),
                "orbital_basis": orbital_basis,
                "natoms": natoms,
                "norb_raw": norb_raw,
            }
        except Exception:
            return empty

    return empty


def compute_dos_near_ef(run_dir: Path, ef: float | None, sigma: float = 0.1) -> float | None:
    """Compute Gaussian-broadened DOS (states/eV) at Ef from sibling reference.json if present."""
    if ef is None:
        return None
    for fname in ("reference.json", "reference_selection.json"):
        ref_path = run_dir / fname
        if not ref_path.is_file():
            continue
        try:
            ref = json.loads(ref_path.read_text())
            bands_list = ref.get("ref_full") or ref.get("ref_ef2") or ref.get("ref")
            if not bands_list or not isinstance(bands_list, list):
                continue
            nk = len(bands_list)
            if nk == 0:
                continue
            ef_use = ref.get("true_ef")
            if ef_use is None:
                ef_use = ef
            inv_2sig2 = 0.5 / (sigma * sigma)
            norm = 1.0 / (sigma * math.sqrt(2.0 * math.pi))
            cutoff = 6.0 * sigma
            acc = 0.0
            for evals in bands_list:
                if not evals:
                    continue
                for e in evals:
                    de = e - ef_use
                    if -cutoff <= de <= cutoff:
                        acc += math.exp(-de * de * inv_2sig2)
            return round((acc * norm) / nk, 6)
        except Exception:
            continue
    return None


def load_candidate_configs(run_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    """Load lightweight fields from candidates/*/scdm_config.json (if directory exists)."""
    cand_root = run_dir / "candidates"
    if not cand_root.is_dir():
        return []
    out = []
    for sub in sorted(cand_root.iterdir()):
        cfg_path = sub / "scdm_config.json"
        if not cfg_path.is_file():
            continue
        try:
            cfg = json.loads(cfg_path.read_text())
            out.append((sub.name, {
                "init_method": cfg.get("init_method", "scdm"),
                "subspace_opt_mode": cfg.get("subspace_opt_mode"),
                "num_wann": cfg.get("num_wann"),
                "num_band": cfg.get("num_band"),
                "kmesh": cfg.get("kmesh"),
                "scdm_frozen": cfg.get("scdm_frozen"),
                "scdm_frozen_policy": cfg.get("scdm_frozen_policy"),
                "scdm_frozen_bounds": cfg.get("scdm_frozen_bounds"),
                "scdm_entanglement": cfg.get("scdm_entanglement"),
                "target_policy": cfg.get("target_policy"),
            }))
        except Exception:
            continue
    return out


def match_candidate_config(
    phase: str | None,
    nw: int | None,
    outer_nb: int | None,
    kmesh: list[int] | None,
    cand_cfgs: list[tuple[str, dict[str, Any]]],
    used_dirs: set[str],
) -> dict[str, Any] | None:
    """Match a controller.results entry to its candidate directory scdm_config.json."""
    if not phase or not cand_cfgs:
        return None
    exact_prefix_nw = f"{phase}-nw-{nw}"
    for dirname, cfg in cand_cfgs:
        if dirname in used_dirs:
            continue
        if dirname == exact_prefix_nw:
            used_dirs.add(dirname)
            return cfg
    # Batch directories like <phase>-s1-nw-<nw> or <phase>-r1-nw-<nw>
    prefix = f"{phase}-"
    suffix = f"-nw-{nw}"
    for dirname, cfg in cand_cfgs:
        if dirname in used_dirs:
            continue
        if dirname.startswith(prefix) and dirname.endswith(suffix):
            if kmesh and cfg.get("kmesh") and list(cfg["kmesh"]) != list(kmesh):
                continue
            used_dirs.add(dirname)
            return cfg
    # Fallback: match by prefix + nw even without strict suffix
    for dirname, cfg in cand_cfgs:
        if dirname in used_dirs:
            continue
        if dirname.startswith(prefix) and cfg.get("num_wann") == nw:
            used_dirs.add(dirname)
            return cfg
    return None


def infer_init_method(
    phase: str | None,
    matched_cfg: dict[str, Any] | None,
    top_cfg: dict[str, Any] | None,
    refine_seeds: list[dict[str, Any]] | None,
) -> str | None:
    if matched_cfg and matched_cfg.get("init_method"):
        return str(matched_cfg["init_method"])
    if not phase:
        return None
    if "pdwf_joint" in phase or ("multicut" in phase and phase.endswith("_joint")):
        return "pdwf_seed"
    if "pdwf" in phase:
        return "pdwf"
    if phase == "default" or phase.endswith("_smv"):
        return "scdm"
    if phase in ("polished_winner", "refined_kmesh"):
        if top_cfg and top_cfg.get("init_method"):
            return str(top_cfg["init_method"])
        if refine_seeds:
            sp = refine_seeds[0].get("phase")
            return infer_init_method(sp, None, None, None)
    if phase.startswith("recovery_multicut"):
        return "pdwf"
    return "scdm"


def find_chosen_index(report: dict[str, Any], results: list[dict[str, Any]]) -> int | None:
    if not results:
        return None
    ctrl = report.get("controller") or {}
    ch_phase = ctrl.get("chosen_phase") or report.get("phase")
    ch_nw = ctrl.get("chosen_num_wann") or report.get("num_wann")
    ch_kmesh = report.get("kmesh")
    ch_outer = report.get("outer_nb")
    ch_omega = report.get("Omega")
    sel = report.get("selection_metrics") or {}
    ch_sel_rms = sel.get("target_rms_meV")

    scored = []
    for idx, c in enumerate(results):
        score = 0
        if c.get("phase") == ch_phase:
            score += 100
        if c.get("num_wann") == ch_nw:
            score += 50
        if ch_kmesh is not None and c.get("kmesh") == ch_kmesh:
            score += 20
        if ch_outer is not None and c.get("outer_nb") == ch_outer:
            score += 10
        diff_omega = abs((c.get("Omega") or 0.0) - ch_omega) if (ch_omega is not None and c.get("Omega") is not None) else 1e9
        diff_rms = abs((c.get("target_rms_meV") or 0.0) - ch_sel_rms) if (ch_sel_rms is not None and c.get("target_rms_meV") is not None) else 1e9
        scored.append((score, -diff_rms, -diff_omega, idx))
    scored.sort(reverse=True)
    best = scored[0]
    return best[3] if best[0] >= 150 else None


def extract_stages(cand: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], float | None]:
    cs = cand.get("convergence_stages") or {}
    stages: dict[str, dict[str, Any]] = {}
    total_s = 0.0
    any_s = False
    for name in STAGE_NAMES:
        st = cs.get(name)
        if not isinstance(st, dict):
            stages[name] = {
                "performed": False,
                "converged": None,
                "stop_reason": None,
                "iterations": None,
                "seconds": None,
            }
            continue
        sec = st.get("seconds")
        ws_sec = st.get("warmstart_seconds")
        if isinstance(sec, (int, float)):
            total_s += float(sec)
            any_s = True
        if isinstance(ws_sec, (int, float)):
            total_s += float(ws_sec)
            any_s = True
        stages[name] = {
            "performed": bool(st.get("performed", False)),
            "converged": st.get("converged"),
            "stop_reason": st.get("stop_reason"),
            "iterations": st.get("iterations"),
            "seconds": round(float(sec), 4) if isinstance(sec, (int, float)) else None,
        }
        if name == "subspace_opt":
            stages[name]["mode"] = st.get("actual_mode") or st.get("mode")
            if st.get("warmstart_iterations") is not None:
                stages[name]["warmstart_iterations"] = st.get("warmstart_iterations")
    return stages, (round(total_s, 4) if any_s else None)


def infer_group_and_system(report_path: Path, explicit_group: str | None) -> tuple[str | None, str]:
    run_name = report_path.parent.name
    if explicit_group:
        return explicit_group, run_name
    for suf in ("_K", "_M", "_V"):
        if run_name.endswith(suf):
            return suf[1:], run_name[:-len(suf)]
    return report_path.parent.parent.parent.name if len(report_path.parents) >= 3 else None, run_name


def extract_report(
    report_path: Path,
    source_group: str | None = None,
    aliases: list[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    report = json.loads(report_path.read_text())
    run_dir = report_path.parent
    group, sys_name = infer_group_and_system(report_path, source_group)
    run_id = f"{group}/{run_dir.name}" if group else run_dir.name

    in_meta = parse_input_metadata(report.get("input"), aliases=aliases)
    iv = report.get("input_validation") or {}
    ef = report.get("fermi_energy_eV")
    win = report.get("target_window_eV")
    win_width = round(float(win[1]) - float(win[0]), 6) if (isinstance(win, list) and len(win) == 2) else None
    semicore = report.get("semicore_excluded_bands")
    virt = report.get("ill_conditioned_virtual_excluded_bands")
    has_cut = None
    if semicore is not None or virt is not None:
        has_cut = bool((semicore or 0) > 0 or (virt or 0) > 0)

    dos_ef = compute_dos_near_ef(run_dir, ef)
    ef2_matched = report.get("ef2_matched_targets")
    val_pts = report.get("validation_points")
    ef2_mean_dos = (
        round(float(ef2_matched) / (float(val_pts) * 4.0), 6)
        if (isinstance(ef2_matched, (int, float)) and isinstance(val_pts, (int, float)) and val_pts > 0)
        else None
    )

    ho = report.get("holdout_validation") or {}
    holdout_rms = ho.get("holdout_target_rms_meV")
    if holdout_rms is None and report.get("validation_set_source") == "holdout_irrational_offset":
        holdout_rms = report.get("target_rms_meV")
    elif holdout_rms is None:
        holdout_rms = report.get("target_rms_meV")

    ctrl = report.get("controller") or {}
    results = ctrl.get("results") or []
    chosen_idx = find_chosen_index(report, results)

    top_cfg = None
    top_cfg_path = run_dir / "scdm_config.json"
    if top_cfg_path.is_file():
        try:
            c = json.loads(top_cfg_path.read_text())
            top_cfg = {
                "init_method": c.get("init_method", "scdm"),
                "subspace_opt_mode": c.get("subspace_opt_mode"),
                "scdm_frozen": c.get("scdm_frozen"),
                "scdm_frozen_policy": c.get("scdm_frozen_policy"),
                "scdm_frozen_bounds": c.get("scdm_frozen_bounds"),
                "target_policy": c.get("target_policy"),
            }
        except Exception:
            top_cfg = None

    system_block = {
        "run_id": run_id,
        "source_group": group,
        "system_name": sys_name,
        "report_path": str(report_path),
        "input_path": report.get("input"),
        "input_format": in_meta["input_format"],
        "elements": in_meta["elements"],
        "formula": in_meta["formula"],
        "orbital_basis": in_meta["orbital_basis"],
        "natoms": in_meta["natoms"],
        "norb_raw": in_meta["norb_raw"],
        "norb": report.get("input_dimension") or in_meta["norb_raw"],
        "dimension": iv.get("dimension"),
        "periodic_axes": iv.get("periodic_axes"),
        "spin_mode": report.get("spin_mode"),
        "spin_channel": report.get("spin_channel"),
        "material_class": report.get("material_class"),
        "fermi_energy_eV": ef,
        "target_window_eV": win,
        "target_window_width_eV": win_width,
        "target_policy": report.get("target_policy"),
        "nf": report.get("max_target_count"),
        "outer_nb_system": report.get("outer_nb"),
        "semicore_excluded_bands": semicore,
        "ill_conditioned_virtual_excluded_bands": virt,
        "has_semicore_or_virtual_excluded": has_cut,
        "overlap_mode": report.get("overlap_mode"),
        "overlap_max_sv": report.get("overlap_max_sv"),
        "dos_at_ef_per_eV": dos_ef,
        "ef2_mean_dos_per_eV": ef2_mean_dos,
    }

    outcome_block = {
        "chosen_phase": ctrl.get("chosen_phase") or report.get("phase"),
        "chosen_nw": ctrl.get("chosen_num_wann") or report.get("num_wann"),
        "chosen_candidate_index": chosen_idx,
        "holdout_rms_meV": holdout_rms,
        "holdout_max_meV": report.get("target_max_meV"),
        "holdout_ghosts": report.get("ghosts_total"),
        "tolerance_meV": report.get("tolerance_meV"),
        "status": report.get("status"),
        "system_elapsed_seconds": report.get("elapsed_seconds"),
        "error_code": report.get("error_code"),
        "error_reason": (report.get("process") or {}).get("reason"),
    }

    if not results:
        row = {
            "record_type": "system_error",
            **system_block,
            "candidate_index": None,
            "phase": None,
            "init_method": None,
            "nw": None,
            "outer_nb": None,
            "effective_nb": None,
            "kmesh": None,
            "subspace_opt_mode": None,
            "frozen_settings": None,
            "selection_rms_meV": None,
            "selection_max_meV": None,
            "selection_ef2_rms_meV": None,
            "selection_ghosts": None,
            "selection_unmatched_targets": None,
            "Omega": None,
            "stages": None,
            "candidate_elapsed_seconds": None,
            "is_chosen": False,
            **outcome_block,
        }
        return [row]

    cand_cfgs = load_candidate_configs(run_dir)
    used_dirs: set[str] = set()
    refine_seeds = report.get("refine_seeds")
    rows = []

    for idx, cand in enumerate(results):
        phase = cand.get("phase")
        nw = cand.get("num_wann")
        outer_nb = cand.get("outer_nb")
        kmesh = cand.get("kmesh")
        matched_cfg = match_candidate_config(phase, nw, outer_nb, kmesh, cand_cfgs, used_dirs)
        if matched_cfg is None and idx == chosen_idx and top_cfg is not None:
            matched_cfg = top_cfg

        init_method = infer_init_method(phase, matched_cfg, top_cfg if idx == chosen_idx else None, refine_seeds)
        stages, cand_elapsed = extract_stages(cand)
        sub_st = (cand.get("convergence_stages") or {}).get("subspace_opt") or {}
        subspace_opt_mode = (
            sub_st.get("actual_mode")
            or sub_st.get("mode")
            or (matched_cfg.get("subspace_opt_mode") if matched_cfg else None)
            or ("none" if sub_st.get("requested") is False else None)
        )

        frozen_settings = {
            "frozen_margin_eV": cand.get("frozen_margin_eV"),
            "target_policy": (matched_cfg.get("target_policy") if matched_cfg else None) or report.get("target_policy"),
            "scdm_frozen": (
                matched_cfg.get("scdm_frozen")
                if (matched_cfg and matched_cfg.get("scdm_frozen") is not None)
                else (report.get("target_policy") == "frozen_window")
            ),
            "scdm_frozen_policy": matched_cfg.get("scdm_frozen_policy") if matched_cfg else None,
            "sparse_frozen_fallback": report.get("sparse_frozen_fallback"),
        }

        row = {
            "record_type": "candidate",
            **system_block,
            "candidate_index": idx,
            "phase": phase,
            "init_method": init_method,
            "nw": nw,
            "outer_nb": outer_nb,
            "effective_nb": cand.get("effective_nb"),
            "kmesh": kmesh,
            "subspace_opt_mode": subspace_opt_mode,
            "frozen_settings": frozen_settings,
            "selection_rms_meV": cand.get("target_rms_meV"),
            "selection_max_meV": cand.get("target_max_meV"),
            "selection_ef2_rms_meV": cand.get("ef2_rms_meV"),
            "selection_ghosts": cand.get("ghosts_total"),
            "selection_unmatched_targets": cand.get("unmatched_targets"),
            "Omega": cand.get("Omega"),
            "stages": stages,
            "candidate_elapsed_seconds": cand_elapsed,
            "is_chosen": (idx == chosen_idx),
            **outcome_block,
        }
        rows.append(row)

    return rows


def collect_report_paths(inputs: list[str], glob_pattern: str | None) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_file():
            paths.append(p)
        elif p.is_dir():
            pat = glob_pattern or "**/report.json"
            for rp in sorted(p.glob(pat)):
                if rp.is_file() and "candidates" not in rp.parts:
                    paths.append(rp)
        else:
            print(f"WARNING: path not found, skipping: {item}", file=sys.stderr)
    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for rp in paths:
        res = rp.resolve()
        if res not in seen:
            seen.add(res)
            unique.append(rp)
    return unique


def compute_completeness(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cand_rows = [r for r in rows if r.get("record_type") == "candidate"]
    err_rows = [r for r in rows if r.get("record_type") != "candidate"]
    if not cand_rows:
        return {"total_rows": len(rows), "candidate_rows": 0, "error_rows": len(err_rows), "fields": {}}
    fields = {}
    keys = [k for k in cand_rows[0].keys() if k not in ("error_code", "error_reason", "spin_channel")]
    for k in keys:
        non_null = sum(1 for r in cand_rows if r.get(k) is not None)
        fields[k] = round(non_null / len(cand_rows), 4)
    return {
        "total_rows": len(rows),
        "candidate_rows": len(cand_rows),
        "error_rows": len(err_rows),
        "unique_runs": len({r["run_id"] for r in rows}),
        "fields": fields,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", help="report.json files or directories containing report.json")
    ap.add_argument("-o", "--output", required=True, help="Output JSONL path")
    ap.add_argument("--group", default=None, help="Explicit source_group label for all inputs")
    ap.add_argument("--glob", default=None, help="Glob pattern when input is a directory (default: **/report.json)")
    ap.add_argument("--input-alias", action="append", default=[],
                    help="Prefix rewrite OLD=NEW when original DFT input dir moved/deleted")
    ap.add_argument("--stats-json", default=None, help="Optional path to write field completeness JSON")
    args = ap.parse_args(argv)

    aliases: list[tuple[str, str]] = []
    for spec in args.input_alias:
        if "=" not in spec:
            ap.error(f"--input-alias must be OLD=NEW, got: {spec}")
        old, new = spec.split("=", 1)
        aliases.append((old, new))

    report_paths = collect_report_paths(args.inputs, args.glob)
    all_rows: list[dict[str, Any]] = []
    for rp in report_paths:
        all_rows.extend(extract_report(rp, source_group=args.group, aliases=aliases))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = compute_completeness(all_rows)
    if args.stats_json:
        Path(args.stats_json).write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({
        "reports_processed": len(report_paths),
        "total_rows": stats["total_rows"],
        "candidate_rows": stats["candidate_rows"],
        "error_rows": stats["error_rows"],
        "unique_runs": stats.get("unique_runs", 0),
        "output": str(out_path),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
