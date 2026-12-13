"""End-to-end validate, build, and check pipelines."""
from __future__ import annotations

import csv
import inspect
import json
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import scipy.linalg as la

from .adapters.deeph import (
    DeepHAdapter,
    channel_inputs,
    detect_spin_mode,
    dock_convert_to_deeph,
    load_exact_overlaps_h5,
    validate_ir,
)
from .backends.eigensolver import EigensolverBackend, resolve_backend
from .config import load_options, resolve_build_config
from .interpolation import WannierInterpolator, generate_trims
from .ir import (
    AWError,
    BuildConfig,
    ERR_EMPTY_WINDOW,
    ERR_FILES_INCOMPLETE,
    ERR_INPUT_INVALID,
    ERR_QUALITY_FAILED,
    ERR_RUNTIME,
    ERR_USAGE,
    EXIT_FAILED,
    EXIT_FILES_INCOMPLETE,
    EXIT_PASSED,
    EXIT_QUALITY_FAILED,
    EXIT_USAGE,
    REQUIRED_FILES,
    SpinMode,
    TightBindingIR,
)
from .metrics import Evaluator, compute_orbital_character_overlap_error, run_physics_check
from .model import WannierModel
from .operators import build_ao_spin_operators, project_ao_operator_to_wannier
from .properties import get_default_registry
from .properties.registry import build_property_payload, json_sanitize
from .search import (
    CandidateGenerator,
    SuccessiveHalvingScheduler,
    build_evaluation_scope,
    holdout_points,
    points_disjoint_from_mesh,
    selection_points,
)
from .status import PropertyStatus, aggregate_status
from .wannier.init import detect_semicore_exclusion
from .wannier.export import (
    eval_hr_bloch,
    read_wannier_hr,
    verify_hr_roundtrip,
    write_centres_xyz,
    write_wannier_hr,
    write_wannier_spn,
    write_wannier_tb,
)
from .wannier.kmesh import build_kpoints, construct_kmesh, midpoint_overlap


def recommend_kmesh(periodic_axes: list[bool], rlat_cols: np.ndarray, n_ao: int) -> list[int]:
    active = [bool(x) for x in periodic_axes]
    ndim = sum(active)
    if ndim == 0:
        return [1, 1, 1]
    b_norms = [float(np.linalg.norm(rlat_cols[:, i])) for i in range(3)]
    even_clamp = lambda v, lo, hi: max(lo, min(hi, 2 * ((int(v) + 1) // 2)))
    if ndim == 1:
        dk = 0.20 if n_ao <= 256 else 0.35
        lo, hi = (6, 12) if n_ao <= 256 else (4, 8)
        return [even_clamp(np.ceil(b_norms[i] / dk), lo, hi) if active[i] else 1 for i in range(3)]
    if ndim == 2:
        if n_ao <= 256:
            return [even_clamp(np.ceil(b_norms[i] / 0.35), 4, 8) if active[i] else 1 for i in range(3)]
        return [4 if active[i] else 1 for i in range(3)]
    if n_ao <= 256:
        return [even_clamp(np.ceil(b_norms[i] / 0.45), 4, 6) if active[i] else 1 for i in range(3)]
    return [2 if active[i] else 1 for i in range(3)]


def _solve_k_grid(
    ir: TightBindingIR,
    k_fracs: np.ndarray,
    backend: EigensolverBackend,
    ef: float,
    num_band: int,
    *,
    window: Optional[tuple[float, float]] = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], bool, list[Optional[int]]]:
    E_list: list[np.ndarray] = []
    C_list: list[np.ndarray] = []
    S_list: list[np.ndarray] = []
    offsets: list[Optional[int]] = []
    all_full = True
    for k in k_fracs:
        Hk = ir.bloch_H(k, dense=(ir.n_ao <= 512))
        Sk = ir.bloch_S(k, dense=(ir.n_ao <= 512))
        res = backend.solve_k(Hk, Sk, ef, num_band, window=window)
        E_list.append(res.energies)
        C_list.append(res.vectors)
        S_list.append(Sk.toarray() if hasattr(Sk, "toarray") else Sk)
        offsets.append(0 if res.is_full_spectrum else res.band_offset)
        all_full = all_full and res.is_full_spectrum
    return E_list, C_list, S_list, all_full, offsets


def _resolve_offsets(
    ir: TightBindingIR,
    ks: np.ndarray,
    E_list: list[np.ndarray],
    backend: Optional[EigensolverBackend],
    ef: float,
    band_offsets: Optional[list[Optional[int]]] = None,
) -> tuple[list[int], list[int]]:
    """Return (global_below_ef, global_band_offset_per_k) consistently for full or truncated spectra."""
    below: list[int] = []
    offsets: list[int] = []
    for k_idx, e in enumerate(E_list):
        local_below = int(np.sum(e < ef))
        off_known = band_offsets[k_idx] if band_offsets is not None else (0 if len(e) == ir.n_ao else None)
        if off_known is not None:
            off_k = int(off_known)
            below.append(off_k + local_below)
            offsets.append(off_k)
        elif backend is not None:
            b_k = backend.count_below(ir.bloch_H(ks[k_idx], dense=False), ir.bloch_S(ks[k_idx], dense=False), ef)
            below.append(b_k)
            offsets.append(b_k - local_below)
        else:
            below.append(local_below)
            offsets.append(0)
    return below, offsets


def _auto_select_target(
    E_list: list[np.ndarray],
    ef: float,
    ir: TightBindingIR,
    auto_mode: str,
    spin_mode: SpinMode,
    *,
    n_valence_override: Optional[int] = None,
    backend: Optional[EigensolverBackend] = None,
    ks: Optional[np.ndarray] = None,
    band_offsets: Optional[list[Optional[int]]] = None,
) -> dict[str, Any]:
    vbm = -np.inf
    cbm = np.inf
    for e in E_list:
        rb = e[e <= ef]
        ra = e[e > ef]
        if len(rb):
            vbm = max(vbm, float(np.max(rb)))
        if len(ra):
            cbm = min(cbm, float(np.min(ra)))
    fund_gap = float(cbm - vbm) if (np.isfinite(vbm) and np.isfinite(cbm)) else 0.0
    full_dense = all(len(e) == ir.n_ao for e in E_list)
    if full_dense:
        below = [int(np.sum(e < ef)) for e in E_list]
        offsets = [0] * len(E_list)
    elif (band_offsets is not None and all(o is not None for o in band_offsets)) or (backend is not None and ks is not None):
        ks_use = ks if ks is not None else np.zeros((len(E_list), 3))
        below, offsets = _resolve_offsets(ir, ks_use, E_list, backend, ef, band_offsets)
    else:
        below = [int(np.sum(e < ef)) for e in E_list]
        offsets = [0] * len(E_list)
    occ_varies = min(below) != max(below)

    if auto_mode in ("smart", "fermi"):
        if fund_gap < 0.05 or occ_varies:
            w = (ef - 2.0, ef + 2.0)
            has_states = any(np.any((e >= w[0]) & (e <= w[1])) for e in E_list)
            if has_states:
                return {
                    "kind": "window",
                    "win": w,
                    "target_source": "auto (metal_fermi_window, Ef-2.0..Ef+2.0 eV)",
                    "material_class": "metal",
                    "fundamental_gap_eV": fund_gap,
                    "ambiguity_score": round(max(0.0, 0.05 - fund_gap), 4),
                }
        else:
            pad = 0.5
            w = (min(ef - 2.0, vbm - pad), max(ef + 2.0, cbm + pad))
            has_states = any(np.any((e >= w[0]) & (e <= w[1])) for e in E_list)
            if has_states and w[0] < vbm and w[1] > cbm:
                return {
                    "kind": "window",
                    "win": w,
                    "target_source": "auto (semiconductor_fermi_window, cross-gap VBM+CBM)",
                    "material_class": "semiconductor_or_insulator",
                    "fundamental_gap_eV": fund_gap,
                    "ambiguity_score": round(max(0.0, 0.1 - fund_gap), 4),
                }

    # Isolated valence / symmetric band-index fallback in global 0-based band indices
    if n_valence_override is not None:
        electrons = n_valence_override
    elif ir.n_valence is not None:
        electrons = ir.n_valence
    else:
        electrons = int(round(float(np.mean(below)))) * (1 if ir.spinful else 2)
    occ = int(electrons) if (spin_mode == SpinMode.COLLINEAR or ir.spinful) else int(electrons // 2)
    b_min = max(offsets)
    b_max = min(off + len(e) for off, e in zip(offsets, E_list))
    if occ <= b_min or occ >= b_max:
        occ = max(b_min + 1, min(b_max - 1, int(round(float(np.mean(below))))))

    best_gap = -1.0
    best_bands: Optional[range] = None
    best_kind = "symmetric"
    max_m = min(8, occ - b_min, b_max - occ)
    for m in range(1, max_m + 1):
        lo_g = min(float(e[occ - m - off] - e[occ - m - 1 - off]) for e, off in zip(E_list, offsets)) if (occ - m - 1) >= b_min else 10.0
        hi_g = min(float(e[occ + m - off] - e[occ + m - 1 - off]) for e, off in zip(E_list, offsets)) if (occ + m) < b_max else 10.0
        g_m = min(lo_g, hi_g)
        if g_m > best_gap:
            best_gap = g_m
            best_bands = range(occ - m, occ + m)
            best_kind = "symmetric"
    if b_min < occ < b_max:
        val_hi_gap = min(float(e[occ - off] - e[occ - 1 - off]) for e, off in zip(E_list, offsets))
        if val_hi_gap > 0.15:
            for k_cnt in range(1, min(16, occ - b_min) + 1):
                if occ - k_cnt == 0:
                    lo_g = val_hi_gap
                elif (occ - k_cnt - 1) >= b_min:
                    lo_g = min(float(e[occ - k_cnt - off] - e[occ - k_cnt - 1 - off]) for e, off in zip(E_list, offsets))
                else:
                    break
                g_k = min(lo_g, val_hi_gap)
                if g_k > best_gap + 1e-6:
                    best_gap = g_k
                    best_bands = range(occ - k_cnt, occ)
                    best_kind = "isolated_valence"
    if best_bands is None:
        best_bands = range(max(b_min, occ - 1), min(b_max, occ + 1))
    return {
        "kind": "bands",
        "bands": best_bands,
        "offsets": offsets,
        "occ": occ,
        "target_source": f"auto ({best_kind}, boundary gap)",
        "material_class": best_kind,
        "fundamental_gap_eV": fund_gap,
        "ambiguity_score": 0.0,
    }


def check_files(out_dir: Path) -> tuple[str, list[str]]:
    missing = [f for f in REQUIRED_FILES if not ((out_dir / f).is_file() and (out_dir / f).stat().st_size > 0)]
    return ("complete" if not missing else "incomplete"), missing


def judge_quality(metrics: dict[str, Any], tolerance_meV: float, max_ghost_states: int) -> tuple[str, list[str]]:
    reasons: list[str] = []
    rms = metrics.get("target_rms_meV")
    if rms is None:
        reasons.append("no RMS (unmatched target states)")
    elif rms > tolerance_meV:
        reasons.append(f"target RMS {rms:.4g} meV > tolerance {tolerance_meV} meV")
    unmatched = int(metrics.get("unmatched_targets") or 0)
    if unmatched > 0:
        reasons.append(f"{unmatched} unmatched target states")
    ghosts = int(metrics.get("ghosts_total") or 0)
    if ghosts > max_ghost_states:
        reasons.append(f"{ghosts} ghost states > allowed {max_ghost_states}")
    return ("passed" if not reasons else "failed"), reasons


def _render_report_md(report: dict[str, Any]) -> str:
    lines = [
        f"# AutoWannier Build Report (`{report.get('status')}`)",
        "",
        f"- **Exit Code**: `{report.get('exit_code')}` (`{report.get('error_code')}`)",
        f"- **Input Format**: `{report.get('input_format')}` | **Spin Mode**: `{report.get('spin_mode')}` | **n_ao**: `{report.get('input_dimension')}`",
        f"- **Target**: `{report.get('target_source')}` | **num_wann**: `{report.get('num_wann')}` | **kmesh**: `{report.get('kmesh')}`",
        f"- **Position Operator Quality**: `{report.get('position_operator_quality')}`",
        "",
    ]
    m = report.get("metrics") or {}
    if m:
        lines.extend([
            "## Multi-Dimensional Evaluation",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| `target_rms_meV` | `{m.get('target_rms_meV')}` |",
            f"| `target_max_meV` | `{m.get('target_max_meV')}` |",
            f"| `eta2_meV` | `{m.get('eta2_meV')}` |",
            f"| `ghosts_total` / `unmatched_targets` | `{m.get('ghosts_total')}` / `{m.get('unmatched_targets')}` |",
            f"| `spread_mean` / `spread_max` (A^2) | `{m.get('spread_mean')}` / `{m.get('spread_max')}` |",
            f"| `edge_to_origin_ratio` | `{m.get('edge_to_origin_ratio')}` |",
            f"| `orbital_character_overlap_error` | `{m.get('orbital_character_overlap_error')}` |",
            f"| `hr_roundtrip_max_diff_eV` | `{m.get('hr_roundtrip_max_diff_eV')}` |",
            "",
        ])
    q = report.get("quality") or {}
    if q.get("reasons"):
        lines.append("## Quality Gate Reasons")
        for r in q["reasons"]:
            lines.append(f"- {r}")
        lines.append("")
    return "\n".join(lines)


def _finalize_report(
    out_dir: Path,
    report: dict[str, Any],
    *,
    tolerance_meV: float = 5.0,
    max_ghost_states: int = 0,
    error: Optional[str] = None,
    error_code: Optional[str] = None,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    files_status, missing = check_files(out_dir)
    report["files"] = {"status": files_status, "missing": missing, "required": list(REQUIRED_FILES)}
    if error is not None:
        report["process"] = {"status": "error", "reason": error}
        report["quality"] = {"status": "not_evaluated", "reasons": ["build did not complete"]}
        report["status"] = "failed"
        report["error_code"] = error_code or ERR_RUNTIME
        rc = EXIT_FAILED
    elif files_status != "complete":
        report["process"] = {"status": "completed"}
        report["quality"] = {"status": "not_evaluated", "reasons": [f"missing files: {', '.join(missing)}"]}
        report["status"] = "files_incomplete"
        report["error_code"] = ERR_FILES_INCOMPLETE
        rc = EXIT_FILES_INCOMPLETE
    else:
        report["process"] = {"status": "completed"}
        m = report.get("metrics", {})
        q_status, reasons = judge_quality(m, tolerance_meV, max_ghost_states)
        report["quality"] = {
            "status": q_status,
            "reasons": reasons,
            "tolerance_meV": tolerance_meV,
            "max_ghost_states": max_ghost_states,
        }
        report["status"] = "passed" if q_status == "passed" else "quality_failed"
        report["error_code"] = "OK" if q_status == "passed" else ERR_QUALITY_FAILED
        rc = EXIT_PASSED if q_status == "passed" else EXIT_QUALITY_FAILED

    report["tolerance_meV"] = tolerance_meV
    report["exit_code"] = rc
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(_render_report_md(report), encoding="utf-8")
    return rc


def validate_command(
    deeph_dir: str | Path,
    *,
    config_path: Optional[str | Path] = None,
    out_json: Optional[str | Path] = None,
) -> tuple[int, dict[str, Any]]:
    try:
        ir = DeepHAdapter.load(deeph_dir)
        val_info = validate_ir(ir)
        spin_mode, coupling, trs_err = detect_spin_mode(ir)
        opts, cfg_path, cfg_src = load_options(deeph_dir, config_path=config_path)
        payload = {
            "status": "ok",
            "input_dir": str(Path(deeph_dir).resolve()),
            "source_format": ir.source_format,
            "n_ao": ir.n_ao,
            "counts": ir.counts,
            "spinful": ir.spinful,
            "spin_mode": spin_mode.value,
            "spin_coupling_max_eV": coupling,
            "trs_breaking_max_eV": trs_err,
            "has_position_matrix": ir.R_pos is not None,
            "fermi_energy_eV": ir.fermi_energy_eV,
            "validation": val_info,
            "config": {"path": cfg_path, "source": cfg_src, "keys": sorted(opts.keys())},
        }
        if out_json is not None:
            Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return EXIT_PASSED, payload
    except AWError as exc:
        payload = {"status": "failed", "error_code": exc.code, "reason": str(exc)}
        if out_json is not None:
            Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return EXIT_FAILED, payload


def build_command(
    deeph_dir: str | Path,
    out_dir: str | Path,
    *,
    cli_overrides: Optional[dict[str, Any]] = None,
    auto_target: bool = False,
    config_path: Optional[str | Path] = None,
    from_dft: Optional[str] = None,
    dock_runner=None,
    external_solver_runner=None,
    exact_overlaps_path: Optional[str | Path] = None,
    target_property: Optional[str] = None,
    auto_refine: bool = False,
) -> tuple[int, dict[str, Any]]:
    out_p = Path(out_dir)
    report: dict[str, Any] = {"input_dir": str(Path(deeph_dir).resolve()), "output_dir": str(out_p.resolve())}
    tol_meV = 5.0
    max_ghosts = 0

    try:
        with tempfile.TemporaryDirectory() as dock_tmp:
            pre_path = Path(deeph_dir)
            if from_dft is not None:
                converted = Path(dock_tmp) / "deeph"
                pre_path = dock_convert_to_deeph(
                    pre_path,
                    converted,
                    from_dft,
                    dock_exe="mock-dock" if dock_runner is not None else None,
                    runner=dock_runner,
                )
                report["dock_convert"] = {"format": from_dft, "converted_dir": str(pre_path), "status": "ok"}

            ir = DeepHAdapter.load(pre_path)
            report["input_format"] = ir.source_format
            report["input_dimension"] = ir.n_ao
            val_info = validate_ir(ir)
            report["input_validation"] = val_info

            opts, cfg_path, cfg_src = load_options(pre_path, config_path=config_path)
            report["config"] = {"path": cfg_path, "source": cfg_src}

            spin_mode, coupling, trs_err = detect_spin_mode(ir)
            report["spin_mode"] = spin_mode.value
            report["spin_coupling_max_eV"] = coupling
            report["trs_breaking_max_eV"] = trs_err

            cfg = resolve_build_config(
                opts,
                ir.n_ao,
                auto_target=auto_target,
                spinful=(spin_mode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC)),
                cli_overrides=cli_overrides,
                config_path=cfg_path,
                config_source=cfg_src,
                target_property=target_property,
                auto_refine=auto_refine,
            )
            tol_meV = float(cfg.params["tolerance_meV"])
            max_ghosts = int(cfg.params["max_ghost_states"])

            if spin_mode == SpinMode.COLLINEAR:
                sc = cfg.params.get("spin_channel")
                if sc not in ("up", "dn"):
                    raise AWError(ERR_USAGE, "Collinear magnetic input: set spin_channel = 'up' or 'dn'")
                ir = channel_inputs(ir, sc)
                report["spin_channel"] = sc

            ef = cfg.params.get("fermi_energy_eV", ir.fermi_energy_eV)
            if ef is None:
                raise AWError(ERR_USAGE, "Set fermi_energy_eV in wannier.toml or info.json")
            ef = float(ef)
            report["fermi_energy_eV"] = ef

            if cfg.sources.get("kmesh") == "default":
                cfg.params["kmesh"] = recommend_kmesh(val_info["periodic_axes"], ir.rlat, ir.n_ao)
                cfg.sources["kmesh"] = "controller"
            mesh = [int(x) for x in cfg.params["kmesh"]]
            report["kmesh"] = mesh

            eff_target_prop = cfg.params.get("target_property")
            eff_auto_refine = bool(cfg.params.get("auto_refine", False))
            prop_target_spec = None
            if eff_target_prop is not None:
                from .refine import _ensure_ao_model, select_property_targets

                ao_model_tmp = _ensure_ao_model(ir, fermi_energy_eV=ef)
                prop_target_spec = select_property_targets(
                    ao_model_tmp,
                    str(eff_target_prop),
                    fermi_energy_eV=ef,
                    base_kmesh=mesh if cfg.sources.get("kmesh") in ("cli", "config") else None,
                )
                report["target_property"] = prop_target_spec.canonical_property
                report["property_target_spec"] = prop_target_spec.to_dict()
                if cfg.sources.get("kmesh") == "controller":
                    mesh = [
                        max(1, min(16, int(m))) if p else 1
                        for m, p in zip(prop_target_spec.recommended_kmesh, val_info["periodic_axes"])
                    ]
                    cfg.params["kmesh"] = mesh
                    cfg.sources["kmesh"] = "property_target"
                    report["kmesh"] = mesh

            report["parameters"] = cfg.params
            report["parameter_sources"] = cfg.sources
            report["manual_parameters"] = cfg.manual_parameters
            report["manual_parameter_count"] = len(cfg.manual_parameters)
            report["manual_target_parameters"] = cfg.manual_target_parameters
            report["manual_target_parameter_count"] = len(cfg.manual_target_parameters)

            backend_name = str(cfg.params["eigensolver_backend"])
            if external_solver_runner is not None and backend_name in ("external_subprocess", "petsc_slepc"):
                from .backends.eigensolver import ExternalSubprocessBackend

                backend: EigensolverBackend = ExternalSubprocessBackend(["mock-petsc"], runner=external_solver_runner)
            else:
                backend = resolve_backend(backend_name, ir.n_ao)
            report["eigensolver_backend"] = backend.name

            ex_path = (
                exact_overlaps_path
                or cfg.params.get("exact_overlaps_path")
                or (os.environ.get("AW_EXACT_OVERLAPS_H5", "").strip() or None)
            )
            if ex_path is None and (pre_path / "exact_overlaps.h5").is_file():
                ex_path = pre_path / "exact_overlaps.h5"

            if eff_auto_refine:
                from .backends.external import export_model_centres_xyz, export_model_hr, export_model_tb
                from .refine import refine_model_for_property

                prop_for_refine = str(eff_target_prop or "general")
                refine_res = refine_model_for_property(
                    ir,
                    prop_for_refine,
                    out_dir=None,
                    base_kmesh=mesh if cfg.sources.get("kmesh") in ("cli", "config") else None,
                    auto_refine=True,
                    fermi_energy_eV=ef,
                    tolerance_meV=tol_meV,
                    subspace_opt_iters=min(120, int(cfg.params["subspace_opt_iters"])),
                    explicit_nw=cfg.params.get("num_wann"),
                    exact_overlaps_path=ex_path,
                    backend=backend_name,
                )
                if ex_path is not None and Path(ex_path).is_file():
                    report["exact_overlaps_source"] = str(Path(ex_path).resolve())
                best_model = refine_res.best_model
                mesh_ref = [int(x) for x in refine_res.error_history[-1].get("kmesh_used", mesh)]
                report["kmesh"] = mesh_ref
                report["auto_refine"] = True
                report["target_property"] = refine_res.target_spec.canonical_property
                report["property_target_spec"] = refine_res.target_spec.to_dict()
                report["target_source"] = f"auto_refine ({refine_res.target_spec.canonical_property})"
                report["num_wann"] = best_model.num_wann
                report["winner_candidate"] = (
                    refine_res.candidate_ranking[0]["candidate_id"] if refine_res.candidate_ranking else "auto_refine"
                )
                report["search_candidates_evaluated"] = len(refine_res.candidate_ranking)

                win_ref = refine_res.target_spec.energy_window_eV
                hw_ref = 0.5 * (win_ref[1] - win_ref[0]) if win_ref is not None else None
                eff_ef_ref = ef
                if win_ref is not None:
                    mid_ref = 0.5 * (win_ref[0] + win_ref[1])
                    eff_ef_ref = ef if abs(mid_ref - ef) <= 0.5 else mid_ref

                report["target_window_eV"] = list(win_ref) if win_ref is not None else None
                out_p.mkdir(parents=True, exist_ok=True)
                export_model_hr(best_model, out_p / "wannier90_hr.dat")
                _, tb_pos_mode = export_model_tb(best_model, out_p / "wannier90_tb.dat")
                _, centres_ref = export_model_centres_xyz(best_model, out_p / "wannier90_centres.xyz")
                pos_quality = "exact" if tb_pos_mode == "exact_continuum_ao" else tb_pos_mode
                report["position_operator_quality"] = pos_quality
                report["wannier_centres_angstrom"] = centres_ref.T.tolist()

                if best_model.spin_R is not None:
                    ks_ref = construct_kmesh(mesh_ref)
                    s_w_k = WannierInterpolator(best_model).bloch_spin(ks_ref)
                    np.savez(
                        out_p / "wannier90_spin.npz",
                        R=best_model.R,
                        deg=best_model.deg,
                        spin_R=best_model.spin_R,
                        spin_operator_mode=np.array(best_model.spin_operator_mode),
                    )
                    write_wannier_spn(
                        out_p / "wannier90.spn",
                        [s_w_k[k] for k in range(len(ks_ref))],
                        input_is_spin_half=True,
                    )
                    report["spin_operator_mode"] = best_model.spin_operator_mode

                refine_payload = refine_res.to_dict()
                refine_payload["provenance"] = json_sanitize(best_model.provenance)
                refine_payload["input_dir"] = report["input_dir"]
                refine_report_p = out_p / "property_refine_report.json"
                refine_report_p.write_text(json.dumps(refine_payload, indent=2), encoding="utf-8")
                report["property_refine_report"] = str(refine_report_p.resolve())
                if refine_res.candidate_ranking:
                    cand_csv_p = out_p / "candidate_ranking.csv"
                    fieldnames = list(refine_res.candidate_ranking[0].keys())
                    with cand_csv_p.open("w", newline="", encoding="utf-8") as fh:
                        writer = csv.DictWriter(fh, fieldnames=fieldnames)
                        writer.writeheader()
                        for row in refine_res.candidate_ranking:
                            writer.writerow(row)
                    report["candidate_ranking_csv"] = str(cand_csv_p.resolve())

                is_gamma_only = all(m == 1 for m in mesh_ref)
                use_holdout = bool(cfg.params.get("holdout_validation", True)) and not is_gamma_only
                sel_pts = selection_points(mesh_ref)
                hold_pts = holdout_points(mesh_ref) if use_holdout else sel_pts

                tgt_idx = refine_res.target_spec.target_band_indices

                def _extract_refine_refs(pts: np.ndarray):
                    e_p, _, _, p_full, _ = _solve_k_grid(ir, pts, backend, eff_ef_ref, int(cfg.params["num_band"]), window=win_ref)
                    refs_t, refs_e2, refs_f = [], [], []
                    for e in e_p:
                        if p_full and tgt_idx is not None and len(e) > max(tgt_idx):
                            refs_t.append([float(e[idx_b]) for idx_b in tgt_idx])
                        elif win_ref is not None:
                            refs_t.append([float(x) for x in e[(e >= win_ref[0]) & (e <= win_ref[1])]])
                        else:
                            refs_t.append([float(x) for x in e])
                        refs_e2.append([float(x) for x in e[(e >= ef - 2.0) & (e <= ef + 2.0)]])
                        refs_f.append([float(x) for x in e])
                    return refs_t, refs_e2, refs_f

                sel_refs, sel_ef2, sel_full = _extract_refine_refs(sel_pts)
                hold_refs, hold_ef2, hold_full = _extract_refine_refs(hold_pts)
                sel_scope = build_evaluation_scope(
                    sel_pts,
                    sel_refs,
                    ef=eff_ef_ref,
                    true_ef=ef,
                    window=win_ref,
                    hw=hw_ref,
                    eval_cfg=cfg.evaluation,
                )
                (out_p / "reference_selection.json").write_text(
                    json.dumps(
                        {
                            "points": sel_pts.tolist(),
                            "ef": eff_ef_ref,
                            "true_ef": ef,
                            "window": list(win_ref) if win_ref is not None else None,
                            "hw": hw_ref,
                            "ref": sel_refs,
                            "ref_ef2": sel_ef2,
                            "ref_full": sel_full,
                            "evaluation_set": "selection",
                            "evaluation": asdict(cfg.evaluation),
                            "evaluation_scope": sel_scope,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                ref_obj = {
                    "points": hold_pts.tolist(),
                    "ef": eff_ef_ref,
                    "true_ef": ef,
                    "window": list(win_ref) if win_ref is not None else None,
                    "hw": hw_ref,
                    "ref": hold_refs,
                    "ref_ef2": hold_ef2,
                    "ref_full": hold_full,
                    "evaluation_set": "gamma_only" if is_gamma_only else ("holdout" if use_holdout else "selection"),
                    "evaluation": asdict(cfg.evaluation),
                    "evaluation_scope": build_evaluation_scope(
                        hold_pts,
                        hold_refs,
                        ef=eff_ef_ref,
                        true_ef=ef,
                        window=win_ref,
                        hw=hw_ref,
                        eval_cfg=cfg.evaluation,
                    ),
                }
                (out_p / "reference.json").write_text(json.dumps(ref_obj, indent=2), encoding="utf-8")

                ks_ref = construct_kmesh(mesh_ref)
                h_k_ref = [WannierInterpolator(best_model).bloch_H(np.asarray([k]))[0] for k in ks_ref]
                hr_rt_diff = verify_hr_roundtrip(out_p / "wannier90_hr.dat", h_k_ref, ks_ref)

                trs_audit = None
                if spin_mode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC):
                    _, R_rd, deg_rd, H_rd = read_wannier_hr(out_p / "wannier90_hr.dat")
                    per_ax = [i for i in range(3) if mesh_ref[i] > 1] or [0, 1]
                    rng_trs = np.random.default_rng(20261211)
                    k_trs = np.zeros((32, 3), dtype=np.float64)
                    for ax in per_ax:
                        k_trs[:, ax] = rng_trs.uniform(0.05, 0.45, size=32)
                    ep = eval_hr_bloch(R_rd, deg_rd, H_rd, k_trs)
                    em = eval_hr_bloch(R_rd, deg_rd, H_rd, -k_trs)
                    nw_hr = H_rd.shape[1]
                    per_bool = tuple(mesh_ref[i] > 1 for i in range(3))
                    if not any(per_bool):
                        per_bool = (True, True, False)
                    trims = generate_trims(per_bool)
                    e_trims = eval_hr_bloch(R_rd, deg_rd, H_rd, trims)
                    kram_split = float(np.max(np.abs(e_trims[:, 1::2] - e_trims[:, 0::2])) * 1000.0) if nw_hr >= 2 and nw_hr % 2 == 0 else None
                    trs_audit = {
                        "offgrid_k_minus_k_max_diff_meV": float(np.max(np.abs(ep - em)) * 1000.0),
                        "kramers_max_splitting_trims_meV": kram_split,
                        "input_trs_breaking_max_eV": trs_err,
                    }

                hold_eval = Evaluator(cfg.evaluation)
                metrics = hold_eval.evaluate(
                    points=hold_pts,
                    ref_targets=hold_refs,
                    hr_path=out_p / "wannier90_hr.dat",
                    lattice_rows=ir.lattice_rows,
                    true_ef=ef,
                    window=win_ref,
                    hw=hw_ref,
                    ref_ef2=hold_ef2,
                    ref_full=hold_full,
                    evaluation_set=ref_obj["evaluation_set"],
                    spread_stats=refine_res.spread_stats,
                    orbital_char_err=refine_res.orbital_char_err,
                    trs_audit=trs_audit,
                    hr_roundtrip_max_diff_eV=hr_rt_diff,
                    position_operator_quality=pos_quality,
                )
                (out_p / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                report["metrics"] = metrics
                report["target_rms_meV"] = metrics["target_rms_meV"]
                report["target_max_meV"] = metrics["target_max_meV"]
                report["ghosts_total"] = metrics["ghosts_total"]
                report["unmatched_targets"] = metrics["unmatched_targets"]
                report["refine_status"] = refine_res.status.to_dict()
                report["objective_breakdown"] = refine_res.objective_breakdown
                rc = _finalize_report(out_p, report, tolerance_meV=tol_meV, max_ghost_states=max_ghosts)
                return rc, report

            ts = cfg.target_spec
            win: Optional[tuple[float, float]] = None
            hw: Optional[float] = None
            use_prop_target = (
                prop_target_spec is not None
                and not cfg.manual_target_parameters
                and ts.mode == "auto"
                and not auto_target
            )
            if use_prop_target and prop_target_spec is not None:
                win = prop_target_spec.energy_window_eV
                if prop_target_spec.evaluation_weighting != "uniform" and not opts.get("evaluation"):
                    cfg.evaluation.weighting = prop_target_spec.evaluation_weighting
                    cfg.evaluation.energy_weights = prop_target_spec.energy_weights
            elif ts.rel_window is not None:
                win = (ef + ts.rel_window[0], ef + ts.rel_window[1])
            elif ts.window is not None:
                win = ts.window
            elif ts.halfwidth is not None:
                hw = ts.halfwidth
                win = (ef - hw, ef + hw)

            eff_ef = ef
            if win is not None:
                mid = 0.5 * (win[0] + win[1])
                eff_ef = ef if abs(mid - ef) <= 0.5 else mid
                hw = 0.5 * (win[1] - win[0])

            ks = construct_kmesh(mesh)
            E_train, C_train, S_train, all_full, train_offsets = _solve_k_grid(
                ir, ks, backend, eff_ef, int(cfg.params["num_band"]), window=win
            )

            # Resolve target bands per training k-point
            if use_prop_target and prop_target_spec is not None:
                report["target_source"] = f"property ({prop_target_spec.canonical_property})"
                if (
                    all_full
                    and prop_target_spec.target_band_indices is not None
                    and all(len(e) > max(prop_target_spec.target_band_indices) for e in E_train)
                ):
                    target_ids = [list(prop_target_spec.target_band_indices) for _ in E_train]
                    band_slice = range(
                        min(prop_target_spec.target_band_indices),
                        max(prop_target_spec.target_band_indices) + 1,
                    )
                else:
                    assert win is not None
                    target_ids = [[int(i) for i in np.where((e >= win[0]) & (e <= win[1]))[0]] for e in E_train]
                    band_slice = None
            elif ts.mode == "auto":
                auto_res = _auto_select_target(
                    E_train,
                    ef,
                    ir,
                    ts.auto_mode,
                    spin_mode,
                    n_valence_override=cfg.params.get("n_valence"),
                    backend=backend,
                    ks=ks,
                    band_offsets=train_offsets,
                )
                report["target_source"] = auto_res["target_source"]
                report["auto_target_info"] = {
                    k: v for k, v in auto_res.items() if k not in ("bands", "offsets")
                }
                if auto_res["kind"] == "window":
                    win = auto_res["win"]
                    mid = 0.5 * (win[0] + win[1])
                    eff_ef = ef if abs(mid - ef) <= 0.5 else mid
                    hw = 0.5 * (win[1] - win[0])
                    target_ids = [[int(i) for i in np.where((e >= win[0]) & (e <= win[1]))[0]] for e in E_train]
                    band_slice = None
                else:
                    band_slice = auto_res["bands"]
                    offs = auto_res["offsets"]
                    target_ids = [
                        [b - offs[k_idx] for b in band_slice if 0 <= b - offs[k_idx] < len(E_train[k_idx])]
                        for k_idx in range(len(E_train))
                    ]
            elif win is not None:
                report["target_source"] = f"manual ({ts.raw_spec})"
                target_ids = [[int(i) for i in np.where((e >= win[0]) & (e <= win[1]))[0]] for e in E_train]
                band_slice = None
            else:
                # count:N mode requires exact occupation counting via inertia when spectrum is truncated
                assert ts.count is not None
                report["target_source"] = f"manual ({ts.raw_spec})"
                if all_full:
                    below = [int(np.sum(e < ef)) for e in E_train]
                    offs = [0] * len(E_train)
                else:
                    below = [backend.count_below(ir.bloch_H(k, dense=False), ir.bloch_S(k, dense=False), ef) for k in ks]
                    offs = [below[k_idx] - int(np.sum(E_train[k_idx] < ef)) for k_idx in range(len(E_train))]
                b_min = max(offs)
                b_max = min(off + len(e) for off, e in zip(offs, E_train))
                occ = int(round(float(np.mean(below))))
                half = ts.count // 2
                lo_b = max(b_min, occ - half)
                hi_b = min(b_max, lo_b + ts.count)
                if hi_b - lo_b < ts.count:
                    lo_b = max(b_min, hi_b - ts.count)
                band_slice = range(lo_b, hi_b)
                target_ids = [
                    [b - offs[k_idx] for b in band_slice if 0 <= b - offs[k_idx] < len(E_train[k_idx])]
                    for k_idx in range(len(E_train))
                ]

            if not any(target_ids):
                raise AWError(ERR_EMPTY_WINDOW, "Empty target window: no eigenstates inside target energy range")

            frozen_ids = [list(t) for t in target_ids]
            active_ids, semicore_cutoff_eV, semicore_excluded = detect_semicore_exclusion(E_train, target_ids)
            report["target_window_eV"] = list(win) if win is not None else None
            report["semicore_excluded_bands"] = semicore_excluded
            report["semicore_cutoff_eV"] = semicore_cutoff_eV

            # Selection & Holdout sets (strictly separated unless Gamma-only [1, 1, 1])
            is_gamma_only = all(m == 1 for m in mesh)
            use_holdout = bool(cfg.params.get("holdout_validation", True)) and not is_gamma_only
            sel_pts = selection_points(mesh)
            hold_pts = holdout_points(mesh) if use_holdout else sel_pts
            if use_holdout and not points_disjoint_from_mesh(hold_pts, mesh):
                raise AWError(ERR_RUNTIME, f"Holdout points collided with training mesh {mesh}")
            if is_gamma_only:
                report["holdout_warning"] = "Gamma-only mesh [1,1,1] has no disjoint k-points; evaluated at Gamma."

            def _extract_refs(pts: np.ndarray):
                E_p, _, _, p_full, p_offsets = _solve_k_grid(ir, pts, backend, eff_ef, int(cfg.params["num_band"]), window=win)
                refs_tgt: list[list[float]] = []
                refs_ef2: list[list[float]] = []
                refs_full: list[list[float]] = []
                if win is None and not p_full:
                    _, p_offs_resolved = _resolve_offsets(ir, pts, E_p, backend, ef, p_offsets)
                else:
                    p_offs_resolved = [0] * len(E_p)
                for idx_p, e in enumerate(E_p):
                    if win is not None:
                        refs_tgt.append([float(x) for x in e[(e >= win[0]) & (e <= win[1])]])
                    else:
                        assert band_slice is not None
                        off_p = p_offs_resolved[idx_p]
                        refs_tgt.append([float(e[b - off_p]) for b in band_slice if 0 <= (b - off_p) < len(e)])
                    refs_ef2.append([float(x) for x in e[(e >= ef - 2.0) & (e <= ef + 2.0)]])
                    refs_full.append([float(x) for x in e])
                return refs_tgt, refs_ef2, refs_full

            sel_refs, sel_ef2, sel_full = _extract_refs(sel_pts)
            hold_refs, hold_ef2, hold_full = _extract_refs(hold_pts)

            # Optional exact PAO overlaps (exact_overlaps.h5) integration hook
            ex_ov_fn = None
            if ex_path is not None and Path(ex_path).is_file():
                ex_data = load_exact_overlaps_h5(ex_path, counts=ir.counts, spinful=ir.spinful)
                if ir.R_pos is None:
                    ir.R_pos = ex_data["R_pos"]
                ex_b = ex_data["b_vectors"]
                ex_I_R = ex_data["I_R"]

                def _exact_ov(ik: int, jk: int, b_vec: np.ndarray) -> np.ndarray:
                    d_pos = np.linalg.norm(ex_b - b_vec[None, :], axis=1)
                    d_neg = np.linalg.norm(ex_b + b_vec[None, :], axis=1)
                    i_pos = int(np.argmin(d_pos))
                    i_neg = int(np.argmin(d_neg))
                    if d_pos[i_pos] < 1e-5:
                        blocks = ex_I_R[i_pos]
                        k_eval = ks[jk]
                        conj_blocks = False
                    elif d_neg[i_neg] < 1e-5:
                        blocks = ex_I_R[i_neg]
                        k_eval = ks[jk]
                        conj_blocks = True
                    else:
                        return midpoint_overlap(
                            C_train[ik], C_train[jk], ir.S_R, ks[ik], ir.rlat, ir.orbital_positions, b_vec
                        )
                    n_ao_loc = C_train[ik].shape[0]
                    I_k = np.zeros((n_ao_loc, n_ao_loc), dtype=np.complex128)
                    for r_vec, mat in blocks.items():
                        m_use = mat.conj() if conj_blocks else mat
                        ph = np.exp(2j * np.pi * (k_eval[0] * r_vec[0] + k_eval[1] * r_vec[1] + k_eval[2] * r_vec[2]))
                        I_k += ph * m_use.toarray()
                    return C_train[ik].conj().T @ I_k @ C_train[jk]

                ex_ov_fn = _exact_ov
                report["exact_overlaps_source"] = str(Path(ex_path).resolve())

            # Build neighbor kpoints
            kpoints = build_kpoints(
                mesh,
                ir.rlat,
                C_train,
                ir.S_R,
                ir.orbital_positions,
                exact_overlap_fn=ex_ov_fn,
            )

            # Candidate generation + Multi-fidelity Successive Halving
            t_vals = [float(e[i]) for e, tids in zip(E_train, target_ids) for i in tids]
            span_eV = (max(t_vals) - min(t_vals)) if t_vals else 4.0

            gen = CandidateGenerator()
            explicit_nw = cfg.params.get("num_wann")
            if explicit_nw is None and use_prop_target and prop_target_spec is not None and prop_target_spec.recommended_num_wann is not None:
                explicit_nw = min(int(cfg.params["num_band"]), max(1, int(prop_target_spec.recommended_num_wann)))
            specs = gen.generate(
                ir,
                E_train,
                C_train,
                S_train,
                target_ids,
                nb=int(cfg.params["num_band"]),
                spinful=(spin_mode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC)),
                target_span_eV=span_eV,
                explicit_nw=explicit_nw,
                explicit_nw_candidates=cfg.params.get("num_wann_candidates"),
                scdm_kernel=str(cfg.params["scdm_entanglement_kernel"]),
                scdm_sigma=float(cfg.params["scdm_sigma"]),
                scdm_basis=str(cfg.params["scdm_basis"]),
                opt_mode=str(cfg.params["subspace_opt_mode"]),
                hamiltonian_weight=float(cfg.params["subspace_opt_hamiltonian_weight"]),
                has_manual_kernel=("scdm_entanglement_kernel" in cfg.manual_parameters),
                has_manual_sigma=("scdm_sigma" in cfg.manual_parameters),
            )

            out_p.mkdir(parents=True, exist_ok=True)
            sel_scope = build_evaluation_scope(
                sel_pts,
                sel_refs,
                ef=eff_ef,
                true_ef=ef,
                window=win,
                hw=hw,
                eval_cfg=cfg.evaluation,
            )
            sel_ref_obj = {
                "points": sel_pts.tolist(),
                "ef": eff_ef,
                "true_ef": ef,
                "window": list(win) if win is not None else None,
                "hw": hw,
                "ref": sel_refs,
                "ref_ef2": sel_ef2,
                "ref_full": sel_full,
                "evaluation_set": "selection",
                "evaluation": asdict(cfg.evaluation),
                "evaluation_scope": sel_scope,
            }
            (out_p / "reference_selection.json").write_text(json.dumps(sel_ref_obj, indent=2), encoding="utf-8")

            scheduler = SuccessiveHalvingScheduler(
                eta=2,
                rung0_iters=min(30, int(cfg.params["subspace_opt_iters"])),
                rung1_iters=int(cfg.params["subspace_opt_iters"]),
                optimizer=str(cfg.params["subspace_opt_optimizer"]),
            )
            sel_eval = Evaluator(cfg.evaluation)
            trs_enforce = bool(spin_mode == SpinMode.NONCOLLINEAR and trs_err < 1e-4)
            winner, all_records = scheduler.run(
                specs,
                ir=ir,
                ks=ks,
                mesh=mesh,
                E_list=E_train,
                C_list=C_train,
                S_list=S_train,
                kpoints=kpoints,
                frozen_ids=frozen_ids,
                target_ids=target_ids,
                active_ids=active_ids,
                eff_ef=eff_ef,
                true_ef=ef,
                sel_points=sel_pts,
                sel_ref_targets=sel_refs,
                sel_ref_full=sel_full,
                sel_window=win,
                sel_hw=hw,
                sel_evaluator=sel_eval,
                tolerance_meV=tol_meV,
                max_ghost_states=max_ghosts,
                hamiltonian_scale_eV=max(1.0, span_eV),
                trs_enforce=trs_enforce,
                kramers_tol_meV=float(cfg.params["trs_kramers_tol_meV"]),
                early_stop=bool(cfg.params["search_early_stop"]),
                log_path=out_p / "search_log.jsonl",
            )

            report["num_wann"] = winner.spec.num_wann
            report["winner_candidate"] = winner.spec.candidate_id
            report["search_candidates_evaluated"] = len(all_records)
            report["selection_metrics"] = winner.selection_metrics

            # Export REQUIRED_FILES
            cells, degs, H_R_wann = write_wannier_hr(
                out_p / "wannier90_hr.dat",
                winner.H_k_list,
                ks,
                mesh,
                lattice_cols=ir.lattice,
            )
            hr_rt_diff = verify_hr_roundtrip(out_p / "wannier90_hr.dat", winner.H_k_list, ks)
            pos_quality = write_wannier_tb(
                out_p / "wannier90_tb.dat",
                ir.lattice,
                cells,
                degs,
                H_R_wann,
                ks,
                C_train,
                winner.frames,
                S_train,
                kpoints,
                R_pos=ir.R_pos,
            )
            centres = write_centres_xyz(
                out_p / "wannier90_centres.xyz",
                C_train,
                winner.frames,
                S_train,
                ir.orbital_positions,
            )
            report["position_operator_quality"] = pos_quality
            report["wannier_centres_angstrom"] = centres.T.tolist()

            # Optional spin operator projection & .spn export for spinful models
            if ir.spin_R is not None or spin_mode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC):
                spin_ao = ir.spin_R
                spin_op_mode = "exact_ao_projected"
                if spin_ao is None:
                    spin_ao, spin_op_mode, _ = build_ao_spin_operators(ir, spin_mode=spin_mode)
                if spin_ao is not None:
                    W_train = [C_train[k] @ winner.frames[k] for k in range(len(ks))]
                    sp_rec = project_ao_operator_to_wannier(
                        "spin",
                        "spin",
                        spin_ao,
                        ks_train=ks,
                        W_train=W_train,
                        mesh=mesh,
                        lattice_cols=ir.lattice,
                        hermitian=True,
                        operator_quality="approximate" if spin_op_mode in ("collinear_diagonal", "approx_spin_channel") else "computed",
                        cells=cells,
                        degs=degs,
                    )
                    np.savez(
                        out_p / "wannier90_spin.npz",
                        R=sp_rec.R,
                        deg=sp_rec.deg,
                        spin_R=sp_rec.blocks_R,
                        spin_operator_mode=np.array(spin_op_mode),
                    )
                    # Evaluate Wannier-gauge S_W(k) on training k-points for .spn export
                    ph_k = np.exp(2j * np.pi * (ks @ sp_rec.R.T)) / sp_rec.deg[None, :]
                    S_W_k = np.einsum("kr,raij->kaij", ph_k, sp_rec.blocks_R)
                    S_W_k = 0.5 * (S_W_k + np.swapaxes(S_W_k.conj(), -1, -2))
                    write_wannier_spn(out_p / "wannier90.spn", [S_W_k[k] for k in range(len(ks))], input_is_spin_half=True)
                    report["spin_operator_mode"] = spin_op_mode
                    report["spin_projection_train_err"] = sp_rec.projection_train_err

            ref_obj = {
                "points": hold_pts.tolist(),
                "ef": eff_ef,
                "true_ef": ef,
                "window": list(win) if win is not None else None,
                "hw": hw,
                "ref": hold_refs,
                "ref_ef2": hold_ef2,
                "ref_full": hold_full,
                "evaluation_set": "gamma_only" if is_gamma_only else ("holdout" if use_holdout else "selection"),
                "evaluation": asdict(cfg.evaluation),
                "evaluation_scope": build_evaluation_scope(
                    hold_pts,
                    hold_refs,
                    ef=eff_ef,
                    true_ef=ef,
                    window=win,
                    hw=hw,
                    eval_cfg=cfg.evaluation,
                ),
            }
            (out_p / "reference.json").write_text(json.dumps(ref_obj, indent=2), encoding="utf-8")

            # TRS audit for spinful/noncollinear models
            trs_audit = None
            if spin_mode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC):
                _, R_rd, deg_rd, H_rd = read_wannier_hr(out_p / "wannier90_hr.dat")
                per_ax = [i for i in range(3) if mesh[i] > 1] or [0, 1]
                rng_trs = np.random.default_rng(20261211)
                k_trs = np.zeros((32, 3), dtype=np.float64)
                for ax in per_ax:
                    k_trs[:, ax] = rng_trs.uniform(0.05, 0.45, size=32)
                ep = eval_hr_bloch(R_rd, deg_rd, H_rd, k_trs)
                em = eval_hr_bloch(R_rd, deg_rd, H_rd, -k_trs)
                nw_hr = H_rd.shape[1]
                per_bool = tuple(mesh[i] > 1 for i in range(3))
                if not any(per_bool):
                    per_bool = (True, True, False)
                trims = generate_trims(per_bool)
                e_trims = eval_hr_bloch(R_rd, deg_rd, H_rd, trims)
                kram_split = float(np.max(np.abs(e_trims[:, 1::2] - e_trims[:, 0::2])) * 1000.0) if nw_hr >= 2 and nw_hr % 2 == 0 else None
                trs_audit = {
                    "offgrid_k_minus_k_max_diff_meV": float(np.max(np.abs(ep - em)) * 1000.0),
                    "kramers_max_splitting_trims_meV": kram_split,
                    "input_trs_breaking_max_eV": trs_err,
                }

            hold_eval = Evaluator(cfg.evaluation)
            metrics = hold_eval.evaluate(
                points=hold_pts,
                ref_targets=hold_refs,
                hr_path=out_p / "wannier90_hr.dat",
                lattice_rows=ir.lattice_rows,
                true_ef=ef,
                window=win,
                hw=hw,
                ref_ef2=hold_ef2,
                ref_full=hold_full,
                evaluation_set=ref_obj["evaluation_set"],
                spread_stats={
                    "spread_mean": winner.spread_mean,
                    "spread_max": winner.spread_max,
                    "omega_total": winner.omega_total,
                    "omega_i": winner.omega_i,
                    "omega_tilde": winner.omega_tilde,
                },
                orbital_char_err=winner.orbital_char_err,
                trs_audit=trs_audit,
                hr_roundtrip_max_diff_eV=hr_rt_diff,
                position_operator_quality=pos_quality,
            )
            (out_p / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

            report["metrics"] = metrics
            report["target_rms_meV"] = metrics["target_rms_meV"]
            report["target_max_meV"] = metrics["target_max_meV"]
            report["ghosts_total"] = metrics["ghosts_total"]
            report["unmatched_targets"] = metrics["unmatched_targets"]
            rc = _finalize_report(out_p, report, tolerance_meV=tol_meV, max_ghost_states=max_ghosts)
            return rc, report

    except AWError as exc:
        rc = _finalize_report(
            out_p,
            report,
            tolerance_meV=tol_meV,
            max_ghost_states=max_ghosts,
            error=str(exc),
            error_code=exc.code,
        )
        return rc, report
    except Exception as exc:
        rc = _finalize_report(
            out_p,
            report,
            tolerance_meV=tol_meV,
            max_ghost_states=max_ghosts,
            error=str(exc),
            error_code=ERR_RUNTIME,
        )
        return rc, report


def check_command(
    out_dir: str | Path,
    *,
    spin_down: Optional[str | Path] = None,
    kgrid: Optional[int] = None,
    out_json: Optional[str | Path] = None,
    fermi_energy: Optional[float] = None,
    strict: bool = False,
) -> tuple[int, dict[str, Any]]:
    out_p = Path(out_dir)
    files_status, missing = check_files(out_p)
    if files_status != "complete":
        payload = {
            "status": "files_incomplete",
            "error_code": ERR_FILES_INCOMPLETE,
            "reason": f"Missing or empty required files in {out_p}: {', '.join(missing)}",
            "missing_files": missing,
            "required_files": list(REQUIRED_FILES),
        }
        if out_json is not None:
            Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return EXIT_FILES_INCOMPLETE, payload
    try:
        res = run_physics_check(
            out_p,
            spin_down_dir=spin_down,
            kgrid=kgrid,
            fermi_energy_eV=fermi_energy,
        )
        target_path = Path(out_json) if out_json is not None else (out_p / "physics_check.json")
        target_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        if strict:
            st = PropertyStatus(**res["summary_status"])
            if not st.is_strict_ok:
                return EXIT_QUALITY_FAILED, res
        return EXIT_PASSED, res
    except AWError as exc:
        payload = {"status": "failed", "error_code": exc.code, "reason": str(exc)}
        return EXIT_FAILED, payload
    except Exception as exc:
        payload = {"status": "failed", "error_code": ERR_RUNTIME, "reason": str(exc)}
        return EXIT_FAILED, payload


_PROPERTY_CATEGORIES = (
    "electronic",
    "transport",
    "topology",
    "magnetism",
    "optics",
    "quantum_geometry",
)


def _load_model_for_property(
    path: str | Path,
    *,
    fermi_energy_eV: Optional[float] = None,
    force_ao: bool = False,
) -> WannierModel:
    p = Path(path)
    if not p.exists():
        raise AWError(ERR_FILES_INCOMPLETE, f"Model directory does not exist: {p}")

    has_w90 = (p / "wannier90_tb.dat").is_file() or (p / "wannier90_hr.dat").is_file()
    has_deeph = any(
        (p / fname).is_file()
        for fname in ("info.json", "hamiltonians.h5", "hamiltonians.npz", "hamiltonians_pred.h5")
    )

    if force_ao:
        if not has_deeph:
            raise AWError(ERR_FILES_INCOMPLETE, f"Missing DeepH AO input files in {p}")
        ir = DeepHAdapter.load(p)
        if fermi_energy_eV is not None:
            ir.fermi_energy_eV = float(fermi_energy_eV)
        smode, _, _ = detect_spin_mode(ir)
        if ir.spin_R is None and smode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC):
            spin_ops, _, _ = build_ao_spin_operators(ir, spin_mode=smode)
            if spin_ops is not None:
                ir.spin_R = spin_ops
        model = WannierModel.from_tight_binding_ir(ir, spin_mode=smode)
        model.validate()
        return model

    if has_w90:
        return WannierModel.from_wannier_dir(p, fermi_energy_eV=fermi_energy_eV)

    if has_deeph:
        ir = DeepHAdapter.load(p)
        if fermi_energy_eV is not None:
            ir.fermi_energy_eV = float(fermi_energy_eV)
        smode, _, _ = detect_spin_mode(ir)
        if ir.spin_R is None and smode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC):
            spin_ops, _, _ = build_ao_spin_operators(ir, spin_mode=smode)
            if spin_ops is not None:
                ir.spin_R = spin_ops
        model = WannierModel.from_tight_binding_ir(ir, spin_mode=smode)
        model.validate()
        return model

    raise AWError(
        ERR_FILES_INCOMPLETE,
        f"Neither Wannier90 (wannier90_tb.dat/wannier90_hr.dat) nor DeepH input files exist in {p}",
    )


def _resolve_requested_properties(properties: str | Sequence[str], reg: Any) -> list[str]:
    available = set(reg.list_properties())
    if isinstance(properties, str):
        tokens = [t.strip() for t in properties.split(",") if t.strip()]
    else:
        tokens = []
        for item in properties:
            for t in str(item).split(","):
                if t.strip():
                    tokens.append(t.strip())
    if not tokens:
        raise AWError(ERR_USAGE, "At least one property or category must be specified")

    resolved: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low == "all":
            resolved.extend(reg.list_properties())
        elif low in _PROPERTY_CATEGORIES:
            resolved.extend(reg.list_properties(category=low))
        elif tok in available:
            resolved.append(tok)
        elif low in available:
            resolved.append(low)
        else:
            raise AWError(
                ERR_USAGE,
                f"Unknown property or category {tok!r}; expected 'all', category {list(_PROPERTY_CATEGORIES)}, or one of {sorted(available)}",
            )
    return list(dict.fromkeys(resolved))


def _summarize_property_metric(prop_name: str, payload: dict[str, Any]) -> tuple[Any, str]:
    d = payload.get("data") or {}
    units = payload.get("units") or {}
    if not d:
        return None, ""
    if prop_name == "bands":
        return d.get("num_kpoints"), "kpoints"
    if prop_name == "band_edges_and_gaps":
        return d.get("direct_gap_eV", d.get("fundamental_gap_eV")), "eV"
    if prop_name == "dos":
        return d.get("dos_at_ef_normalized"), str(units.get("dos_normalized", ""))
    if prop_name == "effective_mass":
        me = d.get("m_e_over_m0") or []
        return (me[0] if me else None), "m0"
    if prop_name == "boltzmann_crta":
        sig = np.asarray(d.get("sigma_over_tau_SI", [[0.0]]), dtype=float)
        val = float(np.trace(sig[:2, :2]) / max(1, min(2, sig.shape[0]))) if sig.ndim >= 2 else float(np.sum(sig))
        return val, str(units.get("sigma_over_tau_SI", "S/(m*s)"))
    if prop_name == "ahc":
        return d.get("sigma_xy"), str(units.get("sigma_xy", ""))
    if prop_name == "chern":
        return d.get("chern"), "1"
    if prop_name == "z2":
        return d.get("z2"), "Z2"
    if prop_name == "spin_magnetic_moment":
        mag = d.get("magnetic_moment_magnitude_muB")
        if mag is None and d.get("magnetic_moment_muB_per_cell") is not None:
            mag = float(np.linalg.norm(np.asarray(d["magnetic_moment_muB_per_cell"], dtype=float)))
        return mag, str(units.get("magnetic_moment_muB_per_cell", "mu_B/cell"))
    if prop_name == "spin_berry_and_shc":
        return d.get("shc"), str(units.get("shc", d.get("unit", "")))
    if prop_name == "flat_band_analysis":
        return d.get("bandwidth_meV"), "meV"
    if prop_name == "quantum_metric_qgt":
        return d.get("g_trace_mean_A2"), "A^2"
    if prop_name == "linear_optics":
        return float(np.max(d.get("sheet_absorbance_xx", [0.0]))), "1"
    if prop_name == "shift_current":
        arr = np.asarray(d.get("sigma_shift", [0.0]), dtype=float)
        return float(np.max(np.abs(arr))) if arr.size else 0.0, str(d.get("unit", ""))
    return None, ""


def _unwrap_complex(val: Any) -> np.ndarray:
    if isinstance(val, dict) and "real" in val:
        re = np.asarray(val["real"], dtype=np.float64)
        im_raw = val.get("imag", val.get("im"))
        if im_raw is not None:
            return re + 1j * np.asarray(im_raw, dtype=np.float64)
        return re.astype(np.complex128)
    return np.asarray(val)


def _write_property_csvs(out_p: Path, results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out_p.mkdir(parents=True, exist_ok=True)
    summary_p = out_p / "property_summary.csv"
    fieldnames = [
        "property",
        "category",
        "execution",
        "integration",
        "operator_quality",
        "reference_validation",
        "summary_metric",
        "unit",
        "notes",
    ]
    with summary_p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for pname, payload in results.items():
            st = payload.get("status") or {}
            val, unit = _summarize_property_metric(pname, payload)
            writer.writerow({
                "property": pname,
                "category": payload.get("category", ""),
                "execution": st.get("execution", ""),
                "integration": st.get("integration", ""),
                "operator_quality": st.get("operator_quality", ""),
                "reference_validation": st.get("reference_validation", ""),
                "summary_metric": "" if val is None else val,
                "unit": unit,
                "notes": "; ".join(st.get("notes") or []),
            })

    array_csvs: dict[str, str] = {}

    if "bands" in results and isinstance(results["bands"].get("data"), dict):
        d = results["bands"]["data"]
        E = np.asarray(d.get("energies_eV", []), dtype=np.float64)
        k_fracs = np.asarray(d.get("k_fracs", []), dtype=np.float64)
        s_dist = np.asarray(d.get("s_dist_invA", []), dtype=np.float64)
        if E.ndim == 2 and len(E) > 0:
            bands_p = out_p / "bands.csv"
            nw = E.shape[1]
            hdr = ["k_idx", "s_dist_invA", "kx", "ky", "kz"] + [f"band_{b}_eV" for b in range(nw)]
            with bands_p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(hdr)
                for ik in range(len(E)):
                    kf = k_fracs[ik] if ik < len(k_fracs) else [0.0, 0.0, 0.0]
                    sd = float(s_dist[ik]) if ik < len(s_dist) else float(ik)
                    w.writerow([ik, sd, float(kf[0]), float(kf[1]), float(kf[2]), *[float(x) for x in E[ik]]])
            array_csvs["bands"] = str(bands_p.resolve())

    if "dos" in results and isinstance(results["dos"].get("data"), dict):
        d = results["dos"]["data"]
        en = np.asarray(d.get("energies_eV", []), dtype=np.float64)
        d_cell = np.asarray(d.get("dos_per_cell", []), dtype=np.float64)
        d_norm = np.asarray(d.get("dos_normalized", []), dtype=np.float64)
        idos = np.asarray(d.get("idos_per_cell", []), dtype=np.float64)
        if en.ndim == 1 and en.size > 0:
            dos_p = out_p / "dos.csv"
            with dos_p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["energy_eV", "dos_per_cell", "dos_normalized", "idos_per_cell"])
                for i in range(len(en)):
                    w.writerow([
                        float(en[i]),
                        float(d_cell[i]) if i < len(d_cell) else 0.0,
                        float(d_norm[i]) if i < len(d_norm) else 0.0,
                        float(idos[i]) if i < len(idos) else 0.0,
                    ])
            array_csvs["dos"] = str(dos_p.resolve())

    # Optics CSV (linear_optics / shift_current / jdos)
    opt_lo = (results.get("linear_optics") or {}).get("data")
    opt_sc = (results.get("shift_current") or {}).get("data")
    opt_jd = (results.get("jdos") or {}).get("data")
    if any(isinstance(x, dict) for x in (opt_lo, opt_sc, opt_jd)):
        ref_d = opt_lo if isinstance(opt_lo, dict) else (opt_sc if isinstance(opt_sc, dict) else opt_jd)
        assert isinstance(ref_d, dict)
        omega = np.asarray(ref_d.get("omega_eV", []), dtype=np.float64)
        if omega.ndim == 1 and omega.size > 0:
            optics_p = out_p / "optics.csv"
            cols: list[tuple[str, np.ndarray]] = [("omega_eV", omega)]
            if isinstance(opt_lo, dict):
                sig = _unwrap_complex(opt_lo.get("sigma_inter_natural", []))
                if sig.ndim == 3 and sig.shape[0] == len(omega):
                    cols.append(("sigma_inter_xx_re", np.real(sig[:, 0, 0])))
                    cols.append(("sigma_inter_yy_re", np.real(sig[:, 1, 1])))
                    cols.append(("sigma_inter_xy_re", np.real(sig[:, 0, 1])))
                    cols.append(("sigma_inter_xy_im", np.imag(sig[:, 0, 1])))
                for k_abs in ("sheet_absorbance_xx", "sheet_absorbance_yy"):
                    arr = np.asarray(opt_lo.get(k_abs, []), dtype=np.float64)
                    if arr.ndim == 1 and len(arr) == len(omega):
                        cols.append((k_abs, arr))
            if isinstance(opt_sc, dict):
                sc_arr = np.asarray(opt_sc.get("sigma_shift", []), dtype=np.float64)
                if sc_arr.ndim >= 1 and sc_arr.shape[0] == len(omega):
                    flat = sc_arr.reshape(len(omega), -1)
                    if flat.shape[1] == 1:
                        cols.append(("sigma_shift", flat[:, 0]))
                    else:
                        for c_i in range(min(flat.shape[1], 6)):
                            cols.append((f"sigma_shift_{c_i}", flat[:, c_i]))
            if isinstance(opt_jd, dict):
                jd_arr = np.asarray(opt_jd.get("jdos_per_measure", []), dtype=np.float64)
                if jd_arr.ndim == 1 and len(jd_arr) == len(omega):
                    cols.append(("jdos_per_measure", jd_arr))
            with optics_p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow([c[0] for c in cols])
                for i in range(len(omega)):
                    w.writerow([float(c[1][i]) for c in cols])
            array_csvs["optics"] = str(optics_p.resolve())

    if "spin_texture" in results and isinstance(results["spin_texture"].get("data"), dict):
        d = results["spin_texture"]["data"]
        kf = np.asarray(d.get("k_fracs", []), dtype=np.float64)
        en = np.asarray(d.get("energies_eV", []), dtype=np.float64)
        sv = np.asarray(d.get("spin_vectors_hbar_half", []), dtype=np.float64)
        if kf.ndim == 2 and len(kf) > 0 and sv.ndim == 3:
            sp_p = out_p / "spin_texture.csv"
            with sp_p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["k_idx", "band_local_idx", "kx", "ky", "kz", "energy_eV", "Sx", "Sy", "Sz"])
                for ik in range(len(kf)):
                    for ib in range(sv.shape[1]):
                        e_val = float(en[ik, ib]) if en.ndim == 2 and ib < en.shape[1] else 0.0
                        w.writerow([
                            ik,
                            ib,
                            float(kf[ik, 0]),
                            float(kf[ik, 1]),
                            float(kf[ik, 2]),
                            e_val,
                            float(sv[ik, ib, 0]),
                            float(sv[ik, ib, 1]),
                            float(sv[ik, ib, 2]),
                        ])
            array_csvs["spin_texture"] = str(sp_p.resolve())

    if "z2" in results and isinstance(results["z2"].get("data"), dict):
        d = results["z2"]["data"]
        wcc = np.asarray(d.get("wcc", []), dtype=np.float64)
        if wcc.ndim == 2 and len(wcc) > 0:
            wcc_p = out_p / "wcc.csv"
            with wcc_p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["k_idx", *[f"wcc_{i}" for i in range(wcc.shape[1])]])
                for ik in range(len(wcc)):
                    w.writerow([ik, *[float(x) for x in wcc[ik]]])
            array_csvs["wcc"] = str(wcc_p.resolve())

    return {"property_summary_csv": str(summary_p.resolve()), "array_csvs": array_csvs}


def _collect_numeric_arrays(obj: Any, prefix: str = "") -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if isinstance(obj, dict):
        if "real" in obj and ("imag" in obj or "im" in obj):
            arr = _unwrap_complex(obj)
            if arr.size > 0:
                out[prefix] = arr
            return out
        for k, v in obj.items():
            key = f"{prefix}__{k}" if prefix else str(k)
            out.update(_collect_numeric_arrays(v, key))
    elif isinstance(obj, (list, tuple)):
        try:
            arr = np.asarray(obj)
            if arr.dtype != object and arr.size > 0 and np.issubdtype(arr.dtype, np.number):
                out[prefix] = arr
        except Exception:
            pass
    elif isinstance(obj, np.ndarray) and obj.size > 0 and np.issubdtype(obj.dtype, np.number):
        out[prefix] = obj
    return out


def _write_property_hdf5_or_npz(
    out_p: Path,
    model: WannierModel,
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    out_p.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "model__lattice": model.lattice,
        "model__rlat": model.rlat,
        "model__R": model.R,
        "model__deg": model.deg,
        "model__H_R": model.H_R,
    }
    if model.r_R is not None:
        arrays["model__r_R"] = model.r_R
    if model.spin_R is not None:
        arrays["model__spin_R"] = model.spin_R
    if model.fermi_energy_eV is not None:
        arrays["model__fermi_energy_eV"] = np.array([model.fermi_energy_eV], dtype=np.float64)

    for pname, payload in results.items():
        d = payload.get("data")
        if isinstance(d, dict):
            arrays.update(_collect_numeric_arrays(d, prefix=f"properties__{pname}"))

    try:
        import h5py

        h5_p = out_p / "property_data.h5"
        with h5py.File(h5_p, "w") as f:
            f.attrs["num_wann"] = int(model.num_wann)
            f.attrs["dimension"] = int(model.dimension)
            f.attrs["spin_mode"] = model.spin_mode.value
            if model.fermi_energy_eV is not None:
                f.attrs["fermi_energy_eV"] = float(model.fermi_energy_eV)
            for key, arr in arrays.items():
                ds_path = key.replace("__", "/")
                f.create_dataset(ds_path, data=arr)
            for pname, payload in results.items():
                grp = f.require_group(f"properties/{pname}")
                grp.attrs["category"] = str(payload.get("category", ""))
                grp.attrs["status_json"] = json.dumps(payload.get("status", {}))
        return {"backend": "h5py", "property_data_h5": str(h5_p.resolve()), "hdf5_fallback_npz": None}
    except ImportError:
        npz_p = out_p / "property_data.npz"
        np.savez(npz_p, **arrays)
        return {"backend": "npz_fallback", "property_data_h5": None, "hdf5_fallback_npz": str(npz_p.resolve())}


def _build_plot_data(results: dict[str, dict[str, Any]], model: WannierModel) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "model": {
            "num_wann": model.num_wann,
            "dimension": model.dimension,
            "fermi_energy_eV": model.fermi_energy_eV,
            "spin_mode": model.spin_mode.value,
        },
        "series": {},
    }
    series = bundle["series"]

    if "bands" in results and isinstance(results["bands"].get("data"), dict):
        d = results["bands"]["data"]
        series["bands"] = {
            "x": d.get("s_dist_invA"),
            "x_label": "k-path (1/Angstrom)",
            "y": d.get("energies_eV"),
            "y_minus_ef": d.get("energies_minus_ef_eV"),
            "y_label": "Energy (eV)",
            "tick_positions": d.get("tick_positions"),
            "tick_labels": d.get("labels"),
            "fermi_energy_eV": d.get("fermi_energy_eV"),
        }

    if "dos" in results and isinstance(results["dos"].get("data"), dict):
        d = results["dos"]["data"]
        series["dos"] = {
            "x": d.get("energies_eV"),
            "x_label": "Energy (eV)",
            "y": d.get("dos_normalized"),
            "y_per_cell": d.get("dos_per_cell"),
            "idos_per_cell": d.get("idos_per_cell"),
            "y_label": (results["dos"].get("units") or {}).get("dos_normalized", "states/eV"),
            "fermi_energy_eV": model.fermi_energy_eV,
        }

    opt_series: dict[str, Any] = {}
    if "linear_optics" in results and isinstance(results["linear_optics"].get("data"), dict):
        d = results["linear_optics"]["data"]
        sig = _unwrap_complex(d.get("sigma_inter_natural", []))
        opt_series["omega_eV"] = d.get("omega_eV")
        if sig.ndim == 3:
            opt_series["sigma_inter_xx_re"] = np.real(sig[:, 0, 0]).tolist()
            opt_series["sigma_inter_yy_re"] = np.real(sig[:, 1, 1]).tolist()
            opt_series["sigma_inter_xy_im"] = np.imag(sig[:, 0, 1]).tolist()
        if "sheet_absorbance_xx" in d:
            opt_series["sheet_absorbance_xx"] = d["sheet_absorbance_xx"]
    if "shift_current" in results and isinstance(results["shift_current"].get("data"), dict):
        d = results["shift_current"]["data"]
        opt_series.setdefault("omega_eV", d.get("omega_eV"))
        opt_series["sigma_shift"] = d.get("sigma_shift")
    if "jdos" in results and isinstance(results["jdos"].get("data"), dict):
        d = results["jdos"]["data"]
        opt_series.setdefault("omega_eV", d.get("omega_eV"))
        opt_series["jdos_per_measure"] = d.get("jdos_per_measure")
    if opt_series:
        series["optics"] = opt_series

    if "spin_texture" in results and isinstance(results["spin_texture"].get("data"), dict):
        d = results["spin_texture"]["data"]
        series["spin_texture"] = {
            "k_fracs": d.get("k_fracs"),
            "k_cart_Ainv": d.get("k_cart_Ainv"),
            "energies_eV": d.get("energies_eV"),
            "spin_vectors_hbar_half": d.get("spin_vectors_hbar_half"),
            "band_indices": d.get("band_indices"),
        }

    if "z2" in results and isinstance(results["z2"].get("data"), dict):
        d = results["z2"]["data"]
        if d.get("wcc") is not None:
            series["wcc"] = {
                "wcc": d.get("wcc"),
                "z2": d.get("z2"),
                "plane_axes": d.get("plane_axes"),
                "k_fixed": d.get("k_fixed"),
            }

    if "berry_curvature_grid" in results and isinstance(results["berry_curvature_grid"].get("data"), dict):
        d = results["berry_curvature_grid"]["data"]
        series["berry_curvature"] = {
            "k_fracs": d.get("k_fracs"),
            "omega_total_A2": d.get("omega_vec_A2", d.get("bz_mean_omega_vec_A2")),
            "omega_dd_A2": d.get("omega_dd_vec_A2", d.get("bz_mean_omega_dd_vec_A2")),
        }

    if "quantum_metric_qgt" in results and isinstance(results["quantum_metric_qgt"].get("data"), dict):
        d = results["quantum_metric_qgt"]["data"]
        series["quantum_metric_qgt"] = {
            "k_fracs": d.get("k_fracs"),
            "g_tensor_A2": d.get("g_tensor_A2"),
            "g_trace_mean_A2": d.get("g_trace_mean_A2"),
        }

    return json_sanitize(bundle)


def _build_repro_config(
    *,
    model_dir: str | Path,
    ao_dir: Optional[str | Path],
    compare_ao: Optional[str | Path],
    spin_down: Optional[str | Path],
    properties_requested: Any,
    properties_resolved: list[str],
    fermi_energy_eV: Optional[float],
    kmesh: Optional[Sequence[int]],
    tau_s: Optional[float],
    formats: Sequence[str],
    strict: bool,
    model: WannierModel,
    cli_argv: Optional[list[str]] = None,
) -> dict[str, Any]:
    git_commit: Optional[str] = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            git_commit = proc.stdout.strip()
    except Exception:
        git_commit = None

    try:
        import h5py as _h5

        h5_ver: Optional[str] = getattr(_h5, "__version__", "installed")
    except Exception:
        h5_ver = None

    return json_sanitize({
        "command": "aw_next property",
        "cli_argv": cli_argv,
        "inputs": {
            "model_dir": str(Path(model_dir).resolve()),
            "ao_dir": str(Path(ao_dir).resolve()) if ao_dir is not None else None,
            "compare_ao": str(Path(compare_ao).resolve()) if compare_ao is not None else None,
            "spin_down": str(Path(spin_down).resolve()) if spin_down is not None else None,
            "properties_requested": properties_requested,
            "properties_resolved": properties_resolved,
            "fermi_energy_eV": fermi_energy_eV,
            "effective_fermi_energy_eV": model.fermi_energy_eV,
            "kmesh": list(kmesh) if kmesh is not None else None,
            "tau_s": tau_s,
            "formats": list(formats),
            "strict": bool(strict),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": sys.modules["scipy"].__version__ if "scipy" in sys.modules else None,
            "h5py": h5_ver,
            "git_commit": git_commit,
        },
        "model_provenance": {
            "num_wann": model.num_wann,
            "dimension": model.dimension,
            "periodic_axes": list(model.periodic_axes),
            "spin_mode": model.spin_mode.value,
            "position_operator_mode": model.position_operator_mode,
            "spin_operator_mode": model.spin_operator_mode,
            "provenance": model.provenance,
        },
    })


def property_command(
    model_dir: str | Path,
    *,
    properties: str | Sequence[str] = "electronic",
    fermi_energy_eV: Optional[float] = None,
    kmesh: Optional[Sequence[int]] = None,
    tau_s: Optional[float] = None,
    spin_down: Optional[str | Path] = None,
    ao_dir: Optional[str | Path] = None,
    out_dir: Optional[str | Path] = None,
    out_json: Optional[str | Path] = None,
    formats: Sequence[str] = ("json", "csv", "hdf5"),
    strict: bool = False,
    compare_ao: Optional[str | Path] = None,
    **kwargs: Any,
) -> tuple[int, dict[str, Any]]:
    """Unified property calculation, AO cross-validation, and structured export pipeline."""
    formats_norm: list[str] = []
    try:
        for fmt in formats:
            fl = str(fmt).strip().lower()
            if fl not in ("json", "csv", "hdf5"):
                raise AWError(ERR_USAGE, f"Unsupported output format {fmt!r}; expected json, csv, or hdf5")
            if fl not in formats_norm:
                formats_norm.append(fl)

        if tau_s is not None and float(tau_s) <= 0:
            raise AWError(ERR_USAGE, "--tau-s must be positive")

        reg = get_default_registry()
        prop_list = _resolve_requested_properties(properties, reg)
    except AWError as exc:
        payload = {"status": "usage_error", "error_code": exc.code, "reason": str(exc)}
        return EXIT_USAGE, payload

    try:
        src_path = ao_dir if ao_dir is not None else model_dir
        model = _load_model_for_property(
            src_path,
            fermi_energy_eV=fermi_energy_eV,
            force_ao=(ao_dir is not None),
        )
    except FileNotFoundError as exc:
        payload = {"status": "files_incomplete", "error_code": ERR_FILES_INCOMPLETE, "reason": str(exc)}
        if out_json is not None:
            Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return EXIT_FILES_INCOMPLETE, payload
    except AWError as exc:
        rc = EXIT_FILES_INCOMPLETE if exc.code == ERR_FILES_INCOMPLETE else EXIT_FAILED
        payload = {
            "status": "files_incomplete" if rc == EXIT_FILES_INCOMPLETE else "failed",
            "error_code": exc.code,
            "reason": str(exc),
        }
        if out_json is not None:
            Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return rc, payload
    except Exception as exc:
        payload = {"status": "failed", "error_code": ERR_RUNTIME, "reason": str(exc)}
        if out_json is not None:
            Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return EXIT_FAILED, payload

    results: dict[str, dict[str, Any]] = {}
    statuses: list[PropertyStatus] = []
    missing_fermi_failure = False
    fatal_property_error = False

    for prop_name in prop_list:
        spec = reg.get(prop_name)
        sig_params = inspect.signature(spec.calculator).parameters
        call_kw: dict[str, Any] = {}
        if "kmesh" in sig_params and kmesh is not None:
            call_kw["kmesh"] = [int(x) for x in kmesh]
        if "fermi_energy_eV" in sig_params and model.fermi_energy_eV is not None:
            call_kw["fermi_energy_eV"] = float(model.fermi_energy_eV)
        if "tau_s" in sig_params and tau_s is not None:
            call_kw["tau_s"] = float(tau_s)
        for k, v in kwargs.items():
            if k in sig_params and v is not None:
                call_kw[k] = v

        if prop_name == "quantum_metric_qgt" and model.num_wann < 2 and "band_indices" not in call_kw:
            st = PropertyStatus(
                execution="unsupported",
                integration="unsupported",
                operator_quality="unsupported",
                reference_validation="unsupported",
                notes=["quantum_metric_qgt requires num_wann >= 2 or explicit band_indices"],
            )
            res_p = build_property_payload(
                property_name=prop_name,
                category=spec.category,
                status=st,
                data=None,
                assumptions=spec.assumptions,
            )
        else:
            try:
                res_p = reg.run(prop_name, model, **call_kw)
            except TypeError as exc:
                st = PropertyStatus(
                    execution="unsupported",
                    integration="unsupported",
                    operator_quality="unsupported",
                    reference_validation="unsupported",
                    notes=[f"skipped (missing extra inputs): {exc}"],
                )
                res_p = build_property_payload(
                    property_name=prop_name,
                    category=spec.category,
                    status=st,
                    data=None,
                    assumptions=spec.assumptions,
                )
            except AWError as exc:
                fatal_property_error = True
                st = PropertyStatus(
                    execution="failed",
                    integration="unsupported",
                    operator_quality="unsupported",
                    reference_validation="unsupported",
                    notes=[str(exc)],
                )
                res_p = build_property_payload(
                    property_name=prop_name,
                    category=spec.category,
                    status=st,
                    data=None,
                    assumptions=spec.assumptions,
                )

        st_obj = PropertyStatus(**res_p["status"])
        if st_obj.execution == "failed" and any("fermi" in n.lower() for n in st_obj.notes):
            missing_fermi_failure = True
        results[prop_name] = res_p
        statuses.append(st_obj)

    spin_down_info: Optional[dict[str, Any]] = None
    if spin_down is not None:
        try:
            model_dn = _load_model_for_property(spin_down, fermi_energy_eV=fermi_energy_eV)
            if not np.allclose(model.lattice, model_dn.lattice, atol=1e-4):
                raise AWError(ERR_INPUT_INVALID, "Spin-up and spin-down lattices do not match")
            if model.fermi_energy_eV is not None and model_dn.fermi_energy_eV is not None:
                if abs(model.fermi_energy_eV - model_dn.fermi_energy_eV) > 1e-3:
                    raise AWError(
                        ERR_INPUT_INVALID,
                        f"Spin-up Ef ({model.fermi_energy_eV}) and spin-down Ef ({model_dn.fermi_energy_eV}) mismatch",
                    )
            mesh_sd = [int(x) if p else 1 for x, p in zip(kmesh or [8, 8, 8], model.periodic_axes)]
            k_sd = construct_kmesh(mesh_sd)
            ef_sd = model.fermi_energy_eV if model.fermi_energy_eV is not None else model_dn.fermi_energy_eV
            if ef_sd is None:
                raise AWError(ERR_INPUT_INVALID, "Collinear spin-down comparison requires fermi_energy_eV")
            e_up = WannierInterpolator(model).solve_k(k_sd, return_vectors=False)
            e_dn = WannierInterpolator(model_dn).solve_k(k_sd, return_vectors=False)
            occ_up = float(np.mean(np.sum(e_up <= ef_sd, axis=1)))
            occ_dn = float(np.mean(np.sum(e_dn <= ef_sd, axis=1)))
            semi_up = model.semicore_excluded_bands or 0
            semi_dn = model_dn.semicore_excluded_bands or 0
            spin_down_info = {
                "spin_down_dir": str(Path(spin_down).resolve()),
                "occ_up_model": occ_up,
                "occ_dn_model": occ_dn,
                "model_only_moment_muB": occ_up - occ_dn,
                "magnetic_moment_muB_per_cell": (occ_up + semi_up) - (occ_dn + semi_dn),
            }
        except AWError as exc:
            rc = EXIT_FILES_INCOMPLETE if exc.code == ERR_FILES_INCOMPLETE else EXIT_FAILED
            return rc, {"status": "failed", "error_code": exc.code, "reason": str(exc)}

    ao_comparison: Optional[dict[str, Any]] = None
    if compare_ao is not None:
        try:
            ao_model = _load_model_for_property(
                compare_ao,
                fermi_energy_eV=fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV,
                force_ao=True,
            )
            from .backends.external import cross_validate_ao_vs_wannier
            from .refine import TARGET_PROPERTY_ALIASES, decompose_property_error

            cv_props = [p for p in prop_list if p != "band_unfolding"]
            if "bands" not in cv_props:
                cv_props = ["bands", *cv_props]
            cv_res = cross_validate_ao_vs_wannier(
                ao_model,
                model,
                properties=cv_props,
                kmesh=kmesh,
                fermi_energy_eV=model.fermi_energy_eV,
            )
            decomp_target = next((p for p in prop_list if p in TARGET_PROPERTY_ALIASES), "bands")
            decomp_res: Optional[dict[str, Any]] = None
            try:
                decomp_res = decompose_property_error(
                    ao_model,
                    model,
                    decomp_target,
                    coarse_kmesh=kmesh,
                    fermi_energy_eV=model.fermi_energy_eV,
                )
            except AWError:
                decomp_res = None
            ao_comparison = {
                "compare_ao_dir": str(Path(compare_ao).resolve()),
                "cross_validation": cv_res,
                "error_decomposition": decomp_res,
            }
            statuses.append(PropertyStatus(**cv_res["status"]))
        except AWError as exc:
            rc = EXIT_FILES_INCOMPLETE if exc.code == ERR_FILES_INCOMPLETE else EXIT_FAILED
            return rc, {"status": "failed", "error_code": exc.code, "reason": str(exc)}

    summary_st = aggregate_status(statuses)
    report: dict[str, Any] = json_sanitize({
        "model_dir": str(Path(model_dir).resolve()),
        "ao_dir": str(Path(ao_dir).resolve()) if ao_dir is not None else None,
        "num_wann": model.num_wann,
        "dimension": model.dimension,
        "periodic_axes": list(model.periodic_axes),
        "spin_mode": model.spin_mode.value,
        "fermi_energy_eV": model.fermi_energy_eV,
        "position_operator_mode": model.position_operator_mode,
        "spin_operator_mode": model.spin_operator_mode,
        "properties_requested": properties,
        "properties_evaluated": prop_list,
        "properties": results,
        "collinear_spin_down": spin_down_info,
        "ao_comparison": ao_comparison,
        "provenance": model.provenance,
        "summary_status": summary_st,
        "artifacts": {},
    })

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        artifacts: dict[str, Any] = {}

        if "csv" in formats_norm:
            csv_info = _write_property_csvs(out_p, results)
            artifacts.update(csv_info)

        if "hdf5" in formats_norm:
            h5_info = _write_property_hdf5_or_npz(out_p, model, results)
            artifacts.update(h5_info)
            if h5_info.get("hdf5_fallback_npz"):
                report["hdf5_fallback_npz"] = h5_info["hdf5_fallback_npz"]

        plot_bundle = _build_plot_data(results, model)
        plot_p = out_p / "plot_data.json"
        plot_p.write_text(json.dumps(plot_bundle, indent=2), encoding="utf-8")
        artifacts["plot_data_json"] = str(plot_p.resolve())

        repro = _build_repro_config(
            model_dir=model_dir,
            ao_dir=ao_dir,
            compare_ao=compare_ao,
            spin_down=spin_down,
            properties_requested=properties,
            properties_resolved=prop_list,
            fermi_energy_eV=fermi_energy_eV,
            kmesh=kmesh,
            tau_s=tau_s,
            formats=formats_norm,
            strict=strict,
            model=model,
            cli_argv=kwargs.get("cli_argv"),
        )
        repro_p = out_p / "repro_config.json"
        repro_p.write_text(json.dumps(repro, indent=2), encoding="utf-8")
        artifacts["repro_config_json"] = str(repro_p.resolve())

        report["artifacts"] = artifacts
        if "json" in formats_norm:
            rep_p = out_p / "property_report.json"
            artifacts["property_report_json"] = str(rep_p.resolve())
            report["artifacts"] = artifacts
            rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if out_json is not None:
        out_j = Path(out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if missing_fermi_failure or fatal_property_error:
        return EXIT_FAILED, report
    if strict:
        if not summary_st.is_strict_ok:
            return EXIT_QUALITY_FAILED, report
        return EXIT_PASSED, report
    return EXIT_PASSED, report
