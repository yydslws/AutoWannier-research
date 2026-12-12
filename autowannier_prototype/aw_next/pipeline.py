"""End-to-end validate, build, and check pipelines."""
from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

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
from .interpolation import generate_trims
from .ir import (
    AWError,
    BuildConfig,
    ERR_EMPTY_WINDOW,
    ERR_FILES_INCOMPLETE,
    ERR_QUALITY_FAILED,
    ERR_RUNTIME,
    ERR_USAGE,
    EXIT_FAILED,
    EXIT_FILES_INCOMPLETE,
    EXIT_PASSED,
    EXIT_QUALITY_FAILED,
    REQUIRED_FILES,
    SpinMode,
    TightBindingIR,
)
from .metrics import Evaluator, compute_orbital_character_overlap_error, run_physics_check
from .operators import build_ao_spin_operators, project_ao_operator_to_wannier
from .search import (
    CandidateGenerator,
    SuccessiveHalvingScheduler,
    build_evaluation_scope,
    holdout_points,
    points_disjoint_from_mesh,
    selection_points,
)
from .status import PropertyStatus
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

            ts = cfg.target_spec
            win: Optional[tuple[float, float]] = None
            hw: Optional[float] = None
            if ts.rel_window is not None:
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
            if ts.mode == "auto":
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
            ex_path = exact_overlaps_path or cfg.params.get("exact_overlaps_path")
            if ex_path is None and (pre_path / "exact_overlaps.h5").is_file():
                ex_path = pre_path / "exact_overlaps.h5"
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
            specs = gen.generate(
                ir,
                E_train,
                C_train,
                S_train,
                target_ids,
                nb=int(cfg.params["num_band"]),
                spinful=(spin_mode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC)),
                target_span_eV=span_eV,
                explicit_nw=cfg.params.get("num_wann"),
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
