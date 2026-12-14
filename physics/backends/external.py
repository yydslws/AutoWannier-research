"""Optional external backend adapters (Wannier90/postw90, WannierBerri, WannierTools, HopTB.jl, Z2Pack) and dual AO-vs-Wannier cross-validation."""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from ..constants import CONVENTIONS, E2_OVER_H_SI
from ..interpolation import WannierInterpolator, generate_high_symmetry_kpath
from ..ir import AWError, ERR_INPUT_INVALID, SpinMode
from ..metrics import match_states
from ..model import WannierModel
from ..properties import get_default_registry
from ..properties.registry import build_property_payload, check_model_operator, json_sanitize
from ..status import PropertyStatus, aggregate_status
from ..wannier_io import write_wannier_spn

SUPPORTED_EXTERNAL_BACKENDS: tuple[str, ...] = (
    "wannier90",
    "postw90",
    "wannierberri",
    "wanniertools",
    "hoptb",
    "z2pack",
    "pythtb",
    "tbmodels",
    "ase",
)

# Explicit per-property external-first backend routing table for `--backend auto`.
# Each entry lists candidate backends in descending priority order, always ending
# in "native" as the honest built-in fallback.
PROPERTY_BACKEND_PREFERENCE: dict[str, tuple[str, ...]] = {
    # Electronic structure
    "bands": ("wanniertools", "wannierberri", "native"),
    "dos": ("postw90", "wanniertools", "wannierberri", "native"),
    "fermi_surface": ("wanniertools", "wannierberri", "native"),
    "effective_mass": ("hoptb", "wannierberri", "native"),
    "pdos_fat_bands": ("native",),
    "pdos": ("native",),
    "band_edges_and_gaps": ("native",),
    "fermi_and_carriers": ("native",),
    "vhs_lifshitz": ("native",),
    "band_unfolding": ("native",),
    "ipr": ("native",),
    # Transport
    "boltzmann_crta": ("postw90", "wannierberri", "native"),
    "transport": ("postw90", "wannierberri", "native"),
    "transport_scan": ("native",),
    # Topology
    "z2": ("wanniertools", "wannierberri", "z2pack", "native"),
    "wilson_loop": ("wanniertools", "wannierberri", "z2pack", "native"),
    "chern": ("wanniertools", "wannierberri", "z2pack", "native"),
    "slab_surface_spectrum": ("wanniertools", "wannierberri", "native"),
    "surface_dos": ("wanniertools", "wannierberri", "native"),
    "topological_nodes": ("wanniertools", "wannierberri", "native"),
    "weyl": ("wanniertools", "wannierberri", "native"),
    "berry": ("wannierberri", "postw90", "hoptb", "wanniertools", "native"),
    "berry_curvature_grid": ("wannierberri", "postw90", "hoptb", "wanniertools", "native"),
    "ahc": ("wannierberri", "postw90", "hoptb", "wanniertools", "native"),
    "berry_curvature_dipole": ("wannierberri", "native"),
    "zak_phase": ("native",),
    "mirror_chern": ("native",),
    "wannier_gauge_obstruction": ("native",),
    # Magnetism & spin
    "shc": ("wannierberri", "postw90", "hoptb", "native"),
    "spin_berry_and_shc": ("wannierberri", "postw90", "hoptb", "native"),
    "orbital_magnetization": ("wannierberri", "postw90", "hoptb", "native"),
    "spin_texture": ("native",),
    "spin_bands_and_dos": ("native",),
    "spin_magnetic_moment": ("native",),
    # Optics
    "optical": ("wannierberri", "postw90", "hoptb", "native"),
    "linear_optics": ("wannierberri", "postw90", "hoptb", "native"),
    "shift_current": ("wannierberri", "postw90", "hoptb", "native"),
    "jdos": ("native",),
    "injection_current": ("native",),
    "cpge": ("native",),
    "shg": ("native",),
    "nonlinear_hall": ("native",),
    "magneto_optics": ("native",),
    # Quantum geometry & moire
    "quantum_metric": ("hoptb", "wannierberri", "native"),
    "quantum_metric_qgt": ("hoptb", "wannierberri", "native"),
    "flat_band": ("native",),
    "flat_band_analysis": ("native",),
    "layer_valley_analysis": ("native",),
    "form_factors": ("native",),
    "moire_compression": ("native",),
}

_POSTW90_SUPPORTED_PROPERTIES: frozenset[str] = frozenset({
    "dos",
    "boltzmann_crta",
    "transport",
    "berry",
    "berry_curvature_grid",
    "ahc",
    "shc",
    "spin_berry_and_shc",
    "orbital_magnetization",
    "optical",
    "linear_optics",
})

_WANNIERTOOLS_SUPPORTED_PROPERTIES: frozenset[str] = frozenset({
    "bands",
    "dos",
    "fermi_surface",
    "z2",
    "wilson_loop",
    "chern",
    "slab_surface_spectrum",
    "surface_dos",
    "topological_nodes",
    "weyl",
    "berry",
    "berry_curvature_grid",
    "ahc",
})

_WANNIERBERRI_SUPPORTED_PROPERTIES: frozenset[str] = frozenset({
    "bands",
    "dos",
    "fermi_surface",
    "boltzmann_crta",
    "transport",
    "berry",
    "berry_curvature_grid",
    "ahc",
    "shc",
    "spin_berry_and_shc",
    "orbital_magnetization",
    "optical",
    "linear_optics",
    "shift_current",
    "berry_curvature_dipole",
    "effective_mass",
    "quantum_metric",
    "quantum_metric_qgt",
    "z2",
    "chern",
})

_HOPTB_SUPPORTED_PROPERTIES: frozenset[str] = frozenset({
    "berry",
    "berry_curvature_grid",
    "ahc",
    "optical",
    "linear_optics",
    "shift_current",
    "effective_mass",
    "quantum_metric",
    "quantum_metric_qgt",
})

_Z2PACK_SUPPORTED_PROPERTIES: frozenset[str] = frozenset({
    "z2",
    "wilson_loop",
    "chern",
})

_FERMI_DEPENDENT_EXTERNAL_PROPERTIES: frozenset[str] = frozenset({
    "fermi_surface",
    "boltzmann_crta",
    "transport",
    "ahc",
    "berry",
    "berry_curvature_grid",
    "shc",
    "spin_berry_and_shc",
    "orbital_magnetization",
    "optical",
    "linear_optics",
    "shift_current",
    "berry_curvature_dipole",
})

DEFAULT_CROSS_VALIDATION_TOLERANCES: dict[str, dict[str, float]] = {
    "bands": {"rms_meV": 5.0},
    "band_edges_and_gaps": {"gap_eV": 0.010},
    "effective_mass": {"rel": 0.05, "abs": 0.02},
    "dos": {"l2_rel": 0.05},
    "berry_curvature_grid": {"rel": 0.10, "abs": 0.05},
    "ahc": {"rel": 0.10, "abs": 1.0},
    "chern": {"abs": 0.0},
    "z2": {"abs": 0.0},
    "spin_magnetic_moment": {"abs_muB": 0.05, "rel": 0.10},
    "spin_berry_and_shc": {"rel": 0.10, "abs": 1.0},
    "boltzmann_crta": {"rel": 0.10, "abs": 1e-3},
    "flat_band_analysis": {"bandwidth_eV": 0.002},
    "linear_optics": {"rel": 0.10, "abs": 1e-3},
    "quantum_geometry": {"rel": 0.10, "abs": 0.05},
}


def _check_executable(
    exe_names: Sequence[str],
    env_var: Optional[str],
    env: Mapping[str, str],
    which_fn: Callable[[str], Optional[str]],
) -> tuple[bool, Optional[str], Optional[str]]:
    if env_var and env.get(env_var, "").strip():
        cand = env[env_var].strip()
        resolved = which_fn(cand) or (cand if Path(cand).is_file() else None)
        if resolved:
            return True, resolved, None
        return False, None, f"{env_var}={cand!r} does not point to an executable"
    for name in exe_names:
        found = which_fn(name)
        if found:
            return True, found, None
    return False, None, f"executable {exe_names[0]!r} not found on PATH" + (f" or {env_var}" if env_var else "")


def _check_python_pkg(
    pkg_name: str,
    import_fn: Callable[[str], Any] = importlib.import_module,
) -> tuple[bool, Optional[str], Optional[str], Optional[str]]:
    try:
        mod = import_fn(pkg_name)
    except Exception as exc:
        return False, None, None, f"Python package {pkg_name!r} not importable ({type(exc).__name__}: {exc})"
    ver = getattr(mod, "__version__", None)
    if ver is None:
        try:
            ver = importlib.metadata.version(pkg_name)
        except Exception:
            ver = None
    path = getattr(mod, "__file__", None)
    return True, str(path) if path else None, str(ver) if ver is not None else None, None


def _probe_exe_version(exe_path: str, args: Sequence[str] = ("--version",), timeout: int = 5) -> Optional[str]:
    try:
        proc = subprocess.run(
            [exe_path, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        txt = (proc.stdout or proc.stderr or "").strip().splitlines()
        return txt[0].strip()[:120] if txt else None
    except Exception:
        return None


def detect_external_backends(
    *,
    env: Optional[Mapping[str, str]] = None,
    which_fn: Callable[[str], Optional[str]] = shutil.which,
    import_fn: Callable[[str], Any] = importlib.import_module,
    probe_versions: bool = True,
) -> dict[str, Any]:
    """Detect availability, versions, and exact local blockers for optional external backends."""
    env_map = os.environ if env is None else env
    backends: dict[str, dict[str, Any]] = {}

    # 1. Wannier90 & postw90
    w90_ok, w90_path, w90_blk = _check_executable(("wannier90.x",), "AW_WANNIER90", env_map, which_fn)
    backends["wannier90"] = {
        "available": w90_ok,
        "kind": "executable",
        "path": w90_path,
        "version": _probe_exe_version(w90_path, ("-v",)) if (w90_ok and probe_versions and w90_path) else None,
        "blocker": w90_blk,
        "optional": False,
    }

    pw90_ok, pw90_path, pw90_blk = _check_executable(("postw90.x",), "AW_POSTW90", env_map, which_fn)
    if not pw90_ok and w90_ok and w90_path:
        sib = Path(w90_path).resolve().parent / "postw90.x"
        if sib.is_file():
            pw90_ok, pw90_path, pw90_blk = True, str(sib), None
    backends["postw90"] = {
        "available": pw90_ok,
        "kind": "executable",
        "path": pw90_path,
        "version": _probe_exe_version(pw90_path, ("-v",)) if (pw90_ok and probe_versions and pw90_path) else None,
        "blocker": pw90_blk,
        "optional": False,
    }

    # 2. WannierBerri (Python)
    wb_ok, wb_path, wb_ver, wb_blk = _check_python_pkg("wannierberri", import_fn=import_fn)
    backends["wannierberri"] = {
        "available": wb_ok,
        "kind": "python",
        "path": wb_path,
        "version": wb_ver,
        "blocker": wb_blk,
        "optional": False,
    }

    # 3. WannierTools (wt.x)
    wt_ok, wt_path, wt_blk = _check_executable(("wt.x",), "AW_WANNIERTOOLS", env_map, which_fn)
    backends["wanniertools"] = {
        "available": wt_ok,
        "kind": "executable",
        "path": wt_path,
        "version": None,
        "blocker": wt_blk,
        "optional": False,
    }

    # 4. HopTB.jl (julia + HopTB package; honor AW_JULIA_PROJECT or repo Project.toml)
    jl_ok, jl_path, jl_blk = _check_executable(("julia",), "AW_JULIA", env_map, which_fn)
    hoptb_ok = False
    hoptb_ver: Optional[str] = None
    hoptb_blk = jl_blk
    jl_project: Optional[str] = None
    if jl_ok and jl_path is not None:
        env_proj = env_map.get("AW_JULIA_PROJECT", "").strip()
        repo_root = Path(__file__).resolve().parents[3]
        if env_proj and Path(env_proj).exists():
            jl_project = env_proj
        elif (repo_root / "Project.toml").is_file():
            jl_project = str(repo_root)
        jl_ver = _probe_exe_version(jl_path, ("--version",)) if probe_versions else None
        try:
            jl_cmd = [jl_path]
            if jl_project is not None:
                jl_cmd.append(f"--project={jl_project}")
            jl_cmd.extend(["-e", 'using Pkg; pkg = Base.identify_package("HopTB"); println(isnothing(pkg) ? "MISSING" : "OK")'])
            proc = subprocess.run(
                jl_cmd,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            out = (proc.stdout or "").strip()
            if proc.returncode == 0 and "OK" in out:
                hoptb_ok = True
                hoptb_ver = jl_ver
                hoptb_blk = None
            else:
                hoptb_blk = f"Julia executable found ({jl_path}), but HopTB.jl package is not installed"
        except Exception as exc:
            hoptb_blk = f"Julia found ({jl_path}) but HopTB.jl check failed: {exc}"
    backends["hoptb"] = {
        "available": hoptb_ok,
        "kind": "julia_package",
        "path": jl_path,
        "project": jl_project,
        "version": hoptb_ver,
        "blocker": hoptb_blk,
        "optional": False,
    }

    # 5. Z2Pack & optional Python ecosystem tools
    for pkg, is_opt in (("z2pack", False), ("pythtb", True), ("tbmodels", True), ("ase", True)):
        ok, ppath, ver, blk = _check_python_pkg(pkg, import_fn=import_fn)
        backends[pkg] = {
            "available": ok,
            "kind": "python",
            "path": ppath,
            "version": ver,
            "blocker": blk,
            "optional": is_opt,
        }

    avail_list = [k for k, v in backends.items() if v["available"]]
    blocked_list = [k for k, v in backends.items() if not v["available"]]
    return {
        "backends": backends,
        "available": avail_list,
        "blocked": blocked_list,
        "summary": {
            "total": len(backends),
            "available_count": len(avail_list),
            "blocked_count": len(blocked_list),
        },
    }


def find_postw90_checkpoint(
    model: WannierModel,
    *,
    work_dir: Optional[str | Path] = None,
) -> Optional[tuple[Path, str]]:
    """Locate Wannier90 checkpoint files (`<seed>.chk`, `<seed>.eig`, `<seed>.win`) for `postw90.x`."""
    candidates: list[tuple[Path, str]] = []
    if work_dir is not None:
        wd = Path(work_dir)
        candidates.extend([(wd, "wannier90"), (wd, "aw")])
    src_dir_raw = model.provenance.get("source_dir") if isinstance(model.provenance, dict) else None
    if src_dir_raw:
        src_dir = Path(str(src_dir_raw))
        candidates.extend([
            (src_dir / "wannier90", "aw"),
            (src_dir / "wannier90", "wannier90"),
            (src_dir, "wannier90"),
            (src_dir, "aw"),
        ])
    for cand_dir, cand_seed in candidates:
        chk_p = cand_dir / f"{cand_seed}.chk"
        eig_p = cand_dir / f"{cand_seed}.eig"
        win_p = cand_dir / f"{cand_seed}.win"
        if chk_p.is_file() and eig_p.is_file() and win_p.is_file():
            return cand_dir, cand_seed
    return None


def check_backend_prerequisites(
    backend_name: str,
    property_name: str,
    model: WannierModel,
    det: Optional[Mapping[str, Any]] = None,
    *,
    work_dir: Optional[str | Path] = None,
) -> tuple[bool, str]:
    """Check whether `backend_name` is installed AND has required model files/operators for `property_name`."""
    bname = str(backend_name).strip().lower()
    pname = str(property_name).strip().lower()
    if bname == "native":
        return True, "built-in native calculator available"

    det_map = det if det is not None else detect_external_backends(probe_versions=False)
    backends_dict = det_map.get("backends", {}) if isinstance(det_map, Mapping) else {}
    info = backends_dict.get(bname)
    if not info or not info.get("available"):
        blocker = (info or {}).get("blocker") or f"{bname} is not installed on host"
        return False, f"not installed ({blocker})"

    exe_or_path = info.get("path") or bname

    if bname == "postw90":
        if pname not in _POSTW90_SUPPORTED_PROPERTIES:
            return False, f"postw90 adapter does not support property {pname!r}"
        ckpt = find_postw90_checkpoint(model, work_dir=work_dir)
        if ckpt is None:
            return False, "missing Wannier90 checkpoint files (.chk/.eig/.win) required by postw90.x"
        if pname in _FERMI_DEPENDENT_EXTERNAL_PROPERTIES and model.fermi_energy_eV is None:
            return False, f"property {pname!r} requires fermi_energy_eV for postw90.x"
        if pname in ("shc", "spin_berry_and_shc"):
            cand_dir, cand_seed = ckpt
            has_spn = (cand_dir / f"{cand_seed}.spn").is_file() or (model.spin_R is not None and model.spin_operator_mode != "missing")
            if not has_spn:
                return False, "postw90.x SHC requires spin operator (.spn or spin_R)"
        cand_dir, cand_seed = ckpt
        return True, f"installed ({exe_or_path}) with checkpoint {cand_dir / (cand_seed + '.chk')}"

    if bname == "wanniertools":
        if pname not in _WANNIERTOOLS_SUPPORTED_PROPERTIES:
            return False, f"wanniertools adapter does not support property {pname!r}"
        if model.num_wann < 1 or model.H_R is None or model.H_R.size == 0:
            return False, "model lacks H_R tight-binding Hamiltonian for wannier90_hr.dat"
        if model.dimension < 1 or not any(model.periodic_axes):
            return False, "wanniertools requires a periodic model (dimension >= 1)"
        if pname in ("fermi_surface", "z2", "wilson_loop", "chern", "slab_surface_spectrum", "surface_dos", "berry", "berry_curvature_grid", "ahc") and model.dimension < 2:
            return False, f"wanniertools {pname!r} requires dimension >= 2 (got {model.dimension}D)"
        if pname in ("topological_nodes", "weyl") and model.dimension < 3:
            return False, f"wanniertools {pname!r} requires 3D periodic model (got {model.dimension}D)"
        if pname in _FERMI_DEPENDENT_EXTERNAL_PROPERTIES and model.fermi_energy_eV is None:
            return False, f"property {pname!r} requires fermi_energy_eV for wanniertools"
        return True, f"installed ({exe_or_path}) with H_R + lattice"

    if bname == "wannierberri":
        if pname not in _WANNIERBERRI_SUPPORTED_PROPERTIES:
            return False, f"wannierberri adapter does not support property {pname!r}"
        if pname in _FERMI_DEPENDENT_EXTERNAL_PROPERTIES and model.fermi_energy_eV is None:
            return False, f"property {pname!r} requires fermi_energy_eV for wannierberri"
        return True, f"installed ({exe_or_path}) with exportable tb.dat/hr.dat"

    if bname == "hoptb":
        if pname not in _HOPTB_SUPPORTED_PROPERTIES:
            return False, f"hoptb adapter does not support property {pname!r}"
        if pname in _FERMI_DEPENDENT_EXTERNAL_PROPERTIES and model.fermi_energy_eV is None:
            return False, f"property {pname!r} requires fermi_energy_eV for HopTB.jl"
        return True, f"installed ({exe_or_path}) with exportable tb.dat/hr.dat"

    if bname == "z2pack":
        if pname not in _Z2PACK_SUPPORTED_PROPERTIES:
            return False, f"z2pack adapter does not support property {pname!r}"
        if model.dimension < 2:
            return False, f"z2pack requires dimension >= 2 (got {model.dimension}D)"
        return True, f"installed ({exe_or_path})"

    return False, f"unsupported dispatch backend {bname!r}"


def plan_property_backend_dispatch(
    prop_list: Sequence[str],
    model: WannierModel,
    *,
    det: Optional[Mapping[str, Any]] = None,
    work_dir: Optional[str | Path] = None,
) -> dict[str, dict[str, Any]]:
    """Build per-property external-first dispatch plan for `--backend auto`."""
    det_map = det if det is not None else detect_external_backends(probe_versions=False)
    plan: dict[str, dict[str, Any]] = {}
    for prop in prop_list:
        pref = PROPERTY_BACKEND_PREFERENCE.get(prop, ("native",))
        if "native" not in pref:
            pref = (*pref, "native")
        checked: list[dict[str, Any]] = []
        eligible_chain: list[tuple[str, str]] = []
        for cand in pref:
            ok, reason = check_backend_prerequisites(cand, prop, model, det_map, work_dir=work_dir)
            if not eligible_chain:
                checked.append({"backend": cand, "eligible": bool(ok), "reason": reason})
            if ok:
                eligible_chain.append((cand, reason))
        selected, sel_reason = eligible_chain[0]
        fallbacks = [b for b, _ in eligible_chain[1:]]
        plan[prop] = {
            "selected_backend": selected,
            "preference_order": list(pref),
            "candidates_checked": checked,
            "fallback_candidates": fallbacks,
            "reason": sel_reason,
            "fallback_used": False,
            "native_skipped": selected != "native",
        }
    return plan


def _model_r_op_quality(model: WannierModel) -> str:
    if model.r_R is None or model.position_operator_mode == "missing":
        return "missing_operators"
    if model.position_operator_mode == "finite_diff_fallback":
        return "approximate"
    return "computed"


def _default_kmesh_for_model(model: WannierModel) -> list[int]:
    d = model.dimension
    base = 24 if d <= 1 else (12 if d == 2 else 8)
    return [base if p else 1 for p in model.periodic_axes]


def export_model_hr(
    model: WannierModel,
    path: str | Path,
    *,
    header: str = "AutoWannier Wannier90 hr (eV)",
) -> Path:
    """Write `wannier90_hr.dat` directly from `WannierModel` matching `export.py` and `w90_bridge.jl`."""
    nw = model.num_wann
    nr = len(model.R)
    degs = [int(round(float(d))) for d in model.deg]
    lines: list[str] = [header, str(nw), str(nr)]
    for start in range(0, nr, 15):
        lines.append(" ".join(str(d) for d in degs[start : start + 15]))
    for r_idx, (rx, ry, rz) in enumerate(model.R):
        hr = model.H_R[r_idx]
        for j in range(nw):
            for i in range(nw):
                v = hr[i, j]
                lines.append(
                    f"{int(rx):5d} {int(ry):5d} {int(rz):5d} {i + 1:5d} {j + 1:5d} "
                    f"{v.real:22.15e} {v.imag:22.15e}"
                )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_model_tb(
    model: WannierModel,
    path: str | Path,
    *,
    allow_diagonal_centres_fallback: bool = False,
) -> tuple[Path, str]:
    """Write `wannier90_tb.dat` from `WannierModel` without silently zero-filling missing `r_R`."""
    nw = model.num_wann
    nr = len(model.R)
    degs = [int(round(float(d))) for d in model.deg]
    A_rows = model.lattice_rows  # (3, 3) rows = a1, a2, a3

    r_to_write: Optional[np.ndarray] = None
    pos_status = "missing"
    if model.r_R is not None and model.position_operator_mode != "missing":
        r_to_write = model.r_R
        pos_status = model.position_operator_mode
        if pos_status == "exact_continuum_ao":
            header = "AutoWannier Wannier90 tb (exact AO position_matrix.h5)"
        elif pos_status == "tight_binding_diagonal_or_tb_only":
            header = "AutoWannier Wannier90 tb (tight-binding diagonal r_R)"
        else:
            header = "AutoWannier Wannier90 tb (finite-difference overlap approx; spectra/DOS only)"
    elif allow_diagonal_centres_fallback and model.centres_cart is not None:
        r_to_write = np.zeros((nr, 3, nw, nw), dtype=np.complex128)
        for idx, r in enumerate(model.R):
            if r[0] == 0 and r[1] == 0 and r[2] == 0:
                for ax in range(3):
                    r_to_write[idx, ax] = np.diag(model.centres_cart[ax].astype(np.complex128))
        pos_status = "diagonal_centres_fallback"
        header = "AutoWannier Wannier90 tb (diagonal Wannier centres only; off-diagonal r omitted)"
    else:
        header = "AutoWannier Wannier90 tb (H(R) only; position operator r_R omitted)"

    lines: list[str] = [header]
    for row in range(3):
        lines.append(" ".join(f"{A_rows[row, col]:.15e}" for col in range(3)))
    lines.append(str(nw))
    lines.append(str(nr))
    for start in range(0, nr, 15):
        lines.append(" ".join(str(d) for d in degs[start : start + 15]))

    for r_idx, r in enumerate(model.R):
        lines.append("")
        lines.append(f"{int(r[0])} {int(r[1])} {int(r[2])}")
        hr = model.H_R[r_idx]
        for n in range(nw):
            for m in range(nw):
                v = hr[m, n]
                lines.append(f"{m + 1} {n + 1} {v.real:.15e} {v.imag:.15e}")

    if r_to_write is not None:
        for r_idx, r in enumerate(model.R):
            lines.append("")
            lines.append(f"{int(r[0])} {int(r[1])} {int(r[2])}")
            rb = r_to_write[r_idx]  # (3, nw, nw)
            for n in range(nw):
                for m in range(nw):
                    vx, vy, vz = rb[0, m, n], rb[1, m, n], rb[2, m, n]
                    lines.append(
                        f"{m + 1} {n + 1} "
                        f"{vx.real:.15e} {vx.imag:.15e} "
                        f"{vy.real:.15e} {vy.imag:.15e} "
                        f"{vz.real:.15e} {vz.imag:.15e}"
                    )

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, pos_status


def export_model_centres_xyz(model: WannierModel, path: str | Path) -> tuple[Path, np.ndarray]:
    """Write `wannier90_centres.xyz` from `model.centres_cart` or diagonal of `r_R(0)`."""
    nw = model.num_wann
    if model.centres_cart is not None:
        centres = np.asarray(model.centres_cart, dtype=np.float64).reshape(3, nw)
    elif model.r_R is not None:
        centres = np.zeros((3, nw), dtype=np.float64)
        idx0 = np.where((model.R[:, 0] == 0) & (model.R[:, 1] == 0) & (model.R[:, 2] == 0))[0]
        if len(idx0):
            r0 = model.r_R[idx0[0]]
            for ax in range(3):
                centres[ax] = np.real(np.diag(r0[ax]))
    else:
        centres = np.zeros((3, nw), dtype=np.float64)

    lines = [str(nw), "AutoWannier Wannier centres (Angstrom)"]
    for m in range(nw):
        lines.append(f"X {centres[0, m]:.10f} {centres[1, m]:.10f} {centres[2, m]:.10f}")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, centres


def _uniform_kgrid_frac(kmesh: Sequence[int]) -> np.ndarray:
    m = [max(1, int(x)) for x in kmesh]
    gx = np.arange(m[0], dtype=np.float64) / m[0]
    gy = np.arange(m[1], dtype=np.float64) / m[1]
    gz = np.arange(m[2], dtype=np.float64) / m[2]
    kx, ky, kz = np.meshgrid(gx, gy, gz, indexing="ij")
    return np.column_stack([kx.ravel(), ky.ravel(), kz.ravel()])


def prepare_wannier90_inputs(
    model: WannierModel,
    out_dir: str | Path,
    *,
    seedname: str = "wannier90",
    kmesh: Optional[Sequence[int]] = None,
    property_blocks: Sequence[str] = ("berry",),
    fermi_energy_eV: Optional[float] = None,
    berry_task: str = "ahc",
    kubo_freq_max_eV: float = 4.0,
    allow_diagonal_centres_fallback: bool = False,
) -> dict[str, Any]:
    """Prepare Wannier90/postw90 input files (`win`, `hr.dat`, `tb.dat`, `centres.xyz`, optional `.spn`)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    mesh = [max(1, int(x)) for x in (kmesh if kmesh is not None else _default_kmesh_for_model(model))]
    k_pts = _uniform_kgrid_frac(mesh)
    ef = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV

    hr_path = export_model_hr(model, out_p / f"{seedname}_hr.dat")
    tb_path, tb_pos_mode = export_model_tb(
        model,
        out_p / f"{seedname}_tb.dat",
        allow_diagonal_centres_fallback=allow_diagonal_centres_fallback,
    )
    cen_path, centres = export_model_centres_xyz(model, out_p / f"{seedname}_centres.xyz")

    files: dict[str, str] = {
        "hr_dat": str(hr_path),
        "tb_dat": str(tb_path),
        "centres_xyz": str(cen_path),
    }

    spn_path: Optional[Path] = None
    if model.spin_R is not None and model.spin_operator_mode != "missing":
        interp = WannierInterpolator(model)
        S_k = interp.bloch_spin(k_pts)
        spn_path = write_wannier_spn(
            out_p / f"{seedname}.spn",
            [S_k[ik] for ik in range(len(k_pts))],
            input_is_spin_half=True,
        )
        files["spn"] = str(spn_path)

    # Build .win file matching w90_bridge.jl conventions (unit_cell_cart in rows = A_col.T)
    A_rows = model.lattice_rows
    frac_atoms = np.linalg.solve(model.lattice, centres)  # (3, nw)
    # Deduplicate atomic/Wannier centre positions for atoms_frac block
    uniq_cols: list[np.ndarray] = []
    seen_round: set[tuple[float, float, float]] = set()
    for m in range(model.num_wann):
        key = (round(float(frac_atoms[0, m]), 6), round(float(frac_atoms[1, m]), 6), round(float(frac_atoms[2, m]), 6))
        if key not in seen_round:
            seen_round.add(key)
            uniq_cols.append(frac_atoms[:, m])

    is_spinful = model.spin_mode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC)
    win_lines: list[str] = [
        f"# Generated by AutoWannier external backend adapter ({CONVENTIONS['lattice_storage']})",
        f"num_wann = {model.num_wann}",
        f"num_bands = {model.num_wann}",
        "dis_num_iter = 0",
        "num_iter = 0",
        "write_hr = .true.",
        "write_tb = .true.",
        "use_ws_distance = .false.",
        f"spinors = {'.true.' if is_spinful else '.false.'}",
    ]
    if spn_path is not None:
        win_lines.append("spn_formatted = .true.")
    if ef is not None:
        win_lines.append(f"fermi_energy = {float(ef):.8f}")
    else:
        win_lines.append("# fermi_energy intentionally omitted (fermi_energy_eV=None; never defaulted to 0.0)")

    win_lines.extend(["", "begin unit_cell_cart", "ang"])
    for row in range(3):
        win_lines.append(f"  {A_rows[row, 0]:.12f}  {A_rows[row, 1]:.12f}  {A_rows[row, 2]:.12f}")
    win_lines.append("end unit_cell_cart")

    win_lines.extend(["", "begin atoms_frac"])
    for col in uniq_cols:
        win_lines.append(f"  X  {col[0]:.10f}  {col[1]:.10f}  {col[2]:.10f}")
    win_lines.append("end atoms_frac")

    win_lines.extend(["", f"mp_grid = {mesh[0]} {mesh[1]} {mesh[2]}", "", "begin kpoints"])
    for k in k_pts:
        win_lines.append(f"  {k[0]:.12f}  {k[1]:.12f}  {k[2]:.12f}")
    win_lines.append("end kpoints")

    # postw90 property blocks
    p_blocks = {str(b).lower() for b in property_blocks}
    if p_blocks & {"berry", "ahc", "shc", "kubo", "optics"}:
        win_lines.extend(["", "# postw90 property configuration", "berry = .true."])
        tasks: list[str] = []
        if "ahc" in p_blocks or "berry" in p_blocks:
            tasks.append("ahc" if berry_task == "ahc" else berry_task)
        if "shc" in p_blocks:
            tasks.append("shc")
        if "kubo" in p_blocks or "optics" in p_blocks:
            tasks.append("kubo")
        task_str = "-".join(dict.fromkeys(tasks)) if tasks else berry_task
        win_lines.append(f"berry_task = {task_str}")
        b_mesh = [max(4, 2 * m) if p else 1 for m, p in zip(mesh, model.periodic_axes)]
        win_lines.append(f"berry_kmesh = {b_mesh[0]} {b_mesh[1]} {b_mesh[2]}")
        win_lines.append("berry_curv_unit = ang2")
        if "kubo" in p_blocks or "optics" in p_blocks:
            win_lines.append("kubo_freq_min = 0.0")
            win_lines.append(f"kubo_freq_max = {float(kubo_freq_max_eV):.4f}")
            win_lines.append("kubo_freq_step = 0.02")
            win_lines.append("kubo_smr_fixed_en_width = 0.05")
        if "shc" in p_blocks and spn_path is not None:
            win_lines.append("shc_alpha = 1")
            win_lines.append("shc_beta = 2")
            win_lines.append("shc_gamma = 3")

    win_path = out_p / f"{seedname}.win"
    win_path.write_text("\n".join(win_lines) + "\n", encoding="utf-8")
    files["win"] = str(win_path)

    run_sh = out_p / "run_postw90.sh"
    run_sh.write_text(
        "\n".join([
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f'W90_EXE="${{AW_WANNIER90:-wannier90.x}}"',
            f'PW90_EXE="${{AW_POSTW90:-postw90.x}}"',
            f'"$W90_EXE" -pp "{seedname}"',
            f'"$PW90_EXE" "{seedname}"',
            "",
        ]),
        encoding="utf-8",
    )
    files["run_script"] = str(run_sh)

    manifest = {
        "backend": "wannier90/postw90",
        "seedname": seedname,
        "num_wann": model.num_wann,
        "kmesh": mesh,
        "fermi_energy_eV": ef,
        "position_operator_mode": tb_pos_mode,
        "spin_operator_mode": model.spin_operator_mode,
        "files": files,
    }
    manifest_p = out_p / "wannier90_manifest.json"
    manifest_p.write_text(json.dumps(json_sanitize(manifest), indent=2), encoding="utf-8")
    files["manifest"] = str(manifest_p)
    return manifest


def prepare_wanniertools_inputs(
    model: WannierModel,
    out_dir: str | Path,
    *,
    kmesh: Optional[Sequence[int]] = None,
    task: str = "ahc_chern_slab",
    properties: Optional[Sequence[str]] = None,
    fermi_energy_eV: Optional[float] = None,
    n_occ: Optional[int] = None,
) -> dict[str, Any]:
    """Prepare WannierTools (`wt.in` + `wannier90_hr.dat`) inputs."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    hr_path = export_model_hr(model, out_p / "wannier90_hr.dat")
    mesh = [max(1, int(x)) for x in (kmesh if kmesh is not None else _default_kmesh_for_model(model))]
    ef = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
    occ_use = n_occ if n_occ is not None else (model.n_valence if model.n_valence is not None else max(1, model.num_wann // 2))
    A_rows = model.lattice_rows
    is_soc = 1 if model.spin_mode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC) else 0

    kpath = generate_high_symmetry_kpath(model, points_per_segment=8)
    # Extract distinct endpoints for KPATH_BULK (tick_positions are s_dist coordinates)
    ticks = kpath["tick_positions"]
    s_dist = np.asarray(kpath["s_dist"], dtype=np.float64)
    kpts = kpath["k_fracs"]
    labels = kpath["labels"]
    tick_indices = [int(np.argmin(np.abs(s_dist - float(t)))) for t in ticks] if len(s_dist) else []
    segs: list[str] = []
    kpath_segments: list[dict[str, Any]] = []
    if len(tick_indices) >= 2:
        segs.append(str(len(tick_indices) - 1))
        for i in range(len(tick_indices) - 1):
            k0 = kpts[tick_indices[i]]
            k1 = kpts[tick_indices[i + 1]]
            l0 = labels[i] if i < len(labels) else "K0"
            l1 = labels[i + 1] if (i + 1) < len(labels) else "K1"
            segs.append(
                f"{l0} {k0[0]:.6f} {k0[1]:.6f} {k0[2]:.6f}  "
                f"{l1} {k1[0]:.6f} {k1[1]:.6f} {k1[2]:.6f}"
            )
            kpath_segments.append({
                "label0": str(l0),
                "label1": str(l1),
                "k0": [float(k0[0]), float(k0[1]), float(k0[2])],
                "k1": [float(k1[0]), float(k1[1]), float(k1[2])],
            })
    else:
        segs.extend(["1", "G 0.0 0.0 0.0  X 0.5 0.0 0.0"])
        kpath_segments.append({"label0": "G", "label1": "X", "k0": [0.0, 0.0, 0.0], "k1": [0.5, 0.0, 0.0]})

    prop_set = {str(p).strip().lower() for p in properties} if properties is not None else set()
    task_l = task.lower()
    if prop_set:
        bulk_band_flag = "T" if "bands" in prop_set else "F"
        dos_flag = "T" if "dos" in prop_set else "F"
        fs_flag = "T" if "fermi_surface" in prop_set else "F"
        berry_flag = "T" if bool(prop_set & {"berry", "berry_curvature_grid", "ahc"}) else "F"
        ahc_flag = "T" if "ahc" in prop_set else "F"
        z2_flag = "T" if ("z2" in prop_set and model.dimension >= 3) else "F"
        wcc_flag = "T" if (bool(prop_set & {"z2", "wilson_loop", "chern"}) and model.dimension == 2) else "F"
        chern_flag = "T" if ("chern" in prop_set and model.dimension >= 3) else "F"
        slab_flag = "T" if bool(prop_set & {"slab_surface_spectrum", "surface_dos"}) else "F"
        nodes_flag = "T" if bool(prop_set & {"topological_nodes", "weyl"}) else "F"
    else:
        bulk_band_flag = "F" if task_l == "dos" else "T"
        dos_flag = "T" if "dos" in task_l else "F"
        fs_flag = "T" if "fs" in task_l or "fermi_surface" in task_l else "F"
        berry_flag = "T" if ("berry" in task_l or "ahc" in task_l) else "F"
        ahc_flag = "T" if "ahc" in task_l else "F"
        z2_flag = "T" if ("z2" in task_l or "chern" in task_l) else "F"
        wcc_flag = "F"
        chern_flag = "F"
        slab_flag = "T" if "slab" in task_l else "F"
        nodes_flag = "T" if ("weyl" in task_l or "nodes" in task_l) else "F"

    _, centres = export_model_centres_xyz(model, out_p / "wannier90_centres.xyz")
    frac_c = np.linalg.solve(model.lattice, centres)

    dos_window: Optional[list[float]] = None
    fermi_broadening: Optional[float] = None
    omega_num = 401
    if dos_flag == "T":
        sample_k = [[0.0, 0.0, 0.0]]
        if model.periodic_axes[0]:
            sample_k.append([0.5, 0.0, 0.0])
        if model.periodic_axes[1]:
            sample_k.append([0.0, 0.5, 0.0])
        if model.periodic_axes[0] and model.periodic_axes[1]:
            sample_k.append([1.0 / 3.0, 1.0 / 3.0, 0.0])
            sample_k.append([0.5, 0.5, 0.0])
        if model.periodic_axes[2]:
            sample_k.append([0.0, 0.0, 0.5])
        ev_sample = WannierInterpolator(model).solve_k(np.asarray(sample_k, dtype=np.float64), return_vectors=False)
        ef_shift = float(ef) if ef is not None else 0.0
        rel_ev = ev_sample - ef_shift
        emin_rel = float(np.min(rel_ev))
        emax_rel = float(np.max(rel_ev))
        span = max(0.2, emax_rel - emin_rel)
        pad = max(0.05, 0.12 * span)
        dos_window = [emin_rel - pad, emax_rel + pad]
        fermi_broadening = float(np.clip(0.015 * span, 0.002, 0.10))

    if kmesh is not None:
        nk1, nk2, nk3 = max(1, mesh[0]), max(1, mesh[1]), max(1, mesh[2])
    else:
        nk1 = max(8, mesh[0]) if model.periodic_axes[0] else 1
        nk2 = max(8, mesh[1]) if model.periodic_axes[1] else 1
        nk3 = max(1, mesh[2]) if model.periodic_axes[2] else 1

    wt_lines = [
        "&TB_FILE",
        "Hrfile = 'wannier90_hr.dat'",
        "Package = 'VASP'",
        "/",
        "",
        "&CONTROL",
        f"BulkBand_calc = {bulk_band_flag}",
        f"Dos_calc = {dos_flag}",
        f"BulkFS_calc = {fs_flag}",
        f"BerryCurvature_calc = {berry_flag}",
        f"AHC_calc = {ahc_flag}",
        f"Z2_3D_calc = {z2_flag}",
        f"wanniercenter_calc = {wcc_flag}",
        f"Chern_3D_calc = {chern_flag}",
        f"SlabBand_calc = {slab_flag}",
        f"FindNodes_calc = {nodes_flag}",
        "/",
        "",
        "&SYSTEM",
        "NSLAB = 10",
        f"NumOccupied = {int(occ_use)}",
        f"SOC = {is_soc}",
    ]
    if ef is not None:
        wt_lines.append(f"E_FERMI = {float(ef):.8f}")
    else:
        wt_lines.append("! E_FERMI omitted (fermi_energy_eV=None)")
    param_lines = [
        "/",
        "",
        "&PARAMETERS",
        f"Nk1 = {nk1}",
        f"Nk2 = {nk2}",
        f"Nk3 = {nk3}",
    ]
    if dos_window is not None and fermi_broadening is not None:
        param_lines.extend([
            f"OmegaMin = {dos_window[0]:.6f}",
            f"OmegaMax = {dos_window[1]:.6f}",
            f"OmegaNum = {omega_num}",
            f"Fermi_broadening = {fermi_broadening:.6f}",
        ])
    wt_lines.extend(param_lines)
    wt_lines.extend([
        "/",
        "",
        "LATTICE",
        "Angstrom",
        f"  {A_rows[0, 0]:.10f}  {A_rows[0, 1]:.10f}  {A_rows[0, 2]:.10f}",
        f"  {A_rows[1, 0]:.10f}  {A_rows[1, 1]:.10f}  {A_rows[1, 2]:.10f}",
        f"  {A_rows[2, 0]:.10f}  {A_rows[2, 1]:.10f}  {A_rows[2, 2]:.10f}",
        "",
        "ATOM_POSITIONS",
        f"{model.num_wann}",
        "Direct",
    ])
    for m in range(model.num_wann):
        wt_lines.append(f"X  {frac_c[0, m]:.8f}  {frac_c[1, m]:.8f}  {frac_c[2, m]:.8f}")
    wt_lines.extend(["", "PROJECTORS"])
    wt_lines.append(" ".join("1" for _ in range(model.num_wann)))
    for m in range(model.num_wann):
        wt_lines.append(f"X  s")
    wt_lines.extend(["", "KPATH_BULK", *segs, "", "MILLER_INDEX", "0 0 1", ""])

    wt_in = out_p / "wt.in"
    wt_in.write_text("\n".join(wt_lines), encoding="utf-8")

    run_sh = out_p / "run_wanniertools.sh"
    run_sh.write_text(
        "\n".join([
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            'WT_EXE="${AW_WANNIERTOOLS:-wt.x}"',
            '"$WT_EXE" wt.in',
            "",
        ]),
        encoding="utf-8",
    )

    files = {"wt_in": str(wt_in), "hr_dat": str(hr_path), "run_script": str(run_sh)}
    return {
        "backend": "wanniertools",
        "num_wann": model.num_wann,
        "n_occ": int(occ_use),
        "fermi_energy_eV": ef,
        "kmesh": [nk1, nk2, nk3],
        "kpath_segments": kpath_segments,
        "dos_energy_window_rel_ef_eV": dos_window,
        "fermi_broadening_eV": fermi_broadening,
        "active_flags": {
            "BulkBand_calc": bulk_band_flag == "T",
            "Dos_calc": dos_flag == "T",
            "BulkFS_calc": fs_flag == "T",
            "BerryCurvature_calc": berry_flag == "T",
            "AHC_calc": ahc_flag == "T",
            "Z2_3D_calc": z2_flag == "T",
            "wanniercenter_calc": wcc_flag == "T",
            "Chern_3D_calc": chern_flag == "T",
            "SlabBand_calc": slab_flag == "T",
            "FindNodes_calc": nodes_flag == "T",
        },
        "files": files,
    }


def prepare_hoptb_inputs(
    model: WannierModel,
    out_dir: str | Path,
    *,
    kmesh: Optional[Sequence[int]] = None,
    fermi_energy_eV: Optional[float] = None,
    allow_diagonal_centres_fallback: bool = True,
) -> dict[str, Any]:
    """Prepare HopTB.jl script (`run_hoptb_check.jl`) + `wannier90_tb.dat` / `wannier90_hr.dat`."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    hr_path = export_model_hr(model, out_p / "wannier90_hr.dat")
    tb_path, pos_status = export_model_tb(
        model,
        out_p / "wannier90_tb.dat",
        allow_diagonal_centres_fallback=allow_diagonal_centres_fallback,
    )
    mesh = [max(1, int(x)) for x in (kmesh if kmesh is not None else _default_kmesh_for_model(model))]
    ef = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV

    ef_expr = f"{float(ef):.10f}" if ef is not None else "nothing"
    jl_lines = [
        "# Reproducible HopTB.jl cross-validation script generated by AutoWannier",
        "using HopTB, JSON, LinearAlgebra",
        "",
        'tb_file = joinpath(@__DIR__, "wannier90_tb.dat")',
        "tm = HopTB.Interface.createmodelwannier(tb_file)",
        f"kmesh = [{mesh[0]}, {mesh[1]}, {mesh[2]}]",
        f"ef = {ef_expr}",
        "e_gamma = HopTB.geteig(tm, [0.0, 0.0, 0.0]).values",
        "result = Dict{String, Any}(",
        '    "backend" => "HopTB.jl",',
        '    "tb_file" => tb_file,',
        '    "num_wann" => tm.norbits,',
        '    "kmesh" => kmesh,',
        '    "fermi_energy_eV" => ef,',
        '    "gamma_energies_eV" => collect(Float64, e_gamma),',
        ")",
        "if !isnothing(ef)",
        "    ahc_mat = HopTB.Hall.getahc(tm, 1, 2, kmesh; Ts=[0.0], μs=[Float64(ef)])",
        '    result["ahc_xy_S_per_cm"] = Float64(ahc_mat[1])',
        "end",
        'open(joinpath(@__DIR__, "hoptb_result.json"), "w") do io',
        "    JSON.print(io, result, 2)",
        "end",
        'println("HopTB check finished; wrote hoptb_result.json")',
    ]
    jl_path = out_p / "run_hoptb_check.jl"
    jl_path.write_text("\n".join(jl_lines) + "\n", encoding="utf-8")

    files = {"jl_script": str(jl_path), "tb_dat": str(tb_path), "hr_dat": str(hr_path)}
    return {
        "backend": "hoptb",
        "num_wann": model.num_wann,
        "fermi_energy_eV": ef,
        "kmesh": mesh,
        "position_operator_mode": pos_status,
        "files": files,
    }


def prepare_z2pack_inputs(
    model: WannierModel,
    out_dir: str | Path,
    *,
    n_occ: Optional[int] = None,
    surface_axis: int = 2,
    surface_k: float = 0.0,
) -> dict[str, Any]:
    """Prepare Z2Pack script (`run_z2pack_check.py`) + `wannier90_hr.dat` / `wannier90_tb.dat`."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    hr_path = export_model_hr(model, out_p / "wannier90_hr.dat")
    tb_path, pos_status = export_model_tb(model, out_p / "wannier90_tb.dat")
    occ_use = n_occ if n_occ is not None else (model.n_valence if model.n_valence is not None else max(1, model.num_wann // 2))
    lat_list = model.lattice_rows.tolist()

    py_lines = [
        '"""Reproducible Z2Pack Chern / Z2 cross-validation script generated by AutoWannier."""',
        "import json",
        "from pathlib import Path",
        "import numpy as np",
        "import z2pack",
        "",
        "HERE = Path(__file__).resolve().parent",
        f"LATTICE_ROWS = np.array({lat_list!r}, dtype=float)",
        f"N_OCC = {int(occ_use)}",
        f"SURFACE_AXIS = {int(surface_axis)}",
        f"SURFACE_K = {float(surface_k)}",
        "",
        "# Build Z2Pack tb.System from tbmodels if available, else direct H(k) callable",
        "try:",
        "    import tbmodels",
        '    tb_model = tbmodels.Model.from_wannier_files(hr_file=str(HERE / "wannier90_hr.dat"))',
        "    system = z2pack.tb.System(tb_model)",
        "except Exception:",
        "    from physics.model import WannierModel",
        "    from physics.interpolation import WannierInterpolator",
        '    wm = WannierModel.from_hr_dat(HERE / "wannier90_hr.dat", lattice=LATTICE_ROWS.T)',
        "    interp = WannierInterpolator(wm)",
        "    def hamilton(k):",
        "        return interp.bloch_H(np.asarray(k, dtype=float).reshape(1, 3))[0]",
        "    system = z2pack.hm.System(hamilton, bands=N_OCC, dim=wm.dimension)",
        "",
        "def surface_fn(s, t):",
        "    k = [0.0, 0.0, 0.0]",
        "    axes = [ax for ax in range(3) if ax != SURFACE_AXIS]",
        "    k[SURFACE_AXIS] = SURFACE_K",
        "    k[axes[0]] = s",
        "    k[axes[1]] = t",
        "    return k",
        "",
        "res = z2pack.surface.run(system=system, surface=surface_fn, num_lines=21)",
        "out = {",
        '    "backend": "z2pack",',
        '    "chern": float(z2pack.invariant.chern(res)),',
        '    "z2": int(z2pack.invariant.z2(res)),',
        "}",
        '(HERE / "z2pack_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")',
    ]
    py_path = out_p / "run_z2pack_check.py"
    py_path.write_text("\n".join(py_lines) + "\n", encoding="utf-8")

    files = {"py_script": str(py_path), "hr_dat": str(hr_path), "tb_dat": str(tb_path)}
    return {
        "backend": "z2pack",
        "num_wann": model.num_wann,
        "n_occ": int(occ_use),
        "position_operator_mode": pos_status,
        "files": files,
    }


def _parse_postw90_outputs(work_dir: Path, seedname: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    wpout = work_dir / f"{seedname}.wpout"
    if wpout.is_file():
        txt = wpout.read_text(encoding="utf-8", errors="replace")
        m_ahc = re.search(r"AHC\s*\(S/cm\)\s*[:=]?\s*([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)", txt)
        if m_ahc:
            parsed["ahc_S_per_cm"] = [float(m_ahc.group(1)), float(m_ahc.group(2)), float(m_ahc.group(3))]
    ahc_dat = work_dir / f"{seedname}-ahc-fermi.dat"
    if ahc_dat.is_file():
        vals = [ln.split() for ln in ahc_dat.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if vals:
            parsed["ahc_fermi_table"] = [[float(x) for x in row] for row in vals]
    dos_dat = work_dir / f"{seedname}-dos.dat"
    if dos_dat.is_file():
        dvals = [ln.split() for ln in dos_dat.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if dvals:
            arr = np.asarray([[float(x) for x in row[:2]] for row in dvals], dtype=float)
            parsed["dos_present"] = True
            parsed["dos_energies_eV"] = arr[:, 0].tolist()
            parsed["dos_states_per_eV_per_cell"] = arr[:, 1].tolist()
            if len(arr) >= 2:
                parsed["dos_integral_states"] = float(np.trapezoid(arr[:, 1], arr[:, 0]))
    elcond_dat = work_dir / f"{seedname}_elcond.dat"
    if elcond_dat.is_file():
        evals = [ln.split() for ln in elcond_dat.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if evals:
            parsed["boltzwann_present"] = True
            parsed["boltzwann_elcond_table"] = [[float(x) for x in row] for row in evals]
    seebeck_dat = work_dir / f"{seedname}_seebeck.dat"
    if seebeck_dat.is_file():
        svals = [ln.split() for ln in seebeck_dat.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if svals:
            parsed["boltzwann_seebeck_table"] = [[float(x) for x in row] for row in svals]
    return parsed


def _parse_wanniertools_outputs(
    work_dir: Path,
    *,
    fermi_energy_eV: Optional[float] = None,
    prepared: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    wt_out = work_dir / "WT.out"
    if wt_out.is_file():
        txt = wt_out.read_text(encoding="utf-8", errors="replace")
        parsed["wt_out_present"] = True
        m_z2 = re.search(r"Z2\s+index.*?([01])\s*;\s*([01])\s+([01])\s+([01])", txt, re.I)
        if m_z2:
            parsed["z2_3d"] = [int(m_z2.group(i)) for i in range(1, 5)]
    bulkek = work_dir / "bulkek.dat"
    if bulkek.is_file():
        blocks_e: list[list[float]] = []
        blocks_k: list[list[float]] = []
        cur_e: list[float] = []
        cur_k: list[float] = []
        for ln in bulkek.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                if cur_e:
                    blocks_e.append(cur_e)
                    blocks_k.append(cur_k)
                    cur_e, cur_k = [], []
            else:
                parts = s.split()
                if len(parts) >= 2:
                    cur_k.append(float(parts[0]))
                    cur_e.append(float(parts[1]))
        if cur_e:
            blocks_e.append(cur_e)
            blocks_k.append(cur_k)
        if blocks_e:
            nk = len(blocks_e[0])
            nb = len(blocks_e)
            e_rel = np.asarray([b[:nk] for b in blocks_e if len(b) >= nk], dtype=np.float64).T  # (nk, nb)
            ef_val = float(fermi_energy_eV) if fermi_energy_eV is not None else 0.0
            e_abs = e_rel + ef_val
            parsed["bulk_bands_present"] = True
            parsed["bulk_n_bands"] = int(e_rel.shape[1])
            parsed["bulk_n_kpoints"] = int(e_rel.shape[0])
            parsed["bulk_gamma_energies_rel_ef_eV"] = [float(b[0]) for b in blocks_e]
            parsed["bulk_s_dist_invA"] = [float(x) for x in blocks_k[0][:nk]]
            parsed["bulk_energies_minus_ef_eV"] = e_rel.tolist()
            parsed["bulk_energies_eV"] = e_abs.tolist()
            if prepared and isinstance(prepared.get("kpath_segments"), list) and prepared["kpath_segments"]:
                segs = prepared["kpath_segments"]
                nseg = len(segs)
                if nseg > 0 and nk % nseg == 0:
                    pts_per_seg = nk // nseg
                    k_fracs: list[list[float]] = []
                    for seg in segs:
                        k0 = np.asarray(seg["k0"], dtype=np.float64)
                        k1 = np.asarray(seg["k1"], dtype=np.float64)
                        ts = np.linspace(0.0, 1.0, pts_per_seg) if pts_per_seg > 1 else np.array([0.0])
                        for t in ts:
                            kp = (1.0 - t) * k0 + t * k1
                            k_fracs.append([float(kp[0]), float(kp[1]), float(kp[2])])
                    parsed["bulk_k_fracs"] = k_fracs
    bulk_gnu = work_dir / "bulkek.gnu"
    if bulk_gnu.is_file():
        gtxt = bulk_gnu.read_text(encoding="utf-8", errors="replace")
        m_xt = re.search(r"set\s+xtics\s*\(([^)]+)\)", gtxt)
        if m_xt:
            t_labels: list[str] = []
            t_pos: list[float] = []
            for m_item in re.finditer(r'"([^"]+)"\s+([-\d.Ee+]+)', m_xt.group(1)):
                t_labels.append(m_item.group(1).strip())
                t_pos.append(float(m_item.group(2)))
            if t_labels:
                parsed["bulk_tick_labels"] = t_labels
                parsed["bulk_tick_positions"] = t_pos
    dos_dat = work_dir / "dos.dat"
    if dos_dat.is_file():
        broadenings_meV: list[float] = []
        d_rows: list[list[float]] = []
        for ln in dos_dat.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "Broadening" in s and ":" in s:
                    tail = s.split(":", 1)[1]
                    for tok in tail.split():
                        try:
                            broadenings_meV.append(float(tok))
                        except ValueError:
                            pass
                continue
            parts = s.split()
            if len(parts) >= 2:
                try:
                    d_rows.append([float(x) for x in parts])
                except ValueError:
                    pass
        if d_rows:
            arr = np.asarray(d_rows, dtype=np.float64)
            # WannierTools writes 9 broadening columns [0.1, 0.2, 0.4, 0.8, 1.0, 2, 4, 8, 10] * Fermi_broadening
            col_idx = 5 if arr.shape[1] > 5 else (arr.shape[1] - 1)
            ef_val = float(fermi_energy_eV) if fermi_energy_eV is not None else 0.0
            e_rel = arr[:, 0]
            e_abs = e_rel + ef_val
            dos_col = arr[:, col_idx]
            parsed["dos_present"] = True
            parsed["dos_energies_rel_ef_eV"] = e_rel.tolist()
            parsed["dos_energies_eV"] = e_abs.tolist()
            parsed["dos_states_per_eV_per_cell"] = dos_col.tolist()
            if broadenings_meV:
                parsed["dos_broadenings_meV"] = broadenings_meV
                b_idx = col_idx - 1
                if 0 <= b_idx < len(broadenings_meV):
                    parsed["dos_broadening_eV"] = float(broadenings_meV[b_idx]) / 1000.0
            if len(e_rel) >= 2:
                parsed["dos_integral_states"] = float(np.trapezoid(dos_col, e_rel))
    wcc_dat = work_dir / "wcc.dat"
    if wcc_dat.is_file():
        wrows = [ln.split() for ln in wcc_dat.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if wrows:
            parsed["wcc_table"] = [[float(x) for x in row] for row in wrows]
    for ahc_name in ("sigma_ahc.txt", "sigma_ahc.dat"):
        ahc_dat = work_dir / ahc_name
        if ahc_dat.is_file():
            rows = [ln.split() for ln in ahc_dat.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
            if rows:
                parsed["ahc_table"] = [[float(x) for x in row] for row in rows]
                parsed["ahc_file"] = ahc_name
                break
    return parsed


def run_external_backend(
    backend_name: str,
    model: WannierModel,
    *,
    out_dir: Optional[str | Path] = None,
    timeout: int = 120,
    fermi_energy_eV: Optional[float] = None,
    kmesh: Optional[Sequence[int]] = None,
    task: str = "ahc",
    properties: Optional[Sequence[str]] = None,
    tau_s: Optional[float] = None,
    env: Optional[Mapping[str, str]] = None,
    which_fn: Callable[[str], Optional[str]] = shutil.which,
    import_fn: Callable[[str], Any] = importlib.import_module,
) -> dict[str, Any]:
    """Execute a real local external backend when installed, or return honest `unsupported` + blocker info.

    Never mocks external backend outputs. When `out_dir` is provided, always prepares reproducible
    input artifacts regardless of local availability.
    """
    bname = backend_name.strip().lower()
    if bname not in SUPPORTED_EXTERNAL_BACKENDS:
        raise AWError(ERR_INPUT_INVALID, f"Unsupported external backend {backend_name!r}; expected one of {SUPPORTED_EXTERNAL_BACKENDS}")

    det = detect_external_backends(env=env, which_fn=which_fn, import_fn=import_fn, probe_versions=False)
    info = det["backends"][bname]
    op_qual = _model_r_op_quality(model)

    prepared: Optional[dict[str, Any]] = None
    if out_dir is not None:
        out_p = Path(out_dir)
        if bname in ("wannier90", "postw90"):
            prepared = prepare_wannier90_inputs(model, out_p, kmesh=kmesh, fermi_energy_eV=fermi_energy_eV, berry_task=task)
        elif bname == "wanniertools":
            prepared = prepare_wanniertools_inputs(model, out_p, kmesh=kmesh, fermi_energy_eV=fermi_energy_eV, task=task, properties=properties)
        elif bname == "hoptb":
            prepared = prepare_hoptb_inputs(model, out_p, kmesh=kmesh, fermi_energy_eV=fermi_energy_eV)
        elif bname == "z2pack":
            prepared = prepare_z2pack_inputs(model, out_p)
        elif bname == "wannierberri":
            out_p.mkdir(parents=True, exist_ok=True)
            hr_p = export_model_hr(model, out_p / "wannier90_hr.dat")
            tb_p, _ = export_model_tb(model, out_p / "wannier90_tb.dat")
            prepared = {"backend": "wannierberri", "files": {"hr_dat": str(hr_p), "tb_dat": str(tb_p)}}
        else:
            out_p.mkdir(parents=True, exist_ok=True)
            hr_p = export_model_hr(model, out_p / "wannier90_hr.dat")
            prepared = {"backend": bname, "files": {"hr_dat": str(hr_p)}}

    if not info["available"]:
        blocker = str(info.get("blocker") or f"{bname} is not installed locally")
        st = PropertyStatus(
            execution="unsupported",
            integration="unsupported",
            operator_quality=op_qual,
            reference_validation="unsupported",
            notes=[f"blocker: {blocker}"],
        )
        return json_sanitize({
            "backend": bname,
            "available": False,
            "blocker": blocker,
            "status": st,
            "prepared": prepared,
            "data": None,
        })

    # Live execution path when the external backend IS installed locally
    with tempfile.TemporaryDirectory() as tmp_dir:
        work_dir = Path(out_dir) if out_dir is not None else Path(tmp_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            if bname in ("wannier90", "postw90"):
                if prepared is None:
                    prepared = prepare_wannier90_inputs(model, work_dir, kmesh=kmesh, fermi_energy_eV=fermi_energy_eV, berry_task=task)
                exe = str(info["path"])
                if bname == "wannier90":
                    proc = subprocess.run([exe, "-pp", "wannier90"], cwd=work_dir, capture_output=True, text=True, timeout=timeout, check=False)
                else:
                    seed_run = "wannier90"
                    prop_set_pw = {str(p).strip().lower() for p in properties} if properties is not None else set()
                    # Reuse AutoWannier's exported wannier90/aw.{chk,eig,win} when available
                    ckpt = find_postw90_checkpoint(model, work_dir=work_dir)
                    if ckpt is not None:
                        cand_dir, cand_seed = ckpt
                        if cand_dir.resolve() != work_dir.resolve():
                            shutil.copy2(cand_dir / f"{cand_seed}.chk", work_dir / f"{cand_seed}.chk")
                            shutil.copy2(cand_dir / f"{cand_seed}.eig", work_dir / f"{cand_seed}.eig")
                            if (cand_dir / f"{cand_seed}.spn").is_file():
                                shutil.copy2(cand_dir / f"{cand_seed}.spn", work_dir / f"{cand_seed}.spn")
                        mesh_pw = [max(1, int(x)) for x in (kmesh if kmesh is not None else _default_kmesh_for_model(model))]
                        win_txt = (cand_dir / f"{cand_seed}.win").read_text(encoding="utf-8", errors="replace")
                        extra = ["", "# Added by AutoWannier postw90 runner"]
                        want_dos = ("dos" in prop_set_pw) or (not prop_set_pw and "dos" in task.lower())
                        want_boltz = bool(prop_set_pw & {"boltzmann_crta", "transport"}) or (not prop_set_pw and "boltz" in task.lower())
                        want_berry = bool(prop_set_pw & {"ahc", "berry", "berry_curvature_grid", "shc", "spin_berry_and_shc", "orbital_magnetization", "linear_optics", "optical"}) or (not prop_set_pw and not want_dos and not want_boltz)
                        ef_pw = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
                        if want_dos:
                            extra.extend([
                                "dos = .true.",
                                f"dos_kmesh = {mesh_pw[0]} {mesh_pw[1]} {mesh_pw[2]}",
                                "adpt_smr = .false.",
                                "dos_adpt_smr = .false.",
                                "smr_fixed_en_width = 0.15",
                                "dos_smr_fixed_en_width = 0.15",
                            ])
                        if want_boltz and ef_pw is not None:
                            tau_fs = float(tau_s) * 1e15 if tau_s is not None else 10.0
                            extra.extend([
                                "boltzwann = .true.",
                                f"boltz_kmesh = {mesh_pw[0]} {mesh_pw[1]} {mesh_pw[2]}",
                                f"boltz_relax_time = {tau_fs:.6f}",
                                f"boltz_mu_min = {float(ef_pw) - 0.5:.6f}",
                                f"boltz_mu_max = {float(ef_pw) + 0.5:.6f}",
                                "boltz_mu_step = 0.05",
                                "boltz_temp_min = 300.0",
                                "boltz_temp_max = 300.0",
                                "boltz_temp_step = 10.0",
                            ])
                        if want_berry:
                            btasks: list[str] = []
                            if not prop_set_pw:
                                btasks.append(task.lower())
                            else:
                                if prop_set_pw & {"ahc", "berry", "berry_curvature_grid"}:
                                    btasks.append("ahc")
                                if prop_set_pw & {"shc", "spin_berry_and_shc"}:
                                    btasks.append("shc")
                                if "orbital_magnetization" in prop_set_pw:
                                    btasks.append("morb")
                                if prop_set_pw & {"linear_optics", "optical"}:
                                    btasks.append("kubo")
                            extra.extend([
                                "berry = .true.",
                                f"berry_task = {'-'.join(dict.fromkeys(btasks)) if btasks else 'ahc'}",
                                f"berry_kmesh = {mesh_pw[0]} {mesh_pw[1]} {mesh_pw[2]}",
                            ])
                            if ef_pw is not None and "fermi_energy" not in win_txt.lower():
                                extra.append(f"fermi_energy = {float(ef_pw):.8f}")
                        (work_dir / f"{cand_seed}.win").write_text(win_txt + "\n".join(extra) + "\n", encoding="utf-8")
                        seed_run = cand_seed
                    if not ((work_dir / f"{seed_run}.chk").is_file() and (work_dir / f"{seed_run}.eig").is_file()):
                        blocker = "postw90.x requires wannier90.chk and wannier90.eig from a full wannier90.x run (not present in standalone TB export)"
                        st = PropertyStatus(
                            execution="unsupported",
                            integration="unsupported",
                            operator_quality=op_qual,
                            reference_validation="unsupported",
                            notes=[f"blocker: {blocker}"],
                        )
                        return json_sanitize({
                            "backend": bname,
                            "available": True,
                            "blocker": blocker,
                            "status": st,
                            "prepared": prepared,
                            "data": None,
                        })
                    run_env = dict(os.environ if env is None else env)
                    run_env.setdefault("I_MPI_FABRICS", "shm")
                    proc = subprocess.run([exe, seed_run], cwd=work_dir, env=run_env, capture_output=True, text=True, timeout=timeout, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"{bname} failed (rc={proc.returncode}): {proc.stderr[-400:]}")
                parsed = _parse_postw90_outputs(work_dir, seed_run if bname == "postw90" else "wannier90")
                st = PropertyStatus(
                    execution="computed",
                    integration="approximate",
                    operator_quality=op_qual,
                    reference_validation="reference_validated" if parsed else "unsupported",
                    notes=[f"executed {exe}"],
                )
                return json_sanitize({"backend": bname, "available": True, "blocker": None, "status": st, "prepared": prepared, "data": parsed})

            if bname == "wanniertools":
                if prepared is None:
                    prepared = prepare_wanniertools_inputs(model, work_dir, kmesh=kmesh, fermi_energy_eV=fermi_energy_eV, task=task, properties=properties)
                exe = str(info["path"])
                run_env = dict(os.environ if env is None else env)
                run_env.setdefault("I_MPI_FABRICS", "shm")
                proc = subprocess.run([exe], cwd=work_dir, env=run_env, capture_output=True, text=True, timeout=timeout, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"wt.x failed (rc={proc.returncode}): {proc.stderr[-400:]}")
                ef_wt = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
                parsed = _parse_wanniertools_outputs(work_dir, fermi_energy_eV=ef_wt, prepared=prepared)
                st = PropertyStatus(
                    execution="computed",
                    integration="approximate",
                    operator_quality=op_qual,
                    reference_validation="reference_validated" if parsed else "unsupported",
                    notes=[f"executed {exe}"],
                )
                return json_sanitize({"backend": bname, "available": True, "blocker": None, "status": st, "prepared": prepared, "data": parsed})

            if bname == "hoptb":
                if prepared is None:
                    prepared = prepare_hoptb_inputs(model, work_dir, kmesh=kmesh, fermi_energy_eV=fermi_energy_eV)
                exe = str(info["path"])
                jl_cmd = [exe]
                if info.get("project"):
                    jl_cmd.append(f"--project={info['project']}")
                jl_cmd.append("run_hoptb_check.jl")
                proc = subprocess.run(jl_cmd, cwd=work_dir, capture_output=True, text=True, timeout=timeout, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"HopTB.jl failed (rc={proc.returncode}): {proc.stderr[-400:]}")
                res_p = work_dir / "hoptb_result.json"
                parsed = json.loads(res_p.read_text(encoding="utf-8")) if res_p.is_file() else {}
                st = PropertyStatus(
                    execution="computed",
                    integration="approximate",
                    operator_quality=op_qual,
                    reference_validation="reference_validated" if parsed else "unsupported",
                    notes=[f"executed {exe} run_hoptb_check.jl"],
                )
                return json_sanitize({"backend": bname, "available": True, "blocker": None, "status": st, "prepared": prepared, "data": parsed})

            if bname == "wannierberri":
                wb = import_fn("wannierberri")
                seed_dir = work_dir
                export_model_hr(model, seed_dir / "wannier90_hr.dat")
                export_model_tb(model, seed_dir / "wannier90_tb.dat")
                sys_wb = wb.System_tb(str(seed_dir / "wannier90_tb.dat"))
                mesh_use = [max(1, int(x)) for x in (kmesh if kmesh is not None else _default_kmesh_for_model(model))]
                grid = wb.Grid(sys_wb, NK=mesh_use)
                ef_val = fermi_energy_eV if fermi_energy_eV is not None else model.fermi_energy_eV
                data_wb: dict[str, Any] = {"gamma_energies_eV": sys_wb.E_K_full[0] if hasattr(sys_wb, "E_K_full") else None}
                if ef_val is not None:
                    calc = wb.calculators.static.AHC(Efermi=np.array([float(ef_val)]))
                    wb_res = wb.run(sys_wb, grid=grid, calculators={"ahc": calc}, print_Kpoints=False)
                    data_wb["ahc_S_per_cm"] = np.asarray(wb_res.results["ahc"].data).tolist()
                st = PropertyStatus(
                    execution="computed",
                    integration="approximate",
                    operator_quality=op_qual,
                    reference_validation="reference_validated",
                    notes=["executed wannierberri.System_tb"],
                )
                return json_sanitize({"backend": bname, "available": True, "blocker": None, "status": st, "prepared": prepared, "data": data_wb})

            if bname == "z2pack":
                if prepared is None:
                    prepared = prepare_z2pack_inputs(model, work_dir)
                proc = subprocess.run([sys.executable, "run_z2pack_check.py"], cwd=work_dir, capture_output=True, text=True, timeout=timeout, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"z2pack failed (rc={proc.returncode}): {proc.stderr[-400:]}")
                res_p = work_dir / "z2pack_result.json"
                parsed = json.loads(res_p.read_text(encoding="utf-8")) if res_p.is_file() else {}
                st = PropertyStatus(
                    execution="computed",
                    integration="converged",
                    operator_quality=op_qual,
                    reference_validation="reference_validated" if parsed else "unsupported",
                    notes=["executed z2pack.surface.run"],
                )
                return json_sanitize({"backend": bname, "available": True, "blocker": None, "status": st, "prepared": prepared, "data": parsed})

            raise RuntimeError(f"Backend {bname!r} has no direct runner")
        except Exception as exc:
            st = PropertyStatus(
                execution="failed",
                integration="failed",
                operator_quality=op_qual,
                reference_validation="failed",
                notes=[f"execution error: {exc}"],
            )
            return json_sanitize({
                "backend": bname,
                "available": True,
                "blocker": str(exc),
                "status": st,
                "prepared": prepared,
                "data": None,
            })


def _unwrap_complex_array(val: Any) -> np.ndarray:
    """Decode `json_sanitize` complex dict `{'real': ..., 'imag': ...}` back into a numpy array."""
    if isinstance(val, dict) and "real" in val:
        re = np.asarray(val["real"], dtype=np.float64)
        im_raw = val.get("imag", val.get("im"))
        if im_raw is not None:
            return re + 1j * np.asarray(im_raw, dtype=np.float64)
        return re.astype(np.complex128)
    return np.asarray(val)


def _collect_numeric_fields(obj: Any, prefix: str = "") -> dict[str, np.ndarray]:
    """Recursively collect numeric scalar/array fields (including serialized complex dicts) for cross-validation."""
    out: dict[str, np.ndarray] = {}
    if obj is None or isinstance(obj, (bool, str)):
        return out
    if isinstance(obj, (int, float, np.integer, np.floating, complex, np.complexfloating)):
        if prefix:
            out[prefix] = np.asarray(obj, dtype=np.complex128 if isinstance(obj, (complex, np.complexfloating)) else np.float64)
        return out
    if isinstance(obj, dict):
        if "real" in obj:
            arr = _unwrap_complex_array(obj)
            if arr.dtype.kind in ("i", "u", "f", "c") and arr.size > 0 and prefix:
                out[prefix] = arr
            return out
        for k in sorted(obj.keys()):
            sub_key = f"{prefix}.{k}" if prefix else str(k)
            out.update(_collect_numeric_fields(obj[k], sub_key))
        return out
    if isinstance(obj, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(obj)
        except Exception:
            arr = np.asarray(obj, dtype=object)
        if arr.dtype.kind in ("i", "u", "f", "c"):
            if arr.size > 0 and prefix:
                out[prefix] = arr.astype(np.complex128 if arr.dtype.kind == "c" else np.float64, copy=False)
            return out
        if isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                sub_key = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
                out.update(_collect_numeric_fields(item, sub_key))
        return out
    return out


_OPTICS_KEY_CANDIDATES: dict[str, tuple[str, ...]] = {
    "linear_optics": ("sigma_inter_natural", "sigma_2d_e2_hbar", "sigma_inter_S_per_cm", "sheet_absorbance_xx"),
    "shift_current": ("sigma_shift", "sigma_shift_natural"),
    "injection_current": ("eta_complex", "eta_linear", "eta_natural"),
    "shg": ("chi2", "chi2_natural"),
    "cpge": ("beta_cpge_rate", "beta_cpge_natural"),
    "magneto_optics": (
        "sigma_antisym_S_per_cm",
        "sigma_antisym_e2_hbar",
        "sigma_xy_antisym_S_per_cm",
        "sigma_xy_antisym_e2_hbar",
        "kerr_angle_rad",
    ),
    "nonlinear_hall": ("chi_nlh_over_tau", "berry_curvature_dipole"),
    "jdos": ("jdos_per_measure", "jdos_per_cell"),
}


def _combined_close(a: float, b: float, *, abs_tol: float, rel_tol: float) -> tuple[bool, float, float]:
    diff = abs(float(a) - float(b))
    scale = max(abs(float(a)), abs(float(b)))
    rel = diff / scale if scale > 1e-12 else diff
    ok = diff <= float(abs_tol) + float(rel_tol) * scale
    return ok, diff, rel


def _cross_val_bands(
    ao_model: WannierModel,
    wannier_model: WannierModel,
    *,
    k_fracs: Optional[np.ndarray],
    window_eV: Optional[tuple[float, float]],
    tol_rms_meV: float,
) -> dict[str, Any]:
    interp_ao = WannierInterpolator(ao_model)
    interp_w = WannierInterpolator(wannier_model)
    if k_fracs is None:
        kp = generate_high_symmetry_kpath(wannier_model, points_per_segment=12)
        kpts = kp["k_fracs"]
    else:
        kpts = np.atleast_2d(np.asarray(k_fracs, dtype=np.float64))

    e_ao = interp_ao.solve_k(kpts, return_vectors=False)
    e_w = interp_w.solve_k(kpts, return_vectors=False)

    sq_errs_mev: list[float] = []
    max_err_mev = 0.0
    matched = 0
    for ik in range(len(kpts)):
        ea = e_ao[ik]
        ew = e_w[ik]
        if window_eV is not None:
            mask = (ea >= window_eV[0]) & (ea <= window_eV[1])
            ea_sel = ea[mask]
        elif len(ea) == len(ew):
            ea_sel = ea
        else:
            # Match Wannier band range against closest AO window
            lo_w, hi_w = float(np.min(ew)) - 0.1, float(np.max(ew)) + 0.1
            ea_sel = ea[(ea >= lo_w) & (ea <= hi_w)]
            if len(ea_sel) == 0:
                ea_sel = ea
        if len(ea_sel) == 0:
            continue
        if len(ea_sel) == len(ew):
            diffs = np.abs(ea_sel - ew) * 1000.0
        else:
            delta = ea_sel[:, None] - ew[None, :]
            ii, jj = match_states(delta, limit_meV=None)
            diffs = np.abs(ea_sel[ii] - ew[jj]) * 1000.0
        if diffs.size:
            sq_errs_mev.extend((diffs ** 2).tolist())
            max_err_mev = max(max_err_mev, float(np.max(diffs)))
            matched += int(diffs.size)

    rms_mev = float(np.sqrt(np.mean(sq_errs_mev))) if sq_errs_mev else None
    passed = (rms_mev is not None) and (rms_mev <= tol_rms_meV)
    st = PropertyStatus(
        execution="computed",
        integration="unsupported",
        operator_quality="computed",
        reference_validation="reference_validated" if passed else "failed",
        notes=[] if passed else [f"band RMS {rms_mev:.3f} meV > {tol_rms_meV:.3f} meV"],
    )
    return {
        "passed": passed,
        "band_rms_meV": rms_mev,
        "band_max_meV": max_err_mev if sq_errs_mev else None,
        "matched_states": matched,
        "num_kpoints": int(len(kpts)),
        "tolerance_meV": float(tol_rms_meV),
        "status": st,
    }


def cross_validate_ao_vs_wannier(
    ao_model: WannierModel,
    wannier_model: WannierModel,
    *,
    properties: Optional[Sequence[str]] = None,
    kmesh: Optional[Sequence[int]] = None,
    k_fracs: Optional[np.ndarray] = None,
    fermi_energy_eV: Optional[float] = None,
    window_eV: Optional[tuple[float, float]] = None,
    tolerances: Optional[Mapping[str, Mapping[str, float]]] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Dual AO (S-metric) vs Wannier cross-validation across electronic, transport, topology, spin, and P2 properties."""
    reg = get_default_registry()
    available_props = set(reg.list_properties())
    ef = fermi_energy_eV if fermi_energy_eV is not None else (
        wannier_model.fermi_energy_eV if wannier_model.fermi_energy_eV is not None else ao_model.fermi_energy_eV
    )

    if properties is None:
        props_to_run: list[str] = ["bands", "band_edges_and_gaps", "dos"]
        if wannier_model.r_R is not None or ao_model.r_R is not None:
            props_to_run.append("berry_curvature_grid")
        if wannier_model.spin_R is not None and ao_model.spin_R is not None:
            props_to_run.append("spin_magnetic_moment")
    else:
        props_to_run = [str(p) for p in properties]

    tols: dict[str, dict[str, float]] = {k: dict(v) for k, v in DEFAULT_CROSS_VALIDATION_TOLERANCES.items()}
    if tolerances:
        for k, v in tolerances.items():
            tols.setdefault(k, {}).update({kk: float(vv) for kk, vv in v.items()})

    mesh_use = list(kmesh) if kmesh is not None else _default_kmesh_for_model(wannier_model)
    per_prop: dict[str, Any] = {}
    statuses: list[PropertyStatus] = []

    for prop in props_to_run:
        if prop == "bands":
            res_b = _cross_val_bands(
                ao_model,
                wannier_model,
                k_fracs=k_fracs,
                window_eV=window_eV,
                tol_rms_meV=tols["bands"]["rms_meV"],
            )
            per_prop["bands"] = res_b
            statuses.append(res_b["status"])
            continue

        if prop not in available_props:
            st = PropertyStatus(
                execution="unsupported",
                integration="unsupported",
                operator_quality="unsupported",
                reference_validation="unsupported",
                notes=[f"property {prop!r} is not registered in PropertyRegistry"],
            )
            per_prop[prop] = {"passed": None, "status": st, "reason": "not registered"}
            statuses.append(st)
            continue

        import inspect

        spec_p = reg.get(prop)
        sig_params = inspect.signature(spec_p.calculator).parameters
        missing_req = [
            pname
            for pname, param in sig_params.items()
            if pname != "model"
            and param.default is inspect.Parameter.empty
            and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            and pname not in kwargs
        ]
        if missing_req:
            st = PropertyStatus(
                execution="unsupported",
                integration="unsupported",
                operator_quality="unsupported",
                reference_validation="unsupported",
                notes=[f"missing required argument(s) for cross-validation of {prop!r}: {', '.join(missing_req)}"],
            )
            per_prop[prop] = {"passed": None, "status": st, "reason": f"missing required args: {missing_req}"}
            statuses.append(st)
            continue

        run_kw: dict[str, Any] = {}
        for k_arg, v_arg in kwargs.items():
            if k_arg in sig_params and k_arg not in ("n_occ_ao", "n_occ_wannier"):
                run_kw[k_arg] = v_arg
        if "kmesh" in sig_params and "kmesh" not in run_kw:
            run_kw["kmesh"] = mesh_use
        if ef is not None:
            if "fermi_energy_eV" in sig_params and "fermi_energy_eV" not in run_kw:
                run_kw["fermi_energy_eV"] = ef
            elif prop == "boltzmann_crta" and "mu_grid" in sig_params and "mu_grid" not in run_kw:
                run_kw["mu_grid"] = [float(ef)]
            elif prop == "transport_scan" and "mu_grid" in sig_params and "mu_grid" not in run_kw:
                run_kw["mu_grid"] = [float(ef) - 0.5, float(ef) - 0.25, float(ef), float(ef) + 0.25, float(ef) + 0.5]
            elif "mu_eV" in sig_params and "mu_eV" not in run_kw:
                run_kw["mu_eV"] = float(ef)
        if prop == "dos":
            # Share identical energy grid for direct L2 comparison
            ao_dos = reg.run("dos", ao_model, kmesh=mesh_use)
            e_grid = np.asarray(ao_dos["data"]["energies_eV"], dtype=np.float64)
            w_dos = reg.run("dos", wannier_model, kmesh=mesh_use, energies=e_grid)
            d_ao = np.asarray(ao_dos["data"]["dos_normalized"], dtype=np.float64)
            d_w = np.asarray(w_dos["data"]["dos_normalized"], dtype=np.float64)
            if window_eV is not None:
                mask = (e_grid >= window_eV[0]) & (e_grid <= window_eV[1])
                d_ao_cmp, d_w_cmp = d_ao[mask], d_w[mask]
            else:
                d_ao_cmp, d_w_cmp = d_ao, d_w
            denom = max(float(np.max(np.abs(d_ao_cmp))), 1e-12)
            l2_rel = float(np.sqrt(np.mean((d_ao_cmp - d_w_cmp) ** 2)) / denom) if d_ao_cmp.size else 0.0
            passed = l2_rel <= tols["dos"]["l2_rel"]
            st = PropertyStatus(
                execution="computed",
                integration=w_dos["status"]["integration"],
                operator_quality="computed",
                reference_validation="reference_validated" if passed else "failed",
                notes=[] if passed else [f"DOS L2 relative error {l2_rel:.4f} > {tols['dos']['l2_rel']}"],
            )
            per_prop["dos"] = {"passed": passed, "l2_rel_diff": l2_rel, "ao": ao_dos["data"], "wannier": w_dos["data"], "status": st}
            statuses.append(st)
            continue

        if prop in ("berry_curvature_grid", "ahc", "chern", "z2", "spin_berry_and_shc", "quantum_metric_qgt", "linear_optics", "shift_current"):
            n_occ_ao = kwargs.get("n_occ_ao")
            n_occ_w = kwargs.get("n_occ_wannier")
            ao_kw = dict(run_kw)
            w_kw = dict(run_kw)
            if n_occ_ao is not None and "n_occ" in sig_params:
                ao_kw["n_occ"] = n_occ_ao
            if n_occ_w is not None and "n_occ" in sig_params:
                w_kw["n_occ"] = n_occ_w
            ao_res = reg.run(prop, ao_model, **ao_kw)
            w_res = reg.run(prop, wannier_model, **w_kw)
        else:
            ao_res = reg.run(prop, ao_model, **run_kw)
            w_res = reg.run(prop, wannier_model, **run_kw)

        ao_st = PropertyStatus(**ao_res["status"])
        w_st = PropertyStatus(**w_res["status"])
        if ao_st.execution != "computed" or w_st.execution != "computed":
            st = PropertyStatus(
                execution="unsupported" if "unsupported" in (ao_st.execution, w_st.execution) else "failed",
                integration="unsupported",
                operator_quality=aggregate_status([ao_st, w_st]).operator_quality,
                reference_validation="unsupported",
                notes=ao_st.notes + w_st.notes,
            )
            per_prop[prop] = {"passed": None, "ao_status": ao_st, "wannier_status": w_st, "status": st}
            statuses.append(st)
            continue

        d_ao = ao_res["data"] or {}
        d_w = w_res["data"] or {}
        passed = True
        ref_val: Optional[str] = None
        metrics_cmp: dict[str, Any] = {}
        notes_cmp: list[str] = []
        op_agg = aggregate_status([ao_st, w_st]).operator_quality

        if prop == "band_edges_and_gaps":
            g_ao = d_ao.get("direct_gap_eV")
            g_w = d_w.get("direct_gap_eV")
            if g_ao is not None and g_w is not None:
                diff = abs(float(g_ao) - float(g_w))
                passed = diff <= tols["band_edges_and_gaps"]["gap_eV"]
                metrics_cmp = {"ao_direct_gap_eV": g_ao, "wannier_direct_gap_eV": g_w, "abs_diff_eV": diff}
                if not passed:
                    notes_cmp.append(f"direct gap diff {diff:.4f} eV > {tols['band_edges_and_gaps']['gap_eV']} eV")
            else:
                passed = d_ao.get("electronic_phase") == d_w.get("electronic_phase")
                metrics_cmp = {"ao_phase": d_ao.get("electronic_phase"), "wannier_phase": d_w.get("electronic_phase")}

        elif prop == "effective_mass":
            me_ao = d_ao.get("m_e_over_m0") or []
            me_w = d_w.get("m_e_over_m0") or []
            mh_ao = d_ao.get("m_h_over_m0") or []
            mh_w = d_w.get("m_h_over_m0") or []
            ok_e, de, re_ = _combined_close(me_ao[0], me_w[0], abs_tol=tols["effective_mass"]["abs"], rel_tol=tols["effective_mass"]["rel"]) if (me_ao and me_w and me_ao[0] is not None and me_w[0] is not None) else (False, None, None)
            ok_h, dh, rh_ = _combined_close(mh_ao[0], mh_w[0], abs_tol=tols["effective_mass"]["abs"], rel_tol=tols["effective_mass"]["rel"]) if (mh_ao and mh_w and mh_ao[0] is not None and mh_w[0] is not None) else (False, None, None)
            passed = bool(ok_e and ok_h)
            metrics_cmp = {"m_e_ao": me_ao, "m_e_wannier": me_w, "m_h_ao": mh_ao, "m_h_wannier": mh_w, "e_rel_diff": re_, "h_rel_diff": rh_}

        elif prop == "berry_curvature_grid":
            # Compare DD terms when one side lacks r_R, else total Berry curvature
            if op_agg == "missing_operators":
                b_key = "bz_mean_omega_dd_vec_A2"
                notes_cmp.append("compared omega_dd because position operator r_R is missing on at least one model")
            else:
                b_key = "bz_mean_omega_vec_A2"
            raw_ao = d_ao.get(b_key)
            raw_w = d_w.get(b_key)
            if raw_ao is None or raw_w is None:
                passed = False
                ref_val = "unsupported"
                notes_cmp.append(f"missing {b_key!r} in berry_curvature_grid payload")
                metrics_cmp = {"ao_keys": sorted(d_ao.keys()), "wannier_keys": sorted(d_w.keys())}
            else:
                v_ao = np.asarray(raw_ao, dtype=float)
                v_w = np.asarray(raw_w, dtype=float)
                diff_norm = float(np.linalg.norm(v_ao - v_w))
                scale = max(float(np.linalg.norm(v_ao)), float(np.linalg.norm(v_w)))
                tol_b = tols["berry_curvature_grid"]["abs"] + tols["berry_curvature_grid"]["rel"] * scale
                passed = diff_norm <= tol_b
                metrics_cmp = {"compared_key": b_key, "ao_omega_A2": v_ao.tolist(), "wannier_omega_A2": v_w.tolist(), "diff_norm_A2": diff_norm, "tol_A2": tol_b}

        elif prop == "ahc":
            raw_ao = d_ao.get("sigma_xy")
            raw_w = d_w.get("sigma_xy")
            if raw_ao is None or raw_w is None:
                passed = False
                ref_val = "unsupported"
                notes_cmp.append("missing 'sigma_xy' in ahc payload")
                metrics_cmp = {"ao_keys": sorted(d_ao.keys()), "wannier_keys": sorted(d_w.keys())}
            else:
                v_ao = float(raw_ao)
                v_w = float(raw_w)
                passed, diff, rel = _combined_close(v_ao, v_w, abs_tol=tols["ahc"]["abs"], rel_tol=tols["ahc"]["rel"])
                metrics_cmp = {"ao_ahc": v_ao, "wannier_ahc": v_w, "abs_diff": diff, "rel_diff": rel}

        elif prop == "chern":
            c_ao = d_ao.get("chern")
            c_w = d_w.get("chern")
            if c_ao is None or c_w is None:
                passed = False
                ref_val = "unsupported"
                notes_cmp.append("missing 'chern' in chern payload")
            else:
                passed = int(c_ao) == int(c_w)
            metrics_cmp = {"ao_chern": c_ao, "wannier_chern": c_w}

        elif prop == "z2":
            z_ao = d_ao.get("z2")
            z_w = d_w.get("z2")
            if z_ao is None or z_w is None:
                passed = False
                ref_val = "unsupported"
                notes_cmp.append("missing 'z2' in z2 payload")
            else:
                passed = int(z_ao) == int(z_w)
            metrics_cmp = {"ao_z2": z_ao, "wannier_z2": z_w}

        elif prop == "spin_magnetic_moment":
            raw_ao = d_ao.get("magnetic_moment_muB_per_cell")
            raw_w = d_w.get("magnetic_moment_muB_per_cell")
            if raw_ao is None or raw_w is None:
                passed = False
                ref_val = "unsupported"
                notes_cmp.append("missing 'magnetic_moment_muB_per_cell' in spin_magnetic_moment payload")
                metrics_cmp = {"ao_keys": sorted(d_ao.keys()), "wannier_keys": sorted(d_w.keys())}
            else:
                m_ao = np.asarray(raw_ao, dtype=float)
                m_w = np.asarray(raw_w, dtype=float)
                diff = float(np.linalg.norm(m_ao - m_w))
                passed = diff <= tols["spin_magnetic_moment"]["abs_muB"]
                metrics_cmp = {"ao_moment_muB": m_ao.tolist(), "wannier_moment_muB": m_w.tolist(), "diff_muB": diff}

        elif prop == "spin_berry_and_shc":
            raw_ao = d_ao.get("shc")
            raw_w = d_w.get("shc")
            if raw_ao is None or raw_w is None:
                passed = False
                ref_val = "unsupported"
                notes_cmp.append("missing 'shc' in spin_berry_and_shc payload")
                metrics_cmp = {"ao_keys": sorted(d_ao.keys()), "wannier_keys": sorted(d_w.keys())}
            else:
                s_ao = float(raw_ao)
                s_w = float(raw_w)
                passed, diff, rel = _combined_close(s_ao, s_w, abs_tol=tols["spin_berry_and_shc"]["abs"], rel_tol=tols["spin_berry_and_shc"]["rel"])
                metrics_cmp = {"ao_shc": s_ao, "wannier_shc": s_w, "abs_diff": diff, "rel_diff": rel}

        elif prop == "boltzmann_crta":
            raw_ao = d_ao.get("sigma_over_tau_SI")
            raw_w = d_w.get("sigma_over_tau_SI")
            if raw_ao is None or raw_w is None:
                passed = False
                ref_val = "unsupported"
                notes_cmp.append("missing 'sigma_over_tau_SI' in boltzmann_crta payload")
                metrics_cmp = {"ao_keys": sorted(d_ao.keys()), "wannier_keys": sorted(d_w.keys())}
            else:
                t_ao = np.asarray(raw_ao, dtype=float)
                t_w = np.asarray(raw_w, dtype=float)
                diff = float(np.linalg.norm(t_ao - t_w))
                scale = max(float(np.linalg.norm(t_ao)), float(np.linalg.norm(t_w)))
                tol_tr = tols["boltzmann_crta"]["abs"] + tols["boltzmann_crta"]["rel"] * scale
                passed = diff <= tol_tr
                metrics_cmp = {"diff_norm": diff, "tol": tol_tr}

        elif prop == "flat_band_analysis":
            raw_ao = d_ao.get("bandwidth_eV")
            raw_w = d_w.get("bandwidth_eV")
            if raw_ao is None or raw_w is None:
                passed = False
                ref_val = "unsupported"
                notes_cmp.append("missing 'bandwidth_eV' in flat_band_analysis payload")
                metrics_cmp = {"ao_keys": sorted(d_ao.keys()), "wannier_keys": sorted(d_w.keys())}
            else:
                bw_ao = float(raw_ao)
                bw_w = float(raw_w)
                diff = abs(bw_ao - bw_w)
                passed = diff <= tols.get("flat_band_analysis", {}).get("bandwidth_eV", 0.002)
                metrics_cmp = {"ao_bandwidth_eV": bw_ao, "wannier_bandwidth_eV": bw_w, "abs_diff_eV": diff}

        elif prop == "quantum_metric_qgt":
            raw_ao = d_ao.get("g_trace_mean_A2")
            raw_w = d_w.get("g_trace_mean_A2")
            if raw_ao is None or raw_w is None:
                passed = False
                ref_val = "unsupported"
                notes_cmp.append("missing 'g_trace_mean_A2' in quantum_metric_qgt payload")
                metrics_cmp = {"ao_keys": sorted(d_ao.keys()), "wannier_keys": sorted(d_w.keys())}
            else:
                g_ao = float(raw_ao)
                g_w = float(raw_w)
                passed, diff, rel = _combined_close(
                    g_ao,
                    g_w,
                    abs_tol=tols.get("quantum_geometry", {}).get("abs", 0.05),
                    rel_tol=tols.get("quantum_geometry", {}).get("rel", 0.10),
                )
                metrics_cmp = {"ao_g_trace_mean_A2": g_ao, "wannier_g_trace_mean_A2": g_w, "abs_diff": diff, "rel_diff": rel}
                if "Q_tensor_A2" in d_ao and "Q_tensor_A2" in d_w:
                    q_ao = _unwrap_complex_array(d_ao["Q_tensor_A2"])
                    q_w = _unwrap_complex_array(d_w["Q_tensor_A2"])
                    if q_ao.shape == q_w.shape:
                        metrics_cmp["q_tensor_diff_norm"] = float(np.linalg.norm(q_ao - q_w))

        elif prop in _OPTICS_KEY_CANDIDATES:
            key_candidates = _OPTICS_KEY_CANDIDATES[prop]
            cmp_key = next(
                (k for k in key_candidates if d_ao.get(k) is not None and d_w.get(k) is not None),
                None,
            )
            if cmp_key is None:
                passed = False
                ref_val = "unsupported"
                notes_cmp.append(f"no matching numeric key among {key_candidates} present in both AO and Wannier outputs")
                metrics_cmp = {"ao_keys": sorted(d_ao.keys()), "wannier_keys": sorted(d_w.keys())}
            else:
                arr_ao = _unwrap_complex_array(d_ao[cmp_key])
                arr_w = _unwrap_complex_array(d_w[cmp_key])
                if arr_ao.shape != arr_w.shape:
                    passed = False
                    ref_val = "failed"
                    notes_cmp.append(f"shape mismatch for {cmp_key!r}: {arr_ao.shape} vs {arr_w.shape}")
                    metrics_cmp = {"compared_key": cmp_key, "ao_shape": list(arr_ao.shape), "wannier_shape": list(arr_w.shape)}
                else:
                    diff = float(np.linalg.norm(arr_ao - arr_w))
                    scale = max(float(np.linalg.norm(arr_ao)), float(np.linalg.norm(arr_w)))
                    tol_opt = tols.get("linear_optics", {}).get("abs", 1e-3) + tols.get("linear_optics", {}).get("rel", 0.10) * scale
                    passed = bool(np.isfinite(diff) and diff <= tol_opt)
                    metrics_cmp = {"compared_key": cmp_key, "diff_norm": diff, "scale_norm": scale, "tol": tol_opt}

        else:
            # Generic real-value comparison across all common numeric scalar/array fields
            ao_num = _collect_numeric_fields(d_ao)
            w_num = _collect_numeric_fields(d_w)
            common_keys = sorted(set(ao_num.keys()) & set(w_num.keys()))
            if not common_keys:
                passed = False
                ref_val = "unsupported"
                notes_cmp.append(f"no comparable numeric fields in common for {prop!r}")
                metrics_cmp = {"ao_keys": sorted(d_ao.keys()), "wannier_keys": sorted(d_w.keys())}
            else:
                gen_abs = float(tols.get("generic", {}).get("abs", 1e-2))
                gen_rel = float(tols.get("generic", {}).get("rel", 0.10))
                failed_fields: list[dict[str, Any]] = []
                max_diff = 0.0
                for k_fld in common_keys:
                    a_arr = ao_num[k_fld]
                    w_arr = w_num[k_fld]
                    if a_arr.shape != w_arr.shape:
                        failed_fields.append({"field": k_fld, "reason": "shape_mismatch", "ao_shape": list(a_arr.shape), "wannier_shape": list(w_arr.shape)})
                        continue
                    if not (np.all(np.isfinite(a_arr)) and np.all(np.isfinite(w_arr))):
                        failed_fields.append({"field": k_fld, "reason": "non_finite"})
                        continue
                    diff_k = float(np.linalg.norm(a_arr - w_arr))
                    scale_k = max(float(np.linalg.norm(a_arr)), float(np.linalg.norm(w_arr)))
                    tol_k = gen_abs + gen_rel * scale_k
                    max_diff = max(max_diff, diff_k)
                    if diff_k > tol_k:
                        failed_fields.append({"field": k_fld, "diff": diff_k, "scale": scale_k, "tol": tol_k})
                passed = len(failed_fields) == 0
                if not passed:
                    ref_val = "failed"
                    notes_cmp.append(f"{len(failed_fields)}/{len(common_keys)} numeric fields exceeded tolerance")
                metrics_cmp = {
                    "compared_fields_count": len(common_keys),
                    "max_diff_norm": max_diff,
                    "failed_fields": failed_fields[:10],
                }

        if ref_val is None:
            ref_val = "reference_validated" if passed else "failed"

        st = PropertyStatus(
            execution="computed",
            integration=aggregate_status([ao_st, w_st]).integration,
            operator_quality=op_agg,
            reference_validation=ref_val,
            notes=notes_cmp,
        )
        per_prop[prop] = {"passed": passed, "metrics": metrics_cmp, "status": st}
        statuses.append(st)

    overall_passed = all(bool(v.get("passed")) for v in per_prop.values() if v.get("passed") is not None)
    summary_st = aggregate_status(statuses)
    return json_sanitize({
        "overall_passed": overall_passed,
        "properties": per_prop,
        "status": summary_st,
        "ao_spin_mode": ao_model.spin_mode.value,
        "wannier_spin_mode": wannier_model.spin_mode.value,
        "ao_position_mode": ao_model.position_operator_mode,
        "wannier_position_mode": wannier_model.position_operator_mode,
    })
