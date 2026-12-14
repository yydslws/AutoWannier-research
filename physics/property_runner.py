"""Unified property calculation, physics check, and DeepH validation runners."""
from __future__ import annotations

import csv
import inspect
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .adapters.deeph import DeepHAdapter, detect_spin_mode, validate_ir
from .interpolation import WannierInterpolator
from .ir import (
    AWError,
    ERR_FILES_INCOMPLETE,
    ERR_INPUT_INVALID,
    ERR_RUNTIME,
    ERR_USAGE,
    EXIT_FAILED,
    EXIT_FILES_INCOMPLETE,
    EXIT_PASSED,
    EXIT_QUALITY_FAILED,
    EXIT_USAGE,
    REQUIRED_FILES,
    SpinMode,
)
from .metrics import run_physics_check
from .model import WannierModel
from .operators import build_ao_spin_operators
from .properties import get_default_registry
from .properties.registry import build_property_payload, json_sanitize
from .status import PropertyStatus, aggregate_status


def check_files(out_dir: Path) -> tuple[str, list[str]]:
    missing = [f for f in REQUIRED_FILES if not ((out_dir / f).is_file() and (out_dir / f).stat().st_size > 0)]
    return ("complete" if not missing else "incomplete"), missing


def construct_kmesh(mesh: Sequence[int]) -> np.ndarray:
    m = [max(1, int(x)) for x in mesh]
    gx = np.arange(m[0], dtype=np.float64) / m[0]
    gy = np.arange(m[1], dtype=np.float64) / m[1]
    gz = np.arange(m[2], dtype=np.float64) / m[2]
    mx, my, mz = np.meshgrid(gx, gy, gz, indexing="ij")
    return np.column_stack([mx.ravel(), my.ravel(), mz.ravel()])


def validate_command(
    deeph_dir: str | Path,
    *,
    out_json: Optional[str | Path] = None,
) -> tuple[int, dict[str, Any]]:
    try:
        ir = DeepHAdapter.load(deeph_dir)
        val_info = validate_ir(ir)
        spin_mode, coupling, trs_err = detect_spin_mode(ir)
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
        }
        if out_json is not None:
            Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return EXIT_PASSED, payload
    except AWError as exc:
        payload = {"status": "failed", "error_code": exc.code, "reason": str(exc)}
        if out_json is not None:
            Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return EXIT_FAILED, payload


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
            cwd=Path(__file__).resolve().parents[1],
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
        "command": "autowannier property",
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


def _dos_norm_unit_for_dim(dimension: int) -> tuple[str, str]:
    if dimension == 3:
        return "states/(eV*A^3)", "per_volume_A3"
    if dimension == 2:
        return "states/(eV*A^2)", "per_area_A2"
    if dimension == 1:
        return "states/(eV*A)", "per_length_A"
    return "states/eV", "per_cell"


def _cumulative_trapz(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    if len(y) == 0:
        return np.zeros(0, dtype=np.float64)
    out = np.zeros(len(y), dtype=np.float64)
    if len(y) >= 2:
        dx = np.diff(x)
        out[1:] = np.cumsum(0.5 * (y[:-1] + y[1:]) * dx)
    return out


def _task_hint_for_backend(backend_name: str, props: Sequence[str]) -> str:
    pset = {str(p).strip().lower() for p in props}
    if backend_name == "postw90":
        if "dos" in pset and len(pset) == 1:
            return "dos"
        if pset & {"boltzmann_crta", "transport"} and not (pset & {"dos", "ahc", "berry", "berry_curvature_grid"}):
            return "boltzwann"
        if "dos" in pset:
            return "dos"
        if pset & {"shc", "spin_berry_and_shc"}:
            return "shc"
        if pset & {"linear_optics", "optical"}:
            return "kubo"
        if "orbital_magnetization" in pset:
            return "morb"
        return "ahc"
    if backend_name == "wanniertools":
        parts: list[str] = []
        if "bands" in pset:
            parts.append("bulk")
        if "dos" in pset:
            parts.append("dos")
        if pset & {"z2", "wilson_loop", "chern"}:
            parts.append("z2")
        if pset & {"slab_surface_spectrum", "surface_dos"}:
            parts.append("slab")
        if pset & {"ahc", "berry", "berry_curvature_grid"}:
            parts.append("ahc")
        if pset & {"fermi_surface"}:
            parts.append("fs")
        if pset & {"topological_nodes", "weyl"}:
            parts.append("weyl")
        return "_".join(parts) if parts else "bulk"
    return "dos" if "dos" in pset else "ahc"


def _extract_external_property_payload(
    backend_name: str,
    prop_name: str,
    ext_res: dict[str, Any],
    model: WannierModel,
    spec: Any,
) -> Optional[dict[str, Any]]:
    """Convert an external backend execution result into a canonical property payload, or None if unsatisfied."""
    st_raw = ext_res.get("status") or {}
    if st_raw.get("execution") != "computed":
        return None
    data_ext = ext_res.get("data")
    if not isinstance(data_ext, dict) or not data_ext:
        return None

    prepared = ext_res.get("prepared") or {}
    ext_files = prepared.get("files") if isinstance(prepared, dict) else None
    notes = list(st_raw.get("notes") or [])
    notes.append(f"computed by external backend {backend_name!r} (native skipped)")
    st_obj = PropertyStatus(
        execution="computed",
        integration=str(st_raw.get("integration", "approximate")),
        operator_quality=str(st_raw.get("operator_quality", "computed")),
        reference_validation=str(st_raw.get("reference_validation", "reference_validated")),
        notes=notes,
    )

    if prop_name == "bands":
        if backend_name == "wanniertools" and data_ext.get("bulk_bands_present") and data_ext.get("bulk_energies_eV"):
            e_abs = np.asarray(data_ext["bulk_energies_eV"], dtype=np.float64)
            e_rel = np.asarray(data_ext.get("bulk_energies_minus_ef_eV", e_abs), dtype=np.float64)
            s_dist = np.asarray(data_ext.get("bulk_s_dist_invA", np.arange(len(e_abs), dtype=np.float64)), dtype=np.float64)
            payload_data: dict[str, Any] = {
                "num_kpoints": int(data_ext.get("bulk_n_kpoints", e_abs.shape[0])),
                "num_bands": int(data_ext.get("bulk_n_bands", e_abs.shape[1] if e_abs.ndim == 2 else 0)),
                "s_dist_invA": s_dist,
                "energies_eV": e_abs,
                "energies_minus_ef_eV": e_rel,
                "tick_positions": data_ext.get("bulk_tick_positions"),
                "labels": data_ext.get("bulk_tick_labels"),
                "gamma_energies_rel_ef_eV": data_ext.get("bulk_gamma_energies_rel_ef_eV"),
                "fermi_energy_eV": model.fermi_energy_eV,
                "external_backend": backend_name,
                "external_files": ext_files,
            }
            if data_ext.get("bulk_k_fracs") is not None:
                payload_data["k_fracs"] = data_ext["bulk_k_fracs"]
            payload = build_property_payload(
                property_name=prop_name,
                category=spec.category,
                status=st_obj,
                data=payload_data,
                units={"energies_eV": "eV", "energies_minus_ef_eV": "eV", "s_dist_invA": "1/Angstrom"},
                assumptions=spec.assumptions,
            )
            payload["backend"] = backend_name
            return payload
        if backend_name == "wannierberri" and data_ext.get("bands_energies_eV"):
            e_abs = np.asarray(data_ext["bands_energies_eV"], dtype=np.float64)
            payload = build_property_payload(
                property_name=prop_name,
                category=spec.category,
                status=st_obj,
                data={
                    "num_kpoints": int(e_abs.shape[0]),
                    "num_bands": int(e_abs.shape[1] if e_abs.ndim == 2 else 0),
                    "energies_eV": e_abs,
                    "energies_minus_ef_eV": (e_abs - float(model.fermi_energy_eV)) if model.fermi_energy_eV is not None else e_abs,
                    "s_dist_invA": data_ext.get("bands_s_dist_invA"),
                    "fermi_energy_eV": model.fermi_energy_eV,
                    "external_backend": backend_name,
                    "external_files": ext_files,
                },
                units={"energies_eV": "eV", "energies_minus_ef_eV": "eV"},
                assumptions=spec.assumptions,
            )
            payload["backend"] = backend_name
            return payload
        return None

    if prop_name == "dos":
        e_list = data_ext.get("dos_energies_eV")
        d_list = data_ext.get("dos_states_per_eV_per_cell")
        if isinstance(e_list, list) and isinstance(d_list, list) and len(e_list) >= 2 and len(e_list) == len(d_list):
            e_arr = np.asarray(e_list, dtype=np.float64)
            d_cell = np.asarray(d_list, dtype=np.float64)
            measure = float(model.cell_measure) if float(model.cell_measure) > 0 else 1.0
            d_norm = d_cell / measure
            idos = _cumulative_trapz(d_cell, e_arr)
            norm_unit, norm_scope = _dos_norm_unit_for_dim(model.dimension)
            dos_ef_cell = None
            dos_ef_norm = None
            if model.fermi_energy_eV is not None:
                dos_ef_cell = float(np.interp(float(model.fermi_energy_eV), e_arr, d_cell))
                dos_ef_norm = float(dos_ef_cell / measure)
            integral = data_ext.get("dos_integral_states")
            if integral is None:
                integral = float(np.trapezoid(d_cell, e_arr))
            payload_data = {
                "energies_eV": e_arr,
                "dos_per_cell": d_cell,
                "dos_normalized": d_norm,
                "idos_per_cell": idos,
                "dos_at_ef_per_cell": dos_ef_cell,
                "dos_at_ef_normalized": dos_ef_norm,
                "dos_integral_states": float(integral),
                "broadening_eV": data_ext.get("dos_broadening_eV", 0.15 if backend_name == "postw90" else None),
                "normalization": norm_scope,
                "external_backend": backend_name,
                "external_files": ext_files,
            }
            if data_ext.get("dos_energies_rel_ef_eV") is not None:
                payload_data["energies_rel_ef_eV"] = data_ext["dos_energies_rel_ef_eV"]
            payload = build_property_payload(
                property_name=prop_name,
                category=spec.category,
                status=st_obj,
                data=payload_data,
                units={
                    "energies_eV": "eV",
                    "dos_per_cell": "states/(eV*cell)",
                    "dos_normalized": norm_unit,
                    "idos_per_cell": "states/cell",
                },
                assumptions=spec.assumptions,
            )
            payload["backend"] = backend_name
            return payload
        return None

    if prop_name in ("boltzmann_crta", "transport"):
        if data_ext.get("boltzwann_present") and data_ext.get("boltzwann_elcond_table"):
            payload = build_property_payload(
                property_name=prop_name,
                category=spec.category,
                status=st_obj,
                data={
                    "boltzwann_elcond_table": data_ext["boltzwann_elcond_table"],
                    "boltzwann_seebeck_table": data_ext.get("boltzwann_seebeck_table"),
                    "external_backend": backend_name,
                    "external_files": ext_files,
                },
                units={"boltzwann_elcond_table": "S/m"},
                assumptions=spec.assumptions,
            )
            payload["backend"] = backend_name
            return payload
        if data_ext.get("sigma_over_tau_SI") is not None:
            payload = build_property_payload(
                property_name=prop_name,
                category=spec.category,
                status=st_obj,
                data={
                    "sigma_over_tau_SI": data_ext["sigma_over_tau_SI"],
                    "external_backend": backend_name,
                    "external_files": ext_files,
                },
                units={"sigma_over_tau_SI": "S/(m*s)"},
                assumptions=spec.assumptions,
            )
            payload["backend"] = backend_name
            return payload
        return None

    if prop_name in ("ahc", "berry_curvature_grid"):
        if data_ext.get("ahc_S_per_cm") is not None or data_ext.get("ahc_fermi_table") is not None or data_ext.get("ahc_table") is not None:
            ahc_vec = data_ext.get("ahc_S_per_cm")
            sigma_xy = float(ahc_vec[2]) if isinstance(ahc_vec, list) and len(ahc_vec) >= 3 else None
            if sigma_xy is None and isinstance(data_ext.get("ahc_table"), list) and data_ext["ahc_table"] and len(data_ext["ahc_table"][0]) >= 2:
                sigma_xy = float(data_ext["ahc_table"][0][1])
            payload = build_property_payload(
                property_name=prop_name,
                category=spec.category,
                status=st_obj,
                data={
                    "sigma_xy": sigma_xy,
                    "ahc_S_per_cm": ahc_vec,
                    "ahc_fermi_table": data_ext.get("ahc_fermi_table"),
                    "ahc_table": data_ext.get("ahc_table"),
                    "external_backend": backend_name,
                    "external_files": ext_files,
                },
                units={"sigma_xy": "S/cm", "ahc_S_per_cm": "S/cm"},
                assumptions=spec.assumptions,
            )
            payload["backend"] = backend_name
            return payload
        return None

    if prop_name in ("z2", "chern"):
        if data_ext.get("z2_3d") is not None or data_ext.get("wcc_table") is not None or data_ext.get(prop_name) is not None:
            z2_val = data_ext.get("z2_3d")[0] if isinstance(data_ext.get("z2_3d"), list) and data_ext["z2_3d"] else data_ext.get(prop_name)
            payload = build_property_payload(
                property_name=prop_name,
                category=spec.category,
                status=st_obj,
                data={
                    prop_name: z2_val,
                    "z2_3d": data_ext.get("z2_3d"),
                    "wcc_table": data_ext.get("wcc_table"),
                    "external_backend": backend_name,
                    "external_files": ext_files,
                },
                units={prop_name: "1"},
                assumptions=spec.assumptions,
            )
            payload["backend"] = backend_name
            return payload
        return None

    # Generic check for additional external properties if returned explicitly by adapter
    if prop_name in data_ext and data_ext[prop_name] is not None:
        raw_sub = data_ext[prop_name]
        sub_dict = raw_sub if isinstance(raw_sub, dict) else {prop_name: raw_sub}
        sub_dict = dict(sub_dict)
        sub_dict["external_backend"] = backend_name
        sub_dict["external_files"] = ext_files
        payload = build_property_payload(
            property_name=prop_name,
            category=spec.category,
            status=st_obj,
            data=sub_dict,
            assumptions=spec.assumptions,
        )
        payload["backend"] = backend_name
        return payload

    return None


def _run_native_property(
    prop_name: str,
    reg: Any,
    model: WannierModel,
    *,
    kmesh: Optional[Sequence[int]] = None,
    tau_s: Optional[float] = None,
    extra_kwargs: Mapping[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Execute the built-in native calculator for a single property. Returns (payload, fatal_error)."""
    spec = reg.get(prop_name)
    sig_params = inspect.signature(spec.calculator).parameters
    call_kw: dict[str, Any] = {}
    if "kmesh" in sig_params and kmesh is not None:
        call_kw["kmesh"] = [int(x) for x in kmesh]
    if "fermi_energy_eV" in sig_params and model.fermi_energy_eV is not None:
        call_kw["fermi_energy_eV"] = float(model.fermi_energy_eV)
    if "tau_s" in sig_params and tau_s is not None:
        call_kw["tau_s"] = float(tau_s)
    for k, v in extra_kwargs.items():
        if k in sig_params and v is not None:
            call_kw[k] = v

    fatal = False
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
            fatal = True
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
    res_p["backend"] = "native"
    return res_p, fatal


def _build_native_cross_check_summary(
    prop_name: str,
    ext_payload: dict[str, Any],
    native_payload: dict[str, Any],
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "native_status": native_payload.get("status"),
        "native_data": native_payload.get("data"),
    }
    ed = ext_payload.get("data") or {}
    nd = native_payload.get("data") or {}
    if prop_name == "bands" and ed.get("gamma_energies_rel_ef_eV") and nd.get("energies_minus_ef_eV"):
        try:
            g_ext = np.asarray(ed["gamma_energies_rel_ef_eV"], dtype=np.float64)
            g_nat = np.asarray(nd["energies_minus_ef_eV"][0], dtype=np.float64)
            if g_ext.shape == g_nat.shape:
                summary["gamma_max_abs_diff_eV"] = float(np.max(np.abs(g_ext - g_nat)))
        except Exception:
            pass
    elif prop_name == "dos" and ed.get("dos_integral_states") is not None and nd.get("idos_per_cell"):
        try:
            summary["dos_integral_external"] = float(ed["dos_integral_states"])
            summary["dos_integral_native"] = float(nd["idos_per_cell"][-1])
        except Exception:
            pass
    return summary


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
    backend: str = "auto",
    cross_check_native: bool = False,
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

    backend_req = str(backend or "auto").strip().lower()
    if backend_req not in ("auto", "external", "wannierberri", "postw90", "wanniertools", "hoptb", "z2pack", "native"):
        return EXIT_USAGE, {"status": "usage_error", "error_code": ERR_USAGE, "reason": f"Unsupported --backend {backend!r}"}

    external_backend_report: Optional[dict[str, Any]] = None
    backend_dispatch: dict[str, dict[str, Any]] = {}
    warnings_list: list[str] = []
    primary_backend = "native" if backend_req == "native" else backend_req

    results: dict[str, dict[str, Any]] = {}
    statuses: list[PropertyStatus] = []
    missing_fermi_failure = False
    fatal_property_error = False

    if backend_req in ("external", "wannierberri", "postw90", "wanniertools", "hoptb", "z2pack"):
        from .backends.external import detect_external_backends, run_external_backend

        det = detect_external_backends(probe_versions=False)
        want_dos = any("dos" in p for p in prop_list)
        want_topo_or_bands = any(p in ("bands", "band_edges_and_gaps", "z2", "chern", "wilson_loop", "surface_dos") for p in prop_list)
        if backend_req == "external":
            if want_dos:
                pref_order = ("postw90", "wanniertools", "wannierberri", "hoptb", "z2pack")
            elif want_topo_or_bands:
                pref_order = ("wanniertools", "wannierberri", "postw90", "hoptb", "z2pack")
            else:
                pref_order = ("wannierberri", "postw90", "hoptb", "wanniertools", "z2pack")
            chosen_ext = next((b for b in pref_order if det["backends"][b]["available"]), "wannierberri")
        else:
            chosen_ext = backend_req

        ext_out = (Path(out_dir) / f"external_{chosen_ext}") if out_dir is not None else None
        task_hint = _task_hint_for_backend(chosen_ext, prop_list)
        ext_res = run_external_backend(
            chosen_ext,
            model,
            out_dir=ext_out,
            fermi_energy_eV=model.fermi_energy_eV,
            kmesh=kmesh,
            task=task_hint,
            properties=prop_list,
            tau_s=tau_s,
        )
        external_backend_report = {
            "requested": backend_req,
            "selected": chosen_ext,
            "detection": det["summary"],
            "result": ext_res,
        }
        report_ext = json_sanitize({
            "model_dir": str(Path(model_dir).resolve()),
            "num_wann": model.num_wann,
            "dimension": model.dimension,
            "periodic_axes": list(model.periodic_axes),
            "spin_mode": model.spin_mode.value,
            "fermi_energy_eV": model.fermi_energy_eV,
            "backend": chosen_ext,
            "external_backend": external_backend_report,
            "status": ext_res["status"],
        })
        if out_json is not None:
            Path(out_json).write_text(json.dumps(report_ext, indent=2), encoding="utf-8")
        st_ext = PropertyStatus(**ext_res["status"])
        rc_ext = 0
        if strict and st_ext.execution in ("failed", "unsupported"):
            rc_ext = EXIT_QUALITY_FAILED
        return rc_ext, report_ext

    if backend_req == "native":
        for prop_name in prop_list:
            backend_dispatch[prop_name] = {
                "selected_backend": "native",
                "preference_order": ["native"],
                "candidates_checked": [
                    {"backend": "native", "eligible": True, "reason": "explicitly requested --backend native"}
                ],
                "native_skipped": False,
                "reason": "explicitly requested --backend native",
                "fallback_used": False,
                "cross_check_native": False,
            }
            res_p, is_fatal = _run_native_property(
                prop_name,
                reg,
                model,
                kmesh=kmesh,
                tau_s=tau_s,
                extra_kwargs=kwargs,
            )
            if is_fatal:
                fatal_property_error = True
            st_obj = PropertyStatus(**res_p["status"])
            if st_obj.execution == "failed" and any("fermi" in n.lower() for n in st_obj.notes):
                missing_fermi_failure = True
            results[prop_name] = res_p
            statuses.append(st_obj)
    else:
        # Per-property external-first dispatch for `--backend auto`
        from .backends.external import (
            detect_external_backends,
            plan_property_backend_dispatch,
            run_external_backend,
        )

        det = detect_external_backends(probe_versions=False)
        dispatch_plan = plan_property_backend_dispatch(prop_list, model, det=det)

        external_runs: dict[str, dict[str, Any]] = {}
        satisfied_by_external: dict[str, str] = {}

        # Group initial external assignments by backend name (preserving property order)
        pending_ext: dict[str, list[str]] = {}
        for prop_name in prop_list:
            sel = dispatch_plan[prop_name]["selected_backend"]
            if sel != "native":
                pending_ext.setdefault(sel, []).append(prop_name)

        while pending_ext:
            bname = next(iter(pending_ext))
            b_props = pending_ext.pop(bname)
            ext_out = (Path(out_dir) / f"external_{bname}") if out_dir is not None else None
            task_hint = _task_hint_for_backend(bname, b_props)
            try:
                ext_res = run_external_backend(
                    bname,
                    model,
                    out_dir=ext_out,
                    fermi_energy_eV=model.fermi_energy_eV,
                    kmesh=kmesh,
                    task=task_hint,
                    properties=b_props,
                    tau_s=tau_s,
                )
            except Exception as exc:
                ext_res = {
                    "backend": bname,
                    "available": True,
                    "blocker": f"runtime exception: {exc}",
                    "status": PropertyStatus(
                        execution="failed",
                        integration="failed",
                        operator_quality="unsupported",
                        reference_validation="failed",
                        notes=[f"runtime exception: {exc}"],
                    ).to_dict(),
                    "prepared": None,
                    "data": None,
                }
            external_runs[bname] = ext_res

            for prop_name in b_props:
                entry = dispatch_plan[prop_name]
                spec = reg.get(prop_name)
                ext_payload = _extract_external_property_payload(bname, prop_name, ext_res, model, spec)
                if ext_payload is not None:
                    results[prop_name] = ext_payload
                    satisfied_by_external[prop_name] = bname
                    entry["selected_backend"] = bname
                    entry["native_skipped"] = not bool(cross_check_native)
                else:
                    fail_reason = (
                        ext_res.get("blocker")
                        or "; ".join((ext_res.get("status") or {}).get("notes") or [])
                        or f"external backend {bname!r} returned no usable data for {prop_name!r}"
                    )
                    entry["candidates_checked"].append({
                        "backend": bname,
                        "eligible": False,
                        "reason": f"runtime fallback triggered: {fail_reason}",
                    })
                    fallbacks = entry.get("fallback_candidates") or ["native"]
                    next_b = fallbacks.pop(0) if fallbacks else "native"
                    entry["fallback_used"] = True
                    entry["selected_backend"] = next_b
                    entry["reason"] = f"fallback to {next_b!r} after {bname!r} failed: {fail_reason}"
                    warnings_list.append(f"{prop_name}: external backend {bname!r} failed ({fail_reason}); falling back to {next_b!r}")
                    if next_b != "native":
                        pending_ext.setdefault(next_b, []).append(prop_name)
                    else:
                        entry["native_skipped"] = False

        # Finalize each property in requested order; skip native when satisfied by external backend unless --cross-check-native
        for prop_name in prop_list:
            entry = dispatch_plan[prop_name]
            if prop_name in satisfied_by_external:
                if cross_check_native:
                    native_res, is_fatal = _run_native_property(
                        prop_name,
                        reg,
                        model,
                        kmesh=kmesh,
                        tau_s=tau_s,
                        extra_kwargs=kwargs,
                    )
                    if is_fatal:
                        fatal_property_error = True
                    results[prop_name]["native_cross_check"] = _build_native_cross_check_summary(
                        prop_name,
                        results[prop_name],
                        native_res,
                    )
                    entry["native_skipped"] = False
                    entry["cross_check_native"] = True
                else:
                    entry["native_skipped"] = True
                    entry["cross_check_native"] = False
            else:
                res_p, is_fatal = _run_native_property(
                    prop_name,
                    reg,
                    model,
                    kmesh=kmesh,
                    tau_s=tau_s,
                    extra_kwargs=kwargs,
                )
                if is_fatal:
                    fatal_property_error = True
                if entry.get("fallback_used"):
                    notes_l = res_p.setdefault("status", {}).setdefault("notes", [])
                    notes_l.append(str(entry["reason"]))
                results[prop_name] = res_p
                entry["native_skipped"] = False
                entry["cross_check_native"] = False

            st_obj = PropertyStatus(**results[prop_name]["status"])
            if st_obj.execution == "failed" and any("fermi" in n.lower() for n in st_obj.notes):
                missing_fermi_failure = True
            statuses.append(st_obj)

            backend_dispatch[prop_name] = {
                "selected_backend": entry["selected_backend"],
                "preference_order": list(entry["preference_order"]),
                "candidates_checked": list(entry["candidates_checked"]),
                "native_skipped": bool(entry["native_skipped"]),
                "reason": str(entry["reason"]),
                "fallback_used": bool(entry["fallback_used"]),
                "cross_check_native": bool(entry.get("cross_check_native", False)),
            }

        used_backends = list(dict.fromkeys(backend_dispatch[p]["selected_backend"] for p in prop_list))
        used_ext_backends = [b for b in used_backends if b != "native"]
        if not used_ext_backends:
            primary_backend = "native_fallback" if any(
                len(backend_dispatch[p]["preference_order"]) > 1 for p in prop_list
            ) else "native"
            external_backend_report = {
                "requested": "auto",
                "selected": None,
                "selected_backends": [],
                "detection": det["summary"],
                "runs": external_runs,
                "note": "No eligible external backend succeeded locally; used built-in native calculators.",
            }
        else:
            primary_backend = used_backends[0] if len(used_backends) == 1 else "+".join(used_backends)
            external_backend_report = {
                "requested": "auto",
                "selected": used_ext_backends[0] if len(used_ext_backends) == 1 else used_ext_backends,
                "selected_backends": used_ext_backends,
                "detection": det["summary"],
                "runs": external_runs,
                "result": external_runs[used_ext_backends[0]] if len(used_ext_backends) == 1 and used_ext_backends[0] in external_runs else None,
            }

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
            from .error_analysis import TARGET_PROPERTY_ALIASES, decompose_property_error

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
        "backend": primary_backend,
        "requested_backend": backend_req,
        "cross_check_native": bool(cross_check_native),
        "backend_dispatch": backend_dispatch,
        "warnings": warnings_list,
        "external_backend": external_backend_report,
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
        repro["backend"] = {
            "requested_backend": backend_req,
            "primary_backend": primary_backend,
            "cross_check_native": bool(cross_check_native),
            "dispatch": backend_dispatch,
        }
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
