#!/usr/bin/env python3
"""Direction B cluster benchmark: Real LIVE DeepH-UMM (Eagle 48M) + AutoWannier universal modeling.

Two subcommands:
  prepare --work-dir <dir> --cases hBN,MoS2,...
      Generates POSCARs under <work-dir>/inputs/dft/group/<name>/ for dock + deeph-infer.
  analyze --work-dir <dir> --repo-root <repo> --out-json <file> --cases hBN,MoS2,...
      1. Recalibrates exact E_F(UMM) from (H_UMM, S_UMM) + occupation (never copies DFT E_F).
      2. Audits H_UMM vs H_DFT (energy-zero offset, Hermiticity, S-PD, aligned band RMS).
      3. Runs current verified `./autowannier` on BOTH live DeepH-UMM and paired DFT inputs.
      4. Performs 4-channel error decomposition (NN error, reduction on UMM, reduction on DFT,
         end-to-end) across bands and downstream physical properties.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTO_ROOT = REPO_ROOT / "autowannier_prototype"
if str(PROTO_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTO_ROOT))

from aw_next.adapters.deeph import DeepHAdapter  # noqa: E402
from aw_next.deeph_umm import (  # noqa: E402
    audit_deeph_prediction_vs_dft,
    decompose_umm_wannier_errors,
    recompute_fermi_energy_from_occupation,
)
from aw_next.model import WannierModel  # noqa: E402
from aw_next.properties.registry import json_sanitize  # noqa: E402

Z_TO_SYMBOL = {
    1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne",
    11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 18: "Ar",
    19: "K", 20: "Ca", 21: "Sc", 22: "Ti", 23: "V", 24: "Cr", 25: "Mn", 26: "Fe", 27: "Co", 28: "Ni", 29: "Cu", 30: "Zn",
    31: "Ga", 32: "Ge", 33: "As", 34: "Se", 35: "Br", 36: "Kr",
    37: "Rb", 38: "Sr", 39: "Y", 40: "Zr", 41: "Nb", 42: "Mo", 43: "Tc", 44: "Ru", 45: "Rh", 46: "Pd", 47: "Ag", 48: "Cd",
    49: "In", 50: "Sn", 51: "Sb", 52: "Te", 53: "I", 54: "Xe",
    55: "Cs", 56: "Ba", 72: "Hf", 73: "Ta", 74: "W", 75: "Re", 76: "Os", 77: "Ir", 78: "Pt", 79: "Au", 80: "Hg",
    81: "Tl", 82: "Pb", 83: "Bi",
}

DEFAULT_UMM_CASES: dict[str, dict[str, Any]] = {
    "hBN": {
        "dft_path": "/home/public/dftcourse3/liwensheng/autowannier-data/plus-six-gate-seven-20261122/dft/hBN/preprocessed",
        "class": "2D insulator",
        "target": "auto",
        "win_rel": (-4.0, 4.0),
    },
    "AlN": {
        "dft_path": "/home/public/dftcourse3/liwensheng/autowannier-data/continuous-gauge-20261127/dft/AlN/eq/preprocessed",
        "class": "2D semiconductor",
        "target": "auto",
        "win_rel": (-3.0, 3.0),
    },
    "MoS2": {
        "dft_path": "/home/public/dftcourse3/liwensheng/autowannier-data/frozen-scdm-extension-20261119/incoming/MoS2",
        "class": "2D TMD semiconductor",
        "target": "auto",
        "win_rel": (-2.0, 2.0),
    },
    "WS2": {
        "dft_path": "/home/public/dftcourse3/liwensheng/autowannier-data/continuous-gauge-20261127/dft/WS2/eq/preprocessed",
        "class": "2D TMD semiconductor",
        "target": "auto",
        "win_rel": (-2.0, 2.0),
    },
    "Si": {
        "dft_path": "/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task5-3d/dft/Si/preprocessed",
        "class": "3D semiconductor",
        "target": "auto",
        "win_rel": (-2.0, 2.0),
    },
    "GaAs": {
        "dft_path": "/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task5-3d/dft/GaAs/preprocessed",
        "class": "3D semiconductor",
        "target": "auto",
        "win_rel": (-2.0, 2.0),
    },
    "GaP": {
        "dft_path": "/home/public/dftcourse3/liwensheng/autowannier-data/p3-pos-berry/GaP-deeph-v1",
        "class": "3D semiconductor (v1)",
        "target": "auto",
        "win_rel": (-2.0, 2.0),
    },
    "TBG76": {
        "dft_path": "/home/public/dftcourse3/liwensheng/autowannier-data/window-1206/TBG76/input",
        "class": "Moire supercell (76 atoms)",
        "target": "count:4",
        "win_rel": (-1.0, 1.0),
    },
    "Si63": {
        "dft_path": "/home/public/dftcourse3/liwensheng/autowannier-data/large-system-compare-20261202/Si63/deeph-new",
        "class": "Defect supercell (63 atoms)",
        "target": "count:4",
        "win_rel": (-1.5, 1.5),
    },
}


def write_poscar_from_deeph(source: Path, dest_poscar: Path, title: str) -> None:
    if (source / "POSCAR").is_file():
        shutil.copyfile(source / "POSCAR", dest_poscar)
        return
    elements = np.atleast_1d(np.loadtxt(source / "element.dat", dtype=int))
    lat = np.loadtxt(source / "lat.dat", dtype=np.float64).reshape(3, 3)
    pos = np.loadtxt(source / "site_positions.dat", dtype=np.float64)
    if pos.ndim == 1:
        pos = pos.reshape(3, 1)
    groups = [(int(el), len(list(g))) for el, g in itertools.groupby(elements)]
    with dest_poscar.open("w", encoding="utf-8") as fh:
        fh.write(f"{title}\n1.0\n")
        for row in lat.T:
            fh.write(f"  {row[0]:.15f}  {row[1]:.15f}  {row[2]:.15f}\n")
        fh.write(" ".join(Z_TO_SYMBOL[el] for el, _ in groups) + "\n")
        fh.write(" ".join(str(cnt) for _, cnt in groups) + "\n")
        fh.write("Cartesian\n")
        for row in pos.T:
            fh.write(f"  {row[0]:.15f}  {row[1]:.15f}  {row[2]:.15f}\n")


def cmd_prepare(args: argparse.Namespace) -> int:
    work = Path(args.work_dir)
    names = [c.strip() for c in args.cases.split(",") if c.strip()]
    for name in names:
        cfg = DEFAULT_UMM_CASES[name]
        src = Path(cfg["dft_path"])
        if not src.is_dir():
            raise FileNotFoundError(f"Missing DFT source for {name}: {src}")
        dest = work / "inputs" / "dft" / "group" / name
        dest.mkdir(parents=True, exist_ok=True)
        write_poscar_from_deeph(src, dest / "POSCAR", name)
        print(f"[Exp-B prepare] {name} -> {dest / 'POSCAR'}", flush=True)
    return 0


def _run_autowannier(
    aw_bin: Path,
    inp_dir: Path,
    out_dir: Path,
    *,
    target: str,
    tolerance_meV: float,
    log_path: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(aw_bin),
        str(inp_dir),
        "--target",
        target,
        "--tolerance-meV",
        str(tolerance_meV),
        "-o",
        str(out_dir),
    ]
    t0 = time.perf_counter()
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    wall = time.perf_counter() - t0
    log_path.write_text(proc.stdout, encoding="utf-8")
    rep_path = out_dir / "report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
    m = rep.get("metrics") or {}
    return {
        "exit_code": int(proc.returncode),
        "wall_seconds": round(wall, 3),
        "status": rep.get("status"),
        "num_wann": rep.get("num_wann"),
        "kmesh": rep.get("kmesh"),
        "target_window_eV": rep.get("target_window_eV"),
        "target_rms_meV": m.get("target_rms_meV", rep.get("target_rms_meV")),
        "target_max_meV": m.get("target_max_meV", rep.get("target_max_meV")),
        "ghosts_total": m.get("ghosts_total"),
        "unmatched_targets": m.get("unmatched_targets"),
        "spread_mean": m.get("spread_mean"),
        "winner_candidate": rep.get("winner_candidate"),
    }


def cmd_analyze(args: argparse.Namespace) -> int:
    work = Path(args.work_dir)
    repo = Path(args.repo_root)
    aw_bin = repo / "autowannier"
    names = [c.strip() for c in args.cases.split(",") if c.strip()]
    results: list[dict[str, Any]] = []

    for name in names:
        cfg = DEFAULT_UMM_CASES[name]
        dft_dir = Path(cfg["dft_path"])
        umm_dir = work / "inputs" / "dft" / "group" / name
        print(f"[Exp-B analyze] === {name} ({cfg['class']}) ===", flush=True)
        row: dict[str, Any] = {
            "name": name,
            "class": cfg["class"],
            "dft_dir": str(dft_dir),
            "umm_dir": str(umm_dir),
            "target": cfg["target"],
        }
        try:
            if not (umm_dir / "hamiltonian_pred.h5").is_file():
                raise FileNotFoundError(f"Missing live DeepH-UMM output: {umm_dir / 'hamiltonian_pred.h5'}")
            info_path = umm_dir / "info.json"
            info = json.loads(info_path.read_text(encoding="utf-8"))
            occ = float(info["occupation"])

            ir_umm = DeepHAdapter.load(umm_dir)
            ir_dft = DeepHAdapter.load(dft_dir)

            # 1. Exact E_F(UMM) from (H_UMM, S_UMM) + occupation
            if ir_umm.n_ao > 400:
                from aw_next.adapters.deeph import detect_dimensionality as _det_dim
                _dim_u, _per_u = _det_dim(ir_umm)
                ef_mesh = (2, 2, 2) if _dim_u == 3 else (3, 3, 1)
            else:
                ef_mesh = None
            ef_umm, ef_info = recompute_fermi_energy_from_occupation(ir_umm, occ, kmesh=ef_mesh)
            ir_umm.fermi_energy_eV = ef_umm
            info["fermi_energy_eV"] = ef_umm
            info["fermi_level"] = ef_umm
            info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
            row["umm_ef_recalibration"] = ef_info

            # 2. Direct NN audit (H_UMM vs H_DFT) when AO bases match
            if ir_umm.n_ao == ir_dft.n_ao:
                audit_mesh = ef_mesh
                row["nn_hamiltonian_audit"] = audit_deeph_prediction_vs_dft(
                    ir_umm, ir_dft, kmesh=audit_mesh, n_bands_around_ef=8
                )
            else:
                row["nn_hamiltonian_audit"] = {
                    "note": f"Basis dimension differs between UMM ({ir_umm.n_ao}) and DFT ({ir_dft.n_ao}); skipping direct AO index match",
                    "n_ao_umm": ir_umm.n_ao,
                    "n_ao_dft": ir_dft.n_ao,
                }

            # 3. Run current verified AutoWannier on BOTH live UMM and paired DFT
            out_umm = work / f"aw-umm-{name}"
            out_dft = work / f"aw-dft-{name}"
            row["autowannier_on_umm"] = _run_autowannier(
                aw_bin, umm_dir, out_umm, target=cfg["target"], tolerance_meV=5.0, log_path=work / f"aw-umm-{name}.log"
            )
            row["autowannier_on_dft"] = _run_autowannier(
                aw_bin, dft_dir, out_dft, target=cfg["target"], tolerance_meV=5.0, log_path=work / f"aw-dft-{name}.log"
            )

            # 4. Full 4-channel property error decomposition for unit-cell materials (n_ao <= 256)
            if (
                ir_umm.n_ao <= 256
                and ir_dft.n_ao <= 256
                and (out_umm / "wannier90_hr.dat").is_file()
                and (out_dft / "wannier90_hr.dat").is_file()
            ):
                ao_dft = WannierModel.from_tight_binding_ir(ir_dft)
                ao_umm = WannierModel.from_tight_binding_ir(ir_umm)
                w_dft = WannierModel.from_wannier_dir(out_dft)
                w_umm = WannierModel.from_wannier_dir(out_umm)
                if w_dft.fermi_energy_eV is None:
                    w_dft.fermi_energy_eV = ir_dft.fermi_energy_eV
                if w_umm.fermi_energy_eV is None:
                    w_umm.fermi_energy_eV = ef_umm
                # Choose relative window from DFT AutoWannier target window if available, else cfg["win_rel"]
                tw_dft = row["autowannier_on_dft"].get("target_window_eV")
                if tw_dft is not None and ir_dft.fermi_energy_eV is not None:
                    win_rel = (float(tw_dft[0]) - float(ir_dft.fermi_energy_eV), float(tw_dft[1]) - float(ir_dft.fermi_energy_eV))
                else:
                    win_rel = tuple(cfg["win_rel"])
                cv_mesh = [8 if ax else 1 for ax in ao_dft.periodic_axes]
                props = ("bands", "band_edges_and_gaps", "dos", "effective_mass_tensor")
                row["four_channel_decomposition"] = decompose_umm_wannier_errors(
                    ao_dft,
                    ao_umm,
                    w_dft,
                    w_umm,
                    properties=props,
                    kmesh=cv_mesh,
                    window_rel_eV=win_rel,
                )

            row["status"] = "ok"
            au = row["autowannier_on_umm"]
            ad = row["autowannier_on_dft"]
            nn_rms = ((row.get("nn_hamiltonian_audit") or {}).get("around_ef_bands") or {}).get("mean_shifted_rms_meV")
            print(
                f"  -> NN_rms={nn_rms} meV | AW(UMM): rc={au['exit_code']} nw={au['num_wann']} rms={au['target_rms_meV']} meV "
                f"| AW(DFT): rc={ad['exit_code']} nw={ad['num_wann']} rms={ad['target_rms_meV']} meV",
                flush=True,
            )
        except Exception as exc:
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  -> ERROR: {row['error']}", flush=True)
        results.append(row)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "direction_b_live_deeph_umm_benchmark",
        "model": "DeepH-UMM.D20k-OpenMX.P48M-Eagle",
        "n_cases": len(results),
        "n_ok": sum(1 for r in results if r.get("status") == "ok"),
        "results": results,
    }
    out_p.write_text(json.dumps(json_sanitize(payload), indent=2), encoding="utf-8")
    print(f"[Exp-B] Saved summary to {out_p}", flush=True)
    return 0 if payload["n_ok"] == payload["n_cases"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Direction B real DeepH-UMM + AutoWannier benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--work-dir", required=True)
    p_prep.add_argument("--cases", required=True)
    p_ana = sub.add_parser("analyze")
    p_ana.add_argument("--work-dir", required=True)
    p_ana.add_argument("--repo-root", required=True)
    p_ana.add_argument("--cases", required=True)
    p_ana.add_argument("--out-json", required=True)
    args = ap.parse_args()
    if args.cmd == "prepare":
        return cmd_prepare(args)
    return cmd_analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
