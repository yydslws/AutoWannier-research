#!/usr/bin/env python3
"""Stage 2 (P2) head-to-head benchmark:
AutoWannier Native (SplitJointManifold) vs Wannier.jl (disentangle + max_localize)
vs Wannier90 v3.1.0 (pass-through parity + SMV+MLWF baseline)
+ WannierIO.jl _tb.dat read-back + WannierTools (wt.x) _hr.dat read-back."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/public/dftcourse3/liwensheng/autowannier-data")
W90_EXE = os.environ.get("AW_WANNIER90", "/home/public/caihz/opt/wannier90-3.1.0-parallel/wannier90.x")
WT_EXE = os.environ.get("AW_WANNIERTOOLS", "/home/public/biance/bak/bin/wt.x")

CASES = [
    {
        "name": "hBN",
        "input": DATA_ROOT / "plus-six-gate-seven-20261122/dft/hBN/preprocessed",
        "cache": DATA_ROOT / "regression-stage0-cache/hBN",
        "toml": """
target_window_eV = [-25.0, -4.5]
kmesh = [16, 16, 1]
num_band = 26
num_wann = 4
scdm_entanglement_kernel = "erfc"
scdm_sigma = 6.0
tolerance_meV = 1.0
subspace_opt_iters = 1500
export_wannier90 = true
run_wannierjl_disentangle = true
run_w90_smv = true
w90_dis_num_iter = 200
w90_num_iter = 200
""",
    },
    {
        "name": "MoS2",
        "input": DATA_ROOT / "frozen-scdm-extension-20261119/incoming/MoS2",
        "cache": DATA_ROOT / "regression-stage0-cache/MoS2",
        "toml": """
target_window_eV = [-12.5, 0.0]
kmesh = [12, 12, 1]
num_band = 24
num_wann = 11
scdm_entanglement_kernel = "erfc"
scdm_sigma = 4.0
tolerance_meV = 1.0
subspace_opt_iters = 1500
export_wannier90 = true
run_wannierjl_disentangle = true
run_w90_smv = true
w90_dis_num_iter = 200
w90_num_iter = 200
""",
    },
    {
        "name": "TBG76",
        "input": DATA_ROOT / "window-1206/TBG76/input",
        "cache": DATA_ROOT / "regression-stage0-cache/TBG76",
        "toml": """
target_count = 4
kmesh = [6, 6, 1]
num_band = 64
num_wann = 40
tolerance_meV = 5.0
subspace_opt_mode = "split_joint_manifold"
subspace_opt_optimizer = "lbfgs"
subspace_opt_iters = 1500
subspace_opt_seconds = 180.0
export_wannier90 = true
run_wannierjl_disentangle = true
run_w90_smv = true
w90_dis_num_iter = 200
w90_num_iter = 200
""",
    },
]


def read_hr_eigs_at_k(hr_path: Path, kpts):
    lines = hr_path.read_text().splitlines()
    nw = int(lines[1].strip())
    nr = int(lines[2].strip())
    deg = []
    idx = 3
    while len(deg) < nr:
        deg.extend(int(x) for x in lines[idx].split())
        idx += 1
    R = np.zeros((nr, 3), dtype=int)
    H = np.zeros((nr, nw, nw), dtype=complex)
    for r in range(nr):
        for _ in range(nw * nw):
            parts = lines[idx].split()
            idx += 1
            R[r] = (int(parts[0]), int(parts[1]), int(parts[2]))
            m, n = int(parts[3]) - 1, int(parts[4]) - 1
            H[r, m, n] = (float(parts[5]) + 1j * float(parts[6])) / deg[r]
    out = []
    for k in kpts:
        ph = np.exp(2j * np.pi * (R @ np.array(k)))
        Hk = np.tensordot(ph, H, axes=(0, 0))
        Hk = 0.5 * (Hk + Hk.conj().T)
        out.append(np.linalg.eigvalsh(Hk))
    return np.array(out)


def verify_wt_readback(out_dir: Path, nw: int):
    """Run WannierTools (wt.x) BulkBand_calc on wannier90_hr.dat and check eigenvalue parity."""
    if not Path(WT_EXE).exists():
        return {"status": "not_available"}
    hr_src = out_dir / "wannier90_hr.dat"
    win_src = out_dir / "wannier90" / "aw.win"
    if not (hr_src.exists() and win_src.exists()):
        return {"status": "skipped"}
    # Extract unit cell from aw.win
    win_lines = win_src.read_text().splitlines()
    lat = []
    for i, ln in enumerate(win_lines):
        if "begin unit_cell_cart" in ln.lower():
            j = i + 1
            if win_lines[j].strip().lower() in ("ang", "angstrom", "bohr"):
                j += 1
            for k in range(3):
                lat.append(win_lines[j + k].strip())
            break
    wt_dir = out_dir / "wanniertools"
    if wt_dir.exists():
        shutil.rmtree(wt_dir)
    wt_dir.mkdir(parents=True)
    shutil.copy2(hr_src, wt_dir / "wannier90_hr.dat")
    wt_in = f"""&TB_FILE
Hrfile = 'wannier90_hr.dat'
/
LATTICE
Angstrom
{lat[0]}
{lat[1]}
{lat[2]}
ATOM_POSITIONS
1
Direct
X 0.0 0.0 0.0
PROJECTORS
{nw}
X {' '.join(['s'] * nw)}
SURFACE
1 0 0
0 1 0
0 0 1
&CONTROL
BulkBand_calc = T
/
&SYSTEM
NumOccupied = 1
SOC = 0
E_FERMI = 0.0
/
&PARAMETERS
Nk1 = 5
/
KPATH_BULK
1
G 0.0 0.0 0.0  M 0.5 0.0 0.0
"""
    (wt_dir / "wt.in").write_text(wt_in)
    env = os.environ.copy()
    env.setdefault("I_MPI_FABRICS", "shm")
    res = subprocess.run([WT_EXE], cwd=wt_dir, env=env, capture_output=True, text=True, timeout=120)
    bk = wt_dir / "bulkek.dat"
    if res.returncode != 0 or not bk.exists():
        return {"status": "error", "rc": res.returncode, "tail": (res.stderr or res.stdout)[-300:]}
    # Parse bulkek.dat (blocks separated by blank lines, one block per band, 5 k-points)
    bands = []
    cur = []
    for ln in bk.read_text().splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            if cur:
                bands.append(cur)
                cur = []
            continue
        parts = s.split()
        cur.append(float(parts[1]))
    if cur:
        bands.append(cur)
    wt_eigs = np.array(bands).T  # (nk, nw)
    nk = wt_eigs.shape[0]
    kpts = [[0.5 * i / max(1, nk - 1), 0.0, 0.0] for i in range(nk)]
    our_eigs = read_hr_eigs_at_k(hr_src, kpts)
    max_diff = float(np.max(np.abs(np.sort(wt_eigs, axis=1) - np.sort(our_eigs, axis=1))))
    return {"status": "ok" if max_diff < 1e-5 else "mismatch", "nk": nk, "max_eig_diff_eV": max_diff}


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_ROOT / "p2-benchmark-out"
    work.mkdir(parents=True, exist_ok=True)
    results = []
    for case in CASES:
        cdir = work / case["name"]
        cdir.mkdir(parents=True, exist_ok=True)
        toml_p = cdir / f"{case['name']}.toml"
        toml_p.write_text(case["toml"].strip() + "\n")
        out_dir = cdir / "out"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        env = os.environ.copy()
        env["AW_CONFIG"] = str(toml_p)
        env["AW_EIGEN_CACHE"] = str(case["cache"])
        env["AW_WANNIER90"] = W90_EXE
        env["I_MPI_FABRICS"] = "shm"
        res = subprocess.run([str(REPO / "autowannier"), str(case["input"]), "-o", str(out_dir)],
                             env=env, capture_output=True, text=True)
        rep = json.loads((out_dir / "report.json").read_text())
        wt_audit = verify_wt_readback(out_dir, rep["num_wann"])
        ext = rep.get("external", {})
        row = {
            "name": case["name"],
            "nw": rep.get("num_wann"),
            "native_rms_meV": rep.get("target_rms_meV"),
            "native_max_meV": rep.get("target_max_meV"),
            "native_ghosts": rep.get("excess_window_states") if rep.get("excess_window_states") is not None else rep.get("unmatched_inside_target_span"),
            "hr_roundtrip_eV": rep.get("hr_roundtrip_max_diff_eV"),
            "tb_readback_diff_eV": ext.get("wannierio_tb_readback", {}).get("max_eig_diff_eV"),
            "ws_nR": ext.get("wannierjl_rspace", {}).get("ws_nR"),
            "mdrs_nR": ext.get("wannierjl_rspace", {}).get("mdrs_nR"),
            "w90_hr_parity_eV": ext.get("wannier90", {}).get("hr_parity_max_diff_eV"),
            "w90_smv": ext.get("wannier90", {}).get("smv_baseline"),
            "wjl_dis": ext.get("wannierjl", {}).get("disentangle_baseline"),
            "wt_readback": wt_audit,
            "external_raw": ext,
        }
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "external_raw"}, ensure_ascii=False), flush=True)
    (work / "p2_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
