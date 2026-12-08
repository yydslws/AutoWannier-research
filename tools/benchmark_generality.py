#!/usr/bin/env python3
"""Cross-family generality benchmark (Stage 3 prep / Roadmap §3 matrix):
Verifies unified ./autowannier CLI across 3D semiconductors, 3D metals, 3D insulators,
2D & 3D defect supercells, 3D metal supercells, and DeepH v0 vs v1 equivalence."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path("/home/public/dftcourse3/liwensheng/autowannier-data")

CASES = [
    {
        "name": "InP_3D_v0",
        "category": "3D zinc-blende semiconductor (v0)",
        "input": DATA / "bulk-literature-20261201/dft/InP/preprocessed",
        "toml": """
target_halfwidth_eV = 1.5
kmesh = [8, 8, 8]
num_band = 16
num_wann_candidates = [8, 12]
scdm_entanglement_kernel = "erfc"
scdm_sigma = 4.0
tolerance_meV = 5.0
subspace_opt_optimizer = "lbfgs"
subspace_opt_iters = 1000
subspace_opt_seconds = 180.0
export_wannier90 = false
""",
    },
    {
        "name": "InP_3D_v1",
        "category": "3D zinc-blende semiconductor (v1 parity check)",
        "input": DATA / "bulk-literature-20261201/dft/InP/deeph-new",
        "toml": """
target_halfwidth_eV = 1.5
kmesh = [8, 8, 8]
num_band = 16
num_wann_candidates = [8, 12]
scdm_entanglement_kernel = "erfc"
scdm_sigma = 4.0
tolerance_meV = 5.0
subspace_opt_optimizer = "lbfgs"
subspace_opt_iters = 1000
subspace_opt_seconds = 180.0
export_wannier90 = false
""",
    },
    {
        "name": "W_3D_metal",
        "category": "3D bcc transition metal (entangled Fermi surface)",
        "input": DATA / "bulk-literature-20261201/dft/W/preprocessed",
        "toml": """
target_halfwidth_eV = 1.5
kmesh = [8, 8, 8]
num_band = 14
num_wann_candidates = [6, 9]
scdm_entanglement_kernel = "erfc"
scdm_sigma = 4.0
tolerance_meV = 10.0
subspace_opt_optimizer = "lbfgs"
subspace_opt_iters = 1000
subspace_opt_seconds = 180.0
export_wannier90 = false
""",
    },
    {
        "name": "CaO_3D_insulator",
        "category": "3D rock-salt wide-gap ionic insulator",
        "input": DATA / "bulk-literature-20261201/dft/CaO/preprocessed",
        "toml": """
target_window_eV = [-16.0, -7.5]
kmesh = [8, 8, 8]
num_band = 14
num_wann_candidates = [4, 6]
scdm_entanglement_kernel = "erfc"
scdm_sigma = 6.0
tolerance_meV = 5.0
subspace_opt_optimizer = "lbfgs"
subspace_opt_iters = 1000
subspace_opt_seconds = 180.0
export_wannier90 = false
""",
    },
    {
        "name": "MoS74_2D_defect",
        "category": "2D 74-atom MoS2 defect supercell (sparse)",
        "input": DATA / "large-system-compare-20261202/MoS74/preprocessed",
        "toml": """
target_halfwidth_eV = 1.0
kmesh = [4, 4, 1]
num_band = 64
num_wann_candidates = [24, 36]
scdm_entanglement_kernel = "erfc"
scdm_sigma = 3.0
tolerance_meV = 5.0
subspace_opt_optimizer = "lbfgs"
subspace_opt_iters = 1500
subspace_opt_seconds = 240.0
export_wannier90 = false
""",
    },
    {
        "name": "Si63_3D_defect",
        "category": "3D 63-atom Si vacancy defect supercell (3D sparse)",
        "input": DATA / "large-system-compare-20261202/Si63/preprocessed",
        "toml": """
target_halfwidth_eV = 1.0
kmesh = [4, 4, 4]
num_band = 48
num_wann_candidates = [16, 24]
scdm_entanglement_kernel = "erfc"
scdm_sigma = 3.0
tolerance_meV = 5.0
subspace_opt_optimizer = "lbfgs"
subspace_opt_iters = 1500
subspace_opt_seconds = 240.0
export_wannier90 = false
""",
    },
    {
        "name": "W54_3D_metal_sc",
        "category": "3D 54-atom W metal supercell (3D sparse metal)",
        "input": DATA / "large-system-compare-20261202/W54/preprocessed",
        "toml": """
target_halfwidth_eV = 0.5
kmesh = [4, 4, 4]
num_band = 48
num_wann_candidates = [20, 32]
scdm_entanglement_kernel = "erfc"
scdm_sigma = 3.0
tolerance_meV = 10.0
subspace_opt_optimizer = "lbfgs"
subspace_opt_iters = 1500
subspace_opt_seconds = 240.0
export_wannier90 = false
""",
    },
    {
        "name": "TBG148_2D_sc",
        "category": "2D 148-atom TBG supercell (sparse few-band)",
        "input": DATA / "large-system-compare-20261202/TBG148/preprocessed",
        "toml": """
target_count = 4
kmesh = [6, 6, 1]
num_band = 64
num_wann_candidates = [32, 48]
tolerance_meV = 5.0
subspace_opt_mode = "split_joint_manifold"
subspace_opt_optimizer = "lbfgs"
subspace_opt_iters = 2000
subspace_opt_seconds = 240.0
export_wannier90 = false
""",
    },
]


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "p3-generality-out"
    cache_root = work / "cache"
    work.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in CASES:
        name = case["name"]
        cdir = work / name
        cdir.mkdir(parents=True, exist_ok=True)
        toml_p = cdir / f"{name}.toml"
        toml_p.write_text(case["toml"].strip() + "\n")
        out_dir = cdir / "out"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        env = os.environ.copy()
        env["AW_CONFIG"] = str(toml_p)
        env["AW_EIGEN_CACHE"] = str(cache_root / name)
        res = subprocess.run(
            [str(REPO / "autowannier"), str(case["input"]), "-o", str(out_dir)],
            env=env, capture_output=True, text=True
        )
        rep_p = out_dir / "report.json"
        rep = json.loads(rep_p.read_text()) if rep_p.exists() else {"status": "no_report", "stderr": res.stderr[-400:]}
        ghosts = rep.get("excess_window_states")
        if ghosts is None:
            ghosts = rep.get("unmatched_inside_target_span")
        row = {
            "name": name,
            "category": case["category"],
            "exit_code": res.returncode,
            "status": rep.get("status"),
            "error_code": rep.get("error_code"),
            "dim": rep.get("input_validation", {}).get("dimension"),
            "backend": rep.get("eigensolver_backend"),
            "n_ao": rep.get("input_dimension"),
            "nw": rep.get("num_wann"),
            "rms_meV": rep.get("target_rms_meV"),
            "max_meV": rep.get("target_max_meV"),
            "ghosts": ghosts,
            "hr_rt_eV": rep.get("hr_roundtrip_max_diff_eV"),
            "elapsed_s": rep.get("elapsed_seconds"),
            "peak_GiB": round(rep["peak_julia_rss_bytes"] / (2**30), 2) if rep.get("peak_julia_rss_bytes") else None,
            "reason": rep.get("process", {}).get("reason") or rep.get("quality", {}).get("reasons"),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        (work / "generality_summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
