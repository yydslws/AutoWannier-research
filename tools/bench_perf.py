#!/usr/bin/env python3
"""Section 2 Performance & Memory Benchmarking Tool for AutoWannier.

Measures cold-start speed and peak memory across three benchmark tasks:
  - T1: 200-point high-symmetry band path (all systems)
  - T2: Converged DOS k-mesh (moiré flat bands & metals)
  - T3: Gamma-only single k-point (dilute point defects)

Quantities measured/recorded (cold start by default):
  - DeepH-UMM inference time (recorded separately, EXCLUDED from speedups; N/A if unrecorded)
  - AO single-k direct solve time t_AO,k (MKL Pardiso shift-invert on single node,
    or SuperLU_DIST multi-node if configured; SAME node & thread config as Wannier)
  - AutoWannier build time t_build (cold-start run or audited cold reconstruction)
  - Wannier interpolation time t_W,k and cold-start full task wall time T_W(T1/T2/T3)
  - Peak memory (GB) for EACH of the 3 steps (kernel VmHWM + /usr/bin/time -v MaxRSS,
    plus PBS resources_used.mem recorded alongside for auditability)
  - H/S file sizes and wannier90_hr.dat file size

Derived metrics:
  - Post-processing speedup: S_post = T_AO / T_W
  - Total speedup:           S_total = T_AO / (t_build + T_W)
  - Break-even k-points:     N_k* = t_build / (t_AO,k - t_W,k)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

DEFAULT_JULIA = os.environ.get(
    "AW_JULIA",
    "/home/public/dftcourse3/liwensheng/software/julia-1.10.13/bin/julia",
)
DEFAULT_PYTHON = os.environ.get("AW_PYTHON", sys.executable)
TIME_BIN = "/usr/bin/time"

BASE_DATA = "/home/public/dftcourse3/liwensheng"
GM_DIR = f"{BASE_DATA}/group-meeting-20261213"

# Canonical Section 2 representative systems (9 systems).
REPRESENTATIVE_SYSTEMS: Dict[str, Dict[str, Any]] = {
    "TBG1084": {
        "system": "TBG1084",
        "category": "moire_flat_band",
        "dim": "2d",
        "crystal": "hex2d",
        "ao_dir": f"{GM_DIR}/deeph_10k_e2e/tbg1084_fresh/inputs/dft/TBG1084",
        "model_dir": f"{GM_DIR}/deeph_10k_e2e/tbg1084_fresh/model",
        "ef_eV": 8.282202,
        "ao_num_band": 48,
        "tasks": ["T1", "T2"],
        "dos_kmesh": [120, 120, 1],
        "build_kmesh": [6, 6, 1],
        "umm_inference": {
            "time_s": 191.17,
            "peak_rss_gb": 53.626,
            "status": "recorded",
            "note": "Direct DeepH-UMM deeph-infer from deeph_10k_e2e/tbg1084_fresh/infer.time (3:11.17, MaxRSS 56231148 KB)",
        },
        "build_peak_mem_hint_gb": 7.6745,
        "build_peak_mem_source": "deeph_10k_e2e/tbg1084_fresh/aw.time (/usr/bin/time -v MaxRSS 8047332 KB, cold build 53:28.50)",
        "cold_build_config": f"{GM_DIR}/deeph_10k_e2e/tbg1084_fresh/tbg1084_auto.toml",
    },
    "TBG3676": {
        "system": "TBG3676",
        "category": "moire_flat_band",
        "dim": "2d",
        "crystal": "hex2d",
        "ao_dir": f"{BASE_DATA}/autowannier-data/pz2-1207/stitch/halo18",
        "model_dir": f"{GM_DIR}/tbg3676_6x6_run/out",
        "ef_eV": 8.2822,
        "ao_num_band": 40,
        "tasks": ["T1", "T2"],
        "dos_kmesh": [180, 180, 1],
        "build_kmesh": [6, 6, 1],
        "umm_inference": {
            "time_s": None,
            "status": "N/A",
            "note": "Pre-existing stitched halo18 H/S from pz2-1207; original inference log not retained",
        },
        "shard_logs_glob": f"{GM_DIR}/tbg3676_6x6_run/logs/live_shard_*.log",
    },
    "TBG11164": {
        "system": "TBG11164",
        "category": "moire_flat_band",
        "dim": "2d",
        "crystal": "hex2d",
        "ao_dir": f"{BASE_DATA}/autowannier-data/diagA-1207/stitch-v2/halo18",
        "model_dir": f"{GM_DIR}/deep_opt_wave3_20261214/audit_s1/runs/wave3_fixed_tbg11164_sf_split",
        "ef_eV": 8.3063,
        "ao_num_band": 40,
        "tasks": ["T1", "T2"],
        "dos_kmesh": [180, 180, 1],
        "build_kmesh": [6, 6, 1],
        "umm_inference": {
            "time_s": None,
            "status": "N/A",
            "note": "Pre-existing stitched halo18 H/S from diagA-1207; original inference log not retained",
        },
        "build_peak_mem_hint_gb": 22.84,
        "build_peak_mem_source": "p2_live_verify/live_tbg11164_snap12.log (peak_julia_rss_gb, warm-cache build)",
    },
    "tMoS2_2p88": {
        "system": "tMoS2_2p88",
        "category": "moire_flat_band",
        "dim": "2d",
        "crystal": "hex2d",
        "ao_dir": f"{GM_DIR}/frontier_campaign_20261215/tiled_safe/tMoS2_2p88/assembled",
        "model_dir": f"{GM_DIR}/frontier_campaign_20261215/models/tMoS2_2p88",
        "ef_eV": 8.9,
        "ao_num_band": 40,
        "tasks": ["T1", "T2"],
        "dos_kmesh": [120, 120, 1],
        "build_kmesh": [3, 3, 1],
        "umm_inference": {
            "time_s": None,
            "status": "N/A",
            "note": "Tiled DeepH-UMM inference log not retained in frontier_campaign logs",
        },
    },
    "hBN_72x72_Vb": {
        "system": "hBN_72x72_Vb",
        "category": "dilute_defect",
        "dim": "2d",
        "crystal": "hex2d",
        "ao_dir": f"{GM_DIR}/multi_system_campaign_20261215/hbn72_5x5/assembled",
        "model_dir": f"{GM_DIR}/multi_system_campaign_20261215/models/hBN_72x72_Vb_5x5",
        "ef_eV": 6.45,
        "ao_num_band": 16,
        "tasks": ["T1", "T3"],
        "dos_kmesh": None,
        "build_kmesh": [3, 3, 1],
        "umm_inference": {
            "time_s": 4565.16,
            "overlap_s": 374.76,
            "assemble_s": 42.11,
            "n_tiles": 25,
            "n_nodes_parallel": 5,
            "peak_rss_gb": 50.147,
            "status": "recorded",
            "note": "5x5 tiling (25 tiles, halo=18 A) from hbn10k_stitch_audit.json: 1.2681 node-hours total tile inference across 5 nodes",
        },
    },
    "MoS2_8x8_Vs": {
        "system": "MoS2_8x8_Vs",
        "category": "dilute_defect",
        "dim": "2d",
        "crystal": "hex2d",
        "ao_dir": f"{GM_DIR}/umm_large_supercells/inputs/dft/group/MoS2_8x8_Vs",
        "model_dir": f"{GM_DIR}/umm_large_supercells/models/MoS2_8x8_Vs",
        "ef_eV": 8.55,
        "ao_num_band": 40,
        "tasks": ["T1", "T3"],
        "dos_kmesh": None,
        "build_kmesh": [4, 4, 1],
        "umm_inference": {
            "time_s": 33.07,
            "status": "recorded",
            "note": "deeph-infer batch step 1/4 from umm_large_supercells/logs/live_dock_umm_probe.log (33.07 s)",
        },
        "cold_build_config": f"{GM_DIR}/umm_large_supercells/configs/MoS2_8x8_Vs.toml",
    },
    "Si_4x4x4_VSi": {
        "system": "Si_4x4x4_VSi",
        "category": "dilute_defect",
        "dim": "3d",
        "crystal": "cubic3d",
        "ao_dir": f"{GM_DIR}/multi_system_campaign_20261215/inputs/dft/group/Si_4x4x4_VSi",
        "model_dir": f"{GM_DIR}/cluster3d_closeout_20261215/models/Si_4x4x4_VSi_t2win",
        "ef_eV": 7.413691,
        "ao_num_band": 48,
        "tasks": ["T1", "T3"],
        "dos_kmesh": None,
        "build_kmesh": [4, 4, 4],
        "umm_inference": {
            "time_s": 86.47,
            "status": "recorded",
            "note": "deeph-infer batch3_3d_semi step 2/3 from multi_system_campaign_20261215/logs/live_batch3_3d_semi.log (~86.47 s/step)",
        },
        "cold_build_config": f"{GM_DIR}/multi_system_campaign_20261215/configs/Si_4x4x4_VSi.toml",
    },
    "Si_6x6x6_VSi": {
        "system": "Si_6x6x6_VSi",
        "category": "dilute_defect",
        "dim": "3d",
        "crystal": "cubic3d",
        "ao_dir": f"{GM_DIR}/frontier_campaign_20261215/tiled_safe/Si_6x6x6_VSi/assembled",
        "model_dir": f"{GM_DIR}/cluster3d_closeout_20261215/models/Si_6x6x6_VSi_t2win",
        "ef_eV": 7.118079,
        "ao_num_band": 48,
        "tasks": ["T1", "T3"],
        "dos_kmesh": None,
        "build_kmesh": [3, 3, 3],
        "umm_inference": {
            "time_s": 5184.4,
            "overlap_s": 758.4,
            "n_tiles": 27,
            "status": "recorded",
            "note": "27 tiles sum_inf=5184.4 s, sum_ov=758.4 s from frontier_campaign_20261215/logs/live_ft_Si_6x6x6__w*.log",
        },
    },
    "Al_5x5x5_VAl": {
        "system": "Al_5x5x5_VAl",
        "category": "metal",
        "dim": "3d",
        "crystal": "cubic3d",
        "ao_dir": f"{GM_DIR}/multi_system_campaign_20261215/inputs/dft/group/Al_5x5x5_VAl",
        "model_dir": f"{GM_DIR}/cluster3d_closeout_20261215/models/Al_5x5x5_VAl_w04b",
        "ef_eV": 8.112767,
        "ao_num_band": 72,
        "tasks": ["T1", "T2"],
        "dos_kmesh": [24, 24, 24],
        "build_kmesh": [4, 4, 4],
        "umm_inference": {
            "time_s": 48.84,
            "status": "recorded",
            "note": "deeph-infer batch4_metal_1d step 2/3 from multi_system_campaign_20261215/logs/live_batch4_metal_1d.log (~48.84 s/step)",
        },
    },
}


# ---------------------------------------------------------------------------
# Pure helper functions (unit-tested)
# ---------------------------------------------------------------------------

def generate_band_path_200(crystal: str = "hex2d", n_points: int = 200) -> np.ndarray:
    """Generate a deterministic N-point high-symmetry k-path in fractional coords."""
    if n_points < 2:
        raise ValueError(f"n_points must be >= 2, got {n_points}")
    if crystal == "hex2d":
        nodes = np.array(
            [
                [0.0, 0.0, 0.0],              # Gamma
                [0.5, 0.0, 0.0],              # M
                [1.0 / 3.0, 1.0 / 3.0, 0.0],  # K
                [0.0, 0.0, 0.0],              # Gamma
            ],
            dtype=np.float64,
        )
    elif crystal == "cubic3d":
        nodes = np.array(
            [
                [0.0, 0.0, 0.0],  # Gamma
                [0.5, 0.0, 0.0],  # X
                [0.5, 0.5, 0.0],  # M
                [0.0, 0.0, 0.0],  # Gamma
                [0.5, 0.5, 0.5],  # R
                [0.5, 0.0, 0.0],  # X
            ],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"Unknown crystal path type: {crystal}")

    seg_vecs = np.diff(nodes, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]
    s_grid = np.linspace(0.0, total, n_points)

    pts = np.zeros((n_points, 3), dtype=np.float64)
    for i, s in enumerate(s_grid):
        seg = int(np.searchsorted(cum, s, side="right")) - 1
        seg = max(0, min(seg, len(seg_lens) - 1))
        t = (s - cum[seg]) / seg_lens[seg] if seg_lens[seg] > 0 else 0.0
        pts[i] = nodes[seg] + t * seg_vecs[seg]
    pts[0] = nodes[0]
    pts[-1] = nodes[-1]
    return pts


def generate_dos_kmesh(kmesh: Sequence[int]) -> np.ndarray:
    """Generate uniform Monkhorst-Pack fractional k-grid of shape (nx*ny*nz, 3)."""
    if len(kmesh) != 3:
        raise ValueError(f"kmesh must have 3 ints, got {kmesh}")
    nx, ny, nz = (int(kmesh[0]), int(kmesh[1]), int(kmesh[2]))
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError(f"kmesh entries must be positive, got {kmesh}")
    gx = np.arange(nx, dtype=np.float64) / nx
    gy = np.arange(ny, dtype=np.float64) / ny
    gz = np.arange(nz, dtype=np.float64) / nz
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


def generate_ao_probe_kpoints(dim: str = "2d", n_general: int = 3) -> Tuple[List[float], List[List[float]]]:
    """Return (gamma_k, general_non_trim_kpoints) for cold-start AO timing."""
    gamma = [0.0, 0.0, 0.0]
    pool_2d = [
        [0.137, 0.271, 0.0],
        [0.319, 0.183, 0.0],
        [0.411, 0.229, 0.0],
        [0.173, 0.397, 0.0],
        [0.263, 0.431, 0.0],
    ]
    pool_3d = [
        [0.137, 0.271, 0.193],
        [0.319, 0.183, 0.241],
        [0.411, 0.229, 0.127],
        [0.173, 0.397, 0.283],
        [0.263, 0.431, 0.353],
    ]
    pool = pool_3d if dim == "3d" else pool_2d
    if n_general > len(pool):
        raise ValueError(f"n_general={n_general} exceeds probe pool size {len(pool)}")
    return gamma, pool[:n_general]


def count_trs_kmesh_points(kmesh: Sequence[int]) -> Tuple[int, int]:
    """Return (n_trim, n_general_canon) under time-reversal symmetry k ~ -k mod 1."""
    nx, ny, nz = (int(kmesh[0]), int(kmesh[1]), int(kmesh[2]))
    seen = set()
    n_trim = 0
    n_gen = 0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                k = (ix % nx, iy % ny, iz % nz)
                mk = ((-ix) % nx, (-iy) % ny, (-iz) % nz)
                canon = min(k, mk)
                if canon in seen:
                    continue
                seen.add(canon)
                if k == mk:
                    n_trim += 1
                else:
                    n_gen += 1
    return n_trim, n_gen


def parse_time_v_stderr(stderr_text: str) -> Dict[str, Optional[float]]:
    """Parse GNU `/usr/bin/time -v` output for Max RSS (GB) and wall time (s)."""
    max_rss_gb: Optional[float] = None
    wall_s: Optional[float] = None
    user_s: Optional[float] = None
    sys_s: Optional[float] = None

    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_text)
    if m:
        max_rss_gb = float(m.group(1)) / (1024.0 * 1024.0)

    m = re.search(r"User time \(seconds\):\s*([\d.]+)", stderr_text)
    if m:
        user_s = float(m.group(1))

    m = re.search(r"System time \(seconds\):\s*([\d.]+)", stderr_text)
    if m:
        sys_s = float(m.group(1))

    m = re.search(r"Elapsed \(wall clock\) time.*?:\s*([0-9:.]+)", stderr_text)
    if m:
        toks = m.group(1).split(":")
        if len(toks) == 2:
            wall_s = int(toks[0]) * 60.0 + float(toks[1])
        elif len(toks) == 3:
            wall_s = int(toks[0]) * 3600.0 + int(toks[1]) * 60.0 + float(toks[2])

    return {
        "max_rss_gb": max_rss_gb,
        "wall_s": wall_s,
        "user_s": user_s,
        "sys_s": sys_s,
    }


def read_vmhwm_gb() -> Optional[float]:
    """Read current Linux process VmHWM (peak RSS) in GiB from /proc/self/status."""
    p = Path("/proc/self/status")
    if not p.exists():
        return None
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("VmHWM:"):
            toks = line.split()
            if len(toks) >= 2:
                return float(toks[1]) / (1024.0 * 1024.0)
    return None


def parse_pbs_mem_to_gb(val: str) -> Optional[float]:
    """Parse PBS memory string (e.g., '12428kb', '22.84gb', '512mb') into GiB."""
    s = val.strip().lower()
    m = re.match(r"^([\d.]+)\s*(b|kb|mb|gb|tb)?$", s)
    if not m:
        return None
    num = float(m.group(1))
    unit = m.group(2) or "b"
    scale = {
        "b": 1.0 / (1024.0 ** 3),
        "kb": 1.0 / (1024.0 ** 2),
        "mb": 1.0 / 1024.0,
        "gb": 1.0,
        "tb": 1024.0,
    }[unit]
    return num * scale


def query_pbs_accounting(job_id: str) -> Dict[str, Any]:
    """Query qstat -xf for PBS resources_used.mem & walltime."""
    out: Dict[str, Any] = {
        "job_id": job_id,
        "pbs_mem_raw": None,
        "pbs_mem_gb": None,
        "pbs_vmem_raw": None,
        "pbs_walltime": None,
        "exit_status": None,
        "note": "On w003, PBS mom resources_used.mem often reflects only the parent shell (~12 MB); kernel VmHWM / time -v MaxRSS is authoritative.",
    }
    try:
        proc = subprocess.run(
            ["qstat", "-xf", str(job_id)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        txt = proc.stdout
        if proc.returncode == 0 and txt:
            m = re.search(r"resources_used\.mem\s*=\s*(\S+)", txt)
            if m:
                out["pbs_mem_raw"] = m.group(1)
                out["pbs_mem_gb"] = parse_pbs_mem_to_gb(m.group(1))
            m = re.search(r"resources_used\.vmem\s*=\s*(\S+)", txt)
            if m:
                out["pbs_vmem_raw"] = m.group(1)
            m = re.search(r"resources_used\.walltime\s*=\s*(\S+)", txt)
            if m:
                out["pbs_walltime"] = m.group(1)
            m = re.search(r"Exit_status\s*=\s*(-?\d+)", txt)
            if m:
                out["exit_status"] = int(m.group(1))
    except Exception as exc:
        out["query_error"] = str(exc)
    return out


def compute_task_speedups(
    t_ao_total_s: Optional[float],
    t_w_total_s: Optional[float],
    t_build_s: Optional[float],
    t_ao_per_k_s: Optional[float],
    t_w_per_k_s: Optional[float],
) -> Dict[str, Optional[float]]:
    """Compute exact Section 2 speedups and break-even k-point count.

    - speedup_post  = T_AO / T_W
    - speedup_total = T_AO / (t_build + T_W)
    - nk_breakeven  = t_build / (t_AO,k - t_W,k)
    """
    speedup_post: Optional[float] = None
    speedup_total: Optional[float] = None
    nk_breakeven: Optional[float] = None

    if t_ao_total_s is not None and t_ao_total_s > 0 and t_w_total_s is not None and t_w_total_s > 0:
        speedup_post = float(t_ao_total_s / t_w_total_s)
        if t_build_s is not None and t_build_s >= 0:
            denom_tot = t_build_s + t_w_total_s
            if denom_tot > 0:
                speedup_total = float(t_ao_total_s / denom_tot)

    if (
        t_build_s is not None
        and t_build_s >= 0
        and t_ao_per_k_s is not None
        and t_w_per_k_s is not None
        and t_ao_per_k_s > t_w_per_k_s
    ):
        nk_breakeven = float(t_build_s / (t_ao_per_k_s - t_w_per_k_s))

    return {
        "speedup_post": speedup_post,
        "speedup_total": speedup_total,
        "nk_breakeven": nk_breakeven,
    }


def estimate_cold_ao_task_time(
    n_k: int,
    ao_load_s: float,
    ao_first_k_s: float,
    ao_steady_k_s: float,
    is_gamma_only: bool = False,
    ao_gamma_s: Optional[float] = None,
) -> float:
    """Compute cold-start T_AO for a task of n_k points."""
    if n_k <= 0:
        raise ValueError(f"n_k must be positive, got {n_k}")
    if is_gamma_only:
        if ao_gamma_s is None:
            raise ValueError("ao_gamma_s required for gamma-only T3")
        return float(ao_load_s + ao_gamma_s)
    if n_k == 1:
        return float(ao_load_s + ao_first_k_s)
    return float(ao_load_s + ao_first_k_s + (n_k - 1) * ao_steady_k_s)


def measure_file_sizes(ao_dir: Optional[Path], hr_path: Optional[Path]) -> Dict[str, Any]:
    """Measure H/S HDF5 sizes and wannier90_hr.dat size in bytes and MB."""
    h_bytes: Optional[int] = None
    h_file: Optional[str] = None
    s_bytes: Optional[int] = None
    s_file: Optional[str] = None
    hr_bytes: Optional[int] = None

    if ao_dir is not None and ao_dir.exists():
        for cand in ("hamiltonian_pred.h5", "hamiltonians_pred.h5", "hamiltonian.h5", "hamiltonians.h5"):
            p = ao_dir / cand
            if p.exists():
                h_bytes = p.stat().st_size
                h_file = cand
                break
        for cand in ("overlap.h5", "overlaps.h5"):
            p = ao_dir / cand
            if p.exists():
                s_bytes = p.stat().st_size
                s_file = cand
                break

    if hr_path is not None and hr_path.exists():
        hr_bytes = hr_path.stat().st_size

    hs_total_bytes = None
    if h_bytes is not None and s_bytes is not None:
        hs_total_bytes = h_bytes + s_bytes
    elif h_bytes is not None:
        hs_total_bytes = h_bytes

    mb = 1024.0 * 1024.0
    storage_ratio = (
        float(hs_total_bytes / hr_bytes)
        if (hs_total_bytes is not None and hr_bytes is not None and hr_bytes > 0)
        else None
    )
    return {
        "h_file": h_file,
        "h_bytes": h_bytes,
        "h_mb": round(h_bytes / mb, 3) if h_bytes is not None else None,
        "s_file": s_file,
        "s_bytes": s_bytes,
        "s_mb": round(s_bytes / mb, 3) if s_bytes is not None else None,
        "hs_total_bytes": hs_total_bytes,
        "hs_total_mb": round(hs_total_bytes / mb, 3) if hs_total_bytes is not None else None,
        "hr_dat_bytes": hr_bytes,
        "hr_dat_mb": round(hr_bytes / mb, 4) if hr_bytes is not None else None,
        "storage_compression_ratio": round(storage_ratio, 2) if storage_ratio is not None else None,
    }


def count_atoms_from_poscar(ao_dir: Optional[Path]) -> Optional[int]:
    if ao_dir is None:
        return None
    poscar = ao_dir / "POSCAR"
    if not poscar.exists():
        return None
    lines = [ln.strip() for ln in poscar.read_text(encoding="utf-8", errors="ignore").splitlines()]
    if len(lines) < 7:
        return None
    for idx in (6, 5):
        toks = lines[idx].split()
        if toks and all(t.isdigit() for t in toks):
            return sum(int(t) for t in toks)
    return None


# ---------------------------------------------------------------------------
# Fast & exact Wannier90 hr.dat loader and batched evaluator
# ---------------------------------------------------------------------------

def load_hr_dat_fast(hr_path: Path) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Load wannier90_hr.dat into (nw, R[nr,3], deg[nr], H[nr,nw,nw]).

    Produces identical matrices to eval_offgrid.load_hr_dat while being
    significantly faster on multi-MB hr.dat files via vectorized parsing.
    """
    hr_path = Path(hr_path)
    with hr_path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            raise ValueError(f"Empty hr.dat file: {hr_path}")
        nw = int(fh.readline().strip())
        nr = int(fh.readline().strip())
        deg: List[int] = []
        while len(deg) < nr:
            line = fh.readline()
            if not line:
                raise ValueError(f"Unexpected EOF reading degeneracies in {hr_path}")
            deg.extend(int(tok) for tok in line.split())
        deg_arr = np.asarray(deg[:nr], dtype=np.float64)
        body = fh.read()

    raw = np.fromstring(body, dtype=np.float64, sep=" ")
    expected = nr * nw * nw * 7
    if raw.size == expected:
        arr = raw.reshape(nr, nw * nw, 7)
        r_vecs = arr[:, 0, :3].copy()
        m_idx = np.rint(arr[:, :, 3]).astype(np.int64) - 1
        n_idx = np.rint(arr[:, :, 4]).astype(np.int64) - 1
        r_check = arr[:, :, :3]
        if np.all(r_check == r_vecs[:, None, :]):
            H = np.zeros((nr, nw, nw), dtype=np.complex128)
            r_grid = np.broadcast_to(np.arange(nr)[:, None], (nr, nw * nw))
            H[r_grid, m_idx, n_idx] = arr[:, :, 5] + 1j * arr[:, :, 6]
            return nw, r_vecs, deg_arr, H

    arr = raw.reshape(-1, 7)
    r_map: Dict[Tuple[int, int, int], int] = {}
    r_list: List[Tuple[int, int, int]] = []
    h_list: List[np.ndarray] = []
    for row in arr:
        r = (int(round(row[0])), int(round(row[1])), int(round(row[2])))
        m = int(round(row[3])) - 1
        n = int(round(row[4])) - 1
        ri = r_map.get(r)
        if ri is None:
            ri = len(r_list)
            r_map[r] = ri
            r_list.append(r)
            h_list.append(np.zeros((nw, nw), dtype=np.complex128))
        h_list[ri][m, n] = complex(row[5], row[6])
    if len(r_list) != nr:
        raise ValueError(f"hr.dat R-vector count mismatch: header nr={nr}, parsed={len(r_list)}")
    return nw, np.asarray(r_list, dtype=np.float64), deg_arr, np.asarray(h_list, dtype=np.complex128)


def eval_wannier_batched(
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    kpts: np.ndarray,
    batch_size: int = 512,
) -> np.ndarray:
    """Evaluate sorted Hermitian Wannier eigenvalues (nk, nw) in bounded memory."""
    kpts = np.atleast_2d(np.asarray(kpts, dtype=np.float64))
    nk = kpts.shape[0]
    nw = H.shape[1]
    if nk == 0:
        return np.zeros((0, nw), dtype=np.float64)

    H_weighted = (H / deg[:, None, None]).reshape(H.shape[0], nw * nw)
    out = np.empty((nk, nw), dtype=np.float64)
    two_pi_i = 2j * np.pi
    for start in range(0, nk, batch_size):
        end = min(nk, start + batch_size)
        kb = kpts[start:end]
        phases = np.exp(two_pi_i * (kb @ R.T))
        Hk = (phases @ H_weighted).reshape(end - start, nw, nw)
        Hk = 0.5 * (Hk + np.conj(np.swapaxes(Hk, -1, -2)))
        out[start:end] = np.linalg.eigvalsh(Hk)
    return out


# ---------------------------------------------------------------------------
# Isolated cold-start subprocess runners
# ---------------------------------------------------------------------------

def _run_with_time_v(
    cmd: List[str],
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[Path] = None,
    timeout: Optional[int] = None,
) -> Tuple[int, str, str, Dict[str, Optional[float]], float]:
    """Run a command wrapped in /usr/bin/time -v (if present) and capture MaxRSS."""
    use_time = Path(TIME_BIN).exists()
    full_cmd = [TIME_BIN, "-v"] + cmd if use_time else cmd
    t0 = time.perf_counter()
    proc = subprocess.run(
        full_cmd,
        env=env,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    wall = time.perf_counter() - t0
    time_metrics = (
        parse_time_v_stderr(proc.stderr)
        if use_time
        else {"max_rss_gb": None, "wall_s": wall, "user_s": None, "sys_s": None}
    )
    return proc.returncode, proc.stdout, proc.stderr, time_metrics, wall


def run_wannier_task_cold(
    hr_path: Path,
    task: str,
    crystal: str = "hex2d",
    dos_kmesh: Optional[Sequence[int]] = None,
    n_path: int = 200,
    batch_size: int = 512,
    threads: int = 4,
) -> Dict[str, Any]:
    """Run a fresh cold-start Python subprocess for Wannier task T1, T2, or T3."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)

    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = str(threads)

    cmd = [
        DEFAULT_PYTHON,
        str(Path(__file__).resolve()),
        "--_internal-wannier-worker",
        "--hr-dat", str(hr_path),
        "--worker-task", task,
        "--crystal", crystal,
        "--n-path", str(n_path),
        "--batch-size", str(batch_size),
        "--out", str(out_json),
    ]
    if dos_kmesh is not None:
        cmd += ["--dos-kmesh", ",".join(str(x) for x in dos_kmesh)]

    try:
        rc, stdout, stderr, tinfo, wall = _run_with_time_v(cmd, env=env, timeout=1800)
        if rc != 0 or not out_json.exists() or out_json.stat().st_size == 0:
            return {
                "task": task,
                "status": "failed",
                "exit_code": rc,
                "proc_wall_s": wall,
                "time_v": tinfo,
                "stderr_tail": stderr[-1000:],
            }
        data = json.loads(out_json.read_text(encoding="utf-8"))
        data["proc_wall_s"] = wall
        data["time_v_max_rss_gb"] = tinfo["max_rss_gb"]
        data["peak_mem_gb"] = max(
            [v for v in (data.get("vmhwm_gb"), tinfo["max_rss_gb"]) if v is not None],
            default=None,
        )
        data["threads"] = threads
        return data
    finally:
        if out_json.exists():
            out_json.unlink()


def _internal_wannier_worker(args: argparse.Namespace) -> int:
    hr_path = Path(args.hr_dat)
    task = args.worker_task
    t_start = time.perf_counter()
    nw, R, deg, H = load_hr_dat_fast(hr_path)
    t_load = time.perf_counter() - t_start

    if task == "T1":
        kpts = generate_band_path_200(args.crystal, args.n_path)
        desc = f"{args.n_path}-pt band path ({args.crystal})"
    elif task == "T2":
        if not args.dos_kmesh:
            raise ValueError("--dos-kmesh required for T2")
        km = [int(x) for x in args.dos_kmesh.split(",")]
        kpts = generate_dos_kmesh(km)
        desc = f"DOS mesh {km[0]}x{km[1]}x{km[2]} (N_k={len(kpts)})"
    elif task == "T3":
        kpts = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        desc = "Gamma-only (N_k=1)"
    else:
        raise ValueError(f"Unknown task: {task}")

    t_e0 = time.perf_counter()
    eigs = eval_wannier_batched(R, deg, H, kpts, batch_size=args.batch_size)
    t_eval = time.perf_counter() - t_e0
    t_total = t_load + t_eval

    res = {
        "task": task,
        "description": desc,
        "status": "ok",
        "nw": int(nw),
        "nr": int(len(R)),
        "n_k": int(len(kpts)),
        "t_load_s": float(t_load),
        "t_eval_s": float(t_eval),
        "t_total_cold_s": float(t_total),
        "t_per_k_s": float(t_eval / len(kpts)),
        "t_per_k_incl_load_s": float(t_total / len(kpts)),
        "eig_min_eV": float(np.min(eigs)),
        "eig_max_eV": float(np.max(eigs)),
        "vmhwm_gb": read_vmhwm_gb(),
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


JULIA_AO_BENCH_SCRIPT = r"""
using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Printf

const ROOT = abspath(ARGS[1])
const SPEC_PATH = ARGS[2]
const OUT_PATH = ARGS[3]

include(joinpath(ROOT, "scdm_utils.jl"))
include(joinpath(ROOT, "kmesh.jl"))
include(joinpath(ROOT, "spread_functional.jl"))
include(joinpath(ROOT, "maximally_localized.jl"))
include(joinpath(ROOT, "scdm_entanglement.jl"))
include(joinpath(ROOT, "subspace_opt.jl"))
include(joinpath(ROOT, "jobs/job_scdm_entanglement.jl"))
include(joinpath(ROOT, "workflow/inertia.jl"))
include(joinpath(ROOT, "workflow/spin_mode.jl"))
include(joinpath(ROOT, "workflow/solver_inputs.jl"))
const job = job_scdm_entanglement

function _read_vmhwm_gb()
    isfile("/proc/self/status") || return nothing
    for line in eachline("/proc/self/status")
        if startswith(line, "VmHWM:")
            toks = split(line)
            length(toks) >= 2 && return parse(Float64, toks[2]) / (1024.0 * 1024.0)
        end
    end
    return nothing
end

function _eig_diag(Hk, Sk, e_vec::Vector{Float64}, C_mat::AbstractMatrix)
    size(C_mat, 2) == 0 && return 0.0, 0.0
    HC = Hk * C_mat
    SC = Sk * C_mat
    rmax = maximum(j -> norm(@view(HC[:, j]) .- e_vec[j] .* @view(SC[:, j])) / max(norm(@view(SC[:, j])), 1e-12), 1:size(C_mat, 2))
    omax = maximum(abs, C_mat' * SC - I)
    return Float64(rmax), Float64(omax)
end

function main()
    spec = JSON.parsefile(SPEC_PATH)
    ao_dir = String(spec["ao_dir"])
    ef = Float64(spec["ef_eV"])
    nb_req = Int(spec["num_band"])
    gamma_k = Float64.(collect(spec["gamma_k"]))
    general_ks = [Float64.(collect(k)) for k in spec["general_ks"]]
    verify_res = Bool(get(spec, "verify_residuals", true))

    t_load = @elapsed d = solver_inputs(ao_dir)
    spin_mode, _ = detect_spin_mode(d)
    n_ao = Int(d.n)
    n_atoms = length(d.counts)
    dense = (n_ao <= 256)
    trs = !(hasproperty(d, :spinful) && Bool(d.spinful)) && job.is_real_hs(d.H, d.S)
    nb = min(n_ao, nb_req)

    sym_pool = job.PardisoSymbolicPool()
    gamma_s = 0.0
    gamma_res = 0.0
    gamma_orth = 0.0
    general_times = Float64[]
    general_res = Float64[]
    general_orth = Float64[]

    try
        t0 = time()
        if !dense && trs && job._nf_is_trim_k(gamma_k)
            Hr = job.bloch_sparse_real(d.H, gamma_k)
            Sr = job.bloch_sparse_real(d.S, gamma_k)
            eg, Cg = job.near_fermi(Hr, Sr, ef, nb; dense=false, sym_pool=sym_pool)
            gamma_s = time() - t0
            if verify_res
                gamma_res, gamma_orth = _eig_diag(Hr, Sr, collect(Float64, eg), Cg)
            end
        else
            Hk = job.bloch_sparse(d.H, gamma_k)
            Sk = job.bloch_sparse(d.S, gamma_k)
            eg, Cg = job.near_fermi(Hk, Sk, ef, nb; dense=dense, sym_pool=sym_pool)
            gamma_s = time() - t0
            if verify_res
                gamma_res, gamma_orth = _eig_diag(Hk, Sk, collect(Float64, eg), Cg)
            end
        end

        for k in general_ks
            t1 = time()
            Hk = job.bloch_sparse(d.H, k)
            Sk = job.bloch_sparse(d.S, k)
            ek, Ck = job.near_fermi(Hk, Sk, ef, nb; dense=dense, sym_pool=sym_pool)
            dt = time() - t1
            push!(general_times, dt)
            if verify_res
                rm, om = _eig_diag(Hk, Sk, collect(Float64, ek), Ck)
                push!(general_res, rm)
                push!(general_orth, om)
            end
        end
    finally
        job.release!(sym_pool)
    end

    steady_times = length(general_times) >= 2 ? general_times[2:end] : general_times
    steady_mean = isempty(steady_times) ? nothing : sum(steady_times) / length(steady_times)
    first_gen = isempty(general_times) ? nothing : general_times[1]

    result = Dict{String,Any}(
        "status" => "ok",
        "ao_dir" => ao_dir,
        "n_atoms" => n_atoms,
        "n_ao" => n_ao,
        "spin_mode" => spin_mode,
        "trs" => trs,
        "solver_backend" => dense ? "dense_lapack" : "sparse_shift_invert_mkl_pardiso",
        "num_band" => nb,
        "ef_eV" => ef,
        "ao_load_s" => t_load,
        "ao_gamma_s" => gamma_s,
        "ao_general_k_s" => general_times,
        "ao_first_general_k_s" => first_gen,
        "ao_steady_general_k_s" => steady_mean,
        "gamma_max_residual" => gamma_res,
        "gamma_max_orth_err" => gamma_orth,
        "general_max_residual" => isempty(general_res) ? 0.0 : maximum(general_res),
        "general_max_orth_err" => isempty(general_orth) ? 0.0 : maximum(general_orth),
        "vmhwm_gb" => _read_vmhwm_gb(),
        "julia_threads" => Threads.nthreads(),
    )
    open(OUT_PATH, "w") do io
        JSON.print(io, result, 2)
    end
end

main()
"""


def run_ao_benchmark_cold(
    ao_dir: Path,
    ef_eV: float,
    num_band: int,
    dim: str = "2d",
    n_general_k: int = 3,
    threads: int = 4,
    timeout_s: int = 7200,
) -> Dict[str, Any]:
    """Run an isolated cold-start Julia MKL Pardiso shift-invert AO benchmark."""
    gamma_k, general_ks = generate_ao_probe_kpoints(dim=dim, n_general=n_general_k)

    with tempfile.TemporaryDirectory(prefix="aw_bench_ao_") as td:
        td_path = Path(td)
        jl_path = td_path / "bench_ao.jl"
        spec_path = td_path / "spec.json"
        out_path = td_path / "out.json"
        jl_path.write_text(JULIA_AO_BENCH_SCRIPT, encoding="utf-8")
        spec_path.write_text(
            json.dumps(
                {
                    "ao_dir": str(ao_dir),
                    "ef_eV": float(ef_eV),
                    "num_band": int(num_band),
                    "gamma_k": gamma_k,
                    "general_ks": general_ks,
                    "verify_residuals": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        env = os.environ.copy()
        env["JULIA_NUM_THREADS"] = "1"
        for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[var] = str(threads)

        cmd = [
            DEFAULT_JULIA,
            f"--project={REPO_ROOT}",
            str(jl_path),
            str(REPO_ROOT),
            str(spec_path),
            str(out_path),
        ]
        try:
            rc, stdout, stderr, tinfo, wall = _run_with_time_v(cmd, env=env, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {
                "status": "跑不动",
                "reason": f"timeout after {timeout_s}s",
                "solver_backend": "sparse_shift_invert_mkl_pardiso",
                "threads": threads,
            }

        if rc != 0 or not out_path.exists():
            reason = f"exit_code={rc}"
            if rc in (137, -9):
                reason = f"OOM killed (SIGKILL, exit_code={rc})"
            elif "OutOfMemory" in stderr or "out of memory" in stderr.lower():
                reason = f"OOM ({reason})"
            return {
                "status": "跑不动",
                "reason": reason,
                "exit_code": rc,
                "proc_wall_s": wall,
                "time_v_max_rss_gb": tinfo["max_rss_gb"],
                "stderr_tail": (stderr[:1200] + "\n...\n" + stderr[-800:]) if len(stderr) > 2000 else stderr,
                "threads": threads,
            }

        data = json.loads(out_path.read_text(encoding="utf-8"))
        data["proc_wall_s"] = wall
        data["time_v_max_rss_gb"] = tinfo["max_rss_gb"]
        data["peak_mem_gb"] = max(
            [v for v in (data.get("vmhwm_gb"), tinfo["max_rss_gb"]) if v is not None],
            default=None,
        )
        data["threads"] = threads
        data["n_general_k_measured"] = len(data.get("ao_general_k_s", []))
        return data


def rewrite_toml_for_cold_build(raw_cfg: str, cache_dir: Path) -> str:
    """Rewrite TOML config for an isolated cold build without mis-scoping keys under [sections]."""
    lines = []
    replaced_cache = False
    first_section_idx: Optional[int] = None
    for ln in raw_cfg.splitlines():
        if first_section_idx is None and re.match(r"^\s*\[.+\]\s*$", ln):
            first_section_idx = len(lines)
        if re.match(r"^\s*eigen_cache_dir\s*=", ln):
            lines.append(f'eigen_cache_dir = "{cache_dir}"')
            replaced_cache = True
        elif re.match(r"^\s*export_wannier90\s*=", ln):
            lines.append("export_wannier90 = true")
        else:
            lines.append(ln)
    if not replaced_cache:
        entry = f'eigen_cache_dir = "{cache_dir}"'
        if first_section_idx is not None:
            lines.insert(first_section_idx, entry)
        else:
            lines.append(entry)
    return "\n".join(lines) + "\n"


def run_cold_build_benchmark(
    ao_dir: Path,
    config_path: Path,
    work_dir: Path,
    threads: int = 4,
    timeout_s: int = 14400,
) -> Dict[str, Any]:
    """Run a fresh cold-start AutoWannier build (empty eigen cache) wrapped in time -v."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = work_dir / "cold_cache"
    out_dir = work_dir / "cold_model"
    cfg_copy = work_dir / "cold_config.toml"

    subprocess.run(["rm", "-rf", str(cache_dir), str(out_dir)], check=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cfg_copy.write_text(
        rewrite_toml_for_cold_build(config_path.read_text(encoding="utf-8"), cache_dir),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["JULIA_NUM_THREADS"] = "1"
    for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[var] = str(threads)
    env["AW_EIGEN_CACHE"] = str(cache_dir)

    cmd = [
        DEFAULT_JULIA,
        f"--project={REPO_ROOT}",
        str(REPO_ROOT / "workflow" / "fewband.jl"),
        str(ao_dir),
        "-o", str(out_dir),
        "--config", str(cfg_copy),
    ]
    rc, stdout, stderr, tinfo, wall = _run_with_time_v(cmd, env=env, timeout=timeout_s)
    rep_path = out_dir / "report.json"
    hr_path = out_dir / "wannier90_hr.dat"
    res: Dict[str, Any] = {
        "source": "cold_start_run",
        "status": "ok" if (rc == 0 and rep_path.exists() and hr_path.exists()) else "failed",
        "exit_code": rc,
        "wall_s": wall,
        "time_v_wall_s": tinfo["wall_s"],
        "peak_mem_gb": tinfo["max_rss_gb"],
        "threads": threads,
        "work_dir": str(work_dir),
        "hr_dat_exists": hr_path.exists(),
    }
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        res["report_elapsed_s"] = rep.get("elapsed_seconds")
        res["report_reference_s"] = rep.get("reference_seconds")
        res["report_overlap_s"] = rep.get("overlap_seconds")
        res["num_wann"] = rep.get("num_wann")
        res["kmesh"] = rep.get("kmesh") or (rep.get("parameters") or {}).get("kmesh")
        res["build_time_s"] = float(rep.get("elapsed_seconds") or wall)
    else:
        res["build_time_s"] = wall
        res["stderr_tail"] = stderr[-1500:]
    return res


def extract_build_info_from_report(
    model_dir: Path,
    ao_bench: Optional[Dict[str, Any]] = None,
    build_kmesh_fallback: Optional[Sequence[int]] = None,
    shard_logs_glob: Optional[str] = None,
    peak_mem_hint_gb: Optional[float] = None,
    peak_mem_hint_source: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract AutoWannier build time & memory from report.json, checking warm vs cold cache."""
    rep_path = model_dir / "report.json"
    if not rep_path.exists():
        return {"source": "missing_report", "status": "pending", "build_time_s": None, "peak_mem_gb": None}

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    elapsed_s = rep.get("elapsed_seconds")
    ref_s = rep.get("reference_seconds")
    ov_s = rep.get("overlap_seconds")
    kmesh = rep.get("kmesh") or (rep.get("parameters") or {}).get("kmesh") or build_kmesh_fallback
    n_ao = rep.get("input_dimension")
    nw = rep.get("num_wann") or rep.get("model_dimension")

    n_trim, n_gen = count_trs_kmesh_points(kmesh) if kmesh else (0, 0)
    est_cold_ref_s = None
    if ao_bench and ao_bench.get("status") == "ok" and kmesh:
        t_g = ao_bench.get("ao_gamma_s")
        t_first = ao_bench.get("ao_first_general_k_s")
        t_steady = ao_bench.get("ao_steady_general_k_s")
        t_load = ao_bench.get("ao_load_s") or 0.0
        if t_g is not None and t_steady is not None:
            gen_part = 0.0
            if n_gen == 1:
                gen_part = float(t_first if t_first is not None else t_steady)
            elif n_gen > 1:
                gen_part = float(t_first if t_first is not None else t_steady) + (n_gen - 1) * float(t_steady)
            est_cold_ref_s = float(t_load + n_trim * float(t_g) + gen_part)

    shard_ref_sum_s = None
    if shard_logs_glob:
        shard_times = []
        for lp in sorted(glob.glob(shard_logs_glob)):
            for line in Path(lp).read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.search(r"done in ([\d.]+)s", line)
                if m:
                    shard_times.append(float(m.group(1)))
        if shard_times:
            shard_ref_sum_s = sum(shard_times)

    cache_stats = rep.get("cache_stats") or {}
    eigen_misses = cache_stats.get("eigen_misses")
    n_canon = n_trim + n_gen
    was_warm_cache = False
    if shard_ref_sum_s is not None and (ref_s is None or ref_s < 0.7 * shard_ref_sum_s):
        was_warm_cache = True
    elif eigen_misses is not None and n_canon > 0 and eigen_misses >= n_canon:
        # All canonical k-mesh eigenpairs were freshly solved (true cold start on 1 node)
        was_warm_cache = False
    elif est_cold_ref_s is not None and ref_s is not None and ref_s < 0.4 * est_cold_ref_s:
        was_warm_cache = True

    non_ref_s = (float(elapsed_s) - float(ref_s)) if (elapsed_s is not None and ref_s is not None) else None
    if was_warm_cache and non_ref_s is not None:
        cold_ref_used = shard_ref_sum_s if shard_ref_sum_s is not None else est_cold_ref_s
        cold_total_s = non_ref_s + cold_ref_used if cold_ref_used is not None else elapsed_s
        source = "reconstructed_single_node_cold"
        note = (
            f"Existing report.json was warm-cache (elapsed={elapsed_s:.1f}s, ref={ref_s:.1f}s); "
            f"reconstructed single-node cold t_build = non_ref ({non_ref_s:.1f}s) + cold_ref ({cold_ref_used:.1f}s) "
            f"for {kmesh} TRS mesh ({n_trim} TRIM + {n_gen} general k-pts)."
        )
    else:
        cold_total_s = float(elapsed_s) if elapsed_s is not None else None
        source = "existing_cold_report"
        note = f"Existing report.json build was cold-start (elapsed={elapsed_s:.1f}s, ref={ref_s:.1f}s)."

    rep_rss_bytes = rep.get("peak_julia_rss_bytes")
    rep_rss_gb = float(rep_rss_bytes) / (1024.0 ** 3) if rep_rss_bytes else None
    if rep_rss_gb is not None and (peak_mem_hint_gb is None or rep_rss_gb > peak_mem_hint_gb):
        peak_mem_hint_gb = rep_rss_gb
        peak_mem_hint_source = "report.json (peak_julia_rss_bytes)"
    ao_peak = ao_bench.get("peak_mem_gb") if ao_bench else None
    peak_candidates = [v for v in (peak_mem_hint_gb, ao_peak) if v is not None]
    peak_mem_gb = max(peak_candidates) if peak_candidates else None
    peak_source = (
        f"max(recorded_build={peak_mem_hint_gb}GB [{peak_mem_hint_source}], cold_ao_peak={ao_peak:.2f}GB)"
        if (peak_mem_hint_gb is not None and ao_peak is not None)
        else (
            peak_mem_hint_source
            if peak_mem_hint_gb is not None
            else ("lower_bound_from_cold_ao_peak_rss" if ao_peak is not None else None)
        )
    )

    return {
        "source": source,
        "status": "ok",
        "was_warm_cache_report": was_warm_cache,
        "build_time_s": cold_total_s,
        "report_elapsed_s": elapsed_s,
        "report_reference_s": ref_s,
        "report_overlap_s": ov_s,
        "non_ref_s": non_ref_s,
        "est_cold_ref_s": est_cold_ref_s,
        "shard_ref_sum_s": shard_ref_sum_s,
        "trs_kmesh_counts": {"n_trim": n_trim, "n_general": n_gen},
        "kmesh": kmesh,
        "n_ao": n_ao,
        "num_wann": nw,
        "peak_mem_gb": peak_mem_gb,
        "peak_mem_source": peak_source,
        "note": note,
    }


# ---------------------------------------------------------------------------
# Full system benchmark driver
# ---------------------------------------------------------------------------

def benchmark_system(args: argparse.Namespace) -> Dict[str, Any]:
    spec: Dict[str, Any] = {}
    if args.system:
        if args.system not in REPRESENTATIVE_SYSTEMS:
            raise SystemExit(f"Unknown system '{args.system}'. Choices: {list(REPRESENTATIVE_SYSTEMS)}")
        spec = dict(REPRESENTATIVE_SYSTEMS[args.system])

    sys_name = args.system or args.name or Path(args.ao_dir).name
    ao_dir = Path(args.ao_dir) if args.ao_dir else (Path(spec["ao_dir"]) if spec.get("ao_dir") else None)
    model_dir = Path(args.model_dir) if args.model_dir else (Path(spec["model_dir"]) if spec.get("model_dir") else None)
    hr_path = Path(args.hr_dat) if args.hr_dat else (model_dir / "wannier90_hr.dat" if model_dir else None)

    category = args.category or spec.get("category", "unknown")
    dim = args.dim or spec.get("dim", "2d")
    crystal = args.crystal or spec.get("crystal", "cubic3d" if dim == "3d" else "hex2d")
    ef_eV = args.ef if args.ef is not None else spec.get("ef_eV")
    ao_num_band = args.num_band if args.num_band is not None else spec.get("ao_num_band", 40)
    tasks = [t.strip().upper() for t in args.tasks.split(",")] if args.tasks else list(spec.get("tasks", ["T1"]))
    dos_kmesh = [int(x) for x in args.dos_kmesh.split(",")] if args.dos_kmesh else spec.get("dos_kmesh")
    build_kmesh = [int(x) for x in args.build_kmesh.split(",")] if args.build_kmesh else spec.get("build_kmesh")
    threads = args.threads

    file_sizes = measure_file_sizes(ao_dir, hr_path)
    n_atoms = count_atoms_from_poscar(ao_dir)

    result: Dict[str, Any] = {
        "schema_version": "perf_bench_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "pbs_jobid": os.environ.get("PBS_JOBID"),
        "system": sys_name,
        "category": category,
        "dim": dim,
        "crystal": crystal,
        "ao_dir": str(ao_dir) if ao_dir else None,
        "h_version": (f"{ao_dir.parent.name}/{ao_dir.name}" if ao_dir.name in ("assembled", "halo18", "halo22", "input") else ao_dir.name) if ao_dir else None,
        "model_dir": str(model_dir) if model_dir else None,
        "hr_path": str(hr_path) if hr_path else None,
        "n_atoms": n_atoms,
        "ao_dim": None,
        "wannier_dim": None,
        "compression_ratio": None,
        "hardware": {
            "nodes": 1,
            "ppn_allocated": int(os.environ.get("PBS_NP", 24)),
            "julia_threads": 1,
            "blas_omp_threads": threads,
            "threads_per_step": threads,
            "platform": platform.platform(),
        },
        "file_sizes": file_sizes,
        "deeph_umm_inference": spec.get("umm_inference", {"time_s": None, "status": "N/A"}),
        "ao_benchmark": None,
        "build_benchmark": None,
        "wannier_benchmarks": {},
        "tasks": {},
        "results_csv_metrics": {},
    }

    # 1. AO cold-start benchmark
    if not args.skip_ao and ao_dir is not None:
        if ef_eV is None:
            raise ValueError("ef_eV must be specified (via --ef or system registry) to run AO benchmark")
        ao_res = run_ao_benchmark_cold(
            ao_dir=ao_dir,
            ef_eV=float(ef_eV),
            num_band=int(ao_num_band),
            dim=dim,
            n_general_k=args.n_ao_k,
            threads=threads,
            timeout_s=args.ao_timeout,
        )
        result["ao_benchmark"] = ao_res
        if ao_res.get("status") == "ok":
            result["ao_dim"] = ao_res.get("n_ao")
            if result["n_atoms"] is None:
                result["n_atoms"] = ao_res.get("n_atoms")
    elif args.ao_json:
        ao_res = json.loads(Path(args.ao_json).read_text(encoding="utf-8"))
        # Support passing either a standalone ao_benchmark dict or a previous full perf_bench_v1 JSON
        if ao_res.get("schema_version") == "perf_bench_v1":
            ao_res = ao_res.get("ao_benchmark")
        result["ao_benchmark"] = ao_res
        if ao_res and ao_res.get("status") == "ok":
            result["ao_dim"] = ao_res.get("n_ao")

    # 2. AutoWannier build benchmark (cold run or report extraction)
    if args.cold_build:
        cfg_path = Path(args.config) if args.config else Path(spec["cold_build_config"])
        work_dir = Path(args.cold_build_dir) if args.cold_build_dir else (Path(args.out).parent / f"cold_build_{sys_name}")
        build_res = run_cold_build_benchmark(
            ao_dir=ao_dir,
            config_path=cfg_path,
            work_dir=work_dir,
            threads=threads,
        )
        result["build_benchmark"] = build_res
        if build_res.get("num_wann"):
            result["wannier_dim"] = build_res["num_wann"]
        if (hr_path is None or not hr_path.exists()) and build_res.get("hr_dat_exists"):
            hr_path = work_dir / "cold_model" / "wannier90_hr.dat"
            result["hr_path"] = str(hr_path)
            result["file_sizes"] = measure_file_sizes(ao_dir, hr_path)
    elif model_dir is not None and model_dir.exists():
        build_res = extract_build_info_from_report(
            model_dir=model_dir,
            ao_bench=result["ao_benchmark"],
            build_kmesh_fallback=build_kmesh,
            shard_logs_glob=spec.get("shard_logs_glob"),
            peak_mem_hint_gb=spec.get("build_peak_mem_hint_gb"),
            peak_mem_hint_source=spec.get("build_peak_mem_source"),
        )
        result["build_benchmark"] = build_res
        if result["ao_dim"] is None and build_res.get("n_ao"):
            result["ao_dim"] = build_res["n_ao"]
        if build_res.get("num_wann"):
            result["wannier_dim"] = build_res["num_wann"]
    else:
        result["build_benchmark"] = {
            "source": "pending_model",
            "status": "pending",
            "build_time_s": None,
            "peak_mem_gb": None,
            "note": "Model rebuild in progress (e.g., cluster-3d); AO & file sizes benchmarked first.",
        }

    # 3. Wannier cold-start benchmarks for T1, T2, T3
    if not args.skip_wannier and hr_path is not None and hr_path.exists():
        for task in tasks:
            if task == "T2" and not dos_kmesh:
                continue
            w_res = run_wannier_task_cold(
                hr_path=hr_path,
                task=task,
                crystal=crystal,
                dos_kmesh=dos_kmesh if task == "T2" else None,
                n_path=args.n_path,
                batch_size=args.batch_size,
                threads=threads,
            )
            result["wannier_benchmarks"][task] = w_res
            if w_res.get("status") == "ok" and w_res.get("nw") is not None:
                result["wannier_dim"] = w_res.get("nw")

    if result["ao_dim"] and result["wannier_dim"]:
        result["compression_ratio"] = round(float(result["ao_dim"]) / float(result["wannier_dim"]), 2)

    # 4. Assemble per-task T1/T2/T3 cold-start comparisons and speedups
    ao_b = result["ao_benchmark"] or {}
    bld_b = result["build_benchmark"] or {}
    t_build = bld_b.get("build_time_s")
    ao_ok = ao_b.get("status") == "ok"

    for task in tasks:
        if task == "T2" and not dos_kmesh:
            continue
        w_b = result["wannier_benchmarks"].get(task)
        w_ok = bool(w_b and w_b.get("status") == "ok")
        if task == "T1":
            n_k = args.n_path
            is_g = False
        elif task == "T2":
            n_k = int(dos_kmesh[0]) * int(dos_kmesh[1]) * int(dos_kmesh[2])
            is_g = False
        else:
            n_k = 1
            is_g = True

        t_ao_total = None
        t_ao_per_k = None
        if ao_ok:
            t_ao_total = estimate_cold_ao_task_time(
                n_k=n_k,
                ao_load_s=ao_b["ao_load_s"],
                ao_first_k_s=ao_b["ao_first_general_k_s"],
                ao_steady_k_s=ao_b["ao_steady_general_k_s"],
                is_gamma_only=is_g,
                ao_gamma_s=ao_b["ao_gamma_s"],
            )
            t_ao_per_k = ao_b["ao_gamma_s"] if is_g else ao_b["ao_steady_general_k_s"]

        t_w_total = w_b["t_total_cold_s"] if w_ok else None
        t_w_per_k = w_b["t_per_k_s"] if w_ok else None
        sp = compute_task_speedups(
            t_ao_total_s=t_ao_total,
            t_w_total_s=t_w_total,
            t_build_s=t_build,
            t_ao_per_k_s=ao_b.get("ao_steady_general_k_s") if ao_ok else None,
            t_w_per_k_s=t_w_per_k,
        )
        result["tasks"][task] = {
            "n_k": n_k,
            "ao_extrapolated": (not is_g) and ao_ok,
            "t_ao_total_s": t_ao_total,
            "t_ao_per_k_s": t_ao_per_k,
            "t_build_s": t_build,
            "t_w_total_cold_s": t_w_total,
            "t_w_per_k_s": t_w_per_k,
            "speedup_post": sp["speedup_post"],
            "speedup_total": sp["speedup_total"],
            "nk_breakeven": sp["nk_breakeven"],
        }

    # 5. Summary fields aligned with docs/data/results.csv (DEFAULT_SPEEDUP_NK=200 / T1)
    peak_mems = {
        "ao_gb": ao_b.get("peak_mem_gb") if ao_ok else ao_b.get("time_v_max_rss_gb"),
        "build_gb": bld_b.get("peak_mem_gb"),
        "wannier_gb": max(
            [wb["peak_mem_gb"] for wb in result["wannier_benchmarks"].values() if wb.get("peak_mem_gb") is not None],
            default=None,
        ),
    }
    result["peak_memory_gb"] = peak_mems

    t_w_ref = None
    if "T1" in result["wannier_benchmarks"] and result["wannier_benchmarks"]["T1"].get("status") == "ok":
        t_w_ref = result["wannier_benchmarks"]["T1"]["t_per_k_s"]
    elif "T2" in result["wannier_benchmarks"] and result["wannier_benchmarks"]["T2"].get("status") == "ok":
        t_w_ref = result["wannier_benchmarks"]["T2"]["t_per_k_s"]

    ao_per_k_csv = ao_b.get("ao_steady_general_k_s") if ao_ok else None
    t1_entry = result["tasks"].get("T1") or {}
    # Match tools/eval_offgrid.py compute_speed_metrics(DEFAULT_SPEEDUP_NK=200)
    sp_csv = compute_task_speedups(
        t_ao_total_s=(200.0 * ao_per_k_csv) if ao_per_k_csv else None,
        t_w_total_s=(200.0 * t_w_ref) if t_w_ref else None,
        t_build_s=t_build,
        t_ao_per_k_s=ao_per_k_csv,
        t_w_per_k_s=t_w_ref,
    )
    overall_peak = max([v for v in (peak_mems["ao_gb"], peak_mems["build_gb"]) if v is not None], default=None)
    result["results_csv_metrics"] = {
        "system": sys_name,
        "ao_time_per_k_s": round(ao_per_k_csv, 4) if ao_per_k_csv is not None else None,
        "build_time_s": round(t_build, 2) if t_build is not None else None,
        "interp_time_per_k_s": float(f"{t_w_ref:.6g}") if t_w_ref is not None else None,
        "peak_mem_gb": round(overall_peak, 2) if overall_peak is not None else None,
        "speedup_post": round(sp_csv["speedup_post"], 2) if sp_csv["speedup_post"] is not None else None,
        "speedup_total": round(sp_csv["speedup_total"], 2) if sp_csv["speedup_total"] is not None else None,
        "nk_breakeven": round(sp_csv["nk_breakeven"], 2) if sp_csv["nk_breakeven"] is not None else None,
        "t1_cold_speedup_post": round(t1_entry["speedup_post"], 2) if t1_entry.get("speedup_post") is not None else None,
        "t1_cold_speedup_total": round(t1_entry["speedup_total"], 2) if t1_entry.get("speedup_total") is not None else None,
    }

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def aggregate_results(results_dir: Path, out_json: Path, out_md: Optional[Path] = None, query_pbs: bool = True) -> Dict[str, Any]:
    """Aggregate per-system benchmark JSONs into master summary JSON & Markdown table."""
    items = []
    for p in sorted(results_dir.glob("*.json")):
        if p.name in (out_json.name, "perf_bench_summary.json", "results_csv_patch.json"):
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("schema_version") != "perf_bench_v1":
            continue
        if query_pbs and data.get("pbs_jobid"):
            data["pbs_accounting"] = query_pbs_accounting(data["pbs_jobid"])
        items.append(data)

    order = {k: i for i, k in enumerate(REPRESENTATIVE_SYSTEMS.keys())}
    items.sort(key=lambda d: order.get(d["system"], 999))

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_systems": len(items),
        "systems": items,
        "results_csv_patches": [d["results_csv_metrics"] for d in items],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if out_md is not None:
        lines = [
            "# Section 2 Performance & Memory Benchmark Summary",
            "",
            "| System | Atoms | AO / W (Comp.) | H+S / hr.dat (MB) | UMM Infer (s) | t_AO,k (s) | t_build (s) | t_W,k (ms) | Peak Mem AO/Bld/W (GB) | T1 S_post / S_tot | T2 or T3 S_post / S_tot | N_k* |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for d in items:
            ao_b = d.get("ao_benchmark") or {}
            bld_b = d.get("build_benchmark") or {}
            fs = d.get("file_sizes") or {}
            pm = d.get("peak_memory_gb") or {}
            umm = d.get("deeph_umm_inference") or {}
            t1 = (d.get("tasks") or {}).get("T1") or {}
            t2 = (d.get("tasks") or {}).get("T2")
            t3 = (d.get("tasks") or {}).get("T3")

            def _fmt(v: Any, spec: str = ".2f", na: str = "N/A") -> str:
                if v is None:
                    return na
                return format(v, spec)

            ao_w = f"{d.get('ao_dim') or '?'} / {d.get('wannier_dim') or '?'} ({_fmt(d.get('compression_ratio'), '.0f')}x)"
            sizes = f"{_fmt(fs.get('hs_total_mb'), '.1f')} / {_fmt(fs.get('hr_dat_mb'), '.2f')}"
            umm_s = _fmt(umm.get("time_s"), ".1f") if umm.get("status") == "recorded" else "N/A"
            t_ao_k = "跑不动" if ao_b.get("status") == "跑不动" else _fmt(ao_b.get("ao_steady_general_k_s"), ".2f")
            t_bld = _fmt(bld_b.get("build_time_s"), ".1f")
            t_wk = _fmt(t1.get("t_w_per_k_s") * 1e3 if t1.get("t_w_per_k_s") is not None else None, ".3f")
            mem_s = f"{_fmt(pm.get('ao_gb'), '.2f')} / {_fmt(pm.get('build_gb'), '.2f')} / {_fmt(pm.get('wannier_gb'), '.2f')}"
            t1_sp = f"{_fmt(t1.get('speedup_post'), '.1f')}x / {_fmt(t1.get('speedup_total'), '.2f')}x"
            if t2:
                t23_sp = f"T2({t2['n_k']}): {_fmt(t2.get('speedup_post'), '.0f')}x / {_fmt(t2.get('speedup_total'), '.1f')}x"
            elif t3:
                t23_sp = f"T3(Γ): {_fmt(t3.get('speedup_post'), '.1f')}x / {_fmt(t3.get('speedup_total'), '.4f')}x"
            else:
                t23_sp = "N/A"
            nk_star = _fmt(t1.get("nk_breakeven"), ".1f")
            lines.append(
                f"| {d['system']} | {d.get('n_atoms') or '?'} | {ao_w} | {sizes} | {umm_s} | {t_ao_k} | {t_bld} | {t_wk} | {mem_s} | {t1_sp} | {t23_sp} | {nk_star} |"
            )
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Section 2 Performance & Memory Benchmark for AutoWannier")
    p.add_argument("--list-systems", action="store_true", help="List built-in 9 representative systems")
    p.add_argument("--system", type=str, help="Built-in representative system key")
    p.add_argument("--name", type=str, help="Custom system name (when not using --system)")
    p.add_argument("--ao-dir", type=str, help="Path to AO DeepH-pack Hamiltonian directory")
    p.add_argument("--model-dir", type=str, help="Path to AutoWannier output directory (report.json + wannier90_hr.dat)")
    p.add_argument("--hr-dat", type=str, help="Explicit path to wannier90_hr.dat")
    p.add_argument("--ef", type=float, help="Fermi energy (eV) for AO shift-invert solve")
    p.add_argument("--num-band", type=int, help="Number of near-E_F bands for AO shift-invert solve")
    p.add_argument("--category", type=str, help="System category (moire_flat_band / dilute_defect / metal)")
    p.add_argument("--dim", choices=("2d", "3d"), help="Dimensionality")
    p.add_argument("--crystal", choices=("hex2d", "cubic3d"), help="High-symmetry path template")
    p.add_argument("--tasks", type=str, help="Comma-separated tasks, e.g. T1,T2 or T1,T3")
    p.add_argument("--dos-kmesh", type=str, help="DOS k-mesh for T2, e.g. 120,120,1")
    p.add_argument("--build-kmesh", type=str, help="Build k-mesh, e.g. 6,6,1")
    p.add_argument("--n-path", type=int, default=200, help="Number of k-points for T1 band path (default: 200)")
    p.add_argument("--n-ao-k", type=int, default=3, help="Number of general non-TRIM k-points for AO timing (default: 3)")
    p.add_argument("--batch-size", type=int, default=512, help="Wannier evaluation k-batch size (default: 512)")
    p.add_argument("--threads", type=int, default=4, help="Threads per step (default: 4, matching AutoWannier PBS convention)")
    p.add_argument("--ao-timeout", type=int, default=7200, help="AO benchmark timeout seconds (default: 7200)")
    p.add_argument("--skip-ao", action="store_true", help="Skip AO solve benchmark")
    p.add_argument("--ao-json", type=str, help="Load precomputed AO benchmark JSON instead of re-running AO")
    p.add_argument("--skip-wannier", action="store_true", help="Skip Wannier interpolation benchmarks")
    p.add_argument("--cold-build", action="store_true", help="Run a true cold-start AutoWannier build (empty cache)")
    p.add_argument("--config", type=str, help="Config TOML path for --cold-build")
    p.add_argument("--cold-build-dir", type=str, help="Scratch directory for --cold-build")
    p.add_argument("--out", type=str, help="Output JSON path")

    p.add_argument("--aggregate", type=str, help="Directory of per-system perf_bench JSONs to aggregate")
    p.add_argument("--out-md", type=str, help="Output Markdown table path (with --aggregate)")
    p.add_argument("--no-pbs-query", action="store_true", help="Skip qstat -xf lookup during --aggregate")

    p.add_argument("--_internal-wannier-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-task", type=str, help=argparse.SUPPRESS)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args._internal_wannier_worker:
        return _internal_wannier_worker(args)

    if args.list_systems:
        for k, v in REPRESENTATIVE_SYSTEMS.items():
            print(f"{k:16s} | {v['category']:16s} | tasks={','.join(v['tasks']):6s} | ao={v['ao_dir']}")
        return 0

    if args.aggregate:
        out_j = Path(args.out) if args.out else Path(args.aggregate) / "perf_bench_summary.json"
        out_m = Path(args.out_md) if args.out_md else None
        summary = aggregate_results(Path(args.aggregate), out_j, out_m, query_pbs=not args.no_pbs_query)
        print(f"Aggregated {summary['n_systems']} systems -> {out_j}")
        return 0

    if not args.system and not args.ao_dir:
        parser.error("Specify --system, --ao-dir, --aggregate, or --list-systems")

    res = benchmark_system(args)
    if not args.out:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(f"[bench_perf] Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
