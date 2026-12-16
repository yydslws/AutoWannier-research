"""Shared evaluation & benchmark domain rules (single source of truth).

Consolidates speedup / break-even k-point formulas and VASP4/5 POSCAR atom
counting shared between tools/eval_offgrid.py, tools/update_results_csv.py,
and tools/bench_perf.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

DEFAULT_SPEEDUP_NK = 200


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


def compute_speed_metrics(
    ao_time_per_k_s: Optional[float],
    build_time_s: Optional[float],
    interp_time_per_k_s: Optional[float],
    speedup_nk: int = DEFAULT_SPEEDUP_NK,
) -> Dict[str, Optional[float]]:
    """Compute rounded T1 (N_k = speedup_nk) speedup_post, speedup_total, and nk_breakeven."""
    t_ao_tot = (speedup_nk * ao_time_per_k_s) if (ao_time_per_k_s is not None and ao_time_per_k_s > 0) else None
    t_w_tot = (speedup_nk * interp_time_per_k_s) if (interp_time_per_k_s is not None and interp_time_per_k_s > 0) else None
    raw = compute_task_speedups(
        t_ao_total_s=t_ao_tot,
        t_w_total_s=t_w_tot,
        t_build_s=build_time_s,
        t_ao_per_k_s=ao_time_per_k_s,
        t_w_per_k_s=interp_time_per_k_s,
    )
    return {
        "speedup_post": round(raw["speedup_post"], 2) if raw["speedup_post"] is not None else None,
        "speedup_total": round(raw["speedup_total"], 2) if raw["speedup_total"] is not None else None,
        "nk_breakeven": round(raw["nk_breakeven"], 2) if raw["nk_breakeven"] is not None else None,
    }


def count_atoms_from_poscar(ao_dir: Optional[Path]) -> Optional[int]:
    """Read total atom count from VASP4/5 DeepH-pack POSCAR."""
    if ao_dir is None:
        return None
    poscar = Path(ao_dir) / "POSCAR"
    if not poscar.is_file():
        return None
    lines = [ln.strip() for ln in poscar.read_text(encoding="utf-8", errors="replace").splitlines()]
    if len(lines) < 7:
        return None
    for idx in (6, 5):
        toks = lines[idx].split()
        if toks and all(t.isdigit() for t in toks):
            return sum(int(t) for t in toks)
    return None
