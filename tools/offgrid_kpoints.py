"""Wannier90 hr.dat evaluation wrappers and strictly off-grid k-point generation/filtering."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from physics.wannier_io import eval_hr_bloch, read_wannier_hr

DEFAULT_SEED = 20261215

def load_hr_dat(hr_path: Path) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Load wannier90_hr.dat via physics.wannier_io.read_wannier_hr."""
    nw, r_int, deg_arr, H = read_wannier_hr(hr_path)
    return nw, r_int.astype(np.float64), deg_arr, H


def eval_wannier_bands(
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    kpts: np.ndarray,
) -> np.ndarray:
    """Evaluate sorted Hermitian Wannier eigenvalues (nk, nw) via physics.wannier_io."""
    return eval_hr_bloch(R, deg, H, kpts, return_vectors=False)  # type: ignore[return-value]


def benchmark_wannier_interp(
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    kpts: np.ndarray,
    min_bench_k: int = 200,
) -> float:
    """Measure average Wannier Fourier interpolation + diagonalization time per k-point (seconds)."""
    kpts = np.atleast_2d(np.asarray(kpts, dtype=np.float64))
    if len(kpts) == 0:
        kpts = np.array([[0.137, 0.291, 0.0]], dtype=np.float64)
    reps = max(1, math.ceil(min_bench_k / len(kpts)))
    bench_k = np.tile(kpts, (reps, 1))
    _ = eval_wannier_bands(R, deg, H, kpts[: min(4, len(kpts))])
    t0 = time.perf_counter()
    _ = eval_wannier_bands(R, deg, H, bench_k)
    dt = time.perf_counter() - t0
    return float(dt / len(bench_k))


# ---------------------------------------------------------------------------
# Off-grid k-point validation & generation
# ---------------------------------------------------------------------------

def normalize_kmesh(kmesh: Sequence[int]) -> Tuple[int, int, int]:
    if len(kmesh) != 3:
        raise ValueError(f"kmesh must have 3 positive integers, got {kmesh}")
    t = tuple(int(x) for x in kmesh)
    if any(x <= 0 for x in t):
        raise ValueError(f"kmesh entries must be positive, got {kmesh}")
    return t  # type: ignore[return-value]


def periodic_k_distance(k1: np.ndarray, k2: np.ndarray) -> float:
    """Euclidean distance between two fractional k-points modulo 1."""
    d = (np.asarray(k1, dtype=np.float64) - np.asarray(k2, dtype=np.float64) + 0.5) % 1.0 - 0.5
    return float(np.linalg.norm(d))


def is_on_kmesh(k: Sequence[float], kmesh: Sequence[int], tol: float = 1e-6) -> bool:
    """Return True iff k lies on the Gamma-centered kmesh (mod 1) along all 3 axes."""
    m = normalize_kmesh(kmesh)
    kv = np.asarray(k, dtype=np.float64)
    for a in range(3):
        val = kv[a] * m[a]
        if abs(val - round(val)) > tol:
            return False
    return True


def is_excluded_kpoint(
    k: Sequence[float],
    exclude_kpts: Optional[np.ndarray],
    tol: float = 1e-5,
    check_trs: bool = True,
) -> bool:
    """Return True iff k matches any point in exclude_kpts (mod 1, optionally with TRS k ~ -k)."""
    if exclude_kpts is None or len(exclude_kpts) == 0:
        return False
    kv = np.asarray(k, dtype=np.float64)
    for ek in exclude_kpts:
        if periodic_k_distance(kv, ek) <= tol:
            return True
        if check_trs and periodic_k_distance(kv, -ek) <= tol:
            return True
    return False


def _halton_value(index: int, base: int) -> float:
    """1-based Van der Corput / Halton radical inverse in [0, 1)."""
    f = 1.0
    r = 0.0
    i = int(index)
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def generate_offgrid_kpoints(
    kmesh: Sequence[int],
    n_k: int = 12,
    exclude_kpts: Optional[np.ndarray] = None,
    mode: str = "random",
    seed: int = DEFAULT_SEED,
    mesh_tol: float = 1e-3,
    exclude_tol: float = 1e-5,
    min_pair_dist: float = 1e-3,
    check_trs: bool = True,
) -> np.ndarray:
    """Generate deterministic off-grid fractional k-points strictly disjoint from
    the construction k-mesh and all excluded (selection/path) k-points."""
    if n_k <= 0:
        raise ValueError(f"n_k must be positive, got {n_k}")
    if mode not in ("random", "halton"):
        raise ValueError(f"Unsupported kmode {mode!r}; expected 'random' or 'halton'")
    m = normalize_kmesh(kmesh)
    active = [a for a in range(3) if m[a] > 1]
    if not active:
        active = [0, 1, 2]

    excl = None if exclude_kpts is None or len(exclude_kpts) == 0 else np.atleast_2d(np.asarray(exclude_kpts, dtype=np.float64))
    rng = np.random.default_rng(seed)
    halton_bases = [2, 3, 5]
    halton_shift = rng.random(3)

    accepted: List[np.ndarray] = []
    max_attempts = max(20000, n_k * 500)
    halton_idx = 1

    for attempt in range(max_attempts):
        if len(accepted) >= n_k:
            break
        k = np.zeros(3, dtype=np.float64)
        if mode == "random":
            for a in active:
                k[a] = float(rng.random())
        else:
            for d_i, a in enumerate(active):
                k[a] = (_halton_value(halton_idx, halton_bases[d_i]) + halton_shift[d_i]) % 1.0
            halton_idx += 1

        if is_on_kmesh(k, m, tol=max(mesh_tol, 1e-6)):
            continue
        if is_excluded_kpoint(k, excl, tol=exclude_tol, check_trs=check_trs):
            continue
        cur_pair_tol = min_pair_dist if attempt < max_attempts // 2 else 1e-5
        if any(
            periodic_k_distance(k, prev) < cur_pair_tol
            or (check_trs and periodic_k_distance(k, -prev) < cur_pair_tol)
            for prev in accepted
        ):
            continue
        accepted.append(k)

    if len(accepted) < n_k:
        raise RuntimeError(f"Could only generate {len(accepted)}/{n_k} off-grid k-points")
    return np.asarray(accepted, dtype=np.float64)


def filter_offgrid_kpoints(
    kpts: np.ndarray,
    kmesh: Sequence[int],
    exclude_kpts: Optional[np.ndarray] = None,
    mesh_tol: float = 1e-6,
    exclude_tol: float = 1e-5,
    dup_tol: float = 1e-6,
    check_trs: bool = True,
    strict: bool = False,
) -> Tuple[List[int], Dict[str, Any]]:
    """Filter candidate k-points to strictly off-grid, non-selection, unique points."""
    kpts = np.atleast_2d(np.asarray(kpts, dtype=np.float64))
    m = normalize_kmesh(kmesh)
    excl = None if exclude_kpts is None or len(exclude_kpts) == 0 else np.atleast_2d(np.asarray(exclude_kpts, dtype=np.float64))

    kept_idx: List[int] = []
    kept_ks: List[np.ndarray] = []
    n_mesh = 0
    n_sel = 0
    n_dup = 0
    violations: List[str] = []

    for i, k in enumerate(kpts):
        if is_on_kmesh(k, m, tol=mesh_tol):
            n_mesh += 1
            violations.append(f"idx={i} k={np.round(k, 6).tolist()} lies on build kmesh {m}")
            continue
        if is_excluded_kpoint(k, excl, tol=exclude_tol, check_trs=check_trs):
            n_sel += 1
            violations.append(f"idx={i} k={np.round(k, 6).tolist()} overlaps excluded selection k-points")
            continue
        if any(periodic_k_distance(k, prev) <= dup_tol for prev in kept_ks):
            n_dup += 1
            continue
        kept_idx.append(i)
        kept_ks.append(k)

    if strict and violations:
        raise ValueError(
            f"Strict off-grid validation failed ({len(violations)} violation(s)): "
            + "; ".join(violations[:5])
        )

    audit = {
        "build_kmesh": list(m),
        "n_input_k": int(len(kpts)),
        "n_excluded_build_mesh": int(n_mesh),
        "n_excluded_selection": int(n_sel),
        "n_excluded_duplicate": int(n_dup),
        "n_offgrid_k": int(len(kept_idx)),
        "n_selection_excluded_pool": int(0 if excl is None else len(excl)),
        "check_trs_exclusion": bool(check_trs),
        "zero_mesh_overlap_verified": True,
        "zero_selection_overlap_verified": True,
    }
    return kept_idx, audit


# ---------------------------------------------------------------------------
# Order-preserving 1-to-1 band matching & scoring (NO global shift, E_F = 0)
# ---------------------------------------------------------------------------
