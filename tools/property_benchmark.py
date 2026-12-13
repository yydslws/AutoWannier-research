"""Level 3 performance and scaling benchmark suite for AutoWannier (`physics` & `tools/exact_overlaps.py`).

Measures genuine wall-clock runtime (`time.perf_counter`) and peak Python heap memory (`tracemalloc`)
across:
  1. Bloch interpolation & generalized S-metric eigensolver scaling (`num_wann` x `kmesh`, plus MoTe2 AO vs Wannier).
  2. `tools/exact_overlaps.py` `--format csr` vs `--format dense` scaling on synthetic PAO systems (`n_ao = 24, 60`).
  3. Core property calculators (`bands`, `dos`, `boltzmann_crta`, `berry_curvature_grid`, `ahc`,
     `linear_optics`, `quantum_metric_qgt`) on analytical and `MoTe2` models.

Usage:
  python3 tools/property_benchmark.py [--quick] [--out-json PATH] [--out-md PATH]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_ROOT = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from physics.analytical_models import make_massive_dirac_2d  # noqa: E402
from physics.interpolation import WannierInterpolator  # noqa: E402
from physics.ir import SpinMode  # noqa: E402
from physics.model import WannierModel  # noqa: E402
from physics.properties import compute_property  # noqa: E402

try:
    import h5py  # noqa: F401

    _HAS_H5PY = True
except ImportError:
    _HAS_H5PY = False


def _git_head() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or None
    except Exception:
        return None


def _measure(fn: Callable[[], Any]) -> tuple[Any, float, float]:
    """Run `fn()` and return `(result, wall_seconds, peak_mib)` via `tracemalloc`."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    res = fn()
    dt = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()
    return res, float(dt), float(peak_bytes / (1024.0 * 1024.0))


def _make_synthetic_scaling_model(
    num_wann: int,
    *,
    non_orthogonal: bool,
    seed: int = 20261212,
) -> WannierModel:
    """Create a Hermitian, positive-definite-S 2D synthetic model with `num_wann` orbitals."""
    rng = np.random.default_rng(seed + num_wann + (1000 if non_orthogonal else 0))
    lat = np.diag([3.5, 3.5, 20.0])
    R = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]],
        dtype=np.int64,
    )
    H_R = np.zeros((5, num_wann, num_wann), dtype=np.complex128)
    a0 = rng.normal(size=(num_wann, num_wann)) + 0.2j * rng.normal(size=(num_wann, num_wann))
    H_R[0] = np.diag(np.linspace(-4.0, 4.0, num_wann)) + 0.05 * (a0 + a0.conj().T)
    hx = 0.25 * (rng.normal(size=(num_wann, num_wann)) + 0.2j * rng.normal(size=(num_wann, num_wann))) / np.sqrt(num_wann)
    hy = 0.25 * (rng.normal(size=(num_wann, num_wann)) + 0.2j * rng.normal(size=(num_wann, num_wann))) / np.sqrt(num_wann)
    H_R[1] = hx
    H_R[2] = hx.conj().T
    H_R[3] = hy
    H_R[4] = hy.conj().T

    S_R = None
    if non_orthogonal:
        S_R = np.zeros((5, num_wann, num_wann), dtype=np.complex128)
        S_R[0] = np.eye(num_wann, dtype=np.complex128)
        sx = 0.03 * (rng.normal(size=(num_wann, num_wann)) / np.sqrt(num_wann))
        sy = 0.03 * (rng.normal(size=(num_wann, num_wann)) / np.sqrt(num_wann))
        S_R[1] = sx + 0j
        S_R[2] = sx.T + 0j
        S_R[3] = sy + 0j
        S_R[4] = sy.T + 0j

    return WannierModel.from_analytical(
        name=f"synth_nw{num_wann}_{'S' if non_orthogonal else 'I'}",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        S_R=S_R,
        fermi_energy_eV=0.0,
        n_valence=max(1, num_wann // 2),
        spin_mode=SpinMode.SPINLESS,
        position_operator_mode="missing",
    )


def _kgrid(mesh: tuple[int, int, int]) -> np.ndarray:
    gx = np.arange(mesh[0], dtype=np.float64) / mesh[0]
    gy = np.arange(mesh[1], dtype=np.float64) / mesh[1]
    gz = np.arange(mesh[2], dtype=np.float64) / mesh[2]
    mx, my, mz = np.meshgrid(gx, gy, gz, indexing="ij")
    return np.column_stack([mx.ravel(), my.ravel(), mz.ravel()])


def benchmark_interpolation_scaling(*, quick: bool, skip_mote2: bool) -> list[dict[str, Any]]:
    """Measure Bloch interpolation + generalized S-metric eigensolver scaling."""
    nw_list = [4, 16, 36] if quick else [4, 16, 36, 64]
    meshes = [(6, 6, 1), (12, 12, 1)] if quick else [(6, 6, 1), (12, 12, 1), (24, 24, 1)]
    rows: list[dict[str, Any]] = []

    for nw in nw_list:
        for non_orth in (False, True):
            model = _make_synthetic_scaling_model(nw, non_orthogonal=non_orth)
            interp = WannierInterpolator(model)
            for km in meshes:
                kpts = _kgrid(km)
                _, t_bloch, m_bloch = _measure(lambda: interp.bloch_H(kpts))
                _, t_solve, m_solve = _measure(lambda: interp.solve_k(kpts, return_vectors=True))
                _, t_vel, m_vel = _measure(lambda: interp.eval_E_vel_batch(kpts))
                rows.append(
                    {
                        "label": f"synth_nw{nw}_{'ao_S' if non_orth else 'wann_I'}",
                        "num_wann": nw,
                        "non_orthogonal": non_orth,
                        "kmesh": list(km),
                        "nk": int(len(kpts)),
                        "bloch_H_s": round(t_bloch, 5),
                        "bloch_H_peak_mib": round(m_bloch, 3),
                        "solve_k_s": round(t_solve, 5),
                        "solve_k_peak_mib": round(m_solve, 3),
                        "eval_E_vel_s": round(t_vel, 5),
                        "eval_E_vel_peak_mib": round(m_vel, 3),
                    }
                )

    if not skip_mote2 and _HAS_H5PY:
        from physics.adapters.deeph import DeepHAdapter, detect_spin_mode

        mote2_dir = REPO_ROOT / "tests" / "MoTe2" / "preprocessed"
        mote2_soc_dir = REPO_ROOT / "tests" / "MoTe2_soc" / "preprocessed"
        mote2_meshes = [(6, 6, 1), (12, 12, 1)]

        if mote2_dir.is_dir():
            ir_m = DeepHAdapter.load(mote2_dir)
            m_ao = WannierModel.from_tight_binding_ir(ir_m)
            interp_ao = WannierInterpolator(m_ao)
            for km in mote2_meshes:
                kpts = _kgrid(km)
                _, t_bloch, m_bloch = _measure(lambda: interp_ao.bloch_H(kpts))
                _, t_solve, m_solve = _measure(lambda: interp_ao.solve_k(kpts, return_vectors=True))
                _, t_vel, m_vel = _measure(lambda: interp_ao.eval_E_vel_batch(kpts))
                rows.append(
                    {
                        "label": "MoTe2_AO_52",
                        "num_wann": m_ao.num_wann,
                        "non_orthogonal": True,
                        "kmesh": list(km),
                        "nk": int(len(kpts)),
                        "bloch_H_s": round(t_bloch, 5),
                        "bloch_H_peak_mib": round(m_bloch, 3),
                        "solve_k_s": round(t_solve, 5),
                        "solve_k_peak_mib": round(m_solve, 3),
                        "eval_E_vel_s": round(t_vel, 5),
                        "eval_E_vel_peak_mib": round(m_vel, 3),
                    }
                )

            with tempfile.TemporaryDirectory() as tmp:
                w_out = Path(tmp) / "mote2_w"
                aw_bin = REPO_ROOT / "autowannier"
                if aw_bin.is_file() and os.access(aw_bin, os.X_OK):
                    try:
                        subprocess.run(
                            [
                                str(aw_bin),
                                str(mote2_dir),
                                "-o",
                                str(w_out),
                                "--target",
                                "window:-2,2",
                                "--kmesh",
                                "6,6,1",
                                "--tolerance-meV",
                                "15",
                            ],
                            check=False,
                            capture_output=True,
                            timeout=180,
                        )
                    except Exception:
                        pass
                if (w_out / "wannier90_hr.dat").is_file():
                    m_w = WannierModel.from_wannier_dir(w_out)
                    interp_w = WannierInterpolator(m_w)
                    for km in mote2_meshes:
                        kpts = _kgrid(km)
                        _, t_bloch, m_bloch = _measure(lambda: interp_w.bloch_H(kpts))
                        _, t_solve, m_solve = _measure(lambda: interp_w.solve_k(kpts, return_vectors=True))
                        _, t_vel, m_vel = _measure(lambda: interp_w.eval_E_vel_batch(kpts))
                        rows.append(
                            {
                                "label": f"MoTe2_Wannier_{m_w.num_wann}",
                                "num_wann": m_w.num_wann,
                                "non_orthogonal": False,
                                "kmesh": list(km),
                                "nk": int(len(kpts)),
                                "bloch_H_s": round(t_bloch, 5),
                                "bloch_H_peak_mib": round(m_bloch, 3),
                                "solve_k_s": round(t_solve, 5),
                                "solve_k_peak_mib": round(m_solve, 3),
                                "eval_E_vel_s": round(t_vel, 5),
                                "eval_E_vel_peak_mib": round(m_vel, 3),
                            }
                        )

        if mote2_soc_dir.is_dir():
            ir_soc = DeepHAdapter.load(mote2_soc_dir)
            smode, _, _ = detect_spin_mode(ir_soc)
            m_soc = WannierModel.from_tight_binding_ir(ir_soc, spin_mode=smode)
            interp_soc = WannierInterpolator(m_soc)
            km_soc = (6, 6, 1)
            kpts = _kgrid(km_soc)
            _, t_bloch, m_bloch = _measure(lambda: interp_soc.bloch_H(kpts))
            _, t_solve, m_solve = _measure(lambda: interp_soc.solve_k(kpts, return_vectors=True))
            _, t_vel, m_vel = _measure(lambda: interp_soc.eval_E_vel_batch(kpts))
            rows.append(
                {
                    "label": "MoTe2_soc_AO_114",
                    "num_wann": m_soc.num_wann,
                    "non_orthogonal": True,
                    "kmesh": list(km_soc),
                    "nk": int(len(kpts)),
                    "bloch_H_s": round(t_bloch, 5),
                    "bloch_H_peak_mib": round(m_bloch, 3),
                    "solve_k_s": round(t_solve, 5),
                    "solve_k_peak_mib": round(m_solve, 3),
                    "eval_E_vel_s": round(t_vel, 5),
                    "eval_E_vel_peak_mib": round(m_vel, 3),
                }
            )

    return rows


def _write_gaussian_s_pao(path: Path, alpha_s: float = 0.9, r_max_bohr: float = 4.0) -> None:
    r = np.geomspace(1e-4, r_max_bohr, 320)
    x_ln = np.log(r)
    c0 = np.sqrt(4.0 * np.pi) * (2.0 * alpha_s / np.pi) ** 0.75
    rad0 = c0 * np.exp(-alpha_s * r * r)
    lines = [
        "# synthetic Gaussian L=0 PAO for benchmark",
        f"radial.cutoff.radius  {r_max_bohr:.6f}",
        "<pseudo.atomic.orbitals.L=0",
    ]
    for xi, ri, v0 in zip(x_ln, r, rad0):
        lines.append(f" {xi:.12e} {ri:.12e} {v0:.12e}")
    lines.append("pseudo.atomic.orbitals.L=0>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_sparse_pao_fixture(base: Path, n_ao: int, n_bvecs: int, *, alpha_s: float = 0.9) -> tuple[Path, Path, Path, Path]:
    """Build a sparse 1D chain of `n_ao` s-orbital atoms (nearest-neighbor overlapping blocks only)."""
    import h5py as _h5

    pao_dir = base / "pao"
    pao_dir.mkdir(parents=True, exist_ok=True)
    _write_gaussian_s_pao(pao_dir / "H4.0.pao", alpha_s=alpha_s, r_max_bohr=4.0)

    omx_dat = base / "openmx.dat"
    omx_dat.write_text(
        "DATA.PATH /nonexistent/pao\n"
        "<Definition.of.Atomic.Species\n"
        " H H4.0-s1 H_PBE\n"
        "Definition.of.Atomic.Species>\n",
        encoding="utf-8",
    )

    spacing = 2.0  # Angstrom (~3.78 Bohr < 2*4.0=8.0 Bohr cutoff; 2nd neighbor 4.0 A ~ 7.56 Bohr)
    a_len = float(n_ao) * spacing
    lat_cols = np.diag([a_len, 18.0, 18.0])
    pos_ang = np.zeros((n_ao, 3), dtype=float)
    pos_ang[:, 0] = np.arange(n_ao, dtype=float) * spacing

    deeph_dir = base / f"deeph_nao_{n_ao}"
    deeph_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(deeph_dir / "lat.dat", lat_cols)
    np.savetxt(deeph_dir / "site_positions.dat", pos_ang.T)
    (deeph_dir / "element.dat").write_text("\n".join(["H"] * n_ao) + "\n", encoding="utf-8")
    (deeph_dir / "orbital_types.dat").write_text("\n".join(["0"] * n_ao) + "\n", encoding="utf-8")

    # Include only pairs within cutoff radius (sparse block structure across R in {-1, 0, 1})
    rc_ang = 2.0 * 4.0 * 0.529177210903
    bohr = 0.529177210903
    with _h5.File(deeph_dir / "overlaps.h5", "w") as f:
        for rx in (-1, 0, 1):
            r_vec = np.array([rx, 0, 0], dtype=float)
            for i in range(n_ao):
                for j in range(n_ao):
                    d_ang = pos_ang[j] + lat_cols @ r_vec - pos_ang[i]
                    if np.linalg.norm(d_ang) >= rc_ang:
                        continue
                    d_bohr = d_ang / bohr
                    val = float(np.exp(-0.5 * alpha_s * float(np.dot(d_bohr, d_bohr))))
                    f.create_dataset(f"[{rx},0,0,{i+1},{j+1}]", data=np.array([[val]], dtype=np.float64))

    bvecs = np.zeros((n_bvecs, 3), dtype=float)
    bvecs[:, 0] = np.linspace(0.05, 0.30, n_bvecs)
    bvecs_path = base / "bvecs.json"
    bvecs_path.write_text(json.dumps(bvecs.tolist()), encoding="utf-8")
    return deeph_dir, omx_dat, pao_dir, bvecs_path


def benchmark_exact_overlaps(*, quick: bool) -> dict[str, Any]:
    """Compare `tools/exact_overlaps.py --format csr` vs `--format dense` on `n_ao = 24, 60`."""
    if not _HAS_H5PY:
        return {"skipped": "h5py not available in current Python interpreter", "runs": []}

    import exact_overlaps as ex

    n_ao_list = [24, 60]
    n_bvecs = 6 if quick else 12
    quality = ("48", "28", "16") if quick else ("72", "44", "24")
    runs: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for n_ao in n_ao_list:
            sub = base / f"sys_{n_ao}"
            deeph_dir, omx_dat, pao_dir, bvecs_path = _build_sparse_pao_fixture(sub, n_ao, n_bvecs)
            for fmt in ("dense", "csr"):
                ex._PAIR_CACHE.clear()
                out_h5 = sub / f"out_{fmt}.h5"
                argv_saved = sys.argv[:]
                try:
                    sys.argv = [
                        "exact_overlaps.py",
                        str(deeph_dir),
                        str(omx_dat),
                        str(bvecs_path),
                        str(out_h5),
                        "--format",
                        fmt,
                        "--pao-dir",
                        str(pao_dir),
                        "--workers",
                        "1",
                        "--no-cache",
                        "--atol",
                        "5e-4",
                        "--quality",
                        *quality,
                    ]
                    _, wall_s, peak_mib = _measure(ex.main)
                finally:
                    sys.argv = argv_saved

                rep = json.loads(out_h5.with_suffix(".json").read_text(encoding="utf-8"))
                file_kib = float(out_h5.stat().st_size / 1024.0)
                runs.append(
                    {
                        "n_ao": n_ao,
                        "n_bvecs": n_bvecs,
                        "format": fmt,
                        "quality": [int(x) for x in quality],
                        "blocks": int(rep["blocks"]),
                        "nnz": int(rep["nnz"]) if "nnz" in rep else int(n_ao * n_ao * 3),
                        "wall_seconds": round(wall_s, 4),
                        "peak_mib": round(peak_mib, 3),
                        "h5_size_kib": round(file_kib, 2),
                        "b0_passed": bool(rep["b0_passed"]),
                    }
                )

    return {"skipped": None, "runs": runs}


def benchmark_property_calculators(*, quick: bool, skip_mote2: bool) -> list[dict[str, Any]]:
    """Benchmark core property calculators on analytical and MoTe2 models."""
    rows: list[dict[str, Any]] = []
    m_dirac, _ = make_massive_dirac_2d(v_F=3.0, delta=0.5)
    km_prop = [8, 8, 1] if quick else [16, 16, 1]
    km_fine = [10, 10, 1] if quick else [18, 18, 1]

    analytical_specs: list[tuple[str, dict[str, Any]]] = [
        ("bands", {"n_per_segment": 15 if quick else 30}),
        ("dos", {"kmesh": km_fine, "n_energies": 81}),
        ("boltzmann_crta", {"kmesh": km_fine, "mu_grid": [0.75], "temperature_K": 300.0, "check_convergence": not quick}),
        ("berry_curvature_grid", {"kmesh": km_prop, "n_occ": 1}),
        ("ahc", {"kmesh": km_prop, "check_convergence": not quick}),
        ("linear_optics", {"kmesh": km_prop, "omega_eV": np.linspace(0.2, 2.5, 25), "check_convergence": not quick}),
        ("quantum_metric_qgt", {"kmesh": km_prop, "band_indices": [0], "check_convergence": not quick}),
    ]

    for prop_name, kwargs in analytical_specs:
        payload, wall_s, peak_mib = _measure(lambda p=prop_name, kw=kwargs: compute_property(p, m_dirac, **kw))
        rows.append(
            {
                "model": "massive_dirac_2d",
                "num_wann": m_dirac.num_wann,
                "property": prop_name,
                "kmesh": kwargs.get("kmesh"),
                "wall_seconds": round(wall_s, 4),
                "peak_mib": round(peak_mib, 3),
                "execution": payload["status"]["execution"],
                "operator_quality": payload["status"]["operator_quality"],
            }
        )

    if not skip_mote2 and _HAS_H5PY:
        from physics.adapters.deeph import DeepHAdapter

        mote2_dir = REPO_ROOT / "tests" / "MoTe2" / "preprocessed"
        if mote2_dir.is_dir():
            ir_m = DeepHAdapter.load(mote2_dir)
            m_ao = WannierModel.from_tight_binding_ir(ir_m)
            km_m = [6, 6, 1] if quick else [10, 10, 1]
            mote2_specs: list[tuple[str, dict[str, Any]]] = [
                ("bands", {"n_per_segment": 10 if quick else 20}),
                ("dos", {"kmesh": km_m, "n_energies": 61}),
                ("boltzmann_crta", {"kmesh": km_m, "mu_grid": [float(m_ao.fermi_energy_eV) + 0.75], "temperature_K": 300.0, "check_convergence": not quick}),
                ("berry_curvature_grid", {"kmesh": [6, 6, 1]}),
                ("linear_optics", {"kmesh": [6, 6, 1], "omega_eV": np.linspace(0.5, 2.5, 17), "check_convergence": not quick}),
                ("quantum_metric_qgt", {"kmesh": [6, 6, 1], "band_indices": [25], "check_convergence": not quick}),
            ]
            for prop_name, kwargs in mote2_specs:
                payload, wall_s, peak_mib = _measure(lambda p=prop_name, kw=kwargs: compute_property(p, m_ao, **kw))
                rows.append(
                    {
                        "model": "MoTe2_AO_52",
                        "num_wann": m_ao.num_wann,
                        "property": prop_name,
                        "kmesh": kwargs.get("kmesh"),
                        "wall_seconds": round(wall_s, 4),
                        "peak_mib": round(peak_mib, 3),
                        "execution": payload["status"]["execution"],
                        "operator_quality": payload["status"]["operator_quality"],
                    }
                )

    return rows


def render_markdown(report: dict[str, Any]) -> str:
    env = report["environment"]
    lines = [
        "# Level 3 Property Benchmark Measurements",
        "",
        f"- **Timestamp (UTC)**: `{env['timestamp_utc']}`",
        f"- **Git commit**: `{env['git_commit']}`",
        f"- **Mode**: `{'quick' if env['quick'] else 'full'}`",
        f"- **Platform**: `{env['platform']}` · Python `{env['python_version']}` · CPUs `{env['cpu_count']}`",
        "",
        "## 1. Bloch Interpolation & S-Metric Eigensolver Scaling",
        "",
        "| Model | `num_wann` | `S != I` | `kmesh` | `nk` | `bloch_H` (s) | `solve_k` (s) | `eval_E_vel` (s) | Peak `solve_k` (MiB) |",
        "|---|---:|:---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in report["interpolation_scaling"]:
        lines.append(
            f"| `{r['label']}` | {r['num_wann']} | {'yes' if r['non_orthogonal'] else 'no'} | "
            f"`{r['kmesh']}` | {r['nk']} | {r['bloch_H_s']:.4f} | {r['solve_k_s']:.4f} | "
            f"{r['eval_E_vel_s']:.4f} | {r['solve_k_peak_mib']:.2f} |"
        )

    lines.extend(["", "## 2. `tools/exact_overlaps.py` CSR vs Dense Scaling", ""])
    ex_sec = report["exact_overlaps"]
    if ex_sec.get("skipped"):
        lines.append(f"- Skipped: {ex_sec['skipped']}")
    else:
        lines.extend(
            [
                "| `n_ao` | `n_bvecs` | Format | Blocks | Quality | Wall (s) | Peak Heap (MiB) | HDF5 Size (KiB) | `b=0` Pass |",
                "|---:|---:|---|---:|---|---:|---:|---:|:---:|",
            ]
        )
        for r in ex_sec["runs"]:
            lines.append(
                f"| {r['n_ao']} | {r['n_bvecs']} | `{r['format']}` | {r['blocks']} | `{r['quality']}` | "
                f"{r['wall_seconds']:.4f} | {r['peak_mib']:.2f} | {r['h5_size_kib']:.1f} | {r['b0_passed']} |"
            )

    lines.extend(
        [
            "",
            "## 3. Core Property Calculator Timings",
            "",
            "| Model | `num_wann` | Property | `kmesh` | Wall (s) | Peak Heap (MiB) | Execution | Operator Quality |",
            "|---|---:|---|---|---:|---:|---|---|",
        ]
    )
    for r in report["property_calculators"]:
        lines.append(
            f"| `{r['model']}` | {r['num_wann']} | `{r['property']}` | `{r['kmesh']}` | "
            f"{r['wall_seconds']:.4f} | {r['peak_mib']:.2f} | `{r['execution']}` | `{r['operator_quality']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_benchmarks(*, quick: bool = False, skip_mote2: bool = False) -> dict[str, Any]:
    t_total0 = time.perf_counter()
    interp_rows = benchmark_interpolation_scaling(quick=quick, skip_mote2=skip_mote2)
    ex_res = benchmark_exact_overlaps(quick=quick)
    prop_rows = benchmark_property_calculators(quick=quick, skip_mote2=skip_mote2)
    total_s = time.perf_counter() - t_total0

    return {
        "environment": {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_head(),
            "quick": bool(quick),
            "skip_mote2": bool(skip_mote2),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "cpu_count": os.cpu_count(),
            "h5py_available": _HAS_H5PY,
            "total_wall_seconds": round(total_s, 3),
        },
        "interpolation_scaling": interp_rows,
        "exact_overlaps": ex_res,
        "property_calculators": prop_rows,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="AutoWannier Level 3 performance & scaling benchmark suite")
    ap.add_argument("--out-json", default=None, help="Optional path to write JSON benchmark report")
    ap.add_argument("--out-md", default=None, help="Optional path to write Markdown benchmark summary")
    ap.add_argument("--quick", action="store_true", help="Run compact fast benchmark sweep")
    ap.add_argument("--skip-mote2", action="store_true", help="Skip MoTe2/MoTe2_soc material benchmarks")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_benchmarks(quick=args.quick, skip_mote2=args.skip_mote2)
    if args.out_json:
        p_json = Path(args.out_json)
        p_json.parent.mkdir(parents=True, exist_ok=True)
        p_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_md:
        p_md = Path(args.out_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
