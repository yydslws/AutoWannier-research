#!/usr/bin/env python3
"""Reproducible HPC driver for large supercell / TBG / moire Wannierization (via Julia `./autowannier`),
band unfolding, flat-band analysis, QGT / form-factors, and compression-vs-accuracy sweeps (via `physics`).

Example (server):
  python3 scripts/server_run_large_supercell.py \
      --deeph-dir /path/to/TBG_deeph \
      --out-dir /path/to/out_tbg \
      --target-bands 4 \
      --kmesh 3,3,1 \
      --band-sweep 4,8,12

Example (local dry-run):
  python3 scripts/server_run_large_supercell.py \
      --deeph-dir /remote/tbg/preprocessed \
      --out-dir /tmp/tbg_out \
      --target-bands 4 \
      --kmesh 3,3,1 \
      --dry-run
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physics.adapters.deeph import DeepHAdapter  # noqa: E402
from physics.interpolation import generate_high_symmetry_kpath  # noqa: E402
from physics.model import WannierModel  # noqa: E402
from physics.properties import compute_property  # noqa: E402
from physics.properties.registry import json_sanitize  # noqa: E402


def _parse_int_list(raw: str, *, expected_len: Optional[int] = None, name: str = "list") -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if expected_len is not None and len(vals) != expected_len:
        raise ValueError(f"{name} must have {expected_len} comma-separated integers, got {raw!r}")
    if not vals:
        raise ValueError(f"{name} must not be empty")
    return vals


def _run_julia_build(
    deeph_dir: Path,
    out_dir: Path,
    *,
    num_wann: int,
    kmesh: list[int],
    backend: str,
    tolerance_meV: float,
    subspace_iters: int,
    output_policy: str,
    target_halfwidth_eV: Optional[float] = None,
    fermi_energy_eV: Optional[float] = None,
) -> tuple[int, dict[str, Any]]:
    """Invoke the canonical Julia `./autowannier` builder with an explicit TOML config."""
    aw_bin = REPO_ROOT / "autowannier"
    toml_lines = [
        f"num_wann = {int(num_wann)}",
        f"kmesh = [{kmesh[0]}, {kmesh[1]}, {kmesh[2]}]",
        f"tolerance_meV = {float(tolerance_meV)}",
        f"subspace_opt_iters = {int(subspace_iters)}",
        f'output_policy = "{output_policy}"',
    ]
    if target_halfwidth_eV is not None:
        toml_lines.append(f"target_halfwidth_eV = {float(target_halfwidth_eV)}")
    else:
        cnt = int(num_wann) if int(num_wann) % 2 == 0 else int(num_wann) + 1
        toml_lines.append(f"target_count = {cnt}")
    if fermi_energy_eV is not None:
        toml_lines.append(f"fermi_energy_eV = {float(fermi_energy_eV)}")

    with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(toml_lines) + "\n")
        cfg_path = Path(tf.name)

    try:
        cmd = [
            str(aw_bin),
            str(deeph_dir),
            "-o",
            str(out_dir),
            "--config",
            str(cfg_path),
            "--backend",
            backend,
            "--output-policy",
            output_policy,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        rep: dict[str, Any] = {}
        rep_path = out_dir / "report.json"
        if rep_path.is_file():
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
        elif proc.stderr.strip():
            rep = {"error": proc.stderr.strip()}
        return int(proc.returncode), rep
    finally:
        cfg_path.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Server-scale supercell / TBG / moire Wannierization (Julia) & quantum-geometry sweep driver",
    )
    ap.add_argument("--deeph-dir", required=True, help="Input DeepH v0/v1 supercell directory")
    ap.add_argument("--out-dir", required=True, help="Output directory for Wannier models and JSON/CSV reports")
    ap.add_argument("--target-bands", type=int, default=4, help="Target flat-band manifold size (default: 4)")
    ap.add_argument(
        "--target-halfwidth-eV",
        type=float,
        default=None,
        help="Optional halfwidth around Ef (eV); defaults to target_count when omitted",
    )
    ap.add_argument("--kmesh", default="3,3,1", help="Training k-mesh nx,ny,nz (default: 3,3,1)")
    ap.add_argument("--kmesh-qgt", default="9,9,1", help="Evaluation k-mesh for flat-band/QGT/form-factors (default: 9,9,1)")
    ap.add_argument("--band-sweep", default=None, help="Comma-separated Wannier band counts for compression sweep (e.g. 4,8,12)")
    ap.add_argument("--reference-dir", default=None, help="Optional pre-built reference Wannier directory for compression sweep")
    ap.add_argument(
        "--backend",
        choices=("auto", "dense_interior", "sparse_interior", "petsc_slepc"),
        default="auto",
        help="Julia eigensolver backend (default: auto)",
    )
    ap.add_argument(
        "--output-policy",
        choices=("minimal", "research", "debug"),
        default="research",
        help="Output retention policy passed to ./autowannier (default: research)",
    )
    ap.add_argument("--fermi-energy", type=float, default=None, help="Optional Fermi energy override (eV)")
    ap.add_argument("--tolerance-meV", type=float, default=2.0, help="Target band RMS tolerance in meV (default: 2.0)")
    ap.add_argument("--subspace-iters", type=int, default=300, help="Subspace optimization iterations (default: 300)")
    ap.add_argument("--unfold-supercell", default=None, help="Optional diagonal supercell repetition sx,sy,sz for band unfolding")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved plan and inspect inputs without heavy execution")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    deeph_dir = Path(args.deeph_dir)
    out_dir = Path(args.out_dir)
    kmesh = _parse_int_list(args.kmesh, expected_len=3, name="--kmesh")
    kmesh_qgt = _parse_int_list(args.kmesh_qgt, expected_len=3, name="--kmesh-qgt")
    target_bands = int(args.target_bands)
    if target_bands < 1:
        raise ValueError("--target-bands must be >= 1")

    sweep_counts = (
        _parse_int_list(args.band_sweep, name="--band-sweep")
        if args.band_sweep
        else [target_bands, max(target_bands + 4, 2 * target_bands)]
    )
    unfold_sc = (
        _parse_int_list(args.unfold_supercell, expected_len=3, name="--unfold-supercell")
        if args.unfold_supercell
        else None
    )

    plan: dict[str, Any] = {
        "builder": str(REPO_ROOT / "autowannier"),
        "deeph_dir": str(deeph_dir),
        "deeph_exists": deeph_dir.is_dir(),
        "out_dir": str(out_dir),
        "target_bands": target_bands,
        "kmesh": kmesh,
        "kmesh_qgt": kmesh_qgt,
        "backend": args.backend,
        "output_policy": args.output_policy,
        "tolerance_meV": float(args.tolerance_meV),
        "compression_sweep_num_wann": sweep_counts,
        "unfold_supercell": unfold_sc,
        "reference_dir": args.reference_dir,
        "dry_run": bool(args.dry_run),
    }

    if deeph_dir.is_dir():
        try:
            ir_preview = DeepHAdapter.load(deeph_dir)
            plan["input_summary"] = {
                "format": ir_preview.source_format,
                "n_ao": ir_preview.n_ao,
                "n_atoms": len(ir_preview.counts),
                "n_R": len(ir_preview.H_R),
                "spinful": ir_preview.spinful,
                "fermi_energy_eV": ir_preview.fermi_energy_eV,
            }
        except Exception as exc:
            plan["input_load_error"] = str(exc)

    if args.dry_run:
        print(json.dumps(json_sanitize(plan), indent=2))
        return 0

    if not deeph_dir.is_dir():
        sys.stderr.write(f"Error: --deeph-dir does not exist on this host: {deeph_dir}\n")
        return 4

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Primary flat-band Wannierization via Julia ./autowannier
    primary_dir = out_dir / f"wannier_nw{target_bands}"
    rc, rep = _run_julia_build(
        deeph_dir,
        primary_dir,
        num_wann=target_bands,
        kmesh=kmesh,
        backend=args.backend,
        tolerance_meV=float(args.tolerance_meV),
        subspace_iters=int(args.subspace_iters),
        output_policy=args.output_policy,
        target_halfwidth_eV=args.target_halfwidth_eV,
        fermi_energy_eV=args.fermi_energy,
    )
    if not (primary_dir / "wannier90_hr.dat").is_file():
        sys.stderr.write(f"Julia Wannier build failed with exit code {rc}: {rep.get('error') or rep.get('process', {}).get('reason')}\n")
        (out_dir / "supercell_report.json").write_text(json.dumps(json_sanitize(rep), indent=2), encoding="utf-8")
        return rc or 1

    w_primary = WannierModel.from_wannier_dir(primary_dir, fermi_energy_eV=args.fermi_energy)
    build_summary: dict[str, Any] = {
        "mode": "julia_autowannier",
        "exit_code": rc,
        "status": rep.get("status"),
        "target_rms_meV": rep.get("target_rms_meV"),
        "num_wann": w_primary.num_wann,
        "disk_usage": rep.get("disk_usage"),
    }

    # 2. Flat-band, QGT, and form-factor diagnostics on primary model
    flat_res = compute_property(
        "flat_band_analysis",
        w_primary,
        n_flat_bands=min(target_bands, w_primary.num_wann),
        fermi_energy_eV=w_primary.fermi_energy_eV,
        kmesh=kmesh_qgt,
    )
    qgt_res = compute_property(
        "quantum_metric_qgt",
        w_primary,
        n_flat_bands=min(target_bands, w_primary.num_wann),
        fermi_energy_eV=w_primary.fermi_energy_eV,
        kmesh=kmesh_qgt,
    )
    ff_res = compute_property(
        "form_factors",
        w_primary,
        kmesh=kmesh_qgt,
    )

    # 3. Optional band unfolding
    unfold_res = None
    if unfold_sc is not None:
        kpath = generate_high_symmetry_kpath(w_primary, points_per_segment=20)
        unfold_res = compute_property(
            "band_unfolding",
            w_primary,
            supercell_matrix=np.diag(np.asarray(unfold_sc, dtype=np.int64)),
            k_prim_fracs=kpath["k_fracs"],
        )

    # 4. Reference model for compression-vs-accuracy sweep
    ref_model: Optional[WannierModel] = None
    if args.reference_dir is not None:
        ref_model = WannierModel.from_wannier_dir(args.reference_dir, fermi_energy_eV=args.fermi_energy)
    else:
        ref_nw = max(sweep_counts)
        if ref_nw == w_primary.num_wann:
            ref_model = w_primary
        else:
            ref_dir = out_dir / f"wannier_ref_nw{ref_nw}"
            _run_julia_build(
                deeph_dir,
                ref_dir,
                num_wann=ref_nw,
                kmesh=kmesh,
                backend=args.backend,
                tolerance_meV=float(args.tolerance_meV),
                subspace_iters=int(args.subspace_iters),
                output_policy=args.output_policy,
                target_halfwidth_eV=args.target_halfwidth_eV,
                fermi_energy_eV=args.fermi_energy,
            )
            if (ref_dir / "wannier90_hr.dat").is_file():
                ref_model = WannierModel.from_wannier_dir(ref_dir, fermi_energy_eV=args.fermi_energy)

    compression_sweep: list[dict[str, Any]] = []
    for nw_c in sweep_counts:
        if nw_c == w_primary.num_wann:
            m_c = w_primary
        else:
            c_dir = out_dir / f"wannier_nw{nw_c}"
            if not (c_dir / "wannier90_hr.dat").is_file():
                rc_c, _ = _run_julia_build(
                    deeph_dir,
                    c_dir,
                    num_wann=nw_c,
                    kmesh=kmesh,
                    backend=args.backend,
                    tolerance_meV=float(args.tolerance_meV),
                    subspace_iters=int(args.subspace_iters),
                    output_policy=args.output_policy,
                    target_halfwidth_eV=args.target_halfwidth_eV,
                    fermi_energy_eV=args.fermi_energy,
                )
                if not (c_dir / "wannier90_hr.dat").is_file():
                    compression_sweep.append({"num_wann": nw_c, "status": "build_failed", "exit_code": rc_c})
                    continue
            m_c = WannierModel.from_wannier_dir(c_dir, fermi_energy_eV=args.fermi_energy)

        comp_res = compute_property(
            "moire_compression",
            m_c,
            reference_model=ref_model,
            n_flat_bands=min(target_bands, m_c.num_wann),
            fermi_energy_eV=m_c.fermi_energy_eV,
            kmesh=kmesh_qgt,
        )
        compression_sweep.append(
            {
                "num_wann": nw_c,
                "status": comp_res["status"],
                "data": comp_res["data"],
            }
        )

    elapsed_s = time.perf_counter() - t0
    final_report = {
        "plan": plan,
        "elapsed_seconds": round(elapsed_s, 3),
        "primary_build": build_summary,
        "flat_band_analysis": flat_res,
        "quantum_metric_qgt": qgt_res,
        "form_factors": ff_res,
        "band_unfolding": unfold_res,
        "compression_sweep": compression_sweep,
    }
    rep_path = out_dir / "supercell_report.json"
    rep_path.write_text(json.dumps(json_sanitize(final_report), indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "elapsed_seconds": round(elapsed_s, 3), "report": str(rep_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
