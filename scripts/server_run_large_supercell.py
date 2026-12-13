#!/usr/bin/env python3
"""Reproducible HPC driver for large supercell / TBG / moire Wannierization, band unfolding,
flat-band analysis, QGT / form-factors, and compression-vs-accuracy sweeps.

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
from aw_next.interpolation import generate_high_symmetry_kpath  # noqa: E402
from aw_next.model import WannierModel  # noqa: E402
from aw_next.pipeline import build_command  # noqa: E402
from aw_next.properties import compute_property  # noqa: E402
from aw_next.properties.registry import json_sanitize  # noqa: E402
from aw_next.refine import refine_model_for_property  # noqa: E402


def _parse_int_list(raw: str, *, expected_len: Optional[int] = None, name: str = "list") -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if expected_len is not None and len(vals) != expected_len:
        raise ValueError(f"{name} must have {expected_len} comma-separated integers, got {raw!r}")
    if not vals:
        raise ValueError(f"{name} must not be empty")
    return vals


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Server-scale supercell / TBG / moire Wannierization & quantum-geometry sweep driver",
    )
    ap.add_argument("--deeph-dir", required=True, help="Input DeepH v0/v1 supercell directory")
    ap.add_argument("--out-dir", required=True, help="Output directory for Wannier models and JSON/CSV reports")
    ap.add_argument("--target-bands", type=int, default=4, help="Target flat-band manifold size (default: 4)")
    ap.add_argument(
        "--target-halfwidth-eV",
        type=float,
        default=None,
        help="Optional halfwidth around Ef (eV) for inertia-free sparse_shift_invert targeting (defaults to 0.5 eV when backend=sparse_shift_invert)",
    )
    ap.add_argument("--kmesh", default="3,3,1", help="Training k-mesh nx,ny,nz (default: 3,3,1)")
    ap.add_argument("--kmesh-qgt", default="9,9,1", help="Evaluation k-mesh for flat-band/QGT/form-factors (default: 9,9,1)")
    ap.add_argument("--band-sweep", default=None, help="Comma-separated Wannier band counts for compression sweep (e.g. 4,8,12)")
    ap.add_argument("--reference-dir", default=None, help="Optional pre-built reference Wannier directory for compression sweep")
    ap.add_argument(
        "--backend",
        choices=("auto", "dense_scipy", "sparse_shift_invert", "external_subprocess"),
        default="sparse_shift_invert",
        help="Eigensolver backend for large supercells (default: sparse_shift_invert)",
    )
    ap.add_argument("--fermi-energy", type=float, default=None, help="Optional Fermi energy override (eV)")
    ap.add_argument("--tolerance-meV", type=float, default=2.0, help="Target band RMS tolerance in meV (default: 2.0)")
    ap.add_argument("--subspace-iters", type=int, default=300, help="Subspace optimization iterations (default: 300)")
    ap.add_argument("--auto-refine", action="store_true", help="Enable outer property-aware refinement loop")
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
        "deeph_dir": str(deeph_dir),
        "deeph_exists": deeph_dir.is_dir(),
        "out_dir": str(out_dir),
        "target_bands": target_bands,
        "kmesh": kmesh,
        "kmesh_qgt": kmesh_qgt,
        "backend": args.backend,
        "tolerance_meV": float(args.tolerance_meV),
        "auto_refine": bool(args.auto_refine),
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

    ir = DeepHAdapter.load(deeph_dir)
    if args.fermi_energy is not None:
        ir.fermi_energy_eV = float(args.fermi_energy)

    extra_cli_overrides: dict[str, Any] = {}
    if args.fermi_energy is not None:
        extra_cli_overrides["fermi_energy_eV"] = float(args.fermi_energy)

    def _build_overrides(nw_val: int) -> dict[str, Any]:
        ov: dict[str, Any] = {
            "num_wann": nw_val,
            "kmesh": kmesh,
            "eigensolver_backend": args.backend,
            "tolerance_meV": float(args.tolerance_meV),
            "subspace_opt_iters": int(args.subspace_iters),
            **extra_cli_overrides,
        }
        if args.target_halfwidth_eV is not None:
            ov["target_halfwidth_eV"] = float(args.target_halfwidth_eV)
        elif args.backend == "sparse_shift_invert":
            # SparseShiftInvertBackend does not expose Sylvester inertia above dense_threshold;
            # use energy halfwidth around Ef so large supercells (n_ao > 512) run out of the box.
            ov["target_halfwidth_eV"] = 0.5
        else:
            ov["target_count"] = nw_val if nw_val % 2 == 0 else nw_val + 1
        return ov

    # 1. Primary flat-band Wannierization (property-aware refinement or direct build)
    primary_dir = out_dir / f"wannier_nw{target_bands}"
    if args.auto_refine:
        ref_res = refine_model_for_property(
            ir,
            "flat_band",
            out_dir=primary_dir,
            base_kmesh=kmesh,
            fermi_energy_eV=ir.fermi_energy_eV,
            auto_refine=True,
            tolerance_meV=float(args.tolerance_meV),
            subspace_opt_iters=args.subspace_iters,
            backend=args.backend,
        )
        w_primary = ref_res.best_model
        build_summary: dict[str, Any] = {
            "mode": "refine_model_for_property",
            "status": ref_res.status.to_dict(),
            "error_history": ref_res.error_history,
            "num_wann": w_primary.num_wann,
        }
    else:
        rc, rep = build_command(
            deeph_dir,
            primary_dir,
            cli_overrides=_build_overrides(target_bands),
        )
        if (
            not (primary_dir / "wannier90_hr.dat").is_file()
            and args.target_halfwidth_eV is None
            and "ERR_EMPTY_WINDOW" in str(rep.get("error") or "")
        ):
            # Coarse meshes (e.g. 2x2x1 on honeycomb TBG) may miss the Dirac K-point;
            # retry once with a wider window only when the user did not pin --target-halfwidth-eV.
            ov_wide = _build_overrides(target_bands)
            ov_wide["target_halfwidth_eV"] = max(1.5, float(ov_wide.get("target_halfwidth_eV", 0.5)) * 3.0)
            rc, rep = build_command(deeph_dir, primary_dir, cli_overrides=ov_wide)
        if not (primary_dir / "wannier90_hr.dat").is_file():
            sys.stderr.write(f"Wannier build failed with exit code {rc}: {rep.get('error') or rep.get('process', {}).get('reason')}\n")
            (out_dir / "supercell_report.json").write_text(json.dumps(json_sanitize(rep), indent=2), encoding="utf-8")
            return rc or 1
        w_primary = WannierModel.from_wannier_dir(primary_dir)
        build_summary = {
            "mode": "build_command",
            "exit_code": rc,
            "status": rep.get("status"),
            "target_rms_meV": rep.get("target_rms_meV"),
            "num_wann": w_primary.num_wann,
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
        band_indices=list(range(min(target_bands, w_primary.num_wann))),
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
        ref_model = WannierModel.from_wannier_dir(args.reference_dir)
    else:
        ref_nw = max(sweep_counts)
        if ref_nw == w_primary.num_wann:
            ref_model = w_primary
        else:
            ref_dir = out_dir / f"wannier_ref_nw{ref_nw}"
            rc_r, _ = build_command(
                deeph_dir,
                ref_dir,
                cli_overrides=_build_overrides(ref_nw),
            )
            if (ref_dir / "wannier90_hr.dat").is_file():
                ref_model = WannierModel.from_wannier_dir(ref_dir)

    compression_sweep: list[dict[str, Any]] = []
    for nw_c in sweep_counts:
        if nw_c == w_primary.num_wann:
            m_c = w_primary
        else:
            c_dir = out_dir / f"wannier_nw{nw_c}"
            if not (c_dir / "wannier90_hr.dat").is_file():
                rc_c, _ = build_command(
                    deeph_dir,
                    c_dir,
                    cli_overrides=_build_overrides(nw_c),
                )
                if not (c_dir / "wannier90_hr.dat").is_file():
                    compression_sweep.append({"num_wann": nw_c, "status": "build_failed", "exit_code": rc_c})
                    continue
            m_c = WannierModel.from_wannier_dir(c_dir)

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
