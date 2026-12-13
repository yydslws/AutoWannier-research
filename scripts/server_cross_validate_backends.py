#!/usr/bin/env python3
"""Reproducible external-backend and dual AO-vs-Wannier cross-validation driver.

Runs `detect_external_backends()` and `run_external_backend()` across:
  wannier90, postw90, wannierberri, wanniertools, hoptb, z2pack
(cleanly skipping missing tools locally with `execution="unsupported"` and explicit blockers),
and optionally runs `cross_validate_ao_vs_wannier()` when both `--deeph-dir` and `--model-dir`
are provided.

Example (server or local):
  python3 scripts/server_cross_validate_backends.py \
      --model-dir /path/to/wannier_out \
      --deeph-dir /path/to/deeph_dir \
      --out-dir /path/to/xval_out
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTO_ROOT = REPO_ROOT / "autowannier_prototype"
if str(PROTO_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTO_ROOT))

from aw_next.adapters.deeph import DeepHAdapter, detect_spin_mode  # noqa: E402
from aw_next.analytical_models import (  # noqa: E402
    make_1d_chain,
    make_haldane_2d,
    make_kane_mele_2d,
    make_massive_dirac_2d,
    make_qwz_2d,
    make_rashba_2d,
)
from aw_next.backends.external import (  # noqa: E402
    cross_validate_ao_vs_wannier,
    detect_external_backends,
    run_external_backend,
)
from aw_next.ir import SpinMode  # noqa: E402
from aw_next.model import WannierModel  # noqa: E402
from aw_next.operators import build_ao_spin_operators  # noqa: E402
from aw_next.properties.registry import json_sanitize  # noqa: E402

DEFAULT_BACKENDS = ("wannier90", "postw90", "wannierberri", "wanniertools", "hoptb", "z2pack")
DEFAULT_PROPERTIES = ("bands", "band_edges_and_gaps", "dos", "berry_curvature_grid", "ahc", "z2")

_ANALYTICAL_FACTORIES = {
    "1d_chain": make_1d_chain,
    "massive_dirac_2d": make_massive_dirac_2d,
    "haldane_2d": make_haldane_2d,
    "qwz_2d": make_qwz_2d,
    "kane_mele_2d": make_kane_mele_2d,
    "rashba_2d": make_rashba_2d,
}


def _parse_csv(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _parse_kmesh(raw: Optional[str]) -> Optional[list[int]]:
    if not raw:
        return None
    parts = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if len(parts) != 3 or any(p < 1 for p in parts):
        raise ValueError(f"--kmesh must be three positive integers nx,ny,nz, got {raw!r}")
    return parts


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Cross-validate AutoWannier models against Wannier90/postw90, WannierBerri, WannierTools, HopTB.jl, Z2Pack, and AO reference",
    )
    ap.add_argument("--model-dir", default=None, help="Wannier output directory (wannier90_tb.dat / wannier90_hr.dat)")
    ap.add_argument("--deeph-dir", default=None, help="Optional DeepH v0/v1 AO input directory for dual AO-vs-Wannier validation")
    ap.add_argument(
        "--analytical",
        choices=sorted(_ANALYTICAL_FACTORIES.keys()),
        default=None,
        help="Optional analytical model to use instead of --model-dir",
    )
    ap.add_argument("--out-dir", required=True, help="Output directory for prepared backend inputs and report JSON")
    ap.add_argument("--out-json", default=None, help="Optional explicit path for comparison JSON report")
    ap.add_argument(
        "--backends",
        default=",".join(DEFAULT_BACKENDS),
        help=f"Comma-separated external backends (default: {','.join(DEFAULT_BACKENDS)})",
    )
    ap.add_argument(
        "--properties",
        default=",".join(DEFAULT_PROPERTIES),
        help="Comma-separated properties for AO-vs-Wannier cross-validation",
    )
    ap.add_argument("--kmesh", default=None, help="Optional k-mesh nx,ny,nz")
    ap.add_argument("--fermi-energy", type=float, default=None, help="Optional Fermi energy override (eV)")
    ap.add_argument("--task", default="ahc", help="External backend task hint (default: ahc)")
    ap.add_argument("--timeout", type=int, default=180, help="Subprocess timeout per backend in seconds (default: 180)")
    ap.add_argument("--dry-run", action="store_true", help="Detect external backends and print plan without running computations")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    backends = _parse_csv(args.backends)
    properties = _parse_csv(args.properties)
    kmesh = _parse_kmesh(args.kmesh)
    out_dir = Path(args.out_dir)
    out_json = Path(args.out_json) if args.out_json else (out_dir / "cross_validation_report.json")

    detection = detect_external_backends(probe_versions=True)

    if args.dry_run:
        summary = {
            "dry_run": True,
            "model_dir": args.model_dir,
            "deeph_dir": args.deeph_dir,
            "analytical": args.analytical,
            "requested_backends": backends,
            "requested_properties": properties,
            "kmesh": kmesh,
            "out_dir": str(out_dir),
            "out_json": str(out_json),
            "backend_detection": detection,
        }
        print(json.dumps(json_sanitize(summary), indent=2))
        return 0

    w_model: Optional[WannierModel] = None
    ao_model: Optional[WannierModel] = None

    if args.analytical is not None:
        w_model, _ = _ANALYTICAL_FACTORIES[args.analytical]()
    elif args.model_dir is not None:
        m_dir = Path(args.model_dir)
        if not m_dir.is_dir():
            sys.stderr.write(f"Error: --model-dir does not exist: {m_dir}\n")
            return 4
        w_model = WannierModel.from_wannier_dir(m_dir, fermi_energy_eV=args.fermi_energy)

    if args.deeph_dir is not None:
        d_dir = Path(args.deeph_dir)
        if not d_dir.is_dir():
            sys.stderr.write(f"Error: --deeph-dir does not exist: {d_dir}\n")
            return 4
        ir = DeepHAdapter.load(d_dir)
        if args.fermi_energy is not None:
            ir.fermi_energy_eV = float(args.fermi_energy)
        smode, _, _ = detect_spin_mode(ir)
        if ir.spin_R is None and smode in (SpinMode.NONCOLLINEAR, SpinMode.NONCOLLINEAR_MAGNETIC):
            spin_ops, _, _ = build_ao_spin_operators(ir, spin_mode=smode)
            if spin_ops is not None:
                ir.spin_R = spin_ops
        ao_model = WannierModel.from_tight_binding_ir(ir, spin_mode=smode)

    target_model = w_model if w_model is not None else ao_model
    if target_model is None:
        sys.stderr.write("Error: provide at least one of --model-dir, --deeph-dir, or --analytical (or pass --dry-run).\n")
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)

    external_results: dict[str, Any] = {}
    for bname in backends:
        b_out = out_dir / f"backend_{bname}"
        external_results[bname] = run_external_backend(
            bname,
            target_model,
            out_dir=b_out,
            timeout=int(args.timeout),
            fermi_energy_eV=args.fermi_energy if args.fermi_energy is not None else target_model.fermi_energy_eV,
            kmesh=kmesh,
            task=args.task,
        )

    ao_vs_wannier: Optional[dict[str, Any]] = None
    if ao_model is not None and w_model is not None:
        window_eV: Optional[tuple[float, float]] = None
        if args.model_dir is not None:
            rep_p = Path(args.model_dir) / "report.json"
            if rep_p.is_file():
                try:
                    rep_d = json.loads(rep_p.read_text(encoding="utf-8"))
                    tw = rep_d.get("target_window_eV")
                    if isinstance(tw, (list, tuple)) and len(tw) == 2 and all(isinstance(v, (int, float)) for v in tw):
                        window_eV = (float(tw[0]), float(tw[1]))
                except Exception:
                    window_eV = None
        ao_vs_wannier = cross_validate_ao_vs_wannier(
            ao_model,
            w_model,
            properties=properties,
            kmesh=kmesh,
            fermi_energy_eV=args.fermi_energy,
            window_eV=window_eV,
        )

    report = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            "model_dir": args.model_dir,
            "deeph_dir": args.deeph_dir,
            "analytical": args.analytical,
            "num_wann": target_model.num_wann,
            "dimension": target_model.dimension,
            "fermi_energy_eV": target_model.fermi_energy_eV,
            "position_operator_mode": target_model.position_operator_mode,
            "spin_operator_mode": target_model.spin_operator_mode,
        },
        "backend_detection": detection,
        "external_backends": external_results,
        "ao_vs_wannier": ao_vs_wannier,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(json_sanitize(report), indent=2), encoding="utf-8")

    summary_out = {
        "report": str(out_json),
        "available_backends": detection["available"],
        "blocked_backends": detection["blocked"],
        "ao_vs_wannier_passed": ao_vs_wannier.get("overall_passed") if ao_vs_wannier else None,
    }
    print(json.dumps(summary_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
